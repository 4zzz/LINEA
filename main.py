# Copyright (c) 2022 IDEA. All Rights Reserved.
# ------------------------------------------------------------------------
import argparse
import datetime
import json
import math
import platform
import random
import shutil
import subprocess
import sys
import tempfile
import time
from bisect import bisect_right
from pathlib import Path
from collections import Counter
import os
import numpy as np

import torch
from torch.utils.data import DataLoader, DistributedSampler

from util.create_model import SUPPLIED_LINE_MODELS
from util.get_param_dicts import get_optim_params
from util.slconfig import DictAction, SLConfig
from util.experiment_tags import (
    resolve_experiment_text,
    validate_tags,
    write_experiment_tags,
    write_experiment_text_metadata,
)
from util.profiler import stats
from util.git_utils import git_output, git_repository_root
import util.misc as utils

from datasets import build_dataset, LineEvaluator, BatchImageCollateFunction
from datasets.loader import build_training_dataloader, dataloader_kwargs as _dataloader_kwargs
from engine import apply_training_loss_schedule, get_amp_dtype, train_one_epoch, evaluate, test

from tensorboardX import SummaryWriter
from warmup import LinearWarmup


CODEBASE_NAME = 'linea'


def get_args_parser():
    parser = argparse.ArgumentParser('Set transformer detector', add_help=False)
    parser.add_argument('--config_file', '-c', type=str, required=True)
    parser.add_argument('--options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config, the key-value pair '
        'in xxx=yyy format will be merged into config file.')

    # dataset parameters
    parser.add_argument('--coco_path', type=str, default='data/wireframe_processed')
    # training parameters
    # parser.add_argument('--output_dir', default='',
    #                     help='path where to save, empty for no saving')
    parser.add_argument('--device', default='cuda',
                        help='device to use for training / testing')
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--resume', default='', help='resume from checkpoint')
    parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                        help='start epoch')
    parser.add_argument('--eval', action='store_true')
    parser.add_argument('--num_workers', default=10, type=int)
    parser.add_argument('--prefetch_factor', '--pretech_factor', dest='prefetch_factor', default=None, type=int)
    parser.add_argument('--no_save_checkpoints', action='store_true')
    parser.add_argument('--no_eval_during_train', action='store_true')
    parser.add_argument('--find_unused_params', action='store_true')

    # distributed training parameters
    parser.add_argument('--world_size', default=1, type=int,
                        help='number of distributed processes')
    parser.add_argument('--rank', default=0, type=int,
                        help='number of distributed processes')
    parser.add_argument("--local_rank", type=int, help='local rank for DistributedDataParallel')
    parser.add_argument('--amp', action='store_true',
                        help="Train with mixed precision")
    parser.add_argument(
        '--amp-dtype',
        dest='_cli_amp_dtype',
        choices=('float16', 'bfloat16'),
        default=None,
        help='autocast dtype; overrides amp_dtype from the config',
    )
    parser.add_argument('--print_freq', default=500, type=int, help='number of distributed processes')
    parser.add_argument(
        '--experiment-tags',
        '--experiment_tags',
        dest='_cli_experiment_tags',
        nargs='+',
        default=None,
        help='custom lowercase tags to add to experiment_tags.json',
    )
    parser.add_argument(
        '--experiment-name',
        '--experiment_name',
        dest='_cli_experiment_name',
        default=None,
        help='human-readable name written to experiment_name.txt',
    )
    parser.add_argument(
        '--experiment-description',
        '--experiment_description',
        dest='_cli_experiment_description',
        default=None,
        help='description written to experiment_description.txt',
    )

    return parser


def _json_safe(value):
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return str(value)


def _git_metadata(untracked_pathspecs=None):
    repository_root = git_repository_root(Path(__file__).resolve().parent)
    metadata = {'name': CODEBASE_NAME}
    commands = {
        'commit': ['git', 'rev-parse', 'HEAD'],
        'branch': ['git', 'rev-parse', '--abbrev-ref', 'HEAD'],
        'status_short': ['git', 'status', '--short'],
        'diff_head_binary': ['git', 'diff', 'HEAD', '--binary'],
    }
    for key, command in commands.items():
        metadata[key] = git_output(command, repository_root)
    metadata['untracked_files'] = []
    metadata['untracked_diff_binary'] = None
    if repository_root is None:
        return metadata
    untracked_command = ['git', 'ls-files', '--others', '--exclude-standard']
    if untracked_pathspecs is not None:
        if (not isinstance(untracked_pathspecs, (list, tuple)) or not untracked_pathspecs
                or not all(isinstance(item, str) and item for item in untracked_pathspecs)):
            raise ValueError('snapshot_untracked_pathspecs must be a non-empty list of Git pathspecs')
        untracked_command.extend(['--', *untracked_pathspecs])
        metadata['untracked_pathspecs'] = untracked_pathspecs
    try:
        untracked_output = subprocess.check_output(
            untracked_command,
            cwd=repository_root,
            text=True,
            stderr=subprocess.DEVNULL,
        )
        untracked_files = [line for line in untracked_output.splitlines() if line]
        metadata['untracked_files'] = untracked_files
        patches = []
        skip_prefixes = ('output/', 'logs/')
        max_untracked_diff_bytes = 1_000_000
        for path in untracked_files:
            normalized_path = path.replace(os.sep, '/')
            if normalized_path.startswith(skip_prefixes):
                patches.append(f'# Skipped generated untracked file: {path}\n')
                continue
            try:
                if os.path.getsize(repository_root / path) > max_untracked_diff_bytes:
                    patches.append(f'# Skipped large untracked file: {path}\n')
                    continue
            except OSError:
                patches.append(f'# Could not stat untracked file: {path}\n')
                continue
            try:
                patch = subprocess.run(
                    ['git', 'diff', '--no-index', '--binary', '/dev/null', path],
                    cwd=repository_root,
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    check=False,
                ).stdout
                if patch:
                    patches.append(patch)
            except Exception:
                patches.append(f'# Could not diff untracked file: {path}\n')
        metadata['untracked_diff_binary'] = ''.join(patches)
    except Exception:
        pass
    return metadata


def _proc_meminfo():
    meminfo_path = Path('/proc/meminfo')
    if not meminfo_path.exists():
        return None
    meminfo = {}
    try:
        with meminfo_path.open() as f:
            for line in f:
                key, value = line.split(':', 1)
                meminfo[key] = value.strip()
    except Exception:
        return None
    return meminfo


def _cuda_devices():
    cuda = {
        'is_available': torch.cuda.is_available(),
        'device_count': torch.cuda.device_count(),
        'devices': [],
    }
    for index in range(torch.cuda.device_count()):
        try:
            props = torch.cuda.get_device_properties(index)
            cuda['devices'].append({
                'index': index,
                'name': props.name,
                'total_memory_bytes': props.total_memory,
                'major': props.major,
                'minor': props.minor,
                'multi_processor_count': props.multi_processor_count,
            })
        except Exception as exc:
            cuda['devices'].append({
                'index': index,
                'error': str(exc),
            })
    return cuda


def _nvidia_smi():
    try:
        return subprocess.check_output(
            [
                'nvidia-smi',
                '--query-gpu=index,name,uuid,memory.total,driver_version',
                '--format=csv,noheader',
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return None


def _selected_environment():
    prefixes = ('SLURM_',)
    names = {
        'CUDA_VISIBLE_DEVICES',
        'NVIDIA_VISIBLE_DEVICES',
        'LOCAL_RANK',
        'RANK',
        'WORLD_SIZE',
        'MASTER_ADDR',
        'MASTER_PORT',
        'HOSTNAME',
    }
    return {
        key: value
        for key, value in sorted(os.environ.items())
        if key in names or any(key.startswith(prefix) for prefix in prefixes)
    }


def _machine_metadata():
    return {
        'hostname': platform.node(),
        'platform': platform.platform(),
        'system': platform.system(),
        'release': platform.release(),
        'version': platform.version(),
        'machine': platform.machine(),
        'processor': platform.processor(),
        'cpu_count': os.cpu_count(),
        'meminfo': _proc_meminfo(),
        'cuda': _cuda_devices(),
        'nvidia_smi': _nvidia_smi(),
        'environment': _selected_environment(),
    }


def save_run_metadata(args):
    if not getattr(args, 'output_dir', None) or not utils.is_main_process():
        return

    output_dir = Path(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    cmdline = {
        'argv': sys.argv,
        'cwd': os.getcwd(),
    }
    with open(output_dir / 'cmdline.json', 'w') as f:
        json.dump(cmdline, f, indent=2)

    effective_config = {
        'args': _json_safe(vars(args)),
        'effective_seed': args.seed + utils.get_rank() if hasattr(args, 'seed') else None,
        'python': sys.version,
        'torch': {
            'version': torch.__version__,
            'cuda': torch.version.cuda,
            'cudnn': torch.backends.cudnn.version(),
        },
    }
    with open(output_dir / 'effective_config.json', 'w') as f:
        json.dump(effective_config, f, indent=2, sort_keys=True)

    with open(output_dir / 'codebase.json', 'w') as f:
        json.dump(_git_metadata(getattr(args, 'snapshot_untracked_pathspecs', None)), f, indent=2, sort_keys=True)
    (output_dir / 'codebase_name.txt').write_text(CODEBASE_NAME + '\n', encoding='utf-8')

    with open(output_dir / 'machine.json', 'w') as f:
        json.dump(_machine_metadata(), f, indent=2, sort_keys=True)

    write_experiment_tags(output_dir, args)
    write_experiment_text_metadata(
        output_dir,
        name=getattr(args, 'experiment_name', None),
        description=getattr(args, 'experiment_description', None),
    )


def create(args, classname):
    # we use register to maintain models from catdet6 on.
    from models.registry import MODULE_BUILD_FUNCS
    class_module = getattr(args, classname)
    assert class_module in MODULE_BUILD_FUNCS._module_dict
    build_func = MODULE_BUILD_FUNCS.get(class_module)
    return build_func(args)


def _update_schedule_options(args):
    eval_interval = getattr(args, 'eval_interval_updates', None)
    if eval_interval is not None and (type(eval_interval) is not int or eval_interval < 1):
        raise ValueError('eval_interval_updates must be a positive integer or None')
    milestones = getattr(args, 'lr_drop_updates', None)
    if type(milestones) is int:
        milestones = [milestones]
    if milestones is not None:
        if not isinstance(milestones, (list, tuple)) or any(
            type(update) is not int or update < 1 for update in milestones
        ):
            raise ValueError('lr_drop_updates must contain positive integers')
        milestones = sorted(milestones)
    resume_updates = getattr(args, 'resume_optimizer_updates', None)
    if resume_updates is not None and (type(resume_updates) is not int or resume_updates < 0):
        raise ValueError('resume_optimizer_updates must be a nonnegative integer or None')
    return eval_interval, milestones, resume_updates


def _update_lr_scheduler(optimizer, milestones, warmup_steps, optimizer_updates):
    def lr_factor(updates):
        warmup = min(1.0, (updates + 1) / warmup_steps) if warmup_steps else 1.0
        return warmup * 0.1 ** bisect_right(milestones, updates)

    for group in optimizer.param_groups:
        group.setdefault('initial_lr', group['lr'])
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_factor, last_epoch=optimizer_updates - 1)


def _training_rng_state(device):
    return {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
        'torch': torch.get_rng_state(),
        'cuda': torch.cuda.get_rng_state(device) if device.type == 'cuda' else None,
    }


def _restore_training_rng_state(state, device):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if device.type == 'cuda' and state['cuda'] is not None:
        torch.cuda.set_rng_state(state['cuda'], device)


def _write_training_checkpoint(state, output_dir, names):
    # Publish only complete files and serialize the payload once for all aliases.
    with tempfile.TemporaryDirectory(prefix='.checkpoint-', dir=output_dir) as temporary:
        temporary = Path(temporary)
        snapshot = temporary / 'snapshot.pth'
        torch.save(state, snapshot)
        for name in names:
            alias = temporary / name
            try:
                os.link(snapshot, alias)
            except OSError:
                shutil.copyfile(snapshot, alias)
            alias.replace(output_dir / name)


def _validation_logged(log, update, epoch, metric=None):
    if log.is_file():
        with log.open() as records:
            for line in records:
                record = json.loads(line) if line.strip() else {}
                if (record.get('optimizer_updates') == update and record.get('epoch') == epoch
                        and (metric is None or metric in record)):
                    return True
    return False


class _BestValidationCheckpoint:
    def __init__(self, output_dir, metric):
        if not isinstance(metric, str) or not metric.removeprefix('test_').strip():
            raise ValueError('checkpoint_best_metric must name a validation loss')
        self.key = metric.removeprefix('test_')
        self.output_dir = output_dir
        self.path = output_dir / 'checkpoint_best.pth'
        self.value = math.inf
        if self.path.is_file():
            best = torch.load(self.path, mmap=True, map_location='cpu', weights_only=False)['best_validation']
            if best['metric'] != self.key:
                raise ValueError(f'{self.path} tracks {best["metric"]!r}. Use a separate output directory '
                                 f'to track {self.key!r}.')
            self.value = best['value']

    def consider(self, stats, source):
        if self.key not in stats:
            raise ValueError(f'Unknown checkpoint_best_metric {self.key!r}. '
                             f'Available validation metrics: {", ".join(sorted(stats))}')
        value = float(stats[self.key])
        if not math.isfinite(value) or value >= self.value:
            return
        # Use the exact pre-validation snapshot, including optimizer and mid-epoch replay state.
        state = torch.load(source, mmap=True, map_location='cpu', weights_only=False)
        state['best_validation'] = {'metric': self.key, 'value': value}
        names = [self.path.name]
        latest = self.output_dir / 'checkpoint.pth'
        if latest.exists() and source.samefile(latest):
            names.append(latest.name)  # Share storage when latest is also best.
        _write_training_checkpoint(state, self.output_dir, names)
        self.value = value
        print(f'Saved {self.path.name} at epoch {state["epoch"]}, update {state["optimizer_updates"]}: '
              f'test_{self.key}={value:.6g}', flush=True)


def main(args):
    utils.init_distributed_mode(args)
    # load cfg file and update the args
    time.sleep(args.rank * 0.02)
    cfg = SLConfig.fromfile(args.config_file)
    if args.options is not None:
        cfg.merge_from_dict(args.options)
    
    cfg_dict = cfg._cfg_dict.to_dict()
    args_vars = vars(args)

    for k,v in cfg_dict.items():
        if k not in args_vars:
            setattr(args, k, v)
        else:
            raise ValueError("Key {} can used by args only".format(k))

    config_amp_dtype = getattr(args, 'amp_dtype', 'float16')
    args.amp_dtype = args._cli_amp_dtype or config_amp_dtype
    del args._cli_amp_dtype
    get_amp_dtype(args)
    eval_interval, update_milestones, resume_updates = _update_schedule_options(args)
    if args.no_eval_during_train:
        eval_interval = None

    config_tags = validate_tags(getattr(args, 'experiment_tags', []))
    cli_tags = validate_tags(getattr(args, '_cli_experiment_tags', []))
    args.experiment_tags = sorted(set(config_tags) | set(cli_tags))
    del args._cli_experiment_tags
    args.experiment_name = resolve_experiment_text(
        getattr(args, 'experiment_name', None),
        args._cli_experiment_name,
        'experiment_name',
    )
    args.experiment_description = resolve_experiment_text(
        getattr(args, 'experiment_description', None),
        args._cli_experiment_description,
        'experiment_description',
        multiline=True,
    )
    del args._cli_experiment_name
    del args._cli_experiment_description

    # setup tensorboar writer
    if not args.eval:
        writer = SummaryWriter(args.output_dir)
        os.makedirs(args.output_dir, exist_ok=True)

    if args.eval:
        if 'HGNetv2' in args.backbone:
            args.pretrained = False

    # setup eval_spatial_size
    if args.eval_spatial_size is not None and isinstance(args.eval_spatial_size, int):
        size = args.eval_spatial_size
        args.eval_spatial_size = [size, size]

    if args.eval_spatial_size is not None and hasattr(args.eval_spatial_size, "__len__") and len(args.eval_spatial_size) == 2:
        assert args.eval_spatial_size[0] == args.eval_spatial_size[1], 'We only support square shapes'
    save_run_metadata(args)
    device = torch.device(args.device)
    dataloader_kwargs = _dataloader_kwargs(args)

    print(args)

    # fix the seed for reproducibility
    seed = args.seed + utils.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    # build model
    model, postprocessors = create(args, 'modelname')
    criterion = create(args, 'criterionname')
    model.to(device)

    model_without_ddp = model
    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu], find_unused_parameters=args.find_unused_params)
        model_without_ddp = model.module
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)

    param_dicts = get_optim_params(args.model_parameters, model_without_ddp)
    optimizer = torch.optim.AdamW(param_dicts, lr=args.lr, betas=args.betas, weight_decay=args.weight_decay)

    evaluate_gt_lines = args.eval and args.modelname in SUPPLIED_LINE_MODELS
    if evaluate_gt_lines:
        dataset_val = build_dataset(image_set='val', args=args)
        data_loader_val = build_training_dataloader(dataset_val, args, 'val')
    elif args.eval:
        dataset_val = build_dataset(image_set='val', args=args)
        if args.distributed:
            sampler_val = DistributedSampler(dataset_val, shuffle=False)
        else:
            sampler_val = torch.utils.data.SequentialSampler(dataset_val)

        data_loader_val = DataLoader(
            dataset_val,
            64,
            sampler=sampler_val,
            drop_last=False,
            collate_fn=BatchImageCollateFunction(),
            **dataloader_kwargs,
        )
    else:
        dataset_train = build_dataset(image_set='train', args=args)
        dataset_val = build_dataset(image_set='val', args=args)
        data_loader_train = build_training_dataloader(dataset_train, args, 'train')
        data_loader_val = build_training_dataloader(dataset_val, args, 'val')
        sampler_train = data_loader_train.batch_sampler
        if not hasattr(sampler_train, 'set_epoch'):
            sampler_train = data_loader_train.sampler

    amp_dtype = get_amp_dtype(args)
    scaler = torch.amp.GradScaler(
        str(device),
        enabled=args.amp and amp_dtype == torch.float16,
    )

    output_dir = Path(args.output_dir)
    resumed_schedule = None
    resumed_warmup = None
    resumed_schedule_unit = 'epoch'
    optimizer_updates = 0
    batches_completed = 0
    resumed_rng = None
    boundary_rng = None
    retry_validation_epoch = None
    retry_epoch_stats = None
    last_schedule_step = None
    best_metric = getattr(args, 'checkpoint_best_metric', None)

    if args.resume:
        checkpoint = torch.load(args.resume, map_location='cpu', weights_only=False)   
        model_without_ddp.load_state_dict(checkpoint['model'], strict=False)

        if not args.eval and 'optimizer' in checkpoint and 'lr_scheduler' in checkpoint and 'epoch' in checkpoint:
            configured_lrs = [group['lr'] for group in optimizer.param_groups]
            optimizer.load_state_dict(checkpoint['optimizer'])
            for group, lr in zip(optimizer.param_groups, configured_lrs):
                group['lr'] = group['initial_lr'] = lr
            resumed_schedule = checkpoint['lr_scheduler']
            resumed_warmup = checkpoint.get('warmup_scheduler')
            resumed_schedule_unit = checkpoint.get('lr_schedule_unit', 'epoch')
            args.start_epoch = checkpoint['epoch'] + 1
            batches_completed = checkpoint.get('batches_completed', 0)
            states = checkpoint.get('training_rng_by_rank')
            if batches_completed:
                args.start_epoch = checkpoint['epoch']
                saved_args = checkpoint['args']
                if (checkpoint['batches_per_epoch'] != len(data_loader_train)
                        or len(states) != utils.get_world_size()
                        or saved_args.seed != args.seed
                        or saved_args.num_workers != args.num_workers
                        or getattr(saved_args, 'batch_size_train', None) != getattr(args, 'batch_size_train', None)):
                    raise ValueError('Mid-epoch resume requires the original training loader layout, '
                                     'seed, worker count, and world size.')
                resumed_rng = states[utils.get_rank()]
            elif states is not None and len(states) == utils.get_world_size():
                boundary_rng = states[utils.get_rank()]['current']
            if resume_updates is not None:
                optimizer_updates = resume_updates
            elif 'optimizer_updates' in checkpoint:
                optimizer_updates = checkpoint['optimizer_updates']
            else:
                optimizer_updates = (
                    resumed_warmup['last_step'] if resumed_warmup is not None
                    else args.start_epoch * len(data_loader_train)
                )
                print(f'Legacy checkpoint: inferred {optimizer_updates} prior optimizer updates. '
                      'Set resume_optimizer_updates to supply an exact count.')
            if (eval_interval is not None and checkpoint.get('pending_update_validation')
                    and optimizer_updates == checkpoint['optimizer_updates']
                    and Path(args.resume).resolve().parent == output_dir.resolve()):
                retry_validation_epoch = checkpoint['epoch']
            elif (best_metric is not None and eval_interval is None and not args.no_eval_during_train
                  and 'pending_epoch_stats' in checkpoint and optimizer_updates == checkpoint['optimizer_updates']
                  and Path(args.resume).resolve().parent == output_dir.resolve()):
                retry_validation_epoch = checkpoint['epoch']
                retry_epoch_stats = checkpoint['pending_epoch_stats']
                last_schedule_step = checkpoint['validation_schedule_step']
            scaler_state = checkpoint.get('scaler')
            if scaler.is_enabled() and scaler_state is not None:
                scaler.load_state_dict(scaler_state)
            elif scaler.is_enabled() and scaler_state is None:
                print('Warning: checkpoint has no AMP GradScaler state; using a fresh scaler.')
        del checkpoint

    if evaluate_gt_lines:
        evaluate(model, criterion, postprocessors, data_loader_val, device, args.output_dir, args=args)
        return
    if args.eval:
        evaluator = LineEvaluator()
        test_stats = test(model, criterion, postprocessors, evaluator,
                        data_loader_val, device, args.output_dir, args=args)
        return

    if update_milestones is not None:
        lr_scheduler = _update_lr_scheduler(
            optimizer, update_milestones, args.warmup_iters if args.use_warmup else 0,
            optimizer_updates)
        warmup_scheduler = None
    else:
        if isinstance(args.lr_drop_list, int):
            args.lr_drop_list = [args.lr_drop_list]
        lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=args.lr_drop_list, gamma=0.1)
        warmup_scheduler = LinearWarmup(lr_scheduler, args.warmup_iters) if args.use_warmup else None
        if resumed_schedule is not None:
            if resumed_schedule_unit == 'epoch':
                lr_scheduler.load_state_dict(resumed_schedule)
                lr_scheduler.milestones = Counter(args.lr_drop_list)
                lr_scheduler.base_lrs = [group['initial_lr'] for group in optimizer.param_groups]
                lr_scheduler.step(lr_scheduler.last_epoch)
            else:
                lr_scheduler.step(args.start_epoch)
            if warmup_scheduler is not None:
                if resumed_warmup is not None:
                    warmup_scheduler.load_state_dict(resumed_warmup)
                elif resumed_schedule_unit == 'update':
                    warmup_scheduler.last_step = optimizer_updates
                else:
                    raise RuntimeError('Cannot safely resume with use_warmup=True: '
                                       'checkpoint does not contain warmup_scheduler state.')
                warmup_scheduler.apply_current_step()

    def track_optimizer_update(_optimizer, _args, _kwargs):
        nonlocal optimizer_updates
        # GradScaler skips AdamW.step on overflow, so skipped batches never reach this hook.
        optimizer_updates += 1
        if update_milestones is not None:
            lr_scheduler.step()

    update_hook = optimizer.register_step_post_hook(track_optimizer_update)
    next_eval_update = ((optimizer_updates // eval_interval + 1) * eval_interval
                        if eval_interval is not None else None)
    save_checkpoints = bool(args.output_dir and not args.no_save_checkpoints)
    best_only = best_metric is not None and save_checkpoints
    best = _BestValidationCheckpoint(output_dir, best_metric) if best_only and utils.is_main_process() else None
    epoch_rng = None

    def get_training_update():
        nonlocal last_schedule_step
        last_schedule_step = optimizer_updates
        return optimizer_updates

    def save_checkpoint(epoch, names, *, batch_cursor=0, rng=None, before_validation=False,
                        pending_update_validation=False, pending_epoch_stats=None):
        if not save_checkpoints:
            return
        states = None
        if rng is not None:
            local_state = {'epoch_start': epoch_rng, 'current': rng}
            if args.distributed:
                states = [None] * utils.get_world_size() if utils.is_main_process() else None
                torch.distributed.gather_object(local_state, object_gather_list=states, dst=0)
            else:
                states = [local_state]
        if utils.is_main_process():
            state = {
                'model': model_without_ddp.state_dict(),
                'optimizer': optimizer.state_dict(),
                'lr_scheduler': lr_scheduler.state_dict(),
                'lr_schedule_unit': 'update' if update_milestones is not None else 'epoch',
                'warmup_scheduler': warmup_scheduler.state_dict() if warmup_scheduler is not None else None,
                'scaler': scaler.state_dict() if scaler.is_enabled() else None,
                'epoch': epoch,
                'optimizer_updates': optimizer_updates,
                'pending_update_validation': pending_update_validation,
                'args': args,
            }
            if states is not None:
                state['training_rng_by_rank'] = states
            if batch_cursor:
                state.update(batches_completed=batch_cursor, batches_per_epoch=len(data_loader_train))
            if pending_epoch_stats is not None:
                state['pending_epoch_stats'] = pending_epoch_stats
                state['validation_schedule_step'] = (last_schedule_step if update_milestones is not None
                                                     else (epoch + 1) * len(data_loader_train) - 1)
            _write_training_checkpoint(state, output_dir, [*names, 'checkpoint.pth'])
        if args.distributed and before_validation:
            torch.distributed.barrier()

    def validate_checkpoint(source, log_step):
        rng = _training_rng_state(device) if eval_interval is not None or best_only else None
        try:
            stats = evaluate(model, criterion, postprocessors, data_loader_val, device, args.output_dir, args=args)
        finally:
            if rng is not None:
                _restore_training_rng_state(rng, device)
                model.train()
                criterion.train()
        if utils.is_main_process():
            if best is not None:
                best.consider(stats, source)
            for key, value in stats.items():
                writer.add_scalar(f'Test/{key}', value, log_step)
        return stats

    def run_update_validation(epoch, checkpoint_name):
        print(f'Validation after {optimizer_updates:,} optimizer updates (epoch {epoch})', flush=True)
        optimizer.zero_grad(set_to_none=True)
        validation_start = time.time()
        stats = validate_checkpoint(output_dir / checkpoint_name if checkpoint_name else None, optimizer_updates)
        if utils.is_main_process() and args.output_dir:
            record = {
                **{f'test_{key}': value for key, value in stats.items()},
                'epoch': epoch,
                'optimizer_updates': optimizer_updates,
                'checkpoint': checkpoint_name,
                'validation_seconds': time.time() - validation_start,
            }
            with (output_dir / 'validation_updates.jsonl').open('a') as log:
                log.write(json.dumps(record) + '\n')

    def save_update_checkpoint(epoch, batch_cursor, epoch_checkpoint_names=()):
        checkpoint_name = None
        if save_checkpoints:
            checkpoint_name = 'checkpoint.pth' if best_only else f'checkpoint_update{optimizer_updates:09d}.pth'
            names = [] if best_only else [*epoch_checkpoint_names, checkpoint_name]
            save_checkpoint(epoch, names, batch_cursor=batch_cursor,
                            rng=_training_rng_state(device), before_validation=True, pending_update_validation=True)
            print(f'Saved {checkpoint_name}', flush=True)
        return checkpoint_name

    def validate_after_batch(epoch, batch_cursor):
        nonlocal next_eval_update
        if optimizer_updates >= next_eval_update and batch_cursor < len(data_loader_train):
            run_update_validation(epoch, save_update_checkpoint(epoch, batch_cursor))
            next_eval_update += eval_interval

    #try:
    #    print(stats(model_without_ddp, args))
    #except Exception as exc:
    #    print(f"Profiler skipped: {exc}")

    print("-"*41 + " Start training " + "-"*42)
    start_time = time.time()
    if boundary_rng is not None:
        _restore_training_rng_state(boundary_rng, device)
    if retry_validation_epoch is not None:
        # All ranks must agree before entering distributed evaluation.
        if retry_epoch_stats is not None:
            logged = utils.is_main_process() and _validation_logged(
                output_dir / 'log.txt', optimizer_updates, retry_validation_epoch, 'test_' + best_metric.removeprefix('test_'))
        else:
            logged = utils.is_main_process() and _validation_logged(
                output_dir / 'validation_updates.jsonl', optimizer_updates, retry_validation_epoch)
        if args.distributed:
            flag = torch.tensor(int(logged), device=device)
            torch.distributed.broadcast(flag, src=0)
            logged = bool(flag.item())
        if not logged:
            if resumed_rng is not None:
                _restore_training_rng_state(resumed_rng['current'], device)
            apply_training_loss_schedule(args, criterion, last_schedule_step if retry_epoch_stats is not None
                                         else optimizer_updates - 1)
            if retry_epoch_stats is None:
                name = Path(args.resume).name if best_only else f'checkpoint_update{optimizer_updates:09d}.pth'
                run_update_validation(retry_validation_epoch, name)
            else:
                stats = validate_checkpoint(Path(args.resume), retry_validation_epoch)
                if utils.is_main_process():
                    retry_epoch_stats.update({f'test_{key}': value for key, value in stats.items()})
                    with (output_dir / 'log.txt').open('a') as log:
                        log.write(json.dumps(retry_epoch_stats) + '\n')
    for epoch in range(args.start_epoch, args.epochs):
        epoch_start_time = time.time()
        if hasattr(sampler_train, 'set_epoch'):
            sampler_train.set_epoch(epoch)
        if resumed_rng is not None:
            print(f'Resuming epoch {epoch} after {batches_completed:,} batches. '
                  'Replaying the loader to restore its position.', flush=True)
            epoch_rng = resumed_rng['epoch_start']
            _restore_training_rng_state(epoch_rng, device)
        elif eval_interval is not None and save_checkpoints:
            epoch_rng = _training_rng_state(device)
        first_batch = batches_completed

        def finish_batch_replay():
            _restore_training_rng_state(resumed_rng['current'], device)

        train_stats = train_one_epoch(
            model, criterion, data_loader_train, optimizer, device, epoch,
            args.clip_max_norm, lr_scheduler=lr_scheduler, warmup_scheduler=warmup_scheduler, 
            writer=writer, args=args, scaler=scaler,
            after_batch=validate_after_batch if eval_interval is not None else None,
            first_batch=first_batch, finish_batch_replay=finish_batch_replay if first_batch else None,
            get_optimizer_updates=get_training_update
            if eval_interval is not None or update_milestones is not None else None)
        batches_completed, resumed_rng = 0, None
        if update_milestones is None:
            if warmup_scheduler is None or warmup_scheduler.finished():
                lr_scheduler.step()
            else:
                print(warmup_scheduler.last_step)

        epoch_checkpoint_names = []
        if save_checkpoints and not best_only and (epoch + 1) % args.save_checkpoint_interval == 0:
            epoch_checkpoint_names.append(f'checkpoint{epoch:04}.pth')
        epoch_validation = not args.no_eval_during_train and eval_interval is None
        log_stats = {
            **{f'train_{k}': v for k, v in train_stats.items()},
            'epoch': epoch, 'optimizer_updates': optimizer_updates, 'n_parameters': n_parameters,
        }
        if first_batch:
            log_stats['batches_previously_completed'] = first_batch
        update_validation_due = eval_interval is not None and optimizer_updates >= next_eval_update
        if update_validation_due:
            # At the epoch boundary, the checkpoint also captures the epoch scheduler step.
            update_checkpoint = save_update_checkpoint(epoch, 0, epoch_checkpoint_names)
        else:
            pending_stats = log_stats if best_only and epoch_validation else None
            boundary_state = _training_rng_state(device) if save_checkpoints and (
                eval_interval is not None or pending_stats is not None) else None
            save_checkpoint(epoch, epoch_checkpoint_names, before_validation=epoch_validation, rng=boundary_state,
                            pending_epoch_stats=pending_stats)

        test_stats = validate_checkpoint(output_dir / 'checkpoint.pth', epoch) if epoch_validation else {}
        log_stats.update({f'test_{k}': v for k, v in test_stats.items()})

        try:
            log_stats.update({'now_time': str(datetime.datetime.now())})
        except:
            pass
        
        epoch_time = time.time() - epoch_start_time
        epoch_time_str = str(datetime.timedelta(seconds=int(epoch_time)))
        log_stats['epoch_time'] = epoch_time_str

        if args.output_dir and utils.is_main_process():
            with (output_dir / "log.txt").open("a") as f:
                f.write(json.dumps(log_stats) + "\n")
        # Preserve the completed epoch's training metrics if validation is interrupted.
        if update_validation_due:
            run_update_validation(epoch, update_checkpoint)
            next_eval_update += eval_interval
                
    update_hook.remove()
    writer.close()

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))


if __name__ == '__main__':
    parser = argparse.ArgumentParser('LINEA training and evaluation script', parents=[get_args_parser()])
    args = parser.parse_args()
    main(args)
