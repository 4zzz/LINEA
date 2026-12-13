#!/usr/bin/env python3
"""Controlled tiny-set training sweep for the optional local 3D line loss."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from datasets import build_dataset
from datasets.collate import BatchImageCollateFunction
from datasets.loader import build_training_dataloader
from datasets.monolines3d import Monolines3D, DEFAULT_SCENE_ANNOTATIONS_FILE, DEFAULT_SCENE_ANNOTATIONS_DIR
import datasets.transforms as transforms
from engine import _get_line3d_loss_weight
from models.linea.criterion import build_criterion
from models.linea.linea import build_linea
from util.get_param_dicts import get_optim_params
from util.slconfig import SLConfig


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, default=str, allow_nan=False) + '\n')


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def digest_state(state):
    result = hashlib.sha256()
    for name, tensor in state.items():
        result.update(name.encode())
        result.update(tensor.contiguous().numpy().tobytes())
    return result.hexdigest()


def gpu_batch(batch):
    images, targets = batch
    return images.cuda(), [
        {key: value.cuda() if torch.is_tensor(value) else value for key, value in target.items()}
        for target in targets
    ]


class BoundedResize:
    """Keep the full image and deterministically bound decoded tensor storage."""

    def __init__(self, max_side):
        self.max_side = max_side

    def __call__(self, image, target):
        width, height = image.size
        scale = min(1., self.max_side / max(width, height))
        size = max(1, round(width * scale)), max(1, round(height * scale))
        original_k = target.get('camera_K')
        image, target = transforms.resize(image, target, size)
        if original_k is not None:
            affine = original_k.new_tensor([[size[0] / width, 0, 0],
                                            [0, size[1] / height, 0], [0, 0, 1]])
            target['camera_K'] = affine @ original_k
        return image, target


def fixed_training_subset(args, count, seed):
    """Choose scene-balanced image names before reading any target annotations."""
    root = Path(args.mono3d_dataset_root)
    resolver = Monolines3D.__new__(Monolines3D)
    resolver.scene_annotations_file = getattr(args, 'mono3d_scene_annotations_file', DEFAULT_SCENE_ANNOTATIONS_FILE)
    resolver.scene_annotations_dir = getattr(args, 'mono3d_scene_annotations_dir', DEFAULT_SCENE_ANNOTATIONS_DIR)
    image_dir = getattr(args, 'mono3d_scene_images_dir', 'images')
    scenes = sorted(resolver.find_scene_roots(root))
    rng = random.Random(seed)
    requested, scene_by_path = [], {}
    quota = math.ceil(count / len(scenes)) + 10
    for scene in scenes:
        source = resolver._get_annotation_source(scene)
        candidates = sorted(relative.with_suffix('') for relative, _, _ in source.iter_annotations())
        rng.shuffle(candidates)
        taken = 0
        for relative in candidates:
            image = scene / image_dir / relative
            if image.is_file():
                requested.append(str(image.relative_to(root)))
                scene_by_path[str(image.resolve())] = str(scene.relative_to(root))
                taken += 1
                if taken >= quota:
                    break
    subset_args = copy.deepcopy(args)
    subset_args.mono3d_validation_samples = requested
    subset_args.mono3d_validation_samples_file = None
    # The explicit-name selector materializes only this small candidate pool.
    # Every selected image is then used for optimization; there is no holdout.
    dataset = build_dataset('val', subset_args, write_dataset_info=False)
    groups = {}
    for entry in dataset.entries:
        scene = scene_by_path[str(Path(entry['image_path']).resolve())]
        groups.setdefault(scene, []).append(entry)
    for entries in groups.values():
        entries.sort(key=lambda entry: entry['image_path'])
        rng.shuffle(entries)
    selected = []
    while len(selected) < count and any(groups.values()):
        for scene in sorted(groups):
            if groups[scene] and len(selected) < count:
                selected.append(groups[scene].pop())
    if len(selected) != count:
        raise RuntimeError(f'Only {len(selected)} eligible images found for a {count}-image subset')
    dataset.entries = selected
    dataset.split = 'train'
    print(f'FIXED_TRAINING_SET: {len(selected)} images from {len(groups)} scenes', flush=True)
    return dataset


@torch.no_grad()
def evaluate(model, criterion, batches, amp=False):
    model.eval()
    criterion.eval()
    records = []
    for images, targets in batches:
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
            outputs = model(images, targets)
            criterion(outputs, targets)
        row = {key: float(value) for key, value in criterion.unscaled_loss_dict.items()}
        row['common_raw'] = sum(row[key] for key in ('loss_logits', 'loss_line', 'loss_line3d'))
        row['common_weighted'] = row['loss_logits'] + 5 * row['loss_line'] + row['loss_line3d']
        if not all(math.isfinite(value) for value in row.values()):
            raise RuntimeError(f'Non-finite evaluation: {row}')
        records.append(row)
    mean = {key: float(np.mean([row[key] for row in records])) for key in records[0]}
    result = {'mean': mean, 'per_batch': records, 'batch_sizes': [len(targets) for _, targets in batches]}
    if all(size == 1 for size in result['batch_sizes']):
        result['per_image'] = records
    return result


def run_seed(options, args, datasets, output, weights, seed, phase):
    seed_all(seed)
    args.seed = seed
    # Load once and reuse exactly the same tensors and microbatches for all arms.
    train_batches = [gpu_batch(batch) for batch in build_training_dataloader(datasets['train'], args, 'train')]
    collate = BatchImageCollateFunction()
    if options.train_only:
        eval_batches = {'train': train_batches, 'train_bf16': train_batches}
    else:
        eval_batches = {
            split: [gpu_batch(collate([dataset[index]])) for index in range(len(dataset))]
            for split, dataset in datasets.items()
        }
    sample_order = [[target['image_path'] for target in targets] for _, targets in train_batches]
    generator = random.Random(seed)
    order = []
    while len(order) < options.steps:
        epoch = list(range(len(train_batches)))
        generator.shuffle(epoch)
        order.extend(epoch)
    order = order[:options.steps]

    seed_all(seed)
    model, _ = build_linea(args)
    model = model.cuda()
    initial = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    initial_hash = digest_state(initial)
    eval_args = copy.deepcopy(args)
    eval_args.weight_dict = {'loss_logits': 1., 'loss_line': 5., 'loss_line3d': 1., 'loss_line3d_local': 1.}
    eval_criterion = build_criterion(eval_args).cuda()
    initial_eval = {split: evaluate(model, eval_criterion, batches, amp=split.endswith('_bf16'))
                    for split, batches in eval_batches.items()}
    dump(output / f'initial_seed{seed}.json', {
        'seed': seed, 'initial_state_sha256': initial_hash, 'batch_sample_order': sample_order,
        'batch_indices_by_step': order, 'metrics': initial_eval,
    })
    results = []
    best_nonzero = math.inf
    for weight in weights:
        label = f'seed{seed}_w{weight:g}'
        directory = output / label
        directory.mkdir()
        model.load_state_dict(initial, strict=True)
        seed_all(seed + 10000)
        run_args = copy.deepcopy(args)
        run_args.weight_dict = {'loss_logits': 1., 'loss_line': 5., 'loss_line3d': 1.,
                                'loss_line3d_local': weight}
        criterion = build_criterion(run_args).cuda()
        optimizer = torch.optim.AdamW(
            get_optim_params(copy.deepcopy(run_args.model_parameters), model),
            lr=run_args.lr, betas=run_args.betas, weight_decay=run_args.weight_decay,
        )
        base_lrs = [group['lr'] for group in optimizer.param_groups]
        dump(directory / 'effective_config.json', vars(run_args))
        history = [{'step': 0, **initial_eval}]
        started = time.monotonic()
        training_seconds, measurement_seconds = 0., 0.
        torch.cuda.reset_peak_memory_stats()
        print(f'START {label}: {options.steps} steps, init={initial_hash[:12]}', flush=True)
        last_progress = time.monotonic()
        with (directory / 'train.jsonl').open('w') as log:
            for step, batch_index in enumerate(order):
                step_started = time.monotonic()
                model.train()
                criterion.train()
                decay = .1 ** sum(step >= milestone for milestone in options.lr_drop_steps)
                for group, lr in zip(optimizer.param_groups, base_lrs):
                    group['lr'] = lr * min(1., (step + 1) / options.warmup_steps) * decay
                criterion.weight_dict['loss_line3d'] = _get_line3d_loss_weight(run_args, criterion, step)
                optimizer.zero_grad(set_to_none=True)
                images, targets = train_batches[batch_index]
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    outputs = model(images, targets)
                    losses = criterion(outputs, targets)
                    loss = sum(losses.values())
                if not torch.isfinite(loss):
                    raise RuntimeError(f'Non-finite training loss: {label}, step {step}')
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), run_args.clip_max_norm,
                                                          error_if_nonfinite=True)
                optimizer.step()
                training_seconds += time.monotonic() - step_started
                if time.monotonic() - last_progress >= 30:
                    print(f'PROGRESS {label} step={step + 1}/{options.steps}, '
                          f'objective={float(loss.detach()):.6f}', flush=True)
                    last_progress = time.monotonic()
                if step == 0 or (step + 1) % options.eval_every == 0 or step + 1 == options.steps:
                    raw = {key: float(value) for key, value in criterion.unscaled_loss_dict.items()}
                    log.write(json.dumps({'step': step + 1, 'batch_index': batch_index,
                                          'objective': float(loss.detach()), 'gradient_norm': float(grad_norm),
                                          'learning_rates': [group['lr'] for group in optimizer.param_groups],
                                          'raw': raw}, allow_nan=False) + '\n')
                    log.flush()
                if (step + 1) % options.eval_every == 0 or step + 1 == options.steps:
                    measurement_started = time.monotonic()
                    metrics = {split: evaluate(model, eval_criterion, batches, amp=split.endswith('_bf16'))
                               for split, batches in eval_batches.items()}
                    history.append({'step': step + 1, **metrics})
                    dump(directory / 'history.json', history)
                    measurement_seconds += time.monotonic() - measurement_started
                    message = f'{label} step={step + 1}:'
                    for split, values in metrics.items():
                        mean = values['mean']
                        message += (f' {split} common={mean["common_weighted"]:.6f}'
                                    f' 3d={mean["loss_line3d"]:.6f} local={mean["loss_line3d_local"]:.6f};')
                    print(message + f' elapsed={time.monotonic() - started:.1f}s', flush=True)
        final = history[-1]
        result = {'phase': phase, 'seed': seed, 'weight': weight, 'steps': options.steps,
                  'initial_state_sha256': initial_hash,
                  **{split: final[split] for split in eval_batches},
                  'seconds': time.monotonic() - started,
                  'training_seconds': training_seconds, 'measurement_seconds': measurement_seconds,
                  'peak_gpu_mib': torch.cuda.max_memory_allocated() / 2**20}
        dump(directory / 'result.json', result)
        results.append(result)
        score_split = 'train' if options.train_only else 'val'
        score = result[score_split]['mean']['loss_line3d']
        if weight == 0 or score < best_nonzero:
            checkpoint = 'baseline' if weight == 0 else 'best_local'
            torch.save({'model': model.state_dict(), 'args': run_args, 'epoch': options.steps // len(train_batches) - 1,
                        'microbatch_sweep': result}, output / f'{checkpoint}_seed{seed}.pth')
        if weight != 0:
            best_nonzero = min(best_nonzero, score)
        del optimizer, criterion, outputs, losses, loss
        torch.cuda.empty_cache()
    del model, initial, eval_criterion, train_batches, eval_batches
    torch.cuda.empty_cache()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/monolines3d/mono3d_imw2020_optimized_model/'
                        'projection_scaleonly_checkpoint_lr_1e-3_encoder_lr_1e-4_decoder_refline3d_local_loss.py')
    parser.add_argument('--dataset-root', default='data/monolines3d_minibatch')
    parser.add_argument('--sample-count', type=int, default=None)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--train-only', action='store_true')
    parser.add_argument('--image-max-side', type=int, default=None)
    parser.add_argument('--no-gradient-checkpointing', action='store_true')
    parser.add_argument('--pretrained', required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--weights', nargs='+', type=float, default=[0., .01, .03, .1, .3, 1.])
    parser.add_argument('--steps', type=int, default=240)
    parser.add_argument('--eval-every', type=int, default=40)
    parser.add_argument('--warmup-steps', type=int, default=20)
    parser.add_argument('--lr', type=float, default=.00025)
    parser.add_argument('--lr-drop-steps', type=int, nargs='*', default=[200, 320])
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--confirm-seed', type=int, default=43)
    parser.add_argument('--no-confirm', action='store_true')
    options = parser.parse_args()
    if (not options.weights or 0 not in options.weights or not any(w > 0 for w in options.weights)
            or any(not math.isfinite(w) or w < 0 for w in options.weights)
            or min(options.steps, options.eval_every, options.warmup_steps) < 1):
        parser.error('Need zero and positive finite weights, and positive step counts.')
    options.output_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    args = argparse.Namespace(**SLConfig.fromfile(options.config)._cfg_dict.to_dict())
    args.mono3d_dataset_root = options.dataset_root
    args.mono3d_lazy_annotations = False
    args.mogev2bb_base_model = options.pretrained
    args.mogev2bb_num_tokens_range = None
    if options.no_gradient_checkpointing:
        args.mogev2bb_gradient_checkpointing = False
    args.batch_size_train = options.batch_size
    args.batch_size_val = 1
    args.num_workers = 0
    args.prefetch_factor = None
    args.distributed = False
    args.seed = options.seed
    args.output_dir = None
    lr_ratio = options.lr / args.lr
    for group in args.model_parameters:
        if 'lr' in group:
            group['lr'] *= lr_ratio
    args.lr = options.lr
    args.warmup_iters = options.warmup_steps
    args.line3d_loss_weight_warmup_steps = options.warmup_steps
    args.data_aug_scales = None
    args.batch_collate_strategy = 'default'
    args.line3d_local_radii = (.05, .1, .2)
    args.line3d_local_num_neighbors = 8
    args.line3d_local_distance_ratio = 1.
    args.line3d_local_smooth_l1_beta = .1
    if options.sample_count is not None:
        if not options.train_only:
            parser.error('--sample-count currently requires --train-only')
        if options.sample_count % options.batch_size:
            parser.error('--sample-count must be divisible by --batch-size so no sample is dropped')
        datasets = {'train': fixed_training_subset(args, options.sample_count, options.seed)}
    else:
        splits = ('train',) if options.train_only else ('train', 'val')
        datasets = {split: build_dataset(split, args, write_dataset_info=False) for split in splits}
    if options.image_max_side:
        for dataset in datasets.values():
            dataset.transforms = transforms.Compose([BoundedResize(options.image_max_side), dataset.transforms])
    batches_per_epoch = len(datasets['train']) // args.batch_size_train
    args.epochs = math.ceil(options.steps / batches_per_epoch)
    args.lr_drop_list = [step / batches_per_epoch for step in options.lr_drop_steps]
    samples = {
        split: [{'path': entry['image_path'], 'image_size': entry['image_size'],
                 'line_count': len(entry.get('target_lines2d', []))} for entry in dataset.entries]
        for split, dataset in datasets.items()
    }
    sources = ['tools/sweep_local_line_loss.py', 'models/linea/linea.py', 'models/linea/criterion.py',
               'models/linea/decoder.py', 'models/linea/mogev2_backbone.py',
               'models/linea/moge/model/mogev2bb.py', 'models/linea/moge/model/modules.py',
               'datasets/monolines3d.py', 'datasets/collate.py', 'datasets/loader.py']
    dump(options.output_dir / 'protocol.json', {
        'options': vars(options), 'samples': samples, 'torch': torch.__version__,
        'gpu': torch.cuda.get_device_name(), 'head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'code_sha256': {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in sources},
        'selection': ('Smallest final training global 3D loss among nonzero weights.' if options.train_only else
                      'Smallest final held-out global 3D loss among nonzero weights; confirm against zero with another seed.'),
        'evaluation': ('Same fixed training microbatches, FP32 and BF16. Common totals exclude local terms; no held-out set.'
                       if options.train_only else
                       'FP32, batch size 1; all arms measured with the same local-loss metric. Common totals exclude local terms.'),
        'training': f'BF16, batch size {options.batch_size}, same initialization and fixed microbatches within each seed.',
    })
    results = run_seed(options, args, datasets, options.output_dir, options.weights, options.seed, 'screen')
    dump(options.output_dir / 'results.json', results)
    if not options.no_confirm:
        score_split = 'train' if options.train_only else 'val'
        winner = min((row for row in results if row['weight'] > 0),
                     key=lambda row: row[score_split]['mean']['loss_line3d'])
        print(f'CONFIRM weight={winner["weight"]:g} versus zero with seed={options.confirm_seed}', flush=True)
        results.extend(run_seed(options, args, datasets, options.output_dir,
                                [0., winner['weight']], options.confirm_seed, 'confirm'))
        dump(options.output_dir / 'results.json', results)
    print('DONE ' + str(options.output_dir / 'results.json'), flush=True)


if __name__ == '__main__':
    main()
