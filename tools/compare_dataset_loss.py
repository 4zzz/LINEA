#!/usr/bin/env python3
"""Compare two checkpoints on identical image/target batches and loss settings."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

from datasets import build_dataset
from datasets.loader import build_training_dataloader, inference_dataset_settings
from engine import _move_targets_to_device, _get_raw_loss_dict
from main import create
from util.create_model import load_checkpoint_model
from util.inference_cli import add_argument, add_model_args
from util.slconfig import DictAction


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_args(parser)
    add_argument(parser, '--compare-checkpoint', type=Path, required=True)
    add_argument(parser, '--dataset-arg', dest='dataset_args_overrides', nargs='+',
                 action=DictAction, default={}, metavar='KEY=VALUE')
    add_argument(parser, '--line3d-alignments', nargs='+', choices=('scale_only', 'xyz_shift', 'z_shift'),
                 default=['scale_only', 'xyz_shift'])
    add_argument(parser, '--num-workers', type=int, default=2)
    add_argument(parser, '--cpu-threads', type=int, default=4)
    add_argument(parser, '--print-freq', type=int, default=100)
    add_argument(parser, '--output', type=Path, required=True)
    return parser


def _saved_split_overlap(checkpoint, samples):
    result = {}
    for split in ('train', 'val'):
        path = checkpoint.parent / f'scene_info_{split}.json'
        if path.is_file():
            scenes = json.loads(path.read_text())
            if isinstance(scenes, list) and all('used_images' in scene for scene in scenes):
                known = {str(Path(Path(scene['scene_root']).name) / 'images' / image)
                         for scene in scenes for image in scene['used_images']}
                result[split] = len(set(samples) & known)
    return result


@torch.no_grad()
def run_comparison(args):
    if args.num_workers < 0 or args.cpu_threads < 1 or args.print_freq < 1:
        raise ValueError('Invalid worker/thread/print settings')
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; use --device cpu or run outside the sandbox')
    torch.set_num_threads(args.cpu_threads)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    started = time.monotonic()
    models, configs, metadata = {}, {}, {}
    checkpoints = {'reference': args.checkpoint, 'comparison': args.compare_checkpoint}
    for name, checkpoint in checkpoints.items():
        model, _, settings, meta = load_checkpoint_model(checkpoint, model_args_overrides=args.model_args_overrides)
        models[name] = model.to(device).eval()
        configs[name], metadata[name] = settings, meta
    # A shared loader is safe here only when both models expect the same pixels.
    for key in ('mono3d_do_not_normalize_images', 'eval_spatial_size', 'data_aug_max_size',
                'num_classes', 'linea3d', 'mogev2bb_num_tokens'):
        values = [getattr(configs[name], key, None) for name in models]
        if values[0] != values[1]:
            raise ValueError(f'Model settings differ for {key}: {values}; specify a common evaluation setting explicitly')
    settings = inference_dataset_settings(configs['reference'], args.dataset_args_overrides)
    settings.distributed = False
    settings.batch_size_val, settings.num_workers, settings.prefetch_factor = 1, args.num_workers, 2
    settings.output_dir = None
    dataset = build_dataset('test', settings, write_dataset_info=False)
    if not len(dataset):
        raise ValueError('No eligible samples found')
    loader = build_training_dataloader(dataset, settings, 'test')
    criterion = create(settings, 'criterionname').to(device).eval()
    alignments = list(dict.fromkeys(args.line3d_alignments))
    sums = {name: {alignment: {} for alignment in alignments} for name in models}
    paths = []
    root = Path(settings.mono3d_dataset_root).resolve()
    for index, (images, targets) in enumerate(loader):
        assert len(targets) == 1
        sample = str(Path(targets[0]['image_path']).resolve().relative_to(root))
        paths.append(sample)
        images = images.to(device)
        targets = _move_targets_to_device(targets, device)
        with torch.amp.autocast(device.type, enabled=False):
            for name, model in models.items():
                outputs = model(images, targets)
                for alignment in alignments:
                    criterion.line3d_alignment = alignment
                    losses = criterion(outputs, targets)
                    raw = _get_raw_loss_dict(criterion)
                    values = {'loss': sum(losses.values()), 'loss_raw': sum(raw.values()), **losses, **raw}
                    for key, value in values.items():
                        value = float(value)
                        if not math.isfinite(value):
                            raise RuntimeError(f'Nonfinite {name}/{alignment}/{key} for {sample}')
                        sums[name][alignment][key] = sums[name][alignment].get(key, 0.) + value
        if index % args.print_freq == 0 or index + 1 == len(dataset):
            elapsed = time.monotonic() - started
            print(f'Comparison: {index + 1}/{len(dataset)} images; elapsed {elapsed:.1f}s; '
                  + json.dumps({name: {a: round(v['loss'] / len(paths), 6) for a, v in modes.items()}
                                for name, modes in sums.items()}), flush=True)
    assert len(paths) == len(dataset)
    manifest = json.dumps(paths, separators=(',', ':'), ensure_ascii=False).encode()
    manifest_path = args.output.with_name(args.output.stem + '.samples.json')
    report = {
        'dataset_root': str(root), 'samples': len(paths), 'split': 'test',
        'sample_manifest': str(manifest_path.resolve()),
        'sample_manifest_sha256': hashlib.sha256(manifest).hexdigest(),
        'same_batches_for_both_models': True, 'batch_size': 1, 'precision': 'float32',
        'averaging': 'per_image', 'device': str(device), 'torch': torch.__version__,
        'cuda': torch.version.cuda,
        'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
        'num_tokens': getattr(settings, 'mogev2bb_num_tokens', None),
        'alignment_modes': alignments, 'loss_weights': dict(criterion.weight_dict),
        'criterion_settings': {key: getattr(settings, key, None) for key in (
            'line3d_loss_type', 'line3d_smooth_l1_beta', 'line3d_z_loss_type',
            'line3d_alignment_min_scale', 'focal_alpha', 'set_cost_class', 'set_cost_lines')},
        'models': {
            name: {'checkpoint': str(checkpoints[name].resolve()),
                   'checkpoint_epoch': metadata[name]['checkpoint_epoch'],
                   'weights_source': metadata[name]['weights_source'],
                   'training_alignment': getattr(configs[name], 'line3d_alignment', None),
                   'saved_split_overlap': _saved_split_overlap(checkpoints[name], paths),
                   'metrics': {alignment: {k: v / len(paths) for k, v in totals.items()}
                               for alignment, totals in sums[name].items()}}
            for name in models
        },
        'elapsed_seconds': time.monotonic() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_bytes(manifest)
    temporary = args.output.with_name(args.output.name + '.tmp')
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    temporary.replace(args.output)
    print('COMPARISON_COMPLETE ' + json.dumps(report, allow_nan=False), flush=True)
    return report


def main(argv=None):
    return run_comparison(build_parser().parse_args(argv))


if __name__ == '__main__':
    main()
