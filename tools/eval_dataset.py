#!/usr/bin/env python3
"""Compute the training validation loss for all eligible samples in a dataset."""
import argparse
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
from engine import evaluate
from main import create
from models.linea.matcher import LSDValidationMatcher
from util.create_model import load_checkpoint_model
from util.inference_cli import add_argument, add_model_args, add_line_detector_args
from util.slconfig import DictAction


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_args(parser)
    add_argument(parser, '--dataset-arg', dest='dataset_args_overrides', nargs='+',
                 action=DictAction, default={}, metavar='KEY=VALUE')
    add_argument(parser, '--split', choices=('test', 'val'), default='test',
                 help='test evaluates every eligible sample; val applies the configured validation split')
    add_argument(parser, '--num-workers', type=int, default=2)
    add_argument(parser, '--cpu-threads', type=int, default=4)
    add_argument(parser, '--print-freq', type=int, default=100)
    add_line_detector_args(parser)
    add_argument(parser, '--output', type=Path, required=True)
    return parser


def run_evaluation(args):
    if args.num_workers < 0 or args.cpu_threads < 1 or args.print_freq < 1:
        raise ValueError('num_workers must be nonnegative; cpu_threads and print_freq must be positive')
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Use --device cpu or run on a GPU node.')
    torch.set_num_threads(args.cpu_threads)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    started = time.monotonic()
    model, postprocessor, settings, meta = load_checkpoint_model(
        args.checkpoint, model_args_overrides=args.model_args_overrides, use_lsd=args.lsd, deeplsd_weights=args.deeplsd,
    )
    settings = inference_dataset_settings(settings, args.dataset_args_overrides)
    # Exactly one image per loss value, matching the training validation loader.
    settings.distributed = False
    settings.world_size, settings.rank = 1, 0
    settings.batch_size_val = 1
    settings.num_workers, settings.prefetch_factor = args.num_workers, 2
    settings.print_freq = args.print_freq
    settings.output_dir = None
    dataset = build_dataset(args.split, settings, write_dataset_info=False)
    if not len(dataset):
        raise ValueError('No eligible samples found; cannot compute a dataset loss')
    loader = build_training_dataloader(dataset, settings, args.split)
    detect_lines = args.lsd or args.deeplsd is not None
    if detect_lines:
        # The checkpoint's index matcher assumes the queries are the annotated lines.
        # LSD has no class scores. Score its two geometry outputs on the same 2D matches.
        settings.losses = ['lines', 'lines3d']
        settings.weight_dict = {'loss_line': 1., 'loss_line3d': 1.}
    criterion = create(settings, 'criterionname')
    if detect_lines:
        criterion.matcher = LSDValidationMatcher()
    model.to(device).eval()
    criterion.to(device).eval()
    # engine.evaluate uses FP32, the native model outputs, and no training crops.
    metrics = evaluate(model, criterion, postprocessor, loader, device, None, args=settings)
    if not all(math.isfinite(value) for value in metrics.values()):
        raise RuntimeError('Evaluation produced nonfinite metrics; refusing to publish a result')
    report = {
        'checkpoint': str(args.checkpoint.resolve()), 'checkpoint_epoch': meta['checkpoint_epoch'],
        'weights_source': meta['weights_source'], 'dataset_name': settings.dataset_name,
        'dataset_root': str(Path(settings.mono3d_dataset_root).resolve()),
        'split': args.split, 'samples': len(dataset), 'batches': len(loader), 'batch_size': 1,
        'device': str(device), 'precision': 'float32', 'averaging': 'per_image',
        'torch': torch.__version__, 'cuda': torch.version.cuda,
        'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
        'num_tokens': getattr(settings, 'mogev2bb_num_tokens', None),
        'line3d_alignment': getattr(settings, 'line3d_alignment', None),
        'loss_weights': dict(criterion.weight_dict), 'metrics': metrics,
        'elapsed_seconds': time.monotonic() - started,
    }
    if getattr(dataset, 'validation_groups', {}):
        report['line3d_group_averaging'] = 'per_target_line'
    if detect_lines:
        matcher = criterion.matcher
        report.update(line_detector=meta['line_detector'], matching='hungarian_2d_endpoint_l1',
                      line3d_endpoint_order=criterion.line3d_endpoint_order,
                      line3d_loss_type=criterion.line3d_loss_type, line3d_smooth_l1_beta=criterion.line3d_smooth_l1_beta,
                      detected_lines=matcher.detected, annotated_lines=matcher.annotated,
                      matched_lines=matcher.matched, images_without_detections=matcher.empty_images)
        if args.deeplsd is not None:
            report['deeplsd_weights'] = meta['deeplsd_weights']
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + '.tmp')
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    temporary.replace(args.output)
    print('EVALUATION_COMPLETE ' + json.dumps(report, allow_nan=False), flush=True)
    return report


def main(argv=None):
    return run_evaluation(build_parser().parse_args(argv))


if __name__ == '__main__':
    main()
