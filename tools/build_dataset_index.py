#!/usr/bin/env python3
"""Prepare the shared lazy-annotation index without allocating a GPU."""
import argparse
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from datasets import build_dataset
from datasets.lazy_annotations import cache_crop_centers
from datasets.monolines3d import extra_train_roots
from util.slconfig import SLConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-c', '--config', required=True)
    parser.add_argument('--workers', type=int, default=None)
    parser.add_argument('--cache-crop-centers', action='store_true',
                        help='Precompute camera centres so the resize/crop sampler skips annotation reads')
    args = parser.parse_args()
    settings = argparse.Namespace(**SLConfig.fromfile(args.config)._cfg_dict.to_dict())
    settings.mono3d_lazy_annotations = True
    settings.mono3d_index_require_cache = False
    if args.workers is not None:
        settings.mono3d_index_workers = args.workers
    started = time.monotonic()
    for root in [settings.mono3d_dataset_root, *extra_train_roots(settings)]:
        settings.mono3d_dataset_root = root
        dataset = build_dataset('test', settings, write_dataset_info=False)
        print(f'INDEX_READY: {dataset.annotation_index_path}; eligible samples={len(dataset):,}; '
              f'elapsed={time.monotonic()-started:.1f}s', flush=True)
        if args.cache_crop_centers:
            path = cache_crop_centers(dataset)
            print(f'CROP_CENTERS_READY: {path}; elapsed={time.monotonic()-started:.1f}s', flush=True)


if __name__ == '__main__':
    main()
