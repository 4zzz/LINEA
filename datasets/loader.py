"""DataLoader construction shared by training and the batch inspector."""

from argparse import Namespace
from pathlib import Path
import torch
from torch.utils.data import DataLoader, DistributedSampler

from .collate import BatchImageCollateFunction, NoPaddingCollateFunction
from .batch_crop import ResizeCropBatchSampler, stack_crop_batch


def inference_dataset_settings(model_args, overrides=None):
    """Use a local lazy index when reusing a checkpoint from another machine."""
    settings = vars(model_args).copy()
    if getattr(model_args, 'mono3d_lazy_annotations', False):
        settings.update(
            mono3d_index_cache_dir=str(Path(__file__).resolve().parents[1] / '.cache' / 'annotation_indices'),
            mono3d_index_require_cache=False,
            mono3d_index_workers=0,
        )
    settings.update(overrides or {})
    return Namespace(**settings)


def dataloader_kwargs(args):
    kwargs = {'num_workers': args.num_workers}
    if args.num_workers > 0 and args.prefetch_factor is not None:
        kwargs['prefetch_factor'] = args.prefetch_factor
    return kwargs


def build_training_dataloader(dataset, args, image_set):
    """Match the train/validation loaders used in main.py (test uses val settings)."""
    if image_set not in {'train', 'val', 'test'}:
        raise ValueError(f'Unsupported split: {image_set}')
    training = image_set == 'train'
    strategy = getattr(args, 'batch_collate_strategy', 'default')
    if strategy not in {'default', 'resize_crop'}:
        raise ValueError(f'Unknown batch_collate_strategy: {strategy!r}')
    if training and strategy == 'resize_crop':
        from .monolines3d import MixedMonolines3D, Monolines3D

        if not isinstance(dataset, (Monolines3D, MixedMonolines3D)):
            raise ValueError('resize_crop currently requires a Monolines3D dataset')
        seed = getattr(args, 'seed', 0)
        if getattr(args, 'distributed', False):
            sampler = DistributedSampler(dataset, shuffle=True, seed=seed)
        else:
            sampler = DistributedSampler(dataset, num_replicas=1, rank=0, shuffle=True, seed=seed)
        batch_sampler = ResizeCropBatchSampler(
            dataset, sampler, args.batch_size_train,
            sizes=getattr(args, 'batch_crop_sizes', None),
            pixel_range=getattr(args, 'batch_crop_pixel_range', (262144, 409600)),
            aspect_range=getattr(args, 'batch_crop_aspect_range', (0.5, 2.0)),
            max_upscale=getattr(args, 'batch_crop_max_upscale', 1.25),
            drop_last=getattr(args, 'batch_crop_drop_last', True),
            seed=seed,
        )
        return DataLoader(dataset, batch_sampler=batch_sampler,
                          collate_fn=stack_crop_batch, **dataloader_kwargs(args))

    if getattr(args, 'distributed', False):
        sampler = DistributedSampler(dataset, shuffle=training)
    elif training:
        sampler = torch.utils.data.RandomSampler(dataset)
    else:
        sampler = torch.utils.data.SequentialSampler(dataset)

    eval_strategy = getattr(args, 'eval_collate_strategy', 'default')
    if not training and eval_strategy not in {'default', 'no_padding'}:
        raise ValueError(f'Unknown eval_collate_strategy: {eval_strategy!r}')
    if not training and eval_strategy == 'no_padding':
        if args.batch_size_val != 1:
            raise ValueError('eval_collate_strategy=no_padding requires batch_size_val=1')
        collate = NoPaddingCollateFunction()
    elif hasattr(args.eval_spatial_size, '__len__'):
        collate = BatchImageCollateFunction(
            base_size=args.eval_spatial_size[0],
            base_size_repeat=3 if training else None,
        )
    else:
        collate = BatchImageCollateFunction()

    return DataLoader(
        dataset,
        args.batch_size_train if training else args.batch_size_val,
        sampler=sampler,
        drop_last=training,
        collate_fn=collate,
        **dataloader_kwargs(args),
    )
