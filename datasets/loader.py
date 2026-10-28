"""DataLoader construction shared by training and the batch inspector."""

import torch
from torch.utils.data import DataLoader, DistributedSampler

from .collate import BatchImageCollateFunction
from .batch_crop import ResizeCropBatchSampler, stack_crop_batch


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
        from .monolines3d import Monolines3D

        if not isinstance(dataset, Monolines3D):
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

    if hasattr(args.eval_spatial_size, '__len__'):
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
