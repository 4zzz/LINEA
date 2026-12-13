# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""
Train and eval functions used in main.py
"""

import math
import sys
from bisect import bisect_right
from typing import Iterable

import torch
import util.misc as utils


_AMP_DTYPES = {
    'float16': torch.float16,
    'bfloat16': torch.bfloat16,
}


def get_amp_dtype(args):
    name = getattr(args, 'amp_dtype', 'float16')
    try:
        return _AMP_DTYPES[name]
    except KeyError as exc:
        raise ValueError(
            f"Unknown amp_dtype {name!r}; expected one of {sorted(_AMP_DTYPES)}."
        ) from exc


def _move_targets_to_device(targets, device):
    return [{k: v.to(device) for k, v in t.items() if torch.is_tensor(v)} for t in targets]


def _get_scheduled_loss_weight(
    args,
    criterion,
    global_step,
    *,
    loss_name,
    config_prefix,
):
    schedule = getattr(args, f'{config_prefix}_schedule', None)
    if schedule is None:
        return None

    if loss_name not in criterion.weight_dict:
        return None

    if schedule == 'piecewise_linear':
        points_key = f'{config_prefix}_points'
        points = getattr(args, points_key, None)
        if not isinstance(points, (list, tuple)) or not points or any(
            not isinstance(point, (list, tuple)) or len(point) != 2 for point in points
        ):
            raise ValueError(f'{points_key} must contain (step, weight) pairs')
        steps, weights = zip(*points)
        if (any(type(step) is not int or step < 0 for step in steps)
                or any(start >= end for start, end in zip(steps, steps[1:]))
                or any(type(weight) not in (int, float) or not math.isfinite(weight) or weight < 0
                       for weight in weights)):
            raise ValueError(f'{points_key} requires increasing nonnegative integer steps '
                             'and finite nonnegative weights')
        right = bisect_right(steps, global_step)
        if right == 0:
            return weights[0]
        if right == len(steps):
            return weights[-1]
        left = right - 1
        alpha = (global_step - steps[left]) / (steps[right] - steps[left])
        return weights[left] + alpha * (weights[right] - weights[left])

    base_weights = getattr(criterion, '_base_scheduled_loss_weights', None)
    if base_weights is None:
        base_weights = {}
        criterion._base_scheduled_loss_weights = base_weights
    base_weight = base_weights.setdefault(loss_name, criterion.weight_dict[loss_name])

    start = getattr(args, f'{config_prefix}_start', 0.0)
    end = getattr(args, f'{config_prefix}_end', base_weight)

    if schedule == 'constant':
        return end

    if schedule == 'linear_warmup':
        warmup_steps = max(1, int(getattr(args, f'{config_prefix}_warmup_steps', 1)))
        start_step = int(getattr(args, f'{config_prefix}_start_step', 0))
        alpha = min(max((global_step - start_step) / warmup_steps, 0.0), 1.0)
        return start + alpha * (end - start)

    raise ValueError(f"Unknown {config_prefix}_schedule '{schedule}'.")


def _get_line3d_loss_weight(args, criterion, global_step):
    return _get_scheduled_loss_weight(
        args,
        criterion,
        global_step,
        loss_name='loss_line3d',
        config_prefix='line3d_loss_weight',
    )


def _get_local_line3d_loss_weights(args, criterion, global_step):
    if getattr(args, 'line3d_local_loss_weight_schedule', None) is None:
        return {}
    return {
        name: _get_scheduled_loss_weight(
            args, criterion, global_step, loss_name=name, config_prefix='line3d_local_loss_weight')
        for name in criterion.weight_dict
        if name == 'loss_line3d_local' or name.startswith('loss_line3d_local_')
    }


def _get_projection_loss_weights(args, criterion, global_step):
    return {
        loss_name: weight
        for loss_name in (
            'loss_line3d_projection',
            'loss_line3d_projection_consistency',
        )
        if (
            weight := _get_scheduled_loss_weight(
                args,
                criterion,
                global_step,
                loss_name=loss_name,
                config_prefix='line3d_projection_loss_weight',
            )
        ) is not None
    }


def apply_training_loss_schedule(args, criterion, step):
    update_blend = getattr(criterion, 'update_line3d_scale_blend', None)
    fraction = update_blend(step) if update_blend is not None else None
    weight = _get_line3d_loss_weight(args, criterion, step)
    if weight is not None:
        criterion.weight_dict['loss_line3d'] = weight
        if getattr(criterion, 'final_dn_depth_enabled', False):
            ratio = args.weight_dict['loss_line3d_dn_final'] / args.weight_dict['loss_line3d']
            criterion.weight_dict['loss_line3d_dn_final'] = ratio * weight
    criterion.weight_dict.update(_get_local_line3d_loss_weights(args, criterion, step))
    criterion.weight_dict.update(_get_projection_loss_weights(args, criterion, step))
    return fraction


def _update_loss_weight_meters(metric_logger, criterion):
    for name, value in criterion.weight_dict.items():
        meter_name = f'{name}_w'
        if meter_name not in metric_logger.meters:
            metric_logger.add_meter(meter_name, utils.SmoothedValue(window_size=1, fmt='{value:.4f}'))
        metric_logger.update(**{meter_name: value})


def _get_raw_loss_dict(criterion):
    return {
        f'{name}_raw': value
        for name, value in getattr(criterion, 'unscaled_loss_dict', {}).items()
    }


def _log_endpoint_order_metrics(criterion, metric_logger):
    metrics = getattr(criterion, 'endpoint_order_metrics', {})
    if not metrics:
        return {}
    totals = utils.reduce_dict(metrics, average=False)
    loss = totals['loss_line3d_unordered_raw'].item() / utils.get_world_size()
    metric_logger.update(loss_line3d_unordered_raw=loss)
    scalars = {'LossRaw/loss_line3d_unordered': loss}
    count = int(totals['count'].item())
    if count:
        fraction = totals['swapped'].item() / count
        metric_logger.meters['line3d_unordered_swap_fraction'].update(fraction, n=count)
        scalars['Alignment/line3d_unordered_swap_fraction'] = fraction
    return scalars


@torch.no_grad()
def _collect_line3d_depth_stats(outputs, targets, *, synchronize=False):
    """Log available depths without reducing empty tensors.

    Exchange fixed-size summaries before omitting empty GT statistics, so a
    distributed batch can contain ranks with no remaining line targets.
    """
    if 'pred_line_depths' not in outputs:
        return {}

    pred_depths = outputs['pred_line_depths']
    if 'line_valid_mask' in outputs:
        pred_depths = pred_depths[outputs['line_valid_mask']]
    target_depths = [target['lines3d'].reshape(-1, 2, 3)[..., 2].reshape(-1)
                     for target in targets or () if 'lines3d' in target]
    tgt_depths = torch.cat(target_depths) if target_depths else pred_depths.new_empty(0)

    def summarize(depths):
        depths = depths.detach().float()
        if not depths.numel():
            return depths.new_tensor([0., 0., float('inf'), -float('inf')])
        return torch.stack((depths.new_tensor(depths.numel()), depths.sum(),
                            depths.min(), depths.max()))

    summary = torch.stack((summarize(pred_depths), summarize(tgt_depths)))
    summaries = [summary]
    if synchronize and utils.is_dist_avail_and_initialized():
        summaries = [torch.empty_like(summary) for _ in range(utils.get_world_size())]
        torch.distributed.all_gather(summaries, summary)
    summaries = torch.stack(summaries)

    stats = {}
    for index, prefix in enumerate(('pred_depth', 'tgt_depth')):
        count = summaries[:, index, 0].sum()
        if count.item() > 0:
            stats.update({
                f'{prefix}_mean': summaries[:, index, 1].sum() / count,
                f'{prefix}_min': summaries[:, index, 2].min(),
                f'{prefix}_max': summaries[:, index, 3].max(),
            })
    return stats


class _RemainingBatches:
    def __init__(self, iterator, size):
        self.iterator = iterator
        self.size = size

    def __iter__(self):
        return self.iterator

    def __len__(self):
        return self.size


def train_one_epoch(model: torch.nn.Module, criterion: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, max_norm: float = 0, writer=None,
                    lr_scheduler=None, warmup_scheduler=None, args=None, ema_m=None,
                    scaler=None, after_batch=None, first_batch=0, finish_batch_replay=None,
                    get_optimizer_updates=None):
    amp_dtype = get_amp_dtype(args)
    if scaler is None:
        scaler = torch.amp.GradScaler(
            str(device),
            enabled=args.amp and amp_dtype == torch.float16,
        )
    model.train()
    criterion.train()
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = args.print_freq
    
    batches = data_loader
    if first_batch:
        iterator = iter(data_loader)
        for _ in range(first_batch):
            next(iterator)
        finish_batch_replay()
        batches = _RemainingBatches(iterator, len(data_loader) - first_batch)

    for i, (samples, targets) in enumerate(metric_logger.log_every(batches, print_freq, header), start=first_batch):

        samples = samples.to(device)
        targets = _move_targets_to_device(targets, device)

        global_step = get_optimizer_updates() if get_optimizer_updates is not None else epoch * len(data_loader) + i
        learning_rates = [group['lr'] for group in optimizer.param_groups]
        dense_scale_fraction = apply_training_loss_schedule(args, criterion, global_step)
        if dense_scale_fraction is not None:
            metric_logger.update(dense_scale_fraction=dense_scale_fraction)
        _update_loss_weight_meters(metric_logger, criterion)


        with torch.amp.autocast(str(device), enabled=args.amp, dtype=amp_dtype):
            outputs = model(samples, targets)
        
            loss_dict = criterion(outputs, targets)
            losses = sum(loss_dict.values())

        # reduce losses over all GPUs for logging purposes
        loss_dict_reduced = utils.reduce_dict(loss_dict)
        raw_loss_dict_reduced = utils.reduce_dict(_get_raw_loss_dict(criterion))
        depth_stats_reduced = _collect_line3d_depth_stats(outputs, targets, synchronize=True)
        losses_reduced_scaled = sum(loss_dict_reduced.values())
        losses_reduced_raw = sum(raw_loss_dict_reduced.values())

        loss_value = losses_reduced_scaled.item()
        raw_loss_value = losses_reduced_raw.item()

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            print(loss_dict_reduced)
            sys.exit(1)

        # amp backward function
        if args.amp:
            optimizer.zero_grad()
            scaler.scale(losses).backward()
            if max_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            # original backward function
            optimizer.zero_grad()
            losses.backward()
            if max_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            optimizer.step()
                    
        if warmup_scheduler is not None:
            warmup_scheduler.step() 

        if args.use_ema:
            if epoch >= args.ema_epoch:
                ema_m.update(model)

        metric_logger.update(
            loss=loss_value,
            loss_raw=raw_loss_value,
            **loss_dict_reduced,
            **raw_loss_dict_reduced,
        )
        if depth_stats_reduced:
            metric_logger.update(**{k: v.item() for k, v in depth_stats_reduced.items()})
        metric_logger.update(lr=learning_rates[0])
        endpoint_scalars = _log_endpoint_order_metrics(criterion, metric_logger)

        if writer and utils.is_main_process() and global_step % 10 == 0:
            for name, value in endpoint_scalars.items():
                writer.add_scalar(name, value, global_step)
            writer.add_scalar('Loss/total', loss_value, global_step)
            if dense_scale_fraction is not None:
                writer.add_scalar('Alignment/dense_scale_fraction', dense_scale_fraction, global_step)
            writer.add_scalar('LossRaw/total', raw_loss_value, global_step)
            for j, lr in enumerate(learning_rates):
                writer.add_scalar(f'Lr/pg_{j}', lr, global_step)
            for k, v in loss_dict_reduced.items():
                writer.add_scalar(f'Loss/{k}', v.item(), global_step)
            for k, v in raw_loss_dict_reduced.items():
                writer.add_scalar(f'LossRaw/{k.removesuffix("_raw")}', v.item(), global_step)
            for k, v in depth_stats_reduced.items():
                writer.add_scalar(f'Depth/{k}', v.item(), global_step)
            for name, value in criterion.weight_dict.items():
                writer.add_scalar(f'LossWeight/{name}', value, global_step)

        if after_batch is not None:
            del outputs, losses, loss_dict, loss_dict_reduced, losses_reduced_scaled
            after_batch(epoch, i + 1)

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items() if meter.count > 0}


def _log_lifted_validation(criterion, postprocessor, outputs, targets, indices, logger,
                           *, record_validation_line3d=False):
    # The sparse criterion normalizes by all target lines in the distributed step.
    # Also report the mean per image used in the single-image IMW evaluation.
    sums = outputs['pred_lines'].new_zeros(3)
    metric_prefix = 'line3d_lifted' if 'pred_lines3d' in outputs else 'line3d'
    methods = (('pred_lines3d', metric_prefix), ('pred_lines3d_endpoints', metric_prefix + '_endpoints'))
    per_image = sums.new_zeros(len(targets)) if record_validation_line3d and metric_prefix == 'line3d' else None
    for b, (src, dst) in enumerate(indices):
        target = targets[b]
        num_gt = len(target['lines3d'])
        sums[2] += num_gt
        if not len(src):
            for _, name in methods:
                logger.update(**{f'loss_{name}_per_image_raw': 0.})
            continue
        selected = {'pred_lines': outputs['pred_lines'][b:b + 1, src]}
        for key in ('points', 'mask', 'metric_scale'):
            if key in outputs:
                selected[key] = outputs[key][b:b + 1]
        # Compare lift quality on every matched query, even when inference rejects a lift.
        lifted = postprocessor.lift_lines(selected, [target], apply_filter=False)
        gt = target['lines3d'][dst].reshape(-1, 2, 3)
        for i, (key, name) in enumerate(methods):
            predicted = lifted[key].reshape(-1, 2, 3)
            error = criterion._aligned_lines3d_loss(predicted, gt)[0].sum()
            sums[i] += error
            if per_image is not None and i == 0:
                per_image[b] = error
            logger.update(**{f'loss_{name}_per_image_raw': error / max(num_gt, 1)})
    if utils.is_dist_avail_and_initialized():
        torch.distributed.all_reduce(sums)
    for i, (_, name) in enumerate(methods):
        logger.update(**{f'loss_{name}_raw': sums[i] / sums[2].clamp_min(utils.get_world_size())})
    return per_image


@torch.no_grad()
def evaluate(model, criterion, postprocessors, data_loader, device, output_dir, args=None):
    model.eval()
    criterion.eval()

    metric_logger = utils.MetricLogger(delimiter="  ")
    dataset = getattr(data_loader, 'dataset', None)
    sample_groups = getattr(dataset, 'validation_groups', {})
    group_names = sorted(set(sample_groups.values()))
    group_slots = {name: index for index, name in enumerate(group_names)}
    group_totals = None
    criterion_options = {}
    if group_names:
        group_totals = torch.zeros((len(group_names), 2), dtype=torch.float64, device=device)
        criterion_options['record_validation_line3d'] = True
        sampler = getattr(data_loader, 'sampler', None)
        # DistributedSampler pads the end of its global index list. Count each real image once.
        remaining_samples = (len(range(sampler.rank, len(dataset), sampler.num_replicas))
                             if isinstance(sampler, torch.utils.data.DistributedSampler) else len(dataset))
   
    header = 'Test:'
    print_freq = args.print_freq
    for samples, targets in metric_logger.log_every(data_loader, print_freq, header):
        if group_totals is not None:
            real_targets = targets[:remaining_samples]
            remaining_samples -= len(real_targets)
            slots = [group_slots[sample_groups[target['image_path']]] for target in real_targets]
            counts = [len(target['labels']) for target in real_targets]
        samples = samples.to(device)
        targets = _move_targets_to_device(targets, device)

        # Validation can overflow in autocast even when the checkpoint is finite;
        # keep training AMP enabled but compute validation loss in FP32.
        with torch.amp.autocast(str(device), enabled=False):
            outputs = model(samples, targets)
            lifted_per_image = None

            if getattr(args, 'eval_lifted_lines3d', False):
                indices = criterion.matcher(outputs, targets)
                loss_dict = criterion(outputs, targets, indices=indices, **criterion_options)
                lifted_per_image = _log_lifted_validation(
                    criterion, postprocessors, outputs, targets, indices, metric_logger,
                    **criterion_options)
            else:
                loss_dict = criterion(outputs, targets, **criterion_options)

        if group_totals is not None:
            per_image = getattr(criterion, 'validation_line3d_per_image', None)
            if per_image is None:
                per_image = lifted_per_image
            if per_image is None:
                raise ValueError('Grouped validation requires a global 3D line loss')
            slots = torch.tensor(slots, dtype=torch.long, device=device)
            counts = group_totals.new_tensor(counts)
            totals = torch.stack((per_image[:len(slots)].to(group_totals), counts), dim=1)
            group_totals.index_add_(0, slots, totals)

        # reduce losses over all GPUs for logging purposes
        loss_dict_reduced = utils.reduce_dict(loss_dict)
        raw_loss_dict_reduced = utils.reduce_dict(_get_raw_loss_dict(criterion))
        depth_stats_reduced = _collect_line3d_depth_stats(outputs, targets, synchronize=True)
        _update_loss_weight_meters(metric_logger, criterion)
        if getattr(criterion, 'validation_metrics', {}):
            metric_logger.update(**utils.reduce_dict(criterion.validation_metrics))
        _log_endpoint_order_metrics(criterion, metric_logger)
        if getattr(criterion, 'slope_metrics', {}):
            slope_stats = utils.reduce_dict(criterion.slope_metrics, average=False)
            count = int(slope_stats['slope_count'].item())
            if count:
                metric_logger.meters['line3d_slope_mae'].update(slope_stats['slope_abs_sum'].item() / count, n=count)
            metric_logger.update(line3d_gt_slope_oracle=slope_stats['line3d_gt_slope_oracle'] / utils.get_world_size())
        metric_logger.update(
            loss=sum(loss_dict_reduced.values()),
            loss_raw=sum(raw_loss_dict_reduced.values()),
            **loss_dict_reduced,
            **raw_loss_dict_reduced,
        )
        if depth_stats_reduced:
            metric_logger.update(**{k: v.item() for k, v in depth_stats_reduced.items()})
        
    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    if group_totals is not None:
        if utils.is_dist_avail_and_initialized():
            torch.distributed.all_reduce(group_totals)
        # Normalize over the target lines in the entire subgroup.
        metric_logger.update(**{
            f'loss_line3d_{name}_raw': error_sum / count
            for name, (error_sum, count) in zip(group_names, group_totals.tolist()) if count
        })
    print("Averaged stats:", metric_logger)
        
    stats = {k: meter.global_avg for k, meter in metric_logger.meters.items() if meter.count > 0}

    return stats

@torch.no_grad()
def test(model, criterion, postprocessors, evaluator, data_loader, device, output_dir, args=None):
    model.eval()
    criterion.eval()

    metric_logger = utils.MetricLogger(delimiter="  ")

    evaluator.cleanup()
   
    header = 'Test:'

    for samples, targets in metric_logger.log_every(data_loader, 250, header):
        samples = samples.to(device)
        targets = _move_targets_to_device(targets, device)

        outputs = model(samples, targets)

        evaluator.update(outputs, targets)

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)

    evaluator.accumulate()
    evaluator.summarize()

            
    return
