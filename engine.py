# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""
Train and eval functions used in main.py
"""

import math
import sys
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


@torch.no_grad()
def _collect_line3d_depth_stats(outputs, targets, *, synchronize=False):
    """Log available depths without reducing empty tensors.

    Exchange fixed-size summaries before omitting empty GT statistics, so a
    distributed batch can contain ranks with no remaining line targets.
    """
    if 'pred_line_depths' not in outputs:
        return {}

    pred_depths = outputs['pred_line_depths']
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


def train_one_epoch(model: torch.nn.Module, criterion: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, max_norm: float = 0, writer=None,
                    lr_scheduler=None, warmup_scheduler=None, args=None, ema_m=None,
                    scaler=None):
    amp_dtype = get_amp_dtype(args)
    if scaler is None:
        scaler = torch.amp.GradScaler(
            str(device),
            enabled=args.amp and amp_dtype == torch.float16,
        )
    model.train()
    criterion.train()
    update_scale_blend = getattr(criterion, 'update_line3d_scale_blend', None)
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = args.print_freq
    
    for i, (samples, targets) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):

        samples = samples.to(device)
        targets = _move_targets_to_device(targets, device)

        global_step = epoch * len(data_loader) + i
        dense_scale_fraction = update_scale_blend(global_step) if update_scale_blend is not None else None
        if dense_scale_fraction is not None:
            metric_logger.update(dense_scale_fraction=dense_scale_fraction)
        line3d_loss_weight = _get_line3d_loss_weight(args, criterion, global_step)
        if line3d_loss_weight is not None:
            criterion.weight_dict['loss_line3d'] = line3d_loss_weight
            if getattr(criterion, 'final_dn_depth_enabled', False):
                # Preserve the DN-to-regular weight ratio throughout the 3D warmup.
                ratio = args.weight_dict['loss_line3d_dn_final'] / args.weight_dict['loss_line3d']
                criterion.weight_dict['loss_line3d_dn_final'] = ratio * line3d_loss_weight
        criterion.weight_dict.update(_get_local_line3d_loss_weights(args, criterion, global_step))
        criterion.weight_dict.update(_get_projection_loss_weights(args, criterion, global_step))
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
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])

        if writer and utils.is_main_process() and global_step % 10 == 0:
            writer.add_scalar('Loss/total', loss_value, global_step)
            if dense_scale_fraction is not None:
                writer.add_scalar('Alignment/dense_scale_fraction', dense_scale_fraction, global_step)
            writer.add_scalar('LossRaw/total', raw_loss_value, global_step)
            for j, pg in enumerate(optimizer.param_groups):
                writer.add_scalar(f'Lr/pg_{j}', pg['lr'], global_step)
            for k, v in loss_dict_reduced.items():
                writer.add_scalar(f'Loss/{k}', v.item(), global_step)
            for k, v in raw_loss_dict_reduced.items():
                writer.add_scalar(f'LossRaw/{k.removesuffix("_raw")}', v.item(), global_step)
            for k, v in depth_stats_reduced.items():
                writer.add_scalar(f'Depth/{k}', v.item(), global_step)
            for name, value in criterion.weight_dict.items():
                writer.add_scalar(f'LossWeight/{name}', value, global_step)

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items() if meter.count > 0}


def _log_lifted_validation(criterion, postprocessor, outputs, targets, indices, logger):
    # The sparse criterion normalizes by all target lines in the distributed step.
    # Also report the mean per image used in the single-image IMW evaluation.
    sums = outputs['pred_lines'].new_zeros(3)
    metric_prefix = 'line3d_lifted' if 'pred_lines3d' in outputs else 'line3d'
    methods = (('pred_lines3d', metric_prefix), ('pred_lines3d_endpoints', metric_prefix + '_endpoints'))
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
            logger.update(**{f'loss_{name}_per_image_raw': error / max(num_gt, 1)})
    if utils.is_dist_avail_and_initialized():
        torch.distributed.all_reduce(sums)
    for i, (_, name) in enumerate(methods):
        logger.update(**{f'loss_{name}_raw': sums[i] / sums[2].clamp_min(utils.get_world_size())})


@torch.no_grad()
def evaluate(model, criterion, postprocessors, data_loader, device, output_dir, args=None):
    model.eval()
    criterion.eval()

    metric_logger = utils.MetricLogger(delimiter="  ")
   
    header = 'Test:'
    print_freq = args.print_freq
    for samples, targets in metric_logger.log_every(data_loader, print_freq, header):
        samples = samples.to(device)
        targets = _move_targets_to_device(targets, device)

        # Validation can overflow in autocast even when the checkpoint is finite;
        # keep training AMP enabled but compute validation loss in FP32.
        with torch.amp.autocast(str(device), enabled=False):
            outputs = model(samples, targets)

            if getattr(args, 'eval_lifted_lines3d', False):
                indices = criterion.matcher(outputs, targets)
                loss_dict = criterion(outputs, targets, indices=indices)
                _log_lifted_validation(criterion, postprocessors, outputs, targets, indices, metric_logger)
            else:
                loss_dict = criterion(outputs, targets)

        # reduce losses over all GPUs for logging purposes
        loss_dict_reduced = utils.reduce_dict(loss_dict)
        raw_loss_dict_reduced = utils.reduce_dict(_get_raw_loss_dict(criterion))
        depth_stats_reduced = _collect_line3d_depth_stats(outputs, targets, synchronize=True)
        _update_loss_weight_meters(metric_logger, criterion)
        if getattr(criterion, 'validation_metrics', {}):
            metric_logger.update(**utils.reduce_dict(criterion.validation_metrics))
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
