import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms.functional import resize

from .matcher import build_matcher

from .linea_utils import weighting_function, bbox2distance, sigmoid_focal_loss, unproject_line_endpoints

from ..registry import MODULE_BUILD_FUNCS

# TODO. Quick solution to make the model run on GoogleColab
import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))
from util.misc import get_world_size, is_dist_avail_and_initialized

from .moge.utils.alignment import (
    align_points_scale,
    align_points_scale_xyz_shift,
    align_points_scale_z_shift,
)
from .line3d_alignment import fit_matched_lines3d_alignment

class LINEACriterion(nn.Module):
    """ This class computes the loss for Conditional DETR.
    The process happens in two steps:
        1) we compute hungarian assignment between ground truth boxes and the outputs of the model
        2) we supervise each pair of matched ground-truth / prediction (supervise class and box)
    """
    _moge_predictions = {
        'loss_moge_global': 'points',
        'loss_moge_local': 'points',
        'loss_moge_edge': 'points',
        'loss_moge_normal': 'normal',
        'loss_moge_mask': 'mask',
        'loss_moge_scale': 'metric_scale',
    }

    def __init__(
        self,
        num_classes,
        matcher,
        weight_dict,
        focal_alpha,
        losses,
        line3d_pred_strategy='direct',
        line3d_alignment='xyz_shift',
        line3d_loss_type='l1',
        line3d_smooth_l1_beta=1.0,
        line3d_z_loss_type='l1',
        line3d_projection_smooth_l1_beta=0.01,
        line3d_alignment_min_scale=None,
        line3d_local_num_neighbors=8,
        line3d_local_radii=(0.05, 0.1, 0.2),
        line3d_local_distance_ratio=1.0,
        line3d_local_smooth_l1_beta=0.1,
        line3d_local_terms=None,
        moge_global_loss_kwargs=None,
        moge_local_loss_kwargs=None,
        moge_local_levels=(4, 16, 64),
        moge_local_terms=None,
        moge_normal_target_source=None,
        moge_mask_target_source=None,
        joint_line_point_alignment=False,
        joint_line_point_weights=(1., 1.),
        joint_line_point_align_resolution=64,
        joint_line_point_detach_scale=False,
        line3d_use_scene_scale=False,
        line3d_final_only=False,
        line3d_scale_blend_start_step=0,
        line3d_scale_blend_steps=None,
        line3d_slope_diagnostics=False,
        line3d_slope_beta=0.1,
        line3d_endpoint_order='unordered',
    ):
        """ Create the criterion.
        Parameters:
            num_classes: number of object categories, omitting the special no-object category
            matcher: module able to compute a matching between targets and proposals
            weight_dict: dict containing as key the names of the losses and as values their relative weight.
            losses: list of all the losses to be applied. See get_loss for list of available losses.
            focal_alpha: alpha in Focal Loss
        """
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        # Scheduled training weights belong to the criterion, while checkpoints keep their configured values.
        self.weight_dict = dict(weight_dict)
        self.losses = losses
        self.line3d_final_only = line3d_final_only
        self.final_dn_depth_enabled = weight_dict.get('loss_line3d_dn_final', 0) > 0
        self.line3d_slope_diagnostics = line3d_slope_diagnostics
        self.line3d_slope_beta = line3d_slope_beta
        if line3d_endpoint_order not in ('ordered', 'unordered'):
            raise ValueError("line3d_endpoint_order must be 'ordered' or 'unordered'")
        self.line3d_endpoint_order = line3d_endpoint_order
        self.endpoint_order_metrics = {}
        self.slope_metrics = {}
        self.validation_metrics = {}
        self.focal_alpha = focal_alpha
        self.line3d_pred_strategy = line3d_pred_strategy
        self.joint_line_point_alignment = joint_line_point_alignment
        self.joint_line_point_weights = tuple(joint_line_point_weights)
        self.joint_line_point_align_resolution = joint_line_point_align_resolution
        self.joint_line_point_detach_scale = joint_line_point_detach_scale
        if joint_line_point_alignment:
            if (len(self.joint_line_point_weights) != 2
                    or any(isinstance(value, bool) or not math.isfinite(value) or value < 0
                           for value in self.joint_line_point_weights)
                    or not any(self.joint_line_point_weights)):
                raise ValueError('joint_line_point_weights must contain two nonnegative finite branch weights, at least one positive')
            if (isinstance(joint_line_point_align_resolution, bool)
                    or not isinstance(joint_line_point_align_resolution, int)
                    or joint_line_point_align_resolution < 1):
                raise ValueError('joint_line_point_align_resolution must be a positive integer')
            if (losses or weight_dict) and (
                    'lines3d' not in losses or weight_dict.get('loss_line3d', 0) <= 0
                    or weight_dict.get('loss_moge_global', 0) <= 0):
                raise ValueError('Joint training requires lines3d losses and positive loss_line3d/loss_moge_global weights')
        if line3d_scale_blend_steps is not None:
            if not joint_line_point_alignment or self.joint_line_point_weights[0] != 0:
                raise ValueError('Scale interpolation requires joint alignment with a dense-only scale fit')
            if (type(line3d_scale_blend_steps) is not int or line3d_scale_blend_steps < 1
                    or type(line3d_scale_blend_start_step) is not int or line3d_scale_blend_start_step < 0):
                raise ValueError('Scale interpolation requires nonnegative start and positive duration in steps')
        self.line3d_scale_blend_steps = line3d_scale_blend_steps
        self.line3d_scale_blend_start_step = line3d_scale_blend_start_step
        self.line3d_dense_scale_fraction = 0.0 if line3d_scale_blend_steps is not None else 1.0
        if 'lines3d_scale' in losses and (
                not joint_line_point_alignment or self.joint_line_point_weights[0] != 0):
            raise ValueError('lines3d_scale requires joint alignment with a dense-only scale fit')
        if 'loss_line3d_free_scale' in weight_dict and not joint_line_point_alignment:
            raise ValueError('loss_line3d_free_scale requires joint_line_point_alignment')
        if not isinstance(line3d_use_scene_scale, bool):
            raise ValueError('line3d_use_scene_scale must be boolean')
        self.line3d_use_scene_scale = line3d_use_scene_scale
        self.line3d_alignment = 'scale_only' if joint_line_point_alignment else line3d_alignment
        self.line3d_loss_type = line3d_loss_type
        self.line3d_smooth_l1_beta = line3d_smooth_l1_beta
        self.line3d_z_loss_type = line3d_z_loss_type
        self.line3d_projection_smooth_l1_beta = line3d_projection_smooth_l1_beta
        self.line3d_alignment_min_scale = line3d_alignment_min_scale
        if (isinstance(line3d_local_num_neighbors, bool)
                or not isinstance(line3d_local_num_neighbors, int)
                or line3d_local_num_neighbors < 1):
            raise ValueError('line3d_local_num_neighbors must be a positive integer')
        self.line3d_local_num_neighbors = line3d_local_num_neighbors
        self.line3d_local_radii = tuple(float(radius) for radius in line3d_local_radii)
        if (not self.line3d_local_radii
                or any(not math.isfinite(radius) or radius <= 0 for radius in self.line3d_local_radii)):
            raise ValueError('line3d_local_radii must contain positive finite radii')
        if not math.isfinite(line3d_local_distance_ratio) or line3d_local_distance_ratio <= 0:
            raise ValueError('line3d_local_distance_ratio must be positive and finite')
        self.line3d_local_distance_ratio = line3d_local_distance_ratio
        if not math.isfinite(line3d_local_smooth_l1_beta) or line3d_local_smooth_l1_beta < 0:
            raise ValueError('line3d_local_smooth_l1_beta must be nonnegative and finite')
        self.line3d_local_smooth_l1_beta = line3d_local_smooth_l1_beta
        if line3d_local_terms is not None and not isinstance(line3d_local_terms, dict):
            raise ValueError('line3d_local_terms must map term names to radii')
        self.line3d_local_terms = {}
        for name, radius in (line3d_local_terms or {}).items():
            if (not isinstance(name, str) or not name.isidentifier() or name.startswith('_')
                    or name in {'raw', 'interm', 'pre'}
                    or name.endswith(('_raw', '_interm', '_pre'))
                    or name.rsplit('_', 1)[-1].isdigit()):
                raise ValueError(f'Invalid local-loss term name: {name!r}')
            radius = float(radius)
            if not math.isfinite(radius) or radius <= 0:
                raise ValueError(f'Local-loss radius for {name!r} must be positive and finite')
            self.line3d_local_terms[name] = radius
        local_names = {'loss_line3d_local'} | {
            f'loss_line3d_local_{name}' for name in self.line3d_local_terms
        }
        for name, weight in self.weight_dict.items():
            if name.startswith('loss_line3d_local'):
                if name not in local_names:
                    raise ValueError(f'{name} needs a matching entry in line3d_local_terms')
                if not math.isfinite(weight) or weight < 0:
                    raise ValueError(f'{name} weight must be nonnegative and finite')
        self.unscaled_loss_dict = {}
        # Named patch losses preserve MoGe's per-level weighting and sampling
        # budgets. Keep a private prediction map so one criterion's optional
        # names never leak into another model's accepted loss keys.
        self._moge_predictions = dict(self._moge_predictions)
        self.moge_local_terms = {}
        if moge_normal_target_source not in (None, 'depth'):
            raise ValueError("moge_normal_target_source must be None or 'depth'")
        if moge_mask_target_source not in (None, 'teacher_validity'):
            raise ValueError("moge_mask_target_source must be None or 'teacher_validity'")
        self.moge_normal_target_source = moge_normal_target_source
        self.moge_mask_target_source = moge_mask_target_source
        if moge_local_terms is not None and not isinstance(moge_local_terms, dict):
            raise ValueError('moge_local_terms must map names to local-loss options')
        local_options = {'level', 'align_resolution', 'num_patches', 'beta', 'trunc',
                         'sparsity_aware', 'improve_weighting'}
        for name, specification in (moge_local_terms or {}).items():
            if (not isinstance(name, str) or not name.isidentifier() or name.startswith('_')
                    or name in {'raw', 'interm', 'pre'} or name.endswith('_raw')):
                raise ValueError(f'Invalid MoGe local-loss term name: {name!r}')
            if not isinstance(specification, dict):
                raise ValueError(f'MoGe local term {name!r} must contain an options dictionary')
            options = dict(specification)
            if options.keys() - local_options:
                raise ValueError(f'Unsupported MoGe local term {name!r}: {sorted(options.keys() - local_options)}')
            if 'level' not in options:
                raise ValueError(f'MoGe local term {name!r} requires level')
            for key in ('level', 'align_resolution', 'num_patches'):
                if key in options and (isinstance(options[key], bool)
                        or not isinstance(options[key], int) or options[key] <= 0):
                    raise ValueError(f'MoGe local term {name!r} {key} must be a positive integer')
            for key in ('beta', 'trunc'):
                if key == 'trunc' and options.get(key) is None:
                    continue
                if key in options and (isinstance(options[key], bool)
                        or not isinstance(options[key], (int, float))
                        or not math.isfinite(options[key]) or options[key] < 0):
                    raise ValueError(f'MoGe local term {name!r} {key} must be nonnegative and finite')
            for key in ('sparsity_aware', 'improve_weighting'):
                if key in options and not isinstance(options[key], bool):
                    raise ValueError(f'MoGe local term {name!r} {key} must be boolean')
            loss_name = f'loss_moge_local_{name}'
            self.moge_local_terms[loss_name] = options
            self._moge_predictions[loss_name] = 'points'
        for name, weight in self.weight_dict.items():
            if name.startswith('loss_moge_'):
                if name not in self._moge_predictions:
                    raise ValueError(f'Unknown MoGe loss: {name}')
                if not math.isfinite(weight) or weight < 0:
                    raise ValueError(f'{name} weight must be nonnegative and finite')
        self.moge_global_loss_kwargs = dict(moge_global_loss_kwargs or {})
        self.moge_local_loss_kwargs = dict(moge_local_loss_kwargs or {})
        self.moge_local_levels = tuple(moge_local_levels)
        if (not self.moge_local_levels or any(
                isinstance(level, bool) or not isinstance(level, int) or level <= 0
                for level in self.moge_local_levels)):
            raise ValueError('moge_local_levels must contain positive integers')
        common_options = {'align_resolution', 'beta', 'trunc', 'sparsity_aware', 'improve_weighting'}
        for name, options, allowed in (
            ('moge_global_loss_kwargs', self.moge_global_loss_kwargs, common_options),
            ('moge_local_loss_kwargs', self.moge_local_loss_kwargs, common_options | {'num_patches'}),
        ):
            if options.keys() - allowed:
                raise ValueError(f'Unsupported {name}: {sorted(options.keys() - allowed)}')

    def _reset_unscaled_losses(self):
        self.unscaled_loss_dict = {}
        self.endpoint_order_metrics = {}
        self.slope_metrics = {}
        self.validation_metrics = {}
        self.validation_line3d_per_image = None

    def _weight_losses(self, losses, suffix=''):
        """Record raw losses for logging, then apply their configured weights."""
        weighted_losses = {}
        for name, value in losses.items():
            if name not in self.weight_dict:
                continue
            output_name = f'{name}{suffix}'
            self.unscaled_loss_dict[output_name] = value.detach()
            weighted_losses[output_name] = value * self.weight_dict[name]
        return weighted_losses

    def _joint_dense_target(self, prediction, target, allow_missing=False):
        """Camera-space dense GT on the unpadded content, with invalid GT masked."""
        height, width = prediction.shape[:2]
        canvas = (height, width)
        if 'image_size_before_padding' in target:
            extent = torch.as_tensor(target['image_size_before_padding']).reshape(-1)
            if extent.numel() != 2:
                raise ValueError('Joint alignment needs image_size_before_padding [height,width]')
            height, width = (int(value) for value in extent.tolist())
            if not (0 < height <= canvas[0] and 0 < width <= canvas[1]):
                raise ValueError('Joint alignment content extent lies outside the point map')
        prediction = prediction[:height, :width].float()

        def spatial(name, tail=()):
            if name not in target:
                raise ValueError(f'Joint alignment requires target {name!r}')
            value = torch.as_tensor(target[name], device=prediction.device).detach()
            if tuple(value.shape) not in ((height, width, *tail), (*canvas, *tail)):
                raise ValueError(f'Joint alignment target {name!r} must match image or padded canvas')
            return value[:height, :width]

        if 'moge_points' in target:
            points = spatial('moge_points', (3,)).float()
        elif 'moge_depth' in target:
            depth = spatial('moge_depth').float()
            if 'camera_K' not in target:
                raise ValueError('Joint alignment with moge_depth needs camera_K')
            k = torch.as_tensor(target['camera_K'], device=prediction.device, dtype=torch.float32).detach()
            yy, xx = torch.meshgrid(torch.arange(height, device=k.device, dtype=k.dtype),
                                    torch.arange(width, device=k.device, dtype=k.dtype), indexing='ij')
            pixels = torch.stack((xx, yy, torch.ones_like(xx)), dim=-1)
            rays = torch.linalg.solve(k, pixels.reshape(-1, 3).T).T.reshape(height, width, 3)
            points = rays / rays[..., 2:] * depth[..., None]
        elif allow_missing:
            return prediction, torch.zeros_like(prediction), torch.zeros((height, width), device=prediction.device, dtype=torch.bool)
        else:
            raise ValueError('Joint alignment requires moge_points or moge_depth in every target')
        mask = spatial('moge_mask').bool() & torch.isfinite(points).all(-1) & (points[..., 2] > 0)
        return prediction, points, mask

    def _prepare_joint_alignment(self, outputs, targets, indices=None, allow_missing_dense=False):
        """Fit once from final predictions and pass that scale to all loss branches."""
        if not self.joint_line_point_alignment or '_joint_line_point_scales' in outputs:
            return outputs
        if outputs.get('points_in_camera_space') is not True:
            raise ValueError('Joint alignment requires camera-space points from an opt-in LINEA model')
        points = outputs.get('points')
        if not torch.is_tensor(points) or points.ndim != 4 or points.shape[-1] != 3 or points.shape[0] != len(targets):
            raise ValueError('Joint alignment requires dense camera points [B,H,W,3]')
        if 'pred_lines3d' not in outputs:
            raise ValueError('Joint alignment requires pred_lines3d')
        line_weight, point_weight = self.joint_line_point_weights
        if indices is None:
            if line_weight == 0:
                # Dense-reference fitting does not depend on matching or lines.
                empty = torch.empty(0, device=points.device, dtype=torch.long)
                indices = [(empty, empty) for _ in targets]
            else:
                if self.matcher is None:
                    raise ValueError('Joint alignment needs matched indices or a matcher')
                indices = self.matcher(outputs, targets)
        from .joint_geometry import shared_scale
        scales, scale_valid = [], []
        with torch.autocast(device_type=points.device.type, enabled=False):
            for batch_i, (target, (src_idx, tgt_idx)) in enumerate(zip(targets, indices)):
                dense_pred, dense_gt, mask = self._joint_dense_target(points[batch_i], target, allow_missing_dense)
                if line_weight and len(src_idx):
                    line_pred = outputs['pred_lines3d'][batch_i, src_idx].float().reshape(-1, 2, 3)
                    line_gt = target['lines3d'][tgt_idx].to(line_pred).detach().reshape(-1, 2, 3)
                    # Resolve endpoint order before pooling geometry; preliminary
                    # line-only scales are not used by any regression loss.
                    _, _, swapped = fit_matched_lines3d_alignment(
                        line_pred, line_gt, self._fit_line3d_alignment, self._line3d_regression_loss)
                    line_gt = torch.where(swapped[:, None, None], line_gt[:, [1, 0]], line_gt)
                else:
                    # A disabled line contribution must not inspect, fit, or
                    # backpropagate through sparse geometry while choosing scale.
                    line_pred = dense_pred.new_empty((0, 2, 3))
                    line_gt = line_pred
                valid = bool((line_weight > 0 and len(src_idx) > 0)
                             or (point_weight > 0 and mask.any()))
                scale_valid.append(valid)
                scales.append(shared_scale(
                    line_pred, line_gt, dense_pred, dense_gt, mask,
                    line_weight=line_weight, point_weight=point_weight,
                    resolution=self.joint_line_point_align_resolution,
                    min_scale=max(1e-6, self.line3d_alignment_min_scale or 0.)))
        scales = torch.stack(scales)
        if self.joint_line_point_detach_scale:
            # Legacy opt-in detaches all consumers. Dense-reference mode below
            # only needs sparse consumers detached, preserving dense-fit gradients.
            scales = scales.detach()
        scale_valid = torch.tensor(scale_valid, device=points.device, dtype=torch.bool)

        def attach(node):
            if isinstance(node, list):
                return [attach(value) for value in node]
            if not isinstance(node, dict):
                return node
            result = dict(node)
            result['_joint_line_point_scales'] = scales
            result['_joint_line_point_scale_valid'] = scale_valid
            for key in ('aux_outputs', 'aux_interm_outputs', 'aux_pre_outputs', 'aux_denoise'):
                if key in result:
                    result[key] = attach(result[key])
            return result

        return attach(outputs)

    @staticmethod
    def _joint_scale_valid(outputs, batch_index):
        valid = outputs.get('_joint_line_point_scale_valid')
        return valid is None or bool(valid[batch_index])

    def _joint_scale_for_lines(self, outputs, batch_index):
        scale = outputs['_joint_line_point_scales'][batch_index]
        if self.joint_line_point_weights[0] == 0:
            # The dense branch defines the units. Sparse losses should adapt
            # their own predictions, rather than pushing the dense scale fit.
            scale = scale.detach()
        return scale

    def loss_moge(self, outputs, targets):
        """Compute dense losses once, optionally reusing the joint line/point scale.

        Targets contain image-aligned moge_points [H,W,3] (or moge_depth [H,W]
        with pixel-space camera_K), moge_mask [H,W], moge_normal [H,W,3],
        moge_mask_pos/neg [H,W], and/or scalar moge_metric_scale as needed.
        Local point loss also needs moge_focal (relative to half the image
        diagonal), or camera_K. Maps may cover the padded canvas or the extent
        in image_size_before_padding. No resizing or teacher inference happens
        here. Each MoGe term is averaged over images, including empty masks.
        """
        if self.joint_line_point_alignment:
            outputs = self._prepare_joint_alignment(outputs, targets)
        configured = {name for name in self._moge_predictions if name in self.weight_dict}
        if not configured:
            return {}
        reference = next(value for value in outputs.values() if torch.is_tensor(value))
        # An empty sum stays differentiable even when unused pixels contain Inf.
        zero = reference.float().reshape(-1)[:0].sum()
        active = {name for name in configured if self.weight_dict[name] != 0}
        if not active:
            return {name: zero for name in configured}

        # Keep the optional geometry dependency out of ordinary line-only runs.
        from .moge import losses as moge_losses

        predictions = {}
        for key in {self._moge_predictions[name] for name in active}:
            value = outputs.get(key)
            if not torch.is_tensor(value) or value.ndim == 0 or value.shape[0] != len(targets):
                raise ValueError(f'MoGe loss requires outputs[{key!r}] with batch size {len(targets)}')
            if key == 'metric_scale':
                if value.numel() != len(targets):
                    raise ValueError('MoGe metric_scale must have one scalar per image')
                value = value.reshape(-1)
            elif ((key == 'mask' and value.ndim != 3)
                  or (key != 'mask' and (value.ndim != 4 or value.shape[-1] != 3))):
                raise ValueError(f'Invalid MoGe {key} shape: {tuple(value.shape)}')
            predictions[key] = value

        per_image = {name: [] for name in configured}
        with torch.autocast(device_type=reference.device.type, enabled=False):
            for image_index, target in enumerate(targets):
                normal_source = self.moge_normal_target_source if 'loss_moge_normal' in active else None
                mask_source = self.moge_mask_target_source if 'loss_moge_mask' in active else None
                if normal_source is not None or mask_source is not None:
                    # Derive camera-frame GT only after the loader's spatial
                    # transforms. Explicit target maps retain precedence.
                    from .moge.utils.targets import prepare_moge_targets
                    target = prepare_moge_targets(target, normal_source=normal_source, mask_source=mask_source)
                sample = {key: value[image_index].float() for key, value in predictions.items()}
                spatial = [value.shape[:2] for key, value in sample.items() if key != 'metric_scale']
                canvas = tuple(spatial[0]) if spatial else None
                if any(tuple(shape) != canvas for shape in spatial):
                    raise ValueError('MoGe prediction maps must share the same spatial dimensions')
                height, width = canvas if canvas else (0, 0)
                if canvas and 'image_size_before_padding' in target:
                    height, width = map(int, target['image_size_before_padding'].tolist())
                    if not (0 < height <= canvas[0] and 0 < width <= canvas[1]):
                        raise ValueError('Invalid image_size_before_padding for MoGe predictions')
                for key in sample:
                    if key != 'metric_scale':
                        sample[key] = sample[key][:height, :width]

                def target_tensor(key):
                    if key not in target:
                        raise ValueError(f'MoGe loss requires targets[{image_index}][{key!r}]')
                    return torch.as_tensor(target[key], device=reference.device, dtype=torch.float32).detach()

                def target_map(key, channels=None):
                    value = target_tensor(key)
                    tail = () if channels is None else (channels,)
                    if tuple(value.shape) not in ((height, width, *tail), (*canvas, *tail)):
                        raise ValueError(
                            f'MoGe target {key!r} shape {tuple(value.shape)} must match '
                            f'the input image {(height, width)} or padded canvas {canvas}'
                        )
                    return value[:height, :width]

                def target_scalar(key):
                    value = target_tensor(key)
                    if value.numel() != 1:
                        raise ValueError(f'MoGe target {key!r} must be a scalar')
                    return value.reshape(())

                def camera_k():
                    value = target_tensor('camera_K')
                    if value.shape != (3, 3) or not torch.isfinite(value).all():
                        raise ValueError('MoGe losses need a finite pixel-space camera_K [3,3]')
                    return value

                def finite_prediction(value, mask, name):
                    if not torch.isfinite(value[mask]).all():
                        raise ValueError(f'Non-finite MoGe {name} prediction on supervised pixels')

                values = {name: zero for name in configured}
                values.update({name: sample[self._moge_predictions[name]].reshape(-1)[:0].sum()
                               for name in active})
                if 'points' in sample:
                    prediction = sample['points']
                    if 'moge_points' in target:
                        points = target_map('moge_points', 3)
                    else:
                        depth = target_map('moge_depth')
                        yy, xx = torch.meshgrid(
                            torch.arange(height, device=reference.device, dtype=torch.float32),
                            torch.arange(width, device=reference.device, dtype=torch.float32), indexing='ij')
                        pixels = torch.stack((xx, yy, torch.ones_like(xx)), dim=-1)
                        rays = torch.linalg.solve(camera_k(), pixels.reshape(-1, 3).T).T.reshape(height, width, 3)
                        points = rays / rays[..., 2:] * depth[..., None]
                    mask = (target_map('moge_mask').bool() & torch.isfinite(points).all(-1)
                            & (points[..., 2] > 0))
                    if self.joint_line_point_alignment and not self._joint_scale_valid(outputs, image_index):
                        mask = torch.zeros_like(mask)
                    finite_prediction(prediction, mask, 'points')
                    if mask.any():
                        # Native losses multiply by masks; sanitize invalid GT first
                        # so masked NaN/Inf values cannot contaminate their arithmetic.
                        neutral = prediction.new_tensor([0., 0., 1.])
                        prediction = torch.where(mask[..., None], prediction, neutral)
                        points = torch.where(mask[..., None], points, neutral)
                        named_local = {name: options for name, options in self.moge_local_terms.items()
                                       if name in active}
                        needs_local = 'loss_moge_local' in active or bool(named_local)
                        if 'loss_moge_global' in active or needs_local:
                            fixed_transform = {}
                            if self.joint_line_point_alignment:
                                fixed_transform = {
                                    'fixed_scale': outputs['_joint_line_point_scales'][image_index].reshape(1),
                                    'fixed_shift': prediction.new_zeros((1, 3)),
                                }
                            global_loss, _, scale, _ = moge_losses.affine_invariant_global_loss(
                                prediction[None], points[None], mask[None],
                                **self.moge_global_loss_kwargs, **fixed_transform)
                            if 'loss_moge_global' in active:
                                values['loss_moge_global'] = global_loss.mean()
                        if needs_local:
                            if 'moge_focal' in target:
                                focal = target_scalar('moge_focal')
                            else:
                                focal = 2 * camera_k()[:2, :2].det().abs().sqrt() / math.hypot(height, width)
                            if not torch.isfinite(focal) or focal <= 0:
                                raise ValueError('MoGe local loss needs a positive finite focal length')
                            if 'loss_moge_local' in active:
                                terms = [moge_losses.affine_invariant_local_loss(
                                    prediction[None], points[None], mask[None], focal[None], scale.detach(),
                                    level=level, **self.moge_local_loss_kwargs)[0].mean()
                                    for level in self.moge_local_levels]
                                values['loss_moge_local'] = values['loss_moge_local'] + torch.stack(terms).mean()
                            for name, options in named_local.items():
                                kwargs = {**self.moge_local_loss_kwargs, **options}
                                values[name] = values[name] + moge_losses.affine_invariant_local_loss(
                                    prediction[None], points[None], mask[None], focal[None], scale.detach(),
                                    **kwargs)[0].mean()
                        if 'loss_moge_edge' in active and height >= 2 and width >= 2:
                            # Native edge_loss averages adjacent finite differences;
                            # an empty axis would otherwise reduce to NaN.
                            has_neighbours = ((mask[:-1] & mask[1:]).any()
                                              or (mask[:, :-1] & mask[:, 1:]).any())
                            if has_neighbours:
                                values['loss_moge_edge'] = values['loss_moge_edge'] + moge_losses.edge_loss(
                                    prediction[None], points[None], mask[None])[0].mean()

                if 'normal' in sample:
                    normal = target_map('moge_normal', 3)
                    mask = (target_map('moge_mask').bool() & torch.isfinite(normal).all(-1)
                            & (normal.norm(dim=-1) > 1e-6))
                    finite_prediction(sample['normal'], mask, 'normal')
                    prediction = torch.where(mask[..., None], sample['normal'], 1.)
                    normal = torch.where(mask[..., None], normal, torch.nan)
                    values['loss_moge_normal'] = moge_losses.normal_map_loss(prediction[None], normal[None])[0].mean()

                if 'mask' in sample:
                    positive = target_map('moge_mask_pos').bool()
                    negative = target_map('moge_mask_neg').bool()
                    if (positive & negative).any():
                        raise ValueError('MoGe positive and negative mask labels must not overlap')
                    labelled = positive | negative
                    finite_prediction(sample['mask'], labelled, 'mask')
                    prediction = torch.where(labelled, sample['mask'], 0.5)
                    values['loss_moge_mask'] = moge_losses.mask_bce_loss(
                        prediction[None], positive[None], negative[None])[0].mean()

                if 'metric_scale' in sample:
                    scale = target_scalar('moge_metric_scale')
                    if torch.isfinite(scale) and scale > 0:
                        prediction = sample['metric_scale']
                        if not torch.isfinite(prediction) or prediction <= 0:
                            raise ValueError('MoGe metric_scale prediction must be positive and finite')
                        values['loss_moge_scale'] = moge_losses.metric_scale_loss(prediction, scale)[0]

                for name in configured:
                    per_image[name].append(values[name])

        return {name: torch.stack(values).mean() if values else zero for name, values in per_image.items()}

    def loss_labels(self, outputs, targets, indices, num_boxes):
        """Classification loss (Binary focal loss)
        targets dicts must contain the key "labels" containing a tensor of dim [nb_target_boxes]
        """
        assert 'pred_logits' in outputs
        src_logits = outputs['pred_logits']
        if src_logits.shape[1] == 0:
            # An all-empty batch has no denoising queries. Focal loss's mean
            # over that empty dimension would otherwise produce NaN.
            return {'loss_logits': src_logits.sum() * 0.0}
        idx = self._get_src_permutation_idx(indices)
        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        target_classes = torch.full(src_logits.shape[:2], self.num_classes,
                                    dtype=torch.int64, device=src_logits.device)
        target_classes[idx] = target_classes_o

        target_classes_onehot = torch.zeros([src_logits.shape[0], src_logits.shape[1], src_logits.shape[2]+1],
                                            dtype=src_logits.dtype, layout=src_logits.layout, device=src_logits.device)
        target_classes_onehot.scatter_(2, target_classes.unsqueeze(-1), 1)
        target_classes_onehot = target_classes_onehot[:,:,:-1]
        
        loss_ce = sigmoid_focal_loss(src_logits, target_classes_onehot, num_boxes, alpha=self.focal_alpha, gamma=2) * src_logits.shape[1]
        losses = {'loss_logits': loss_ce}

        return losses

    def loss_lines(self, outputs, targets, indices, num_boxes):
        """Compute the losses related to the bounding boxes, the L1 regression loss and the GIoU loss
           targets dicts must contain the key "boxes" containing a tensor of dim [nb_target_boxes, 4]
           The target boxes are expected in format (center_x, center_y, w, h), normalized by the image size.
        """
        assert 'pred_lines' in outputs
        idx = self._get_src_permutation_idx(indices)
        src_lines = outputs['pred_lines'][idx]
        target_lines = torch.cat([t['lines'][i] for t, (_, i) in zip(targets, indices)], dim=0)

        loss_line = F.l1_loss(src_lines, target_lines, reduction='none')

        losses = {}
        losses['loss_line'] = loss_line.sum() / num_boxes

        return losses

    @torch.no_grad()
    def _native_line3d_metric(self, outputs, targets, indices, num_boxes, *, endpoint_order=None):
        """Score final matches with the same alignment as a scene-scaling-disabled run."""
        total = outputs['pred_lines3d'].new_zeros(())
        for b, ((src, dst), target) in enumerate(zip(indices, targets)):
            if not len(src):
                continue
            scale = None
            if self.joint_line_point_alignment:
                if not self._joint_scale_valid(outputs, b):
                    continue
                scale = self._joint_scale_for_lines(outputs, b)
            predicted = outputs['pred_lines3d'][b, src].reshape(-1, 2, 3)
            gt = target['lines3d'][dst].reshape(-1, 2, 3)
            errors, _ = self._aligned_lines3d_loss(
                predicted, gt, fixed_scale=scale, endpoint_order=endpoint_order)
            total = total + errors.sum()
        return total / num_boxes

    def _line3d_endpoint_multiplier(self, target, reference):
        """Convert loss endpoints only; alignment and shared geometry stay native."""
        if not self.line3d_use_scene_scale:
            return None
        value = target.get('scene_metres_per_unit', 1.0)
        if isinstance(value, bool) or (torch.is_tensor(value) and value.dtype == torch.bool):
            raise ValueError('scene_metres_per_unit must be a positive finite scalar')
        try:
            multiplier = torch.as_tensor(value, device=reference.device, dtype=torch.float32).detach()
        except (TypeError, ValueError, RuntimeError) as error:
            raise ValueError('scene_metres_per_unit must be a positive finite scalar') from error
        if multiplier.numel() != 1 or not torch.isfinite(multiplier).all() or not (multiplier > 0).all():
            raise ValueError('scene_metres_per_unit must be a positive finite scalar')
        return multiplier.reshape(())

    def update_line3d_scale_blend(self, global_step):
        if self.line3d_scale_blend_steps is None:
            return None
        progress = (global_step - self.line3d_scale_blend_start_step) / self.line3d_scale_blend_steps
        self.line3d_dense_scale_fraction = min(max(progress, 0.0), 1.0)
        return self.line3d_dense_scale_fraction

    def _final_dn_depth_loss(self, outputs, targets, regular_scales, num_boxes):
        """Use positive DN copies only, in the scale fitted to regular queries."""
        final = outputs['aux_denoise']['aux_outputs'][-1]
        with torch.autocast(device_type=final['pred_lines'].device.type, enabled=False):
            xyz = unproject_line_endpoints(final['pred_lines'].float(), final['pred_line_depths'].float(), targets)
        group_size, groups = self.prep_for_dn(outputs['dn_meta'])
        total = xyz.reshape(-1)[:0].sum()
        for image, (target, scale) in enumerate(zip(targets, regular_scales)):
            if scale is None:
                continue
            gt = target['lines3d'].float().reshape(-1, 2, 3)
            # Each group starts with positives, then padding and negatives.
            pos = xyz[image].reshape(groups, group_size, 2, 3)[:, :len(gt)]
            pred = pos.reshape(-1, 2, 3)
            error, _ = self._aligned_lines3d_loss(
                pred, gt.repeat(groups, 1, 1), fixed_scale=scale.detach(),
                endpoint_multiplier=self._line3d_endpoint_multiplier(target, pred))
            total = total + error.sum() / groups
        return total / num_boxes

    def _matched_slope_terms(self, outputs, targets, indices, num_boxes, diagnostics):
        """Compare signed slopes using the correspondence of the projected 2D endpoints."""
        zero = outputs['pred_line_depths'].float().reshape(-1)[:0].sum()
        slope_sum = absolute_sum = oracle_sum = zero
        count = 0
        for b, ((src, dst), target) in enumerate(zip(indices, targets)):
            if not len(src):
                continue
            gt = target['lines3d'][dst].float().reshape(-1, 2, 3)
            valid = (gt[..., 2].isfinite() & (gt[..., 2] > 0)).all(-1)
            uv = outputs['pred_lines'][b, src].detach().float().reshape(-1, 2, 2)
            gt_uv = target['lines'][dst].reshape_as(uv)
            # Measure correspondence in pixels, accounting for non-square images.
            wh = target['size'].flip(0).to(uv)
            direct_error = ((uv - gt_uv) * wh).square().sum((1, 2))
            reversed_error = ((uv - gt_uv.flip(1)) * wh).square().sum((1, 2))
            swapped = reversed_error < direct_error
            gt_z = gt[valid, :, 2]
            gt_z = torch.where(swapped[valid, None], gt_z.flip(1), gt_z)
            # Matcher indices can be on CPU. Mask the gathered depths on their own device.
            z = outputs['pred_line_depths'][b, src][valid].float()
            slope = (z[:, 0] - z[:, 1]) / z.sum(-1)
            target_slope = (gt_z[:, 0] - gt_z[:, 1]) / gt_z.sum(-1)
            count += len(z)
            slope_sum = slope_sum + F.smooth_l1_loss(slope, target_slope, reduction='sum', beta=self.line3d_slope_beta)
            if diagnostics:
                absolute_sum = absolute_sum + (slope - target_slope).abs().sum()
                # Give GT depths the predicted harmonic midpoint depth. Keep the
                # predicted rays, query matches and invalid-slope lines unchanged.
                xyz = outputs['pred_lines3d'][b, src].float().reshape_as(gt).clone()
                ratio = gt_z.reciprocal().sum(-1) / z.reciprocal().sum(-1)
                xyz[valid] *= (gt_z * ratio[:, None] / z).unsqueeze(-1)
                errors, _ = self._aligned_lines3d_loss(
                    xyz, gt, endpoint_multiplier=self._line3d_endpoint_multiplier(target, xyz))
                oracle_sum = oracle_sum + errors.sum()
        if diagnostics:
            self.slope_metrics = {'slope_abs_sum': absolute_sum.detach(), 'slope_count': zero.new_tensor(count),
                                  'line3d_gt_slope_oracle': oracle_sum.detach() / num_boxes}
        if self.weight_dict.get('loss_line3d_slope', 0) > 0:
            denominator = zero.new_tensor(float(count))
            if is_dist_avail_and_initialized():
                torch.distributed.all_reduce(denominator)
            return {'loss_line3d_slope': slope_sum / (denominator.clamp_min(1) / get_world_size())}
        return {}

    def loss_lines3d(self, outputs, targets, indices, num_boxes, return_alignments=False,
                     *, record_validation_line3d=False):
        """Compute aligned endpoint and optional geometry losses for matched lines."""
        assert 'pred_lines3d' in outputs
        if self.joint_line_point_alignment:
            outputs = self._prepare_joint_alignment(
                outputs, targets, indices, allow_missing_dense=return_alignments)

        free_scale_loss_name = 'loss_line3d_free_scale'
        compute_free_scale_loss = free_scale_loss_name in self.weight_dict and not return_alignments
        # Validation and exported alignments use a fixed dense-reference protocol.
        dense_fraction = self.line3d_dense_scale_fraction if self.training and not return_alignments else 1.0
        blend_scale = dense_fraction < 1.0
        free_scale_losses = []
        losses_per_image = []
        # Preserve the final aligned numerator per image before batch normalization.
        validation_sums = outputs['pred_lines3d'].new_zeros(len(targets)) if record_validation_line3d else None
        projection_losses_per_image = []
        projection_consistency_losses_per_image = []
        alignments = []
        dn_depth = self.final_dn_depth_enabled and self.training and not return_alignments and 'aux_denoise' in outputs
        regular_scales = []
        local_groups = {'loss_line3d_local': self.line3d_local_radii}
        local_groups.update({f'loss_line3d_local_{name}': (radius,)
                             for name, radius in self.line3d_local_terms.items()})
        local_groups = {name: radii for name, radii in local_groups.items()
                        if name in self.weight_dict and not return_alignments}
        active_local_groups = {name: radii for name, radii in local_groups.items()
                               if self.weight_dict[name] != 0}
        local_losses_per_image = {name: [] for name in local_groups}
        compute_local_loss = bool(active_local_groups)
        active_radii = tuple(dict.fromkeys(radius for radii in active_local_groups.values() for radius in radii))
        local_radius_indices = {
            name: [active_radii.index(radius) for radius in radii]
            for name, radii in active_local_groups.items()
        }
        compute_gt_projection_loss = (
            self.line3d_pred_strategy == 'direct'
            and 'loss_line3d_projection' in self.weight_dict
            and not return_alignments
        )
        compute_projection_consistency_loss = (
            self.line3d_pred_strategy == 'direct'
            and 'loss_line3d_projection_consistency' in self.weight_dict
            and not return_alignments
        )

        for batch_i, ((src_idx, tgt_idx), target) in enumerate(zip(indices, targets)):
            valid_scale = not self.joint_line_point_alignment or self._joint_scale_valid(outputs, batch_i)
            if len(src_idx) == 0 or not (valid_scale or compute_free_scale_loss or blend_scale):
                alignments.append(None)
                if dn_depth:
                    regular_scales.append(None)
                continue

            src_lines3d = outputs['pred_lines3d'][batch_i, src_idx]   # [M, 6]
            tgt_lines3d = target['lines3d'][tgt_idx]

            # [M, 2, 3]
            src_pts = src_lines3d.view(-1, 2, 3)
            tgt_pts = tgt_lines3d.view(-1, 2, 3)

            multiplier = self._line3d_endpoint_multiplier(target, src_pts)
            if compute_free_scale_loss or blend_scale:
                with torch.autocast(device_type=src_pts.device.type, enabled=False):
                    free_error, free_alignment = self._aligned_lines3d_loss(
                        src_pts.float(), tgt_pts.float(), endpoint_multiplier=multiplier)
                if compute_free_scale_loss:
                    free_scale_losses.append(free_error.sum())
            if not (valid_scale or blend_scale):
                alignments.append(None)
                continue

            if blend_scale and (dense_fraction == 0.0 or not valid_scale):
                losses, alignment = free_error, free_alignment
            else:
                scale = (self._joint_scale_for_lines(outputs, batch_i)
                         if self.joint_line_point_alignment else None)
                if blend_scale:
                    scale = free_alignment['scale'].lerp(scale, dense_fraction)
                losses, alignment = self._aligned_lines3d_loss(
                    src_pts, tgt_pts, fixed_scale=scale, endpoint_multiplier=multiplier)
            image_loss = losses.sum()
            losses_per_image.append(image_loss)
            if validation_sums is not None:
                validation_sums[batch_i] = image_loss.detach()
            if dn_depth:
                regular_scales.append(alignment['scale'])
            if compute_gt_projection_loss or compute_projection_consistency_loss or compute_local_loss:
                target_pts_ordered = torch.where(
                    alignment['final_use_swapped'][:, None, None],
                    tgt_pts[:, [1, 0], :],
                    tgt_pts,
                )
            if compute_gt_projection_loss or compute_projection_consistency_loss:
                required_keys = {'camera_K', 'size'}
                if compute_gt_projection_loss:
                    required_keys.add('lines')
                missing_keys = required_keys - target.keys()
                if missing_keys:
                    missing = ', '.join(sorted(missing_keys))
                    raise ValueError(
                        f'Direct XYZ projection loss requires target keys: {missing}.'
                    )
            if compute_gt_projection_loss or compute_local_loss:
                if 'lines' not in target:
                    raise ValueError('loss_line3d_local requires normalized 2D target lines')
                target_lines2d = target['lines'][tgt_idx].view(-1, 2, 2)
                target_lines2d_ordered = torch.where(
                    alignment['final_use_swapped'][:, None, None],
                    target_lines2d[:, [1, 0], :],
                    target_lines2d,
                )

            if compute_local_loss:
                radius_losses, radius_valid = self._line3d_local_loss(
                    alignment['fitted_matched_lines3d'],
                    target_pts_ordered,
                    target_lines2d_ordered,
                    tgt_idx,
                    radii=active_radii,
                    return_per_radius=True,
                )
                for name, slots in local_radius_indices.items():
                    # The legacy aggregate averages only supported radii per
                    # endpoint. A named term selects exactly one radius.
                    endpoint_loss = radius_losses[slots].sum(0) / radius_valid[slots].sum(0).clamp_min(1)
                    local_losses_per_image[name].append(endpoint_loss.mean(-1).sum())

            if compute_gt_projection_loss:
                projection_losses_per_image.append(
                    self._line3d_projection_loss(
                        alignment['fitted_matched_lines3d'],
                        target_pts_ordered,
                        target_lines2d_ordered,
                        target['camera_K'],
                        target['size'],
                    ).sum()
                )

            if compute_projection_consistency_loss:
                predicted_lines2d = outputs['pred_lines'][batch_i, src_idx].view(-1, 2, 2).detach()
                consistency_direct = self._line3d_projection_loss(
                    alignment['fitted_matched_lines3d'],
                    target_pts_ordered,
                    predicted_lines2d,
                    target['camera_K'],
                    target['size'],
                )
                consistency_swapped = self._line3d_projection_loss(
                    alignment['fitted_matched_lines3d'],
                    target_pts_ordered,
                    predicted_lines2d[:, [1, 0], :],
                    target['camera_K'],
                    target['size'],
                )
                projection_consistency_losses_per_image.append(
                    torch.minimum(consistency_direct, consistency_swapped).sum()
                )
            if return_alignments:
                alignments.append(alignment)

        if return_alignments:
            return alignments

        zero = outputs['pred_lines3d'].reshape(-1)[:0].sum()
        result = {'loss_line3d': torch.stack(losses_per_image).sum() / num_boxes if losses_per_image else zero}
        if validation_sums is not None:
            self.validation_line3d_per_image = validation_sums
        if dn_depth:
            result['loss_line3d_dn_final'] = self._final_dn_depth_loss(outputs, targets, regular_scales, num_boxes)
        diagnostics = self.line3d_slope_diagnostics and not self.training
        if diagnostics or self.weight_dict.get('loss_line3d_slope', 0) > 0:
            result.update(self._matched_slope_terms(outputs, targets, indices, num_boxes, diagnostics))
        if compute_free_scale_loss:
            result[free_scale_loss_name] = (
                torch.stack(free_scale_losses).sum() / num_boxes if free_scale_losses else zero)
        for name, values in local_losses_per_image.items():
            result[name] = torch.stack(values).sum() / num_boxes if values else zero
        if compute_gt_projection_loss:
            result['loss_line3d_projection'] = (
                torch.stack(projection_losses_per_image).sum() / num_boxes if projection_losses_per_image else zero)
        if compute_projection_consistency_loss:
            result['loss_line3d_projection_consistency'] = (
                torch.stack(projection_consistency_losses_per_image).sum() / num_boxes
                if projection_consistency_losses_per_image else zero)
        return result

    def _line3d_local_loss(self, aligned_pts, target_pts, target_lines2d, line_ids,
                           *, radii=None, return_per_radius=False):
        """Compare cross-line endpoint vectors using the existing image-level alignment.

        Select nearest GT endpoints within each normalized-image radius and within
        distance_ratio times the longer segment's GT length in 3D. Normalize vector
        errors by that length. Repeated targets in denoising groups are the same
        line, so they cannot become each other's neighbors. By default return one
        loss per line; per-radius mode returns [radius, line, endpoint] losses and
        support masks so multiple configured terms share the same distance search.
        """
        num_lines = len(aligned_pts)
        radius_values = self.line3d_local_radii if radii is None else tuple(radii)
        if num_lines < 2:
            zero = aligned_pts.sum(dim=(1, 2)) * 0.0
            if return_per_radius:
                zero = zero[None, :, None].expand(len(radius_values), -1, 2)
                return zero, torch.zeros_like(zero, dtype=torch.bool)
            return zero
        prediction = aligned_pts.float().reshape(-1, 3)
        with torch.no_grad():
            target = target_pts.detach().float().reshape(-1, 3)
            uv = target_lines2d.detach().float().reshape(-1, 2)
            lengths = (target_pts.detach().float()[:, 1] - target_pts.detach().float()[:, 0]).norm(dim=-1)
            lengths = lengths.repeat_interleave(2)
            owners = line_ids.to(device=prediction.device).repeat_interleave(2)
            valid_points = torch.isfinite(target).all(-1) & torch.isfinite(uv).all(-1) & (lengths > 0)
            valid_points &= torch.isfinite(lengths)
            # Invalid annotations cannot leak NaNs through masked vector arithmetic.
            target = torch.where(valid_points[:, None], target, 0.0)
            uv = torch.where(valid_points[:, None], uv, 0.0)
            lengths = torch.where(valid_points, lengths, 1.0)

        endpoint_losses = []
        endpoint_support = []
        count = len(target)
        neighbors = min(self.line3d_local_num_neighbors, count)
        radii = prediction.new_tensor(radius_values).view(-1, 1, 1)
        # Keep distance-search storage linear in endpoint count, not a full NxN matrix.
        for start in range(0, count, 128):
            end = min(start + 128, count)
            with torch.no_grad(), torch.autocast(device_type=prediction.device.type, enabled=False):
                distance = torch.cdist(target[start:end], target, compute_mode='donot_use_mm_for_euclid_dist')
                distance2d = torch.cdist(uv[start:end], uv, compute_mode='donot_use_mm_for_euclid_dist')
                pair_scale = torch.maximum(lengths[start:end, None], lengths[None, :])
                allowed = (owners[start:end, None] != owners[None, :])
                allowed &= valid_points[start:end, None] & valid_points[None, :]
                allowed &= distance <= self.line3d_local_distance_ratio * pair_scale
                # Batch the radius levels together to avoid repeating GPU launches.
                ranked = distance[None].expand(len(radii), -1, -1).masked_fill(
                    ~(allowed[None] & (distance2d[None] <= radii)), float('inf')
                )
                nearest_distance, nearest = ranked.topk(neighbors, largest=False, dim=-1)
                valid_neighbors = torch.isfinite(nearest_distance)
                normalization = pair_scale[None].expand(len(radii), -1, -1).gather(-1, nearest)
                normalization = normalization.clamp_min(torch.finfo(torch.float32).tiny)
            pred_vectors = prediction[None, start:end, None] - prediction[nearest]
            target_vectors = target[None, start:end, None] - target[nearest]
            errors = F.smooth_l1_loss(
                pred_vectors / normalization[..., None],
                target_vectors / normalization[..., None],
                beta=self.line3d_local_smooth_l1_beta,
                reduction='none',
            ).mean(-1)
            errors = torch.where(valid_neighbors, errors, 0.0)
            scale_losses = errors.sum(-1) / valid_neighbors.sum(-1).clamp_min(1)
            support = valid_neighbors.any(-1)
            if return_per_radius:
                endpoint_losses.append(scale_losses)
                endpoint_support.append(support)
            else:
                endpoint_losses.append(scale_losses.sum(0) / support.sum(0).clamp_min(1))
        if return_per_radius:
            return (torch.cat(endpoint_losses, dim=1).view(len(radii), num_lines, 2),
                    torch.cat(endpoint_support, dim=1).view(len(radii), num_lines, 2))
        return torch.cat(endpoint_losses).view(num_lines, 2).mean(-1)

    def loss_lines3d_scale(self, outputs, targets, indices, num_boxes):
        """Supervise the per-image gain from sparse native units to MoGe units."""
        outputs = self._prepare_joint_alignment(outputs, targets, indices)
        unscaled = outputs['pred_lines3d_unscaled']
        log_scales = outputs['pred_line_log_scale'].float()
        fitted_targets = []
        image_indices = []
        with torch.no_grad(), torch.autocast(device_type=unscaled.device.type, enabled=False):
            for i, ((src_idx, tgt_idx), target) in enumerate(zip(indices, targets)):
                if len(src_idx) == 0 or not self._joint_scale_valid(outputs, i):
                    continue
                src_pts = unscaled[i, src_idx].float().reshape(-1, 2, 3)
                tgt_pts = target['lines3d'][tgt_idx].float().reshape(-1, 2, 3)
                multiplier = self._line3d_endpoint_multiplier(target, src_pts)
                _, line_fit = self._aligned_lines3d_loss(src_pts, tgt_pts, endpoint_multiplier=multiplier)
                scales = torch.stack((line_fit['scale'].reshape(()), self._joint_scale_for_lines(outputs, i)))
                if not (torch.isfinite(scales) & (scales > 0)).all():
                    continue
                fitted_targets.append(scales[0].log() - scales[1].log())
                image_indices.append(i)

        if not fitted_targets:
            return {'loss_line3d_scale': log_scales[:0].sum()}
        loss = F.smooth_l1_loss(log_scales[image_indices], torch.stack(fitted_targets), beta=0.1)
        return {'loss_line3d_scale': loss}

    def loss_lines3d_z(self, outputs, targets, indices, num_boxes):
        assert 'pred_lines3d' in outputs
        if self.joint_line_point_alignment:
            outputs = self._prepare_joint_alignment(outputs, targets, indices)

        losses_per_image = []

        for batch_i, ((src_idx, tgt_idx), target) in enumerate(zip(indices, targets)):
            if (len(src_idx) == 0 or (self.joint_line_point_alignment
                    and not self._joint_scale_valid(outputs, batch_i))):
                continue

            src_lines3d = outputs['pred_lines3d'][batch_i, src_idx].view(-1, 2, 3)
            tgt_lines3d = target['lines3d'][tgt_idx].view(-1, 2, 3)

            src_z = src_lines3d[..., 2]
            if self.joint_line_point_alignment:
                src_z = src_z * self._joint_scale_for_lines(outputs, batch_i)
            tgt_z = tgt_lines3d[..., 2]
            multiplier = self._line3d_endpoint_multiplier(target, src_z)
            if multiplier is not None:
                src_z, tgt_z = src_z.float() * multiplier, tgt_z.float() * multiplier
            tgt_z_swapped = tgt_z[:, [1, 0]]

            loss_direct = self._line3d_z_regression_loss(src_z, tgt_z).sum(dim=-1)
            loss_swapped = self._line3d_z_regression_loss(src_z, tgt_z_swapped).sum(dim=-1)
            losses_per_image.append(torch.minimum(loss_direct, loss_swapped).sum())

        if len(losses_per_image) == 0:
            return {'loss_line3d_z': outputs['pred_lines3d'].sum() * 0.0}

        loss_line3d_z = torch.stack(losses_per_image).sum() / num_boxes
        return {'loss_line3d_z': loss_line3d_z}

    def _aligned_lines3d_loss(self, src_pts, tgt_pts, fixed_scale=None, endpoint_multiplier=None,
                              *, endpoint_order=None):
        # src_pts, tgt_pts: [M, 2, 3]. Fit and return geometry in native units.
        regression_loss = self._line3d_regression_loss
        if endpoint_multiplier is not None:
            def regression_loss(prediction, ground_truth):
                return self._line3d_regression_loss(
                    prediction.float() * endpoint_multiplier,
                    ground_truth.float() * endpoint_multiplier)
        ordered = (self.line3d_endpoint_order if endpoint_order is None else endpoint_order) == 'ordered'
        src_pts_flat = src_pts.reshape(1, -1, 3)
        initial_use_swapped = None
        if fixed_scale is not None:
            scale = fixed_scale.reshape(1)
            shift = src_pts.new_zeros((1, 3))
        elif ordered:
            # The supplied endpoint order fixes the correspondence for the image-level fit.
            scale, shift = self._fit_line3d_alignment(
                src_pts_flat, tgt_pts.reshape_as(src_pts_flat), src_pts.new_ones(src_pts_flat.shape[:2]))
        else:
            scale, shift, initial_use_swapped = fit_matched_lines3d_alignment(
                src_pts,
                tgt_pts,
                self._fit_line3d_alignment,
                regression_loss,
            )
        src_aligned = scale[:, None, None] * src_pts_flat + shift[:, None, :]
        src_aligned = src_aligned.reshape(-1, 2, 3)
        loss_direct = regression_loss(src_aligned, tgt_pts).sum(dim=(1, 2))
        if ordered:
            aligned_error = loss_direct
            final_use_swapped = torch.zeros_like(loss_direct, dtype=torch.bool)
        else:
            loss_swapped = regression_loss(src_aligned, tgt_pts.flip(1)).sum(dim=(1, 2))
            final_use_swapped = loss_swapped < loss_direct
            aligned_error = torch.minimum(loss_direct, loss_swapped)
        if initial_use_swapped is None:
            initial_use_swapped = final_use_swapped

        return aligned_error, {
            'scale': scale,
            'shift': shift,
            'initial_use_swapped': initial_use_swapped,
            'final_use_swapped': final_use_swapped,
            'fitted_matched_lines3d': src_aligned,
            'aligned_error': aligned_error,
        }

    def _line3d_projection_loss(
        self,
        aligned_pts,
        target_pts,
        target_lines2d,
        camera_k,
        image_size,
    ):
        """Measure endpoint-to-camera-ray error without dividing by predicted depth."""
        dtype = torch.float32
        aligned_pts = aligned_pts.to(dtype=dtype)
        target_pts = target_pts.to(device=aligned_pts.device, dtype=dtype)
        target_lines2d = target_lines2d.to(device=aligned_pts.device, dtype=dtype)
        camera_k = camera_k.to(device=aligned_pts.device, dtype=dtype)
        image_size = image_size.to(device=aligned_pts.device, dtype=dtype)

        height, width = image_size.unbind()
        pixel_scale = torch.stack([width, height])
        target_uv = target_lines2d * pixel_scale
        target_uv_h = torch.cat(
            [target_uv, torch.ones_like(target_uv[..., :1])], dim=-1
        )
        rays = torch.linalg.solve(camera_k, target_uv_h.flatten(0, 1).T).T
        rays = rays.reshape_as(target_uv_h)
        rays_xy = rays[..., :2] / rays[..., 2:].clamp_min(1e-6)

        ray_residual = (
            aligned_pts[..., :2] - rays_xy * aligned_pts[..., 2:3]
        )
        # In normalized image coordinates this is the first-order reprojection
        # error around the target depth, but remains finite at predicted Z=0.
        target_depth = target_pts[..., 2:3].abs().detach().clamp_min(1e-3)
        focal_over_size = torch.stack([
            camera_k[0, 0] / width,
            camera_k[1, 1] / height,
        ])
        normalized_residual = ray_residual / target_depth * focal_over_size
        return F.smooth_l1_loss(
            normalized_residual,
            torch.zeros_like(normalized_residual),
            reduction='none',
            beta=self.line3d_projection_smooth_l1_beta,
        ).sum(dim=(1, 2))

    def _fit_line3d_alignment(self, src_pts, tgt_pts, weight):
        min_scale = self.line3d_alignment_min_scale
        if self.line3d_alignment == 'scale_only':
            scale = align_points_scale(src_pts, tgt_pts, weight)
            if min_scale is not None:
                scale = scale.clamp_min(min_scale)
            shift = torch.zeros((*scale.shape, 3), dtype=scale.dtype, device=scale.device)
            return scale, shift
        if self.line3d_alignment == 'xyz_shift':
            return align_points_scale_xyz_shift(
                src_pts, tgt_pts, weight, min_scale=min_scale
            )
        if self.line3d_alignment == 'z_shift':
            return align_points_scale_z_shift(
                src_pts, tgt_pts, weight, min_scale=min_scale
            )
        raise ValueError(f"Unknown line3d_alignment value '{self.line3d_alignment}'.")

    def _line3d_regression_loss(self, src_aligned, tgt_pts_flat):
        if self.line3d_loss_type == 'l1':
            return F.l1_loss(src_aligned, tgt_pts_flat, reduction='none')
        if self.line3d_loss_type == 'smooth_l1':
            return F.smooth_l1_loss(
                src_aligned,
                tgt_pts_flat,
                reduction='none',
                beta=self.line3d_smooth_l1_beta,
            )
        raise ValueError(f"Unknown line3d_loss_type '{self.line3d_loss_type}'.")

    def _line3d_z_regression_loss(self, src_z, tgt_z):
        if self.line3d_z_loss_type == 'l1':
            return F.l1_loss(src_z, tgt_z, reduction='none')
        if self.line3d_z_loss_type == 'smooth_l1':
            return F.smooth_l1_loss(
                src_z,
                tgt_z,
                reduction='none',
                beta=self.line3d_smooth_l1_beta,
            )
        raise ValueError(f"Unknown line3d_z_loss_type '{self.line3d_z_loss_type}'.")

    def loss_lmap(self, outputs, targets, indices, num_boxes):
        losses = {}
        if 'aux_lmap' in outputs:
            src_lmap = outputs['aux_lmap']
            size = src_lmap[0].size(2)
            target_lmap = []
            for t in targets:
                lmaps_flatten = []
                for lmap, downsampling in zip(t['lmap'], [1, 2, 4]):
                    lmap_ = resize(lmap, (size//downsampling, size//downsampling))
                    lmaps_flatten.append(lmap_.flatten(1))
                target_lmap.append(torch.cat(lmaps_flatten, dim=1))
            target_lmap = torch.cat(target_lmap, dim=0)

            src_lmap = torch.cat([lmap_.flatten(1) for lmap_ in src_lmap], dim=1)

            loss_lmap = F.binary_cross_entropy_with_logits(src_lmap, target_lmap, reduction='mean')

            losses['loss_lmap'] = loss_lmap

        return losses

    def _get_src_permutation_idx(self, indices):
        # permute predictions following indices
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def _get_tgt_permutation_idx(self, indices):
        # permute targets following indices
        batch_idx = torch.cat([torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)])
        tgt_idx = torch.cat([tgt for (_, tgt) in indices])
        return batch_idx, tgt_idx

    @property
    def auxiliary_losses(self):
        final_only = ('lines3d', 'lines3d_z', 'lines3d_scale') if self.line3d_final_only else ('lines3d_scale',)
        return [loss for loss in self.losses if loss not in final_only]

    def get_loss(self, loss, outputs, targets, indices, num_boxes, **kwargs):
        loss_map = {
            'labels': self.loss_labels,
            'lines': self.loss_lines,
            'lines3d': self.loss_lines3d,
            'lines3d_z': self.loss_lines3d_z,
            'lines3d_scale': self.loss_lines3d_scale,
            'lmap': self.loss_lmap,
        }
        assert loss in loss_map, f'do you really want to compute {loss} loss?'
        return loss_map[loss](outputs, targets, indices, num_boxes, **kwargs)

    @torch.no_grad()
    def _unordered_endpoint_metrics(self, outputs, targets, indices, num_boxes):
        """Score the same final predictions with the detector's independent unordered fit."""
        predictions = outputs['pred_lines3d']
        error_sum = predictions.new_zeros((), dtype=torch.float32)
        swapped = predictions.new_zeros((), dtype=torch.long)
        count = 0
        for prediction, target, (src, tgt) in zip(predictions, targets, indices):
            if not len(src):
                continue
            xyz = prediction[src].reshape(-1, 2, 3)
            errors, alignment = self._aligned_lines3d_loss(
                xyz, target['lines3d'][tgt].reshape_as(xyz), endpoint_order='unordered',
                endpoint_multiplier=self._line3d_endpoint_multiplier(target, xyz))
            error_sum += errors.sum()
            swapped += alignment['final_use_swapped'].sum()
            count += len(src)
        return {'loss_line3d_unordered_raw': error_sum / num_boxes,
                'swapped': swapped, 'count': swapped.new_tensor(count)}

    def _final_loss(self, loss, outputs, targets, indices, num_boxes, record_validation_line3d):
        if loss == 'lines3d' and self.line3d_endpoint_order == 'ordered':
            self.endpoint_order_metrics = self._unordered_endpoint_metrics(outputs, targets, indices, num_boxes)
        if loss == 'lines3d' and not self.training:
            if self.line3d_use_scene_scale:
                self.validation_metrics['loss_line3d_native_raw'] = self._native_line3d_metric(
                    outputs, targets, indices, num_boxes)
                if self.line3d_endpoint_order == 'ordered':
                    self.validation_metrics['loss_line3d_unordered_native_raw'] = self._native_line3d_metric(
                        outputs, targets, indices, num_boxes, endpoint_order='unordered')
            if record_validation_line3d:
                return self.get_loss(loss, outputs, targets, indices, num_boxes, record_validation_line3d=True)
        return self.get_loss(loss, outputs, targets, indices, num_boxes)

    def forward(self, outputs, targets, return_indices=False, *, indices=None, record_validation_line3d=False):
        """ This performs the loss computation.
        Parameters:
             outputs: dict of tensors, see the output specification of the model for the format
             targets: list of dicts, such that len(targets) == batch_size.
                      The expected keys in each dict depends on the losses applied, see each loss' doc
            
             return_indices: used for vis. if True, the layer0-5 indices will be returned as well.

        """
        outputs_without_aux = {k: v for k, v in outputs.items() if 'aux' not in k}
        device = next(iter(outputs.values())).device
        if indices is None:
            indices = self.matcher(outputs_without_aux, targets)
        if return_indices:
            return indices
        self._reset_unscaled_losses()

        # Compute the average number of target boxes accross all nodes, for normalization purposes
        num_boxes = sum(len(t["labels"]) for t in targets)
        num_boxes = torch.as_tensor([num_boxes], dtype=torch.float, device=device)
        if is_dist_avail_and_initialized():
            torch.distributed.all_reduce(num_boxes)
        num_boxes = torch.clamp(num_boxes / get_world_size(), min=1).item()

        # Fit only from final predictions; all decoder layers reuse this scale.
        outputs = self._prepare_joint_alignment(outputs, targets, indices)
        # Dense backbone losses are computed once, outside all decoder/DN loops.
        losses = self._weight_losses(self.loss_moge(outputs, targets))

        for loss in self.losses:
            l_dict = self._final_loss(loss, outputs, targets, indices, num_boxes, record_validation_line3d)
            l_dict = self._weight_losses(l_dict)
            losses.update(l_dict)

        auxiliary_losses = self.auxiliary_losses
        # In case of auxiliary losses, we repeat this process with the output of each intermediate layer.
        if 'aux_outputs' in outputs:
            for idx, aux_outputs in enumerate(outputs['aux_outputs']):
                indices = self.matcher(aux_outputs, targets)
                for loss in auxiliary_losses:
                    l_dict = self.get_loss(loss, aux_outputs, targets, indices, num_boxes)
                    l_dict = self._weight_losses(l_dict, suffix=f'_{idx}')
                    losses.update(l_dict)

        # interm_outputs loss
        if 'aux_interm_outputs' in outputs:
            interm_outputs = outputs['aux_interm_outputs']
            indices = self.matcher(interm_outputs, targets)
            for loss in auxiliary_losses:
                l_dict = self.get_loss(loss, interm_outputs, targets, indices, num_boxes)
                l_dict = self._weight_losses(l_dict, suffix='_interm')
                losses.update(l_dict)

        # pre output loss
        if 'aux_pre_outputs' in outputs:
            pre_outputs = outputs['aux_pre_outputs']
            indices = self.matcher(pre_outputs, targets)
            for loss in auxiliary_losses:
                l_dict = self.get_loss(loss, pre_outputs, targets, indices, num_boxes)
                l_dict = self._weight_losses(l_dict, suffix='_pre')
                losses.update(l_dict)

        # prepare for dn loss
        dn_meta = outputs.get('dn_meta')

        if self.training and dn_meta and 'aux_denoise' in outputs:
            single_pad, scalar = self.prep_for_dn(dn_meta)
            dn_pos_idx = []
            dn_neg_idx = []
            for i in range(len(targets)):
                if len(targets[i]['labels']) > 0:
                    t = torch.arange(len(targets[i]['labels']), device=device, dtype=torch.long)
                    t = t.unsqueeze(0).repeat(scalar, 1)
                    tgt_idx = t.flatten()
                    output_idx = torch.arange(scalar, device=device).unsqueeze(1) * single_pad + t
                    output_idx = output_idx.flatten()
                else:
                    output_idx = tgt_idx = torch.empty(0, device=device, dtype=torch.long)

                dn_pos_idx.append((output_idx, tgt_idx))
                dn_neg_idx.append((output_idx + single_pad // 2, tgt_idx))

            dn_outputs = outputs['aux_denoise']

            # In case of auxiliary losses, we repeat this process with the output of each intermediate layer.
            if 'aux_outputs' in dn_outputs:
                for idx, aux_outputs in enumerate(dn_outputs['aux_outputs']):
                    for loss in auxiliary_losses:
                        l_dict = self.get_loss(loss, aux_outputs, targets, dn_pos_idx, num_boxes*scalar)
                        l_dict = self._weight_losses(l_dict, suffix=f'_dn_{idx}')
                        losses.update(l_dict)

            if 'aux_pre_outputs' in dn_outputs:
                aux_outputs_known = dn_outputs['aux_pre_outputs']
                l_dict={}
                for loss in auxiliary_losses:
                    l_dict.update(self.get_loss(loss, aux_outputs_known, targets, dn_pos_idx, num_boxes*scalar))
                l_dict = self._weight_losses(l_dict, suffix='_pre_dn')
                losses.update(l_dict)

        losses = {k: v for k, v in sorted(losses.items(), key=lambda item: item[0])}

        return losses

    def prep_for_dn(self,dn_meta):
        # output_known_lbs_lines = dn_meta['output_known_lbs_lines']
        num_dn_groups, pad_size=dn_meta['num_dn_group'],dn_meta['pad_size']
        assert pad_size % num_dn_groups==0
        single_pad=pad_size//num_dn_groups

        return single_pad,num_dn_groups

class DFINESetCriterion(LINEACriterion):
    def __init__(self, num_classes, matcher, weight_dict, focal_alpha, reg_max, losses, **kwargs):
        super().__init__(num_classes, matcher, weight_dict, focal_alpha, losses, **kwargs)
        self.reg_max = reg_max

    def loss_local(self, outputs, targets, indices, num_boxes, T=5):
        losses = {}
        if 'pred_corners' in outputs:
            idx = self._get_src_permutation_idx(indices)
            target_lines = torch.cat([t['lines'][i] for t, (_, i) in zip(targets, indices)], dim=0)

            pred_corners = outputs['pred_corners'][idx].reshape(-1, (self.reg_max+1))
            ref_points = outputs['ref_points'][idx].detach()

            with torch.no_grad():
                if self.fgl_targets_dn is None and 'is_dn' in outputs:
                        self.fgl_targets_dn= bbox2distance(ref_points, target_lines,
                                                        self.reg_max, outputs['reg_scale'], 
                                                        outputs['up'])
                if self.fgl_targets is None and 'is_dn' not in outputs:
                        self.fgl_targets = bbox2distance(ref_points, target_lines,
                                                        self.reg_max, outputs['reg_scale'], 
                                                        outputs['up'])

            target_corners, weight_right, weight_left = self.fgl_targets_dn if 'is_dn' in outputs else self.fgl_targets

            losses['loss_fgl'] = self.unimodal_distribution_focal_loss(
                pred_corners, target_corners, weight_right, weight_left, None, avg_factor=num_boxes)

            if 'teacher_corners' in outputs:
                pred_corners = outputs['pred_corners'].reshape(-1, (self.reg_max+1))
                target_corners = outputs['teacher_corners'].reshape(-1, (self.reg_max+1))
                if torch.equal(pred_corners, target_corners):
                    losses['loss_ddf'] = pred_corners.sum() * 0
                else:
                    weight_targets_local = outputs['teacher_logits'].sigmoid().max(dim=-1)[0]

                    mask = torch.zeros_like(weight_targets_local, dtype=torch.bool)
                    mask[idx] = True
                    mask = mask.unsqueeze(-1).repeat(1, 1, 4).reshape(-1)

                    weight_targets_local = weight_targets_local.unsqueeze(-1).repeat(1, 1, 4).reshape(-1).detach()

                    loss_match_local = weight_targets_local * (T ** 2) * (nn.KLDivLoss(reduction='none')
                    (F.log_softmax(pred_corners / T, dim=1), F.softmax(target_corners.detach() / T, dim=1))).sum(-1)
                    if 'is_dn' not in outputs:
                        batch_scale = 8 / outputs['pred_lines'].shape[0]  # Avoid the influence of batch size per GPU
                        self.num_pos, self.num_neg = (mask.sum() * batch_scale) ** 0.5, ((~mask).sum() * batch_scale) ** 0.5
                    loss_match_local1 = loss_match_local[mask].mean() if mask.any() else 0
                    loss_match_local2 = loss_match_local[~mask].mean() if (~mask).any() else 0
                    losses['loss_ddf'] = (loss_match_local1 * self.num_pos + loss_match_local2 * self.num_neg) / (self.num_pos + self.num_neg)

        return losses

    def _clear_cache(self):
        self.fgl_targets, self.fgl_targets_dn = None, None
        self.own_targets, self.own_targets_dn = None, None
        self.num_pos, self.num_neg = None, None

    def unimodal_distribution_focal_loss(self, pred, label, weight_right, weight_left, weight=None, reduction='sum', avg_factor=None):
        dis_left = label.long()
        dis_right = dis_left + 1

        loss = F.cross_entropy(pred, dis_left, reduction='none') * weight_left.reshape(-1) \
             + F.cross_entropy(pred, dis_right, reduction='none') * weight_right.reshape(-1)

        if weight is not None:
            weight = weight.float()
            loss = loss * weight

        if avg_factor is not None:
            loss = loss.sum() / avg_factor
        elif reduction == 'mean':
            loss = loss.mean()
        elif reduction == 'sum':
            loss = loss.sum()

        return loss

    def _get_go_indices(self, indices, indices_aux_list):
        """Get a matching union set across all decoder layers. """
        results = []
        for indices_aux in indices_aux_list:
            indices = [(torch.cat([idx1[0], idx2[0]]), torch.cat([idx1[1], idx2[1]]))
                        for idx1, idx2 in zip(indices.copy(), indices_aux.copy())]

        for ind in [torch.cat([idx[0][:, None], idx[1][:, None]], 1) for idx in indices]:
            unique, counts = torch.unique(ind, return_counts=True, dim=0)
            count_sort_indices = torch.argsort(counts, descending=True)
            unique_sorted = unique[count_sort_indices]
            column_to_row = {}
            for idx in unique_sorted:
                row_idx, col_idx = idx[0].item(), idx[1].item()
                if row_idx not in column_to_row:
                    column_to_row[row_idx] = col_idx
            final_rows = torch.tensor(list(column_to_row.keys()), device=ind.device)
            final_cols = torch.tensor(list(column_to_row.values()), device=ind.device)
            results.append((final_rows.long(), final_cols.long()))
        return results

    def get_loss(self, loss, outputs, targets, indices, num_boxes, **kwargs):
        loss_map = {
            'labels': self.loss_labels,
            'lines': self.loss_lines,
            'lines3d': self.loss_lines3d,
            'lines3d_z': self.loss_lines3d_z,
            'lines3d_scale': self.loss_lines3d_scale,
            'lmap': self.loss_lmap,
            'local': self.loss_local,
        }
        assert loss in loss_map, f'do you really want to compute {loss} loss?'
        return loss_map[loss](outputs, targets, indices, num_boxes, **kwargs)

    def forward(self, outputs, targets, *, record_validation_line3d=False):
        """ This performs the loss computation.
        Parameters:
             outputs: dict of tensors, see the output specification of the model for the format
             targets: list of dicts, such that len(targets) == batch_size.
                      The expected keys in each dict depends on the losses applied, see each loss' doc
            
             return_indices: used for vis. if True, the layer0-5 indices will be returned as well.

        """
        outputs_without_aux = {k: v for k, v in outputs.items() if 'aux' not in k}
        device = next(iter(outputs.values())).device
        indices = self.matcher(outputs_without_aux, targets)

        self._clear_cache()
        self._reset_unscaled_losses()

        # Get the matching union set across all decoder layers.
        if 'aux_outputs' in outputs:
            indices_aux_list, cached_indices, cached_indices_enc = [], [], []
            for i, aux_outputs in enumerate(outputs['aux_outputs'] + [outputs['aux_pre_outputs']]):
                indices_aux = self.matcher(aux_outputs, targets)
                cached_indices.append(indices_aux)
                indices_aux_list.append(indices_aux)
            for i, aux_outputs in enumerate([outputs['aux_interm_outputs']]):
                indices_enc = self.matcher(aux_outputs, targets)
                cached_indices_enc.append(indices_enc)
                indices_aux_list.append(indices_enc)
            indices_go = self._get_go_indices(indices, indices_aux_list)

            num_boxes_go = sum(len(x[0]) for x in indices_go)
            num_boxes_go = torch.as_tensor([num_boxes_go], dtype=torch.float, device=next(iter(outputs.values())).device)
            if is_dist_avail_and_initialized():
                torch.distributed.all_reduce(num_boxes_go)
            num_boxes_go = torch.clamp(num_boxes_go / get_world_size(), min=1).item()
        else:
            # assert 'aux_outputs' in outputs, ''
            indices_go = indices

            num_boxes_go = sum(len(x[0]) for x in indices_go)
            num_boxes_go = torch.as_tensor([num_boxes_go], dtype=torch.float, device=next(iter(outputs.values())).device)
            if is_dist_avail_and_initialized():
                torch.distributed.all_reduce(num_boxes_go)
            num_boxes_go = torch.clamp(num_boxes_go / get_world_size(), min=1).item()

        # Compute the average number of target boxes accross all nodes, for normalization purposes
        num_boxes = sum(len(t["labels"]) for t in targets)
        num_boxes = torch.as_tensor([num_boxes], dtype=torch.float, device=device)
        if is_dist_avail_and_initialized():
            torch.distributed.all_reduce(num_boxes)
        num_boxes = torch.clamp(num_boxes / get_world_size(), min=1).item()

        # Fit only from final predictions; all decoder layers reuse this scale.
        outputs = self._prepare_joint_alignment(outputs, targets, indices)
        # Dense backbone losses are computed once, outside all decoder/DN loops.
        losses = self._weight_losses(self.loss_moge(outputs, targets))

        for loss in self.losses:
            indices_in = indices_go if loss in ['lines', 'local'] else indices
            num_boxes_in = num_boxes_go if loss in ['lines', 'local'] else num_boxes
            l_dict = self._final_loss(loss, outputs, targets, indices_in, num_boxes_in, record_validation_line3d)
            l_dict = self._weight_losses(l_dict)
            losses.update(l_dict)

        auxiliary_losses = self.auxiliary_losses
        # In case of auxiliary losses, we repeat this process with the output of each intermediate layer.
        if 'aux_outputs' in outputs:
            for idx, aux_outputs in enumerate(outputs['aux_outputs']):
                aux_outputs['up'], aux_outputs['reg_scale'] = outputs['up'], outputs['reg_scale']
                # indices = self.matcher(aux_outputs, targets)
                for loss in auxiliary_losses:
                    indices_in = indices_go if loss in ['lines', 'local'] else cached_indices[idx]
                    num_boxes_in = num_boxes_go if loss in ['lines', 'local'] else num_boxes
                    l_dict = self.get_loss(loss, aux_outputs, targets, indices_in, num_boxes_in)
                    l_dict = self._weight_losses(l_dict, suffix=f'_{idx}')
                    losses.update(l_dict)

        # interm_outputs loss
        if 'aux_interm_outputs' in outputs:
            interm_outputs = outputs['aux_interm_outputs']
            # indices = self.matcher(interm_outputs, targets)
            for loss in auxiliary_losses:
                indices_in = indices_go if loss in ['lines', 'local'] else cached_indices_enc[0]
                num_boxes_in = num_boxes_go if loss in ['lines', 'local'] else num_boxes
                l_dict = self.get_loss(loss, interm_outputs, targets, indices_in, num_boxes_in)
                l_dict = self._weight_losses(l_dict, suffix='_interm')
                losses.update(l_dict)

        # pre output loss
        if 'aux_pre_outputs' in outputs:
            pre_outputs = outputs['aux_pre_outputs']
            # indices = self.matcher(pre_outputs, targets)
            for loss in auxiliary_losses:
                indices_in = indices_go if loss in ['lines', 'local'] else cached_indices[-1]
                num_boxes_in = num_boxes_go if loss in ['lines', 'local'] else num_boxes
                l_dict = self.get_loss(loss, pre_outputs, targets, indices_in, num_boxes_in)
                l_dict = self._weight_losses(l_dict, suffix='_pre')
                losses.update(l_dict)


        # prepare for dn loss
        dn_meta = outputs['dn_meta']

        if self.training and dn_meta and 'aux_denoise' in outputs:
            single_pad, scalar = self.prep_for_dn(dn_meta)
            dn_pos_idx = []
            dn_neg_idx = []
            for i in range(len(targets)):
                if len(targets[i]['labels']) > 0:
                    t = torch.arange(len(targets[i]['labels']), device=device, dtype=torch.long)
                    t = t.unsqueeze(0).repeat(scalar, 1)
                    tgt_idx = t.flatten()
                    output_idx = torch.arange(scalar, device=device).unsqueeze(1) * single_pad + t
                    output_idx = output_idx.flatten()
                else:
                    output_idx = tgt_idx = torch.empty(0, device=device, dtype=torch.long)

                dn_pos_idx.append((output_idx, tgt_idx))
                dn_neg_idx.append((output_idx + single_pad // 2, tgt_idx))

            dn_outputs = outputs['aux_denoise']

            # In case of auxiliary losses, we repeat this process with the output of each intermediate layer.
            if 'aux_outputs' in dn_outputs:
                for idx, aux_outputs in enumerate(dn_outputs['aux_outputs']):
                    aux_outputs['is_dn'] = True
                    aux_outputs['reg_scale'] = outputs['reg_scale']
                    aux_outputs['up'] = outputs['up']
                    # indices = self.matcher(aux_outputs, targets)
                    for loss in auxiliary_losses:
                        l_dict = self.get_loss(loss, aux_outputs, targets, dn_pos_idx, num_boxes*scalar)
                        l_dict = self._weight_losses(l_dict, suffix=f'_dn_{idx}')
                        losses.update(l_dict)

            if 'aux_pre_outputs' in dn_outputs:
                aux_outputs_known = dn_outputs['aux_pre_outputs']
                l_dict={}
                for loss in auxiliary_losses:
                    l_dict.update(self.get_loss(loss, aux_outputs_known, targets, dn_pos_idx, num_boxes*scalar))
                l_dict = self._weight_losses(l_dict, suffix='_pre_dn')
                losses.update(l_dict)

        if 'aux_lmap' in outputs:
            l_dict = self.get_loss('lmap', outputs, targets, indices, num_boxes, **kwargs)
            l_dict = self._weight_losses(l_dict)
            losses.update(l_dict)

        losses = {k: v for k, v in sorted(losses.items(), key=lambda item: item[0])}

        return losses

@MODULE_BUILD_FUNCS.registe_with_name(module_name='LINEACRITERION')
def build_criterion(args):
    num_classes = args.num_classes
    diagnostics = getattr(args, 'line3d_slope_diagnostics', False)
    slope_beta = getattr(args, 'line3d_slope_beta', 0.1)
    dn_weight = args.weight_dict.get('loss_line3d_dn_final', 0)
    slope_weight = args.weight_dict.get('loss_line3d_slope', 0)
    if any(not math.isfinite(v) or v < 0 for v in (dn_weight, slope_weight, slope_beta)):
        raise ValueError('Final DN and slope loss weights and line3d_slope_beta must be finite and nonnegative')
    if dn_weight or slope_weight or diagnostics:
        if dn_weight and args.weight_dict.get('loss_line3d', 0) <= 0:
            raise ValueError('Final DN depth supervision requires a positive base loss_line3d weight')
        if not getattr(args, 'line_depth_attention', False) or 'lines3d' not in args.losses:
            raise ValueError('One-shot depth supervision requires line_depth_attention and lines3d loss')
        if (dn_weight or diagnostics) and (getattr(args, 'line3d_alignment', None) != 'scale_only'
                                           or getattr(args, 'joint_line_point_alignment', False)):
            raise ValueError('Final DN depth supervision and the slope oracle use regular-query scale_only alignment')
        if (slope_weight or diagnostics) and getattr(args, 'line_depth_parameterization', None) != 'midpoint_inverse_depth_slope':
            raise ValueError('Signed slope supervision and diagnostics require midpoint_inverse_depth_slope')
    if (getattr(args, 'line3d_use_scene_scale', False)
            and getattr(args, 'mono3d_normalize_3d_line_space', False)):
        raise ValueError('line3d_use_scene_scale requires mono3d_normalize_3d_line_space=False')

    matcher = build_matcher(args)
    local_loss_kwargs = {
        'line3d_endpoint_order': getattr(args, 'line3d_endpoint_order', 'unordered'),
        'line3d_slope_diagnostics': diagnostics,
        'line3d_slope_beta': slope_beta,
        'line3d_use_scene_scale': getattr(args, 'line3d_use_scene_scale', False),
        'line3d_local_num_neighbors': getattr(args, 'line3d_local_num_neighbors', 8),
        'line3d_local_radii': getattr(args, 'line3d_local_radii', (0.05, 0.1, 0.2)),
        'line3d_local_distance_ratio': getattr(args, 'line3d_local_distance_ratio', 1.0),
        'line3d_local_smooth_l1_beta': getattr(args, 'line3d_local_smooth_l1_beta', 0.1),
        'line3d_local_terms': getattr(args, 'line3d_local_terms', None),
        'moge_global_loss_kwargs': getattr(args, 'moge_global_loss_kwargs', None),
        'moge_local_loss_kwargs': getattr(args, 'moge_local_loss_kwargs', None),
        'moge_local_levels': getattr(args, 'moge_local_levels', (4, 16, 64)),
        'moge_local_terms': getattr(args, 'moge_local_terms', None),
        'moge_normal_target_source': getattr(args, 'moge_normal_target_source', None),
        'moge_mask_target_source': getattr(args, 'moge_mask_target_source', None),
        'joint_line_point_alignment': getattr(args, 'joint_line_point_alignment', False),
        'line3d_final_only': (getattr(args, 'line_neck_channels', None) is not None
                              or getattr(args, 'line_depth_attention', False)),
        'line3d_scale_blend_start_step': getattr(args, 'line3d_scale_blend_start_step', 0),
        'line3d_scale_blend_steps': getattr(args, 'line3d_scale_blend_steps', None),
        'joint_line_point_weights': getattr(args, 'joint_line_point_weights', (1., 1.)),
        'joint_line_point_align_resolution': getattr(args, 'joint_line_point_align_resolution', 64),
        'joint_line_point_detach_scale': getattr(args, 'joint_line_point_detach_scale', False),
    }

    if args.criterion_type == 'default':
        criterion = LINEACriterion(
            num_classes, 
            matcher=matcher, 
            weight_dict=args.weight_dict,
            focal_alpha=args.focal_alpha, 
            losses=args.losses, 
            line3d_pred_strategy=getattr(args, 'line3d_pred_strategy', 'direct'),
            line3d_alignment=getattr(args, 'line3d_alignment', 'xyz_shift'),
            line3d_loss_type=getattr(args, 'line3d_loss_type', 'l1'),
            line3d_smooth_l1_beta=getattr(args, 'line3d_smooth_l1_beta', 1.0),
            line3d_z_loss_type=getattr(args, 'line3d_z_loss_type', 'l1'),
            line3d_projection_smooth_l1_beta=getattr(
                args, 'line3d_projection_smooth_l1_beta', 0.01
            ),
            line3d_alignment_min_scale=getattr(
                args, 'line3d_alignment_min_scale', None
            ),
            **local_loss_kwargs,
        )
    elif args.criterion_type == 'dfine':
        criterion = DFINESetCriterion(num_classes, matcher=matcher, weight_dict=args.weight_dict,
                             focal_alpha=args.focal_alpha, reg_max=args.reg_max, losses=args.losses,
                             **local_loss_kwargs,
                             **({
                                 'line3d_pred_strategy': getattr(args, 'line3d_pred_strategy', 'direct'),
                                 'line3d_loss_type': getattr(args, 'line3d_loss_type', 'l1'),
                                 'line3d_smooth_l1_beta': getattr(args, 'line3d_smooth_l1_beta', 1.0),
                                 'line3d_z_loss_type': getattr(args, 'line3d_z_loss_type', 'l1'),
                                 'line3d_projection_smooth_l1_beta': getattr(args, 'line3d_projection_smooth_l1_beta', 0.01),
                                 'line3d_alignment_min_scale': getattr(args, 'line3d_alignment_min_scale', None),
                             } if getattr(args, 'joint_line_point_alignment', False) else {}))
    else:
        raise Exception(f"Criterion type: {args.criterion_type}.We only support two classes: 'default' and 'dfine'. ")

    return criterion
