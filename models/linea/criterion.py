import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms.functional import resize

from .matcher import build_matcher

from .linea_utils import weighting_function, bbox2distance, sigmoid_focal_loss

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
        line3d_use_scene_scale=False,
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
        self.weight_dict = weight_dict
        self.losses = losses
        self.focal_alpha = focal_alpha
        self.line3d_pred_strategy = line3d_pred_strategy
        if not isinstance(line3d_use_scene_scale, bool):
            raise ValueError('line3d_use_scene_scale must be boolean')
        self.line3d_use_scene_scale = line3d_use_scene_scale
        self.line3d_alignment = line3d_alignment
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

    def _reset_unscaled_losses(self):
        self.unscaled_loss_dict = {}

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

    def loss_lines3d(self, outputs, targets, indices, num_boxes, return_alignments=False):
        """Align matched 3D lines once and compute endpoint and optional geometry losses."""
        assert 'pred_lines3d' in outputs

        losses_per_image = []
        projection_losses_per_image = []
        projection_consistency_losses_per_image = []
        alignments = []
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
            if len(src_idx) == 0:
                alignments.append(None)
                continue

            src_lines3d = outputs['pred_lines3d'][batch_i, src_idx]   # [M, 6]
            tgt_lines3d = target['lines3d'][tgt_idx]

            # [M, 2, 3]
            src_pts = src_lines3d.view(-1, 2, 3)
            tgt_pts = tgt_lines3d.view(-1, 2, 3)

            multiplier = self._line3d_endpoint_multiplier(target, src_pts)
            losses, alignment = self._aligned_lines3d_loss(
                src_pts, tgt_pts, endpoint_multiplier=multiplier)
            losses_per_image.append(losses.sum())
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

        if len(losses_per_image) == 0:
            zero = outputs['pred_lines3d'].sum() * 0.0
            result = {'loss_line3d': zero}
            result.update({name: zero for name in local_groups})
            if compute_gt_projection_loss:
                result['loss_line3d_projection'] = zero
            if compute_projection_consistency_loss:
                result['loss_line3d_projection_consistency'] = zero
            return result

        result = {'loss_line3d': torch.stack(losses_per_image).sum() / num_boxes}
        for name, values in local_losses_per_image.items():
            result[name] = (torch.stack(values).sum() / num_boxes
                            if values else outputs['pred_lines3d'].sum() * 0.0)
        if compute_gt_projection_loss:
            result['loss_line3d_projection'] = (
                torch.stack(projection_losses_per_image).sum() / num_boxes
            )
        if compute_projection_consistency_loss:
            result['loss_line3d_projection_consistency'] = (
                torch.stack(projection_consistency_losses_per_image).sum() / num_boxes
            )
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

    def loss_lines3d_z(self, outputs, targets, indices, num_boxes):
        assert 'pred_lines3d' in outputs

        losses_per_image = []

        for batch_i, ((src_idx, tgt_idx), target) in enumerate(zip(indices, targets)):
            if len(src_idx) == 0:
                continue

            src_lines3d = outputs['pred_lines3d'][batch_i, src_idx].view(-1, 2, 3)
            tgt_lines3d = target['lines3d'][tgt_idx].view(-1, 2, 3)

            src_z = src_lines3d[..., 2]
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

    def _aligned_lines3d_loss(self, src_pts, tgt_pts, endpoint_multiplier=None):
        # src_pts, tgt_pts: [M, 2, 3]. Fit and return geometry in native units.
        regression_loss = self._line3d_regression_loss
        if endpoint_multiplier is not None:
            def regression_loss(prediction, ground_truth):
                return self._line3d_regression_loss(
                    prediction.float() * endpoint_multiplier,
                    ground_truth.float() * endpoint_multiplier)
        tgt_pts_swapped = tgt_pts[:, [1, 0], :]
        scale, shift, initial_use_swapped = fit_matched_lines3d_alignment(
            src_pts,
            tgt_pts,
            self._fit_line3d_alignment,
            regression_loss,
        )
        src_pts_flat = src_pts.reshape(1, -1, 3)   # [1, 2M, 3]
        src_aligned = scale[:, None, None] * src_pts_flat + shift[:, None, :]
        src_aligned = src_aligned.reshape(-1, 2, 3)
        loss_direct = regression_loss(src_aligned, tgt_pts)
        loss_swapped = regression_loss(src_aligned, tgt_pts_swapped)

        loss_direct = loss_direct.sum(dim=(1, 2))
        loss_swapped = loss_swapped.sum(dim=(1, 2))
        final_use_swapped = loss_swapped < loss_direct
        aligned_error = torch.minimum(loss_direct, loss_swapped)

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

    def get_loss(self, loss, outputs, targets, indices, num_boxes, **kwargs):
        loss_map = {
            'labels': self.loss_labels,
            'lines': self.loss_lines,
            'lines3d': self.loss_lines3d,
            'lines3d_z': self.loss_lines3d_z,
            'lmap': self.loss_lmap,
        }
        assert loss in loss_map, f'do you really want to compute {loss} loss?'
        return loss_map[loss](outputs, targets, indices, num_boxes, **kwargs)

    def forward(self, outputs, targets, return_indices=False):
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
        if return_indices:
            return indices
        self._reset_unscaled_losses()

        # Compute the average number of target boxes accross all nodes, for normalization purposes
        num_boxes = sum(len(t["labels"]) for t in targets)
        num_boxes = torch.as_tensor([num_boxes], dtype=torch.float, device=device)
        if is_dist_avail_and_initialized():
            torch.distributed.all_reduce(num_boxes)
        num_boxes = torch.clamp(num_boxes / get_world_size(), min=1).item()

        # Compute all the requested losses
        losses = {}

        for loss in self.losses:
            indices_in = indices
            num_boxes_in = num_boxes
            l_dict = self.get_loss(loss, outputs, targets, indices_in, num_boxes_in)
            l_dict = self._weight_losses(l_dict)
            losses.update(l_dict)

        # In case of auxiliary losses, we repeat this process with the output of each intermediate layer.
        if 'aux_outputs' in outputs:
            for idx, aux_outputs in enumerate(outputs['aux_outputs']):
                indices = self.matcher(aux_outputs, targets)
                for loss in self.losses:      
                    l_dict = self.get_loss(loss, aux_outputs, targets, indices, num_boxes)
                    l_dict = self._weight_losses(l_dict, suffix=f'_{idx}')
                    losses.update(l_dict)

        # interm_outputs loss
        if 'aux_interm_outputs' in outputs:
            interm_outputs = outputs['aux_interm_outputs']
            indices = self.matcher(interm_outputs, targets)
            for loss in self.losses:
                l_dict = self.get_loss(loss, interm_outputs, targets, indices, num_boxes)
                l_dict = self._weight_losses(l_dict, suffix='_interm')
                losses.update(l_dict)

        # pre output loss
        if 'aux_pre_outputs' in outputs:
            pre_outputs = outputs['aux_pre_outputs']
            indices = self.matcher(pre_outputs, targets)
            for loss in self.losses:
                l_dict = self.get_loss(loss, pre_outputs, targets, indices, num_boxes)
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
                    for loss in self.losses:
                        l_dict = self.get_loss(loss, aux_outputs, targets, dn_pos_idx, num_boxes*scalar)
                        l_dict = self._weight_losses(l_dict, suffix=f'_dn_{idx}')
                        losses.update(l_dict)

            if 'aux_pre_outputs' in dn_outputs:
                aux_outputs_known = dn_outputs['aux_pre_outputs']
                l_dict={}
                for loss in self.losses:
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
            'lmap': self.loss_lmap,
            'local': self.loss_local,
        }
        assert loss in loss_map, f'do you really want to compute {loss} loss?'
        return loss_map[loss](outputs, targets, indices, num_boxes, **kwargs)

    def forward(self, outputs, targets):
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

        # Compute all the requested losses
        losses = {}

        for loss in self.losses:
            indices_in = indices_go if loss in ['lines', 'local'] else indices
            num_boxes_in = num_boxes_go if loss in ['lines', 'local'] else num_boxes
            l_dict = self.get_loss(loss, outputs, targets, indices_in, num_boxes_in)
            l_dict = self._weight_losses(l_dict)
            losses.update(l_dict)

        # In case of auxiliary losses, we repeat this process with the output of each intermediate layer.
        if 'aux_outputs' in outputs:
            for idx, aux_outputs in enumerate(outputs['aux_outputs']):
                aux_outputs['up'], aux_outputs['reg_scale'] = outputs['up'], outputs['reg_scale']
                # indices = self.matcher(aux_outputs, targets)
                for loss in self.losses:      
                    indices_in = indices_go if loss in ['lines', 'local'] else cached_indices[idx]
                    num_boxes_in = num_boxes_go if loss in ['lines', 'local'] else num_boxes
                    l_dict = self.get_loss(loss, aux_outputs, targets, indices_in, num_boxes_in)
                    l_dict = self._weight_losses(l_dict, suffix=f'_{idx}')
                    losses.update(l_dict)

        # interm_outputs loss
        if 'aux_interm_outputs' in outputs:
            interm_outputs = outputs['aux_interm_outputs']
            # indices = self.matcher(interm_outputs, targets)
            for loss in self.losses:
                indices_in = indices_go if loss in ['lines', 'local'] else cached_indices_enc[0]
                num_boxes_in = num_boxes_go if loss in ['lines', 'local'] else num_boxes
                l_dict = self.get_loss(loss, interm_outputs, targets, indices_in, num_boxes_in)
                l_dict = self._weight_losses(l_dict, suffix='_interm')
                losses.update(l_dict)

        # pre output loss
        if 'aux_pre_outputs' in outputs:
            pre_outputs = outputs['aux_pre_outputs']
            # indices = self.matcher(pre_outputs, targets)
            for loss in self.losses:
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
                    for loss in self.losses:
                        l_dict = self.get_loss(loss, aux_outputs, targets, dn_pos_idx, num_boxes*scalar)
                        l_dict = self._weight_losses(l_dict, suffix=f'_dn_{idx}')
                        losses.update(l_dict)

            if 'aux_pre_outputs' in dn_outputs:
                aux_outputs_known = dn_outputs['aux_pre_outputs']
                l_dict={}
                for loss in self.losses:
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
    if (getattr(args, 'line3d_use_scene_scale', False)
            and getattr(args, 'mono3d_normalize_3d_line_space', False)):
        raise ValueError('line3d_use_scene_scale requires mono3d_normalize_3d_line_space=False')

    matcher = build_matcher(args)
    local_loss_kwargs = {
        'line3d_use_scene_scale': getattr(args, 'line3d_use_scene_scale', False),
        'line3d_local_num_neighbors': getattr(args, 'line3d_local_num_neighbors', 8),
        'line3d_local_radii': getattr(args, 'line3d_local_radii', (0.05, 0.1, 0.2)),
        'line3d_local_distance_ratio': getattr(args, 'line3d_local_distance_ratio', 1.0),
        'line3d_local_smooth_l1_beta': getattr(args, 'line3d_local_smooth_l1_beta', 0.1),
        'line3d_local_terms': getattr(args, 'line3d_local_terms', None),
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
                             **local_loss_kwargs)
    else:
        raise Exception(f"Criterion type: {args.criterion_type}.We only support two classes: 'default' and 'dfine'. ")

    return criterion
