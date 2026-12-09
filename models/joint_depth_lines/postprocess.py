"""Lift normalized LINEA segments using the MoGe camera-depth prediction."""

import torch
import torch.nn.functional as F

from ..linea.joint_geometry import camera_space_points
from ..linea.linea_head import LINEAPostProcess
from ..linea.linea_utils import unproject_line_endpoints


def _fit_inverse_depth(values, t):
    """Theil–Sen fit to inverse depth. Missing samples are NaN."""
    i, j = torch.triu_indices(len(t), len(t), offset=1, device=t.device)
    slope = ((values[..., j] - values[..., i]) / (t[j] - t[i])).nanmedian(-1).values
    intercept = (values - slope[..., None] * t).nanmedian(-1).values
    fitted = intercept[..., None] + slope[..., None] * t
    # Require a majority consistent to 5%, spanning at least half the segment.
    inlier = (values - fitted).abs() <= 0.05 * values
    span = t.masked_fill(~inlier, -1).amax(-1) - t.masked_fill(~inlier, 2).amin(-1)
    valid = (inlier.sum(-1) > len(t) // 2) & (span >= 0.5)
    return torch.stack((intercept, intercept + slope), -1), valid


def _endpoint_depths(lines, depth, valid_pixels, extent, method):
    height, width = depth.shape
    canvas = lines.new_tensor([width, height])
    endpoints = lines.reshape(-1, 2, 2) * canvas
    inside = ((endpoints >= 0) & (endpoints <= extent.flip(0) - 1)).all(dim=(-1, -2))
    inside &= (endpoints[:, 0] != endpoints[:, 1]).any(-1)
    t = torch.linspace(0, 1, 2 if method == 'endpoints' else 32, device=lines.device)
    xy = torch.lerp(endpoints[:, :1], endpoints[:, 1:], t[:, None])
    grid = (xy + 0.5) * 2 / canvas - 1
    # Inverse Z is linear in screen coordinates for a straight 3D line.
    inv_z = torch.where(valid_pixels, depth.reciprocal(), 0)
    maps = torch.stack((inv_z, valid_pixels.float()))
    samples, support = F.grid_sample(maps[None], grid[None], align_corners=False)[0]
    samples = samples.masked_fill(support < 1 - 1e-5, float('nan'))
    if method == 'inverse_depth_fit':
        samples, supported = _fit_inverse_depth(samples, t)
        inside = inside & supported
    depths = samples.reciprocal()
    valid = inside & torch.isfinite(depths).all(-1) & (depths > 0).all(-1)
    return torch.where(valid[:, None], depths, 0), valid


def _near_side_depths(lines, depth, valid, extent, endpoint_z, endpoint_ok):
    """Fit inverse Z on three parallel traces and lift on the original rays."""
    canvas = lines.new_tensor([depth.shape[1], depth.shape[0]])
    uv = lines.reshape(-1, 2, 2) * canvas
    direction = uv[:, 1] - uv[:, 0]
    normal = F.normalize(torch.stack((-direction[:, 1], direction[:, 0]), dim=-1), dim=-1)
    t = torch.linspace(0, 1, 32, device=lines.device)
    centers = torch.lerp(uv[:, :1], uv[:, 1:], t[:, None])
    offsets = lines.new_tensor([0., -2., 2.])
    xy = centers[:, None] + normal[:, None, None] * offsets[None, :, None, None]
    grid = (xy.flatten(1, 2) + 0.5) * 2 / canvas - 1
    inv = torch.where(valid, depth.reciprocal(), 0.)
    maps = torch.stack((inv, valid.float()))
    samples, support = F.grid_sample(maps[None], grid[None], align_corners=False)[0]
    samples = samples.masked_fill(support < 1 - 1e-5, float('nan')).reshape(len(lines), 3, len(t))

    image_inv = inv.masked_fill(~valid, float('nan')).nanmedian()
    image_depth = torch.where(image_inv.isfinite() & (image_inv > 0), image_inv.reciprocal(), 1.)
    median = samples[:, 0].nanmedian(-1).values.reciprocal()
    fallback = torch.where(median.isfinite() & (median > 0), median, image_depth)
    endpoint_full = torch.where(endpoint_ok[:, None], endpoint_z, fallback[:, None])

    inv_fit, accepted = _fit_inverse_depth(samples, t)
    fit = inv_fit.reciprocal()
    inside = ((uv >= 0) & (uv <= extent.flip(0) - 1)).all((1, 2)) & direction.ne(0).any(-1)
    accepted &= inside[:, None] & (fit.isfinite() & (fit > 0)).all(-1)
    nearest = fit.mean(-1).masked_fill(~accepted, float('inf')).argmin(-1)
    near = fit[torch.arange(len(lines), device=lines.device), nearest]
    return torch.where(accepted.any(-1)[:, None], near, endpoint_full), endpoint_full


def _line_depth_evidence(segments, depth, camera_k, extent):
    """Fractions of a 3D segment supported or contradicted by the visible surface."""
    points = segments.reshape(-1, 2, 3)
    t = torch.linspace(0, 1, 32, device=points.device)
    samples = torch.lerp(points[:, :1], points[:, 1:], t[None, :, None])
    projected = samples @ camera_k.T
    z = samples[..., 2:3]
    uv = projected[..., :2] / projected[..., 2:3].clamp_min(1e-12)
    dx, dy = (uv[:, -1] - uv[:, 0]).unbind(-1)
    normal = F.normalize(torch.stack((-dy, dx), -1), dim=-1)
    offsets = points.new_tensor([-2., 0., 2.])
    pixels = (uv[:, :, None] + normal[:, None, None] * offsets[None, None, :, None]).round().long()
    x, y = pixels.unbind(-1)
    h, w = depth.shape
    measured = depth[y.clamp(0, h - 1), x.clamp(0, w - 1)]
    visible = ((x >= 0) & (x < extent[1]) & (y >= 0) & (y < extent[0])
               & (measured > 0) & (z > 0))
    homogeneous = torch.cat((pixels.to(points), torch.ones_like(measured[..., None])), -1)
    surface = (homogeneous @ torch.linalg.inv(camera_k).T) * measured[..., None]
    tolerance = 0.05 * z
    nearby = (surface - samples[:, :, None]).square().sum(-1) <= tolerance.square()
    supported = (visible & nearby).any(-1)
    free = (visible & (measured > z + tolerance)).all(-1) & ~supported
    return supported.float().mean(-1), free.float().mean(-1)


class JointDepthLinesPostProcess(LINEAPostProcess):
    """Keep LINEA scores and 2D lines, and lift calibrated detections into camera XYZ."""

    def __init__(self, method='endpoints', max_free_space_fraction=None):
        super().__init__()
        if method not in ('endpoints', 'inverse_depth_fit', 'near_side_fit'):
            raise ValueError(f'Unknown line3d_lift_method: {method}')
        self.method = method
        if max_free_space_fraction is not None and (
            isinstance(max_free_space_fraction, bool) or not isinstance(max_free_space_fraction, (int, float))
            or not 0 <= max_free_space_fraction <= 1
        ):
            raise ValueError('line3d_lift_max_free_space_fraction must be between 0 and 1')
        self.max_free_space_fraction = max_free_space_fraction

    @torch.no_grad()
    def lift_lines(self, outputs, targets, *, apply_filter=True):
        """Recover dense camera depth and lift the supplied 2D queries."""
        if targets is None or 'points' not in outputs or not any(t.get('camera_K') is not None for t in targets):
            return {}
        lines = outputs['pred_lines'].float()
        points = outputs['points']
        batch, height, width, _ = points.shape
        mask = outputs.get('mask')
        scale = outputs.get('metric_scale')
        depths = lines.new_zeros(batch, height, width)
        endpoint_z = lines.new_zeros(*lines.shape[:2], 2)
        xyz = lines.new_zeros(*lines.shape[:2], 6)
        valid = torch.zeros(lines.shape[:2], dtype=torch.bool, device=lines.device)
        extra = {}
        if self.method == 'near_side_fit':
            extra['pred_lines3d_endpoints'] = torch.zeros_like(xyz)
        if len(targets) != batch:
            raise ValueError('Expected camera metadata for each image in the batch')
        for b, target in enumerate(targets):
            if target.get('camera_K') is None:
                continue
            with torch.autocast(device_type=lines.device.type, enabled=False):
                raw = points[b:b + 1]
                support = raw.isfinite().all(-1)
                if mask is not None:
                    support &= torch.isfinite(mask[b:b + 1]) & (mask[b:b + 1] > 0.5)
                camera = camera_space_points(raw.nan_to_num(nan=0, posinf=0, neginf=0), [target], support)
                z = camera['depth'][0]
                usable = z > 1e-6  # Exclude padding and the recovery helper's clamped negative Z.
                if scale is not None:
                    z = z * scale[b].float()
                usable &= torch.isfinite(z) & (z > 0)
                usable &= support[0]
                depths[b] = torch.where(usable, z, 0)
                canvas = lines.new_tensor([height, width])
                extent = torch.as_tensor(target.get('image_size_before_padding', canvas), device=lines.device)
                metadata = {'size': canvas, 'camera_K': torch.as_tensor(target['camera_K'])}
                if self.method == 'near_side_fit':
                    ends, ok = _endpoint_depths(lines[b], z, usable, extent, 'endpoints')
                    endpoint_z[b], ends = _near_side_depths(lines[b], z, usable, extent, ends, ok)
                    extra['pred_lines3d_endpoints'][b] = unproject_line_endpoints(
                        lines[b:b + 1], ends[None], [metadata])[0]
                    valid[b] = True  # Both methods return a completed estimate, including fallback.
                else:
                    endpoint_z[b], valid[b] = _endpoint_depths(lines[b], z, usable, extent, self.method)
                lifted = unproject_line_endpoints(lines[b:b + 1], endpoint_z[b:b + 1], [metadata])[0]
                xyz[b] = torch.where(valid[b, :, None], lifted, 0)
        lifted = {**extra, 'pred_lines3d': xyz, 'pred_lines3d_valid': valid,
                  'pred_line_depths': endpoint_z, 'depth': depths, 'depth_is_metric': scale is not None}
        if apply_filter and self.max_free_space_fraction is not None:
            self._filter_free_space(lifted, targets)
        return lifted

    def prepare_outputs(self, outputs, targets):
        """Keep learned endpoint depths and XYZ as the primary prediction."""
        lifted = self.lift_lines(outputs, targets)
        if 'pred_line_depths' in outputs and lifted:
            lifted['pred_lines3d_lifted'] = lifted.pop('pred_lines3d')
            lifted['pred_line_depths_lifted'] = lifted.pop('pred_line_depths')
            lifted['pred_lines3d_lifted_valid'] = lifted.pop('pred_lines3d_valid')
            if 'pred_lines3d_endpoints' in lifted:
                lifted['pred_lines3d_lifted_endpoints'] = lifted.pop('pred_lines3d_endpoints')
        return {**outputs, **lifted}

    @torch.no_grad()
    def _filter_free_space(self, lifted, targets):
        # Keep the query axis intact for matching and for parallel 2D/3D exports.
        for suffix in ('', '_endpoints'):
            key = 'pred_lines3d' + suffix
            if key not in lifted:
                continue
            xyz = lifted[key]
            valid = lifted['pred_lines3d_valid'] if not suffix else torch.zeros_like(lifted['pred_lines3d_valid'])
            support = xyz.new_zeros(valid.shape)
            free = torch.zeros_like(support)
            for b, target in enumerate(targets):
                if target.get('camera_K') is None:
                    continue
                k = torch.as_tensor(target['camera_K'], device=xyz.device, dtype=torch.float32)
                extent = target.get('image_size_before_padding', lifted['depth'].shape[-2:])
                with torch.autocast(device_type=xyz.device.type, enabled=False):
                    support[b], free[b] = _line_depth_evidence(xyz[b], lifted['depth'][b], k, extent)
                keep = free[b] <= self.max_free_space_fraction
                if suffix:
                    valid[b] = keep  # near_side_fit supplies a completed endpoint fallback.
                else:
                    valid[b] &= keep
            lifted['pred_lift' + suffix + '_support_fraction'] = support
            lifted['pred_lift' + suffix + '_free_space_fraction'] = free
            lifted[key] = xyz.masked_fill(~valid[..., None], 0)
            if suffix:
                lifted['pred_lift_endpoints_valid'] = valid
            else:
                lifted['pred_line_depths'] = lifted['pred_line_depths'].masked_fill(~valid[..., None], 0)

    @torch.no_grad()
    def forward(self, outputs, target_sizes, *, targets=None, image_sizes=None, padded_sizes=None):
        if targets is not None and image_sizes is None and padded_sizes is None:
            if all('image_size_before_padding' in target for target in targets):
                image_sizes = torch.stack([t['image_size_before_padding'].flip(0) for t in targets])
                padded_sizes = torch.stack([t['size'].flip(0) for t in targets])
        results = super().forward(outputs, target_sizes, image_sizes=image_sizes, padded_sizes=padded_sizes)
        if self.deploy_mode:
            return results  # The deployment wrapper carries 3D fields in the batched outputs.
        predictions = self.prepare_outputs(outputs, targets)
        for key in predictions:
            if key.startswith(('pred_lines3d', 'pred_line_depths', 'pred_lift_')):
                for i, result in enumerate(results):
                    result[key.removeprefix('pred_')] = predictions[key][i]
        return results
