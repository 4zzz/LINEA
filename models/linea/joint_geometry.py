"""Camera geometry and branch-balanced scale fitting for combined models.

All operations use torch and retain gradients to both prediction heads. Camera
recovery uses image metadata and optional predicted confidence only, never GT
geometry. Pixel centers match Monolines3D supervision's integer convention.
"""
import math

import torch
import torch.nn.functional as F


def _resolution(value, name='resolution'):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f'{name} must be a positive integer')
    return value


def _positive(value, name):
    if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be positive and finite')
    return float(value)


def _extent(target, height, width):
    if 'image_size_before_padding' not in target:
        return height, width
    extent = torch.as_tensor(target['image_size_before_padding']).reshape(-1)
    if extent.numel() != 2 or not torch.isfinite(extent.float()).all():
        raise ValueError('image_size_before_padding must contain [height,width]')
    h, w = (int(value) for value in extent.tolist())
    if h != float(extent[0]) or w != float(extent[1]) or not (0 < h <= height and 0 < w <= width):
        raise ValueError('image_size_before_padding must be a positive integer extent inside the point map')
    return h, w


def camera_space_points(points, targets, predicted_mask=None, recovery_resolution=64):
    """Resolve native affine-point Z origin and constrain points to camera rays.

    The raw head uses image-oriented XY coordinates. The camera matrix's polar
    orientation maps camera XY to that image orientation; its inverse also
    handles horizontal/vertical flips and 90-degree image rotations. Calibration
    must have orthogonal focal columns (PINHOLE, including these augmentations).
    Genuine sensor skew/shear is rejected because its native-head XY convention
    cannot be inferred from K alone.

    Solve ``P_xy = ray_xy * (P_z + tau)`` in least squares, independently per
    image, on at most ``recovery_resolution**2`` content pixels. Predicted-mask
    empty support falls back to all content pixels. Degenerate rays give tau=0.
    Depth is clamped positive; bottom/right padding is zero with zero gradient.

    Returns camera-frame ``points`` [B,H,W,3], ``depth`` [B,H,W], the internal
    ``points_z_shift`` [B], and ``image_to_camera`` [B,3,3] for optional normals.
    The internal Z-origin correction is not a fitted GT translation or metric
    scale. A later joint loss fits one shared positive scale for both branches.
    """
    _resolution(recovery_resolution, 'recovery_resolution')
    if not torch.is_tensor(points) or points.ndim != 4 or points.shape[-1] != 3 or not points.is_floating_point():
        raise ValueError('Camera-space conversion requires floating points [B,H,W,3]')
    batch, height, width, _ = points.shape
    if targets is None or len(targets) != batch:
        raise ValueError('Camera-space conversion requires one target metadata dict per image')
    if predicted_mask is not None:
        if not torch.is_tensor(predicted_mask) or predicted_mask.shape != points.shape[:3]:
            raise ValueError('Predicted point mask must have shape [B,H,W]')
    maps, depths, shifts, rotations = [], [], [], []
    with torch.autocast(device_type=points.device.type, enabled=False):
        for index, target in enumerate(targets):
            h, w = _extent(target, height, width)
            if 'camera_K' not in target:
                raise ValueError('Camera-space conversion requires target camera_K')
            k = torch.as_tensor(target['camera_K'], device=points.device, dtype=torch.float32).detach()
            if k.shape != (3, 3) or not torch.isfinite(k).all():
                raise ValueError('camera_K must be a finite [3,3] pixel-space matrix')
            if not torch.allclose(k[2], k.new_tensor([0., 0., 1.]), atol=1e-6, rtol=0):
                raise ValueError('camera_K must have the pinhole homogeneous row [0,0,1]')
            if torch.linalg.det(k).abs() <= torch.finfo(k.dtype).tiny:
                raise ValueError('camera_K must be invertible')
            linear = k[:2, :2]
            gram = linear.T @ linear
            column_scale = (gram[0, 0] * gram[1, 1]).sqrt().clamp_min(torch.finfo(k.dtype).tiny)
            if gram[0, 1].abs() > 1e-5 * column_scale:
                raise ValueError('Joint camera conversion requires a PINHOLE matrix without sensor skew/shear')
            u, _, vh = torch.linalg.svd(linear)
            orientation = u @ vh
            image_to_camera = torch.eye(3, device=k.device, dtype=k.dtype)
            image_to_camera[:2, :2] = orientation.T

            raw = points[index, :h, :w].float()
            if not torch.isfinite(raw).all():
                raise ValueError('Non-finite affine point prediction inside the image content')
            yy, xx = torch.meshgrid(torch.arange(h, device=k.device, dtype=k.dtype),
                                    torch.arange(w, device=k.device, dtype=k.dtype), indexing='ij')
            pixels = torch.stack((xx, yy, torch.ones_like(xx)), dim=-1)
            rays = torch.linalg.solve(k, pixels.reshape(-1, 3).T).T.reshape(h, w, 3)
            rays = rays / rays[..., 2:]
            ys = torch.linspace(0, h-1, min(h, recovery_resolution), device=k.device).round().long()
            xs = torch.linspace(0, w-1, min(w, recovery_resolution), device=k.device).round().long()
            sample = raw[ys[:, None], xs[None, :]]
            sample_rays = rays[ys[:, None], xs[None, :]]
            usable = torch.ones(sample.shape[:2], device=k.device, dtype=torch.bool)
            if predicted_mask is not None:
                confidence = predicted_mask[index, :h, :w][ys[:, None], xs[None, :]]
                candidate = torch.isfinite(confidence) & (confidence > .5)
                if candidate.any():
                    usable = candidate
            # Row-vector convention: native XY @ orientation is camera XY.
            xy = sample[..., :2] @ orientation
            rxy = sample_rays[..., :2]
            residual = xy - rxy * sample[..., 2:]
            weights = usable.to(k.dtype)
            numerator = (weights[..., None] * rxy * residual).sum()
            denominator = (weights[..., None] * rxy.square()).sum()
            zero = sample.reshape(-1)[:0].sum()
            shift = torch.where(denominator > 1e-12, numerator / denominator.clamp_min(1e-12), zero)
            depth = (raw[..., 2] + shift).clamp_min(1e-6)
            camera = rays * depth[..., None]
            maps.append(F.pad(camera.permute(2, 0, 1), (0, width-w, 0, height-h)).permute(1, 2, 0))
            depths.append(F.pad(depth, (0, width-w, 0, height-h)))
            shifts.append(shift)
            rotations.append(image_to_camera)
    return {'points': torch.stack(maps), 'depth': torch.stack(depths),
            'points_z_shift': torch.stack(shifts), 'image_to_camera': torch.stack(rotations)}


def shared_scale(line_pred, line_target, dense_pred, dense_target, dense_mask,
                 line_weight=1., point_weight=1., resolution=64, min_scale=1e-6):
    """Fit a shared positive scalar with normalized relative-XYZ L1 residuals.

    Each branch contributes ``lambda/N * sum(abs(s*P-G)/G_z)`` so dense-map
    density cannot overwhelm sparse lines. Dense samples are selected uniformly
    from actual valid pixels, capped at ``resolution**2``; no invalid values are
    interpolated. The convex scalar L1 optimum is a weighted median of G/P,
    differentiable through the selected source/target ratio. No GT translation
    is fitted. Empty branches are skipped; both empty yield differentiable one.
    Endpoint orientation must be resolved by the caller before this function.
    """
    _resolution(resolution)
    min_scale = _positive(min_scale, 'min_scale')
    for value, name in ((line_weight, 'line_weight'), (point_weight, 'point_weight')):
        if isinstance(value, bool) or not math.isfinite(value) or value < 0:
            raise ValueError(f'{name} must be nonnegative and finite')
    if line_weight == point_weight == 0:
        raise ValueError('At least one alignment branch weight must be positive')
    if line_pred.shape != line_target.shape or line_pred.ndim != 3 or line_pred.shape[-2:] != (2, 3):
        raise ValueError('Joint line samples must have matching [M,2,3] shapes')
    if dense_pred.shape != dense_target.shape or dense_pred.ndim != 3 or dense_pred.shape[-1] != 3:
        raise ValueError('Joint dense samples must have matching [H,W,3] shapes')
    if dense_mask.shape != dense_pred.shape[:2]:
        raise ValueError('Joint dense validity mask must have shape [H,W]')
    if line_pred.device != dense_pred.device:
        raise ValueError('Joint line and dense predictions must share a device')
    sources, targets, weights = [], [], []
    with torch.autocast(device_type=dense_pred.device.type, enabled=False):
        lp, lt = line_pred.float().reshape(-1, 3), line_target.float().reshape(-1, 3)
        if line_weight and lp.numel():
            if not torch.isfinite(lp).all() or not torch.isfinite(lt).all() or not (lt[:, 2] > 0).all():
                raise ValueError('Joint line samples must be finite with positive target camera Z')
            sources.append(lp); targets.append(lt)
            weights.append(float(line_weight) / (len(lp) * lt[:, 2].clamp_min(1e-2)))
        dp, dt = dense_pred.float().reshape(-1, 3), dense_target.float().reshape(-1, 3)
        valid = dense_mask.bool().reshape(-1) & torch.isfinite(dt).all(-1) & (dt[:, 2] > 0)
        if point_weight and valid.any():
            if not torch.isfinite(dp[valid]).all():
                raise ValueError('Non-finite joint dense prediction on supervised pixels')
            ids = valid.nonzero(as_tuple=False).flatten()
            if ids.numel() > resolution ** 2:
                chosen = torch.linspace(0, ids.numel()-1, resolution ** 2, device=ids.device).round().long()
                ids = ids[chosen]
            pred, gt = dp[ids], dt[ids]
            sources.append(pred); targets.append(gt)
            weights.append(float(point_weight) / (len(ids) * gt[:, 2].clamp_min(1e-2)))
        if not sources:
            return (dense_pred.float().reshape(-1)[:0].sum()
                    + line_pred.float().reshape(-1)[:0].sum() + 1.)
        source = torch.cat(sources)
        target = torch.cat(targets)
        weight = torch.cat(weights)[:, None].expand_as(source)
        x, y, w = source.reshape(-1), target.reshape(-1), weight.reshape(-1)
        # Near-zero XYZ components cannot anchor a useful scale. Excluding them
        # also avoids 0*Inf in the backward of unselected tiny-denominator ratios.
        supported = x.abs() > 1e-7
        if not supported.any():
            return source.reshape(-1)[:0].sum() + 1.
        x, y, w = x[supported], y[supported], w[supported]
        ratios = y / x
        with torch.no_grad():
            order = torch.argsort(ratios.detach())
            importance = (w * x.abs()).detach()[order]
            cumulative = importance.cumsum(0)
            selected = torch.searchsorted(cumulative, cumulative[-1] * .5, right=False).clamp_max(len(order)-1)
            index = order[selected]
        return ratios[index].clamp_min(min_scale)
