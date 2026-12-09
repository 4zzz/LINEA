"""Optional pseudo targets from the already augmented camera-Z depth cache.

Depth masks in the legacy cache combine teacher confidence and finite geometry.
They do not preserve the finite / infinite / unknown categories of MoGe's raw
training datasets. ``teacher_validity`` explicitly distils that binary validity
label; it must not be interpreted as recovered ground-truth infinity labels.
"""

import math

import torch
import torch.nn.functional as F


@torch.no_grad()
def depth_to_camera_normals(depth, camera_k, mask=None, *, edge_threshold=88.):
    """Return camera-facing normals and their validity from pixel-space depth/K.

    Use MoGe's four adjacent-triangle construction, rejecting grazing triangles
    above ``edge_threshold`` degrees. Integer pixel centres match Monolines3D.
    Orient each triangle toward the camera so mirrored/rotated pixel grids keep
    the same camera-frame normal convention (a frontal plane has normal -Z).
    Missing neighbors and nonfinite/nonpositive depth cannot create normals.
    """
    if (isinstance(edge_threshold, bool) or not isinstance(edge_threshold, (int, float))
            or not math.isfinite(edge_threshold) or not 0 < edge_threshold <= 90):
        raise ValueError('Normal edge_threshold must be in (0,90] degrees')
    depth = torch.as_tensor(depth).detach().float()
    if depth.ndim != 2 or not depth.numel():
        raise ValueError('Normal depth must be a nonempty [H,W] camera-Z map')
    height, width = depth.shape
    k = torch.as_tensor(camera_k, device=depth.device, dtype=depth.dtype).detach()
    if k.shape != (3, 3) or not torch.isfinite(k).all():
        raise ValueError('Normal targets require a finite pixel-space camera_K [3,3]')
    if not torch.allclose(k[2], k.new_tensor([0., 0., 1.]), atol=1e-6, rtol=0):
        raise ValueError('Normal camera_K must have pinhole homogeneous row [0,0,1]')
    if torch.linalg.det(k).abs() <= torch.finfo(k.dtype).tiny:
        raise ValueError('Normal camera_K must be invertible')
    valid_depth = torch.isfinite(depth) & (depth > 0)
    if mask is not None:
        mask = torch.as_tensor(mask, device=depth.device).detach()
        if mask.shape != depth.shape:
            raise ValueError('Normal validity mask must match the depth [H,W] map')
        if mask.dtype != torch.bool:
            raise ValueError('Normal validity mask must be boolean')
        valid_depth &= mask
    yy, xx = torch.meshgrid(torch.arange(height, device=k.device, dtype=k.dtype),
                            torch.arange(width, device=k.device, dtype=k.dtype), indexing='ij')
    pixels = torch.stack((xx, yy, torch.ones_like(xx)), dim=-1)
    rays = torch.linalg.solve(k, pixels.reshape(-1, 3).T).T.reshape(height, width, 3)
    rays = rays / rays[..., 2:]
    points = rays * torch.where(valid_depth, depth, 0)[..., None]
    padded = F.pad(points.permute(2, 0, 1), (1, 1, 1, 1)).permute(1, 2, 0)
    padded_valid = F.pad(valid_depth, (1, 1, 1, 1))
    center = padded[1:-1, 1:-1]
    neighbors = (padded[:-2, 1:-1] - center, padded[1:-1, :-2] - center,
                 padded[2:, 1:-1] - center, padded[1:-1, 2:] - center)
    neighbor_masks = (padded_valid[:-2, 1:-1], padded_valid[1:-1, :-2],
                      padded_valid[2:, 1:-1], padded_valid[1:-1, 2:])
    summed = torch.zeros_like(points)
    supported = torch.zeros_like(valid_depth)
    tiny = torch.finfo(points.dtype).tiny
    point_norm = torch.linalg.vector_norm(points, dim=-1).clamp_min(tiny)
    cosine_threshold = math.cos(math.radians(edge_threshold))
    for first in range(4):
        second = (first + 1) % 4
        normal = torch.linalg.cross(neighbors[first], neighbors[second], dim=-1)
        length = torch.linalg.vector_norm(normal, dim=-1)
        normal = normal / length.clamp_min(tiny)[..., None]
        view_dot = (normal * points).sum(-1)
        normal = torch.where((view_dot > 0)[..., None], -normal, normal)
        usable = (valid_depth & neighbor_masks[first] & neighbor_masks[second]
                  & torch.isfinite(normal).all(-1) & (length > tiny)
                  & (view_dot.abs() / point_norm > cosine_threshold))
        summed += torch.where(usable[..., None], normal, 0)
        supported |= usable
    length = torch.linalg.vector_norm(summed, dim=-1)
    supported &= torch.isfinite(length) & (length > tiny)
    normals = summed / length.clamp_min(tiny)[..., None]
    normals = torch.where(supported[..., None], normals, 0)
    return normals, supported


def _content_depth(target):
    if 'moge_depth' not in target or 'moge_mask' not in target:
        raise ValueError('Derived MoGe targets require moge_depth and moge_mask')
    depth = torch.as_tensor(target['moge_depth']).detach().float()
    mask = torch.as_tensor(target['moge_mask'], device=depth.device).detach()
    if depth.ndim != 2 or mask.ndim != 2 or not depth.numel() or not mask.numel():
        raise ValueError('Derived MoGe targets require nonempty [H,W] depth and mask maps')
    if mask.dtype != torch.bool:
        raise ValueError('Derived MoGe targets require a boolean moge_mask')
    extent = target.get('image_size_before_padding', depth.shape)
    extent = torch.as_tensor(extent).detach().cpu().reshape(-1).tolist()
    if (len(extent) != 2 or any(not float(v).is_integer() for v in extent)
            or any(v <= 0 or v > min(depth.shape[i], mask.shape[i]) for i, v in enumerate(extent))):
        raise ValueError('Derived MoGe target content extent must lie inside depth and mask maps')
    height, width = (int(v) for v in extent)
    return depth[:height, :width], mask[:height, :width]


@torch.no_grad()
def prepare_moge_targets(target, *, normal_source=None, mask_source=None):
    """Copy target and fill missing supervision maps using explicit opt-ins.

    ``normal_source='depth'`` computes normals after spatial augmentation from
    current depth and camera_K. Explicit normals take precedence. Unsupported
    normal pixels are zero, allowing the criterion to ignore them by norm.

    ``mask_source='teacher_validity'`` uses the cached teacher mask as binary
    pseudo labels, restricted to image content. Invalid depths labelled positive
    by a malformed cache are ignored, rather than relabelled negative. Explicit
    mask labels take precedence and must contain both positive and negative maps.
    Defaults leave target contents unchanged. Neither path mutates the input.
    """
    if normal_source not in (None, 'depth'):
        raise ValueError("moge_normal_target_source must be None or 'depth'")
    if mask_source not in (None, 'teacher_validity'):
        raise ValueError("moge_mask_target_source must be None or 'teacher_validity'")
    result = dict(target)
    need_normal = normal_source == 'depth' and 'moge_normal' not in result
    has_positive = 'moge_mask_pos' in result
    has_negative = 'moge_mask_neg' in result
    if mask_source is not None and has_positive != has_negative:
        raise ValueError('Explicit MoGe mask targets require both moge_mask_pos and moge_mask_neg')
    need_mask = mask_source == 'teacher_validity' and not has_positive
    if not need_normal and not need_mask:
        return result
    depth, mask = _content_depth(result)
    if need_normal:
        if 'camera_K' not in result:
            raise ValueError('Depth-derived MoGe normal targets require current camera_K')
        result['moge_normal'], _ = depth_to_camera_normals(depth, result['camera_K'], mask)
    if need_mask:
        result['moge_mask_pos'] = mask & torch.isfinite(depth) & (depth > 0)
        result['moge_mask_neg'] = ~mask
    return result
