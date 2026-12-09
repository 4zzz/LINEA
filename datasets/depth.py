"""Load image-aligned depth pseudo-GT and resize it without invalid-pixel bleed."""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


DEPTH_FIELDS = ('moge_depth', 'moge_mask')


def depth_file(scene_root, depth_dir, relative_image):
    relative_image = Path(relative_image)
    return Path(scene_root) / depth_dir / relative_image.parent / (relative_image.name + '.npz')


def load_depth_target(path, image_size, camera_k):
    """Read one NPZ, close it immediately, and verify its image/camera frame."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Depth GT file not found: {path}')
    try:
        with np.load(path, allow_pickle=False) as data:
            depth = data['depth'].copy()
            mask = data['mask'].copy()
            stored_size = data['image_size']
            stored_k = data['camera_K']
            expected_size = tuple(reversed(image_size))
            if depth.ndim != 2 or depth.shape != expected_size or mask.shape != depth.shape:
                raise ValueError(f'depth/mask shapes must match image [H,W]={expected_size}')
            if stored_size.shape != (2,) or tuple(stored_size) != expected_size:
                raise ValueError('image_size metadata does not match the image')
            if not np.issubdtype(depth.dtype, np.floating) or mask.dtype != np.bool_:
                raise ValueError('depth must be floating point and mask must be boolean')
            if camera_k is None:
                raise ValueError('depth supervision requires annotation camera_K')
            if (stored_k.shape != (3, 3) or not np.isfinite(stored_k).all()
                    or not np.allclose(stored_k, camera_k, rtol=1e-4, atol=1e-3)):
                raise ValueError('camera_K metadata differs from image-scaled annotation intrinsics')
            depth = depth.astype(np.float32, copy=False)
            if not (np.isfinite(depth[mask]).all() and (depth[mask] > 0).all()):
                raise ValueError('valid depths must be finite and positive')
            depth = np.where(mask, depth, np.float32(0))
    except Exception as error:
        raise ValueError(f'Cannot load depth GT {path}: {error}') from error
    return {'moge_depth': torch.from_numpy(depth), 'moge_mask': torch.from_numpy(mask)}


def resize_depth_target(target, size):
    """Update a copied target with masked bilinear depth and a discrete mask.

    Depth is camera Z, so its values are not scaled when resizing the image.
    Both bilinear filters use identical pixel centers and antialiasing; dividing
    their results avoids interpolating invalid zero/NaN/Inf depths into GT.
    Nearest-exact sampling of validity matches PIL's pixel-center convention.
    """
    if not any(key in target for key in DEPTH_FIELDS):
        return
    if not all(key in target for key in DEPTH_FIELDS):
        raise ValueError('Depth transforms require both moge_depth and moge_mask')
    depth, mask = target['moge_depth'], target['moge_mask']
    if depth.ndim != 2 or mask.shape != depth.shape:
        raise ValueError('Depth transforms require matching [H,W] depth and mask')
    if tuple(depth.shape) == tuple(size):
        return
    depth = depth.float()
    valid = mask.bool() & torch.isfinite(depth) & (depth > 0)
    safe_depth = torch.where(valid, depth, 0.)
    weights = F.interpolate(valid[None, None].float(), size=size, mode='bilinear',
                            align_corners=False, antialias=True)[0, 0]
    resized = F.interpolate(safe_depth[None, None], size=size, mode='bilinear',
                            align_corners=False, antialias=True)[0, 0] / weights.clamp_min(1e-6)
    mask = F.interpolate(valid[None, None].float(), size=size, mode='nearest-exact')[0, 0].bool()
    mask &= (weights > 1e-6) & torch.isfinite(resized) & (resized > 0)
    target['moge_depth'] = torch.where(mask, resized, 0.)
    target['moge_mask'] = mask
