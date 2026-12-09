"""Camera-Z depth fields shared by inference JSON and prediction records."""

import torch


def build_depth_prediction(raw_outputs, index, target=None, alignment=None):
    """Export one unpadded depth map without changing the model's global scale.

    Native affine MoGe point Z is not camera depth. Only use a points fallback
    when the model explicitly marks its points as camera-space coordinates.
    An optional scale-only GT fit is exported separately, never applied to the
    raw prediction. Arbitrary XYZ fits cannot be represented by scaling depth.
    """
    depth = raw_outputs.get('depth')
    camera_points = raw_outputs.get('points_in_camera_space') is True
    if depth is None and camera_points and raw_outputs.get('points') is not None:
        depth = raw_outputs['points'][..., 2]
    if depth is None:
        return {}
    depth_shape = depth.shape
    depth = depth[index].detach().float()
    if depth.ndim != 2:
        raise ValueError('Predicted depth must have shape [B,H,W]')

    target = {} if target is None else target
    padded_size = list(depth.shape)
    extent = target.get('image_size_before_padding', target.get('size', padded_size))
    extent = torch.as_tensor(extent).detach().cpu().reshape(-1).tolist()
    if (len(extent) != 2 or any(not float(v).is_integer() for v in extent)
            or any(v <= 0 or v > limit for v, limit in zip(extent, padded_size))):
        raise ValueError('Depth image extent must be [height,width] inside the predicted map')
    height, width = (int(v) for v in extent)
    depth = depth[:height, :width]
    valid = torch.isfinite(depth) & (depth > 0)
    mask = raw_outputs.get('mask')
    if mask is not None:
        if mask.shape != depth_shape:
            raise ValueError('Predicted depth mask must have shape [B,H,W]')
        mask = mask[index, :height, :width].detach()
        valid = valid & torch.isfinite(mask) & (mask > .5)
    # A zero plus an explicit mask keeps JSON finite, including masked sky.
    depth = torch.where(valid, depth, 0).cpu()
    metadata = {
        'coordinate_system': 'camera_z', 'scale': 'metric' if raw_outputs.get('depth_is_metric') else 'model',
        'image_size': [height, width], 'padded_image_size': padded_size,
        'invalid_value': 0.0,
    }
    for key in ('camera_K', 'orig_size'):
        if key in target:
            metadata[key] = target[key]
    prediction = {'depth': depth, 'depth_mask': valid.cpu(), 'depth_metadata': metadata}

    if camera_points and alignment is not None:
        scale = torch.as_tensor(alignment['scale']).detach().float().cpu().reshape(-1)
        shift = torch.as_tensor(alignment['shift']).detach().float().cpu().reshape(-1)
        if (scale.numel() == 1 and torch.isfinite(scale).all() and scale[0] > 0
                and shift.numel() == 3 and (shift == 0).all()):
            prediction['depth_fitted'] = depth * scale[0]
            metadata['fitted_scale'] = float(scale[0])
    return prediction
