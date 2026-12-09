"""MoGe loss helpers missing from the older bundled geometry utilities.

Adapted from microsoft/MoGe revision 74fbce054ebed49800de42d0ad0e83495065719a.
See ../_vendor/LICENSE-MoGe for the upstream license. Existing LINEA alignment
implementations are deliberately retained in their original module.
"""
from typing import *
import math

import torch
from torch import Tensor

from .._vendor import utils3d_moge as utils3d


def mask_aware_nearest_resize(
    inputs: Union[torch.Tensor, Sequence[torch.Tensor], None],
    mask: torch.BoolTensor, 
    size: Tuple[int, int], 
    return_index: bool = False
) -> Tuple[Union[torch.Tensor, Sequence[torch.Tensor], None], torch.BoolTensor, Tuple[torch.LongTensor, ...]]:
    """
    Resize 2D map by nearest interpolation. Return the nearest neighbor index and mask of the resized map.

    ### Parameters
    - `inputs`: a single or a list of input 2D map(s) of shape (..., H, W, ...). 
    - `mask`: input 2D mask of shape (..., H, W)
    - `size`: target size (target_width, target_height)

    ### Returns
    - `resized_maps`: resized map(s) of shape (..., target_height, target_width, ...). 
    - `resized_mask`: mask of the resized map of shape (..., target_height, target_width)
    - `nearest_idx`: if return_index is True, nearest neighbor index of the resized map of shape (..., target_height, target_width) for each dimension, .
    """
    height, width = mask.shape[-2:]
    target_width, target_height = size
    device = mask.device
    filter_h_f, filter_w_f = max(1, height / target_height), max(1, width / target_width)
    filter_h_i, filter_w_i = math.ceil(filter_h_f), math.ceil(filter_w_f)
    filter_size = filter_h_i * filter_w_i
    padding_h, padding_w = filter_h_i // 2 + 1, filter_w_i // 2 + 1

    # Window the original mask and uv
    uv = utils3d.pt.pixel_coord_map((height, width), dtype=torch.float32, device=device)
    indices = torch.arange(height * width, dtype=torch.long, device=device).reshape(height, width)
    padded_uv = torch.full((height + 2 * padding_h, width + 2 * padding_w, 2), 0, dtype=torch.float32, device=device)
    padded_uv[padding_h:padding_h + height, padding_w:padding_w + width] = uv
    padded_mask = torch.full((*mask.shape[:-2], height + 2 * padding_h, width + 2 * padding_w), False, dtype=torch.bool, device=device)
    padded_mask[..., padding_h:padding_h + height, padding_w:padding_w + width] = mask
    padded_indices = torch.full((height + 2 * padding_h, width + 2 * padding_w), 0, dtype=torch.long, device=device)
    padded_indices[padding_h:padding_h + height, padding_w:padding_w + width] = indices
    windowed_uv = utils3d.pt.sliding_window(padded_uv, (filter_h_i, filter_w_i), 1, dim=(0, 1))
    windowed_mask = utils3d.pt.sliding_window(padded_mask, (filter_h_i, filter_w_i), 1, dim=(-2, -1))
    windowed_indices = utils3d.pt.sliding_window(padded_indices, (filter_h_i, filter_w_i), 1, dim=(0, 1))

    # Gather the target pixels's local window
    target_uv = utils3d.pt.uv_map((target_height, target_width), dtype=torch.float32, device=device) * torch.tensor([width, height], dtype=torch.float32, device=device)
    target_lefttop = target_uv - torch.tensor((filter_w_f / 2, filter_h_f / 2), dtype=torch.float32, device=device)
    target_window = torch.round(target_lefttop).long() + torch.tensor((padding_w, padding_h), dtype=torch.long, device=device)

    target_window_uv = windowed_uv[target_window[..., 1], target_window[..., 0], :, :, :].reshape(target_height, target_width, 2, filter_size)                          # (target_height, tgt_width, 2, filter_size)
    target_window_mask = windowed_mask[..., target_window[..., 1], target_window[..., 0], :, :].reshape(*mask.shape[:-2], target_height, target_width, filter_size)     # (..., target_height, tgt_width, filter_size)
    target_window_indices = windowed_indices[target_window[..., 1], target_window[..., 0], :, :].reshape(target_height, target_width, filter_size)                      # (target_height, tgt_width, filter_size)
    target_window_indices = target_window_indices.expand_as(target_window_mask)

    # Compute nearest neighbor in the local window for each pixel 
    dist = torch.where(target_window_mask, torch.norm(target_window_uv - target_uv[..., None], dim=-2), torch.inf)  # (..., target_height, tgt_width, filter_size)
    nearest = torch.argmin(dist, dim=-1, keepdim=True)                                                              # (..., target_height, tgt_width, 1)
    nearest_idx = torch.gather(target_window_indices, index=nearest, dim=-1).squeeze(-1)                            # (..., target_height, tgt_width)
    target_mask = torch.any(target_window_mask, dim=-1)
    nearest_i, nearest_j = nearest_idx // width, nearest_idx % width
    batch_indices = [torch.arange(n, device=device).reshape([1] * i + [n] + [1] * (mask.dim() - i - 1)) for i, n in enumerate(mask.shape[:-2])]
    
    index = (*batch_indices, nearest_i, nearest_j)
    
    if inputs is None:
        outputs = None
    elif isinstance(inputs, torch.Tensor):
        outputs = inputs[index]
    elif isinstance(inputs, Sequence):
        outputs = tuple(x[index] for x in inputs)
    else:
        raise ValueError(f'Invalid input type: {type(inputs)}')
    
    if return_index:
        return outputs, target_mask, index
    else:
        return outputs, target_mask

def segment_robust_weighted_median(x: Tensor, w: Tensor, offsets: Tensor, trunc: Optional[Union[float, Tensor]] = None) -> Tuple[Tensor, Tensor]:
    """
    Get the median of `x` weighted by `w`, which is the solution to `min_t sum_i w_i * |t - x_i|`, within each segment.

    ### Parameters:
    - `x: Tensor` of shape `(..., N)`. Leading dimensions are batch dimensions. Last dimension is flattened segments.
    - `w: Tensor` of shape `(..., N)`
    - `offsets: Tensor` of shape `(M + 1)`, segment offsets applied to the last dimension of `x` and `w`.

    ### Returns:
    - `median_values: Tensor` of shape `(..., M)`, median values for each segment.
    - `median_indices: Tensor` of shape `(..., M)`, indices of the median in `x` for each segment.
    """
    lengths = torch.diff(offsets)
    seg_ids = torch.arange(len(lengths), device=x.device).repeat_interleave(lengths)

    x, w = torch.broadcast_tensors(x, w)
    batch_shape = x.shape[:-1]
    batch_size = math.prod(batch_shape)
    x, w = x.reshape(batch_size, -1), w.reshape(batch_size, -1)
    num_segs = len(lengths)

    if trunc is None:
        with torch.no_grad():
            x, w = torch.broadcast_tensors(x, w)

            sorted_indices = utils3d.pt.segment_argsort(x, offsets, dim=-1)
            
            # Calculate right derivatives at each point
            Q = utils3d.pt.segment_cumsum(torch.take_along_dim(w, sorted_indices, dim=-1).double(), offsets, dim=-1).float()    # NOTE: Use double to avoid numerical issues
            right_derivatives = 2 * Q - Q.index_select(-1, offsets[1:] - 1).repeat_interleave(lengths, dim=-1)      # (..., N)

            # Find zero points where right_derivative changes from negative to non-negative
            zero_points_where_batch, zero_points_where_pos = torch.where((right_derivatives[..., :-1] <= 0) & (right_derivatives[..., 1:] > 0))  # ndim * (num_zero_points,)
            zero_points_where_pos += 1  # shift to the right point because we are looking for left <= 0 and right > 0
            zero_points_indices = sorted_indices[(zero_points_where_batch, zero_points_where_pos)]
            zero_points_where_in_result = (zero_points_where_batch, seg_ids[zero_points_indices])

            # Put COO zero points into (..., M) dense tensor
            median_indices = torch.full((*x.shape[:-1], len(lengths)), torch.iinfo(torch.long).max, dtype=torch.long, device=x.device)
            utils3d.pt.index_reduce_(median_indices, zero_points_where_in_result, zero_points_indices, reduce='min')

            # If no zero point found, take the first element as median.
            median_indices = torch.where(
                median_indices == torch.iinfo(torch.long).max,
                sorted_indices.index_select(-1, offsets[:-1]),   
                median_indices
            )
    else:
        raise NotImplementedError("Segmented truncated weighted median is not implemented yet.")
    
    median_values = torch.take_along_dim(x, median_indices, dim=-1)
    median_values, median_indices = median_values.reshape(*batch_shape, -1), median_indices.reshape(*batch_shape, -1)
    
    return median_values, median_indices

def segment_align_shift(x: Tensor, y: Tensor, w: Tensor, offsets: Tensor, trunc: Optional[Union[float, Tensor]] = None):
    """
    Solve `min sum_i w_i * |x_i + t - y_i|` if trunc is None, or `min sum_i min(trunc, w_i * |x_i + t - y_i|)` if trunc is given.

    Parameters
    -----
    - `x: Tensor` of shape (..., N)
    - `y: Tensor` of shape (..., N)
    - `w: Tensor` of shape (..., N)
    - `offsets: Tensor` of shape (..., M+1)

    """
    # Delegate unsupported truncation to the helper's explicit error rather
    # than returning uninitialized variables as the original wrapper did.
    return segment_robust_weighted_median(y - x, w, offsets, trunc)
