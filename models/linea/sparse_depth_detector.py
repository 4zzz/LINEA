"""Estimate endpoint depths with a line-conditioned subset of DINOv2 patch tokens."""

from functools import lru_cache
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from ..registry import MODULE_BUILD_FUNCS
from .depth_head import MoGeGTLineDepth, build_moge_gt_line_depth


@lru_cache(maxsize=64)
@torch.inference_mode(False)  # Cached indices are also used by autograd after validation.
def _region_layout(rows, cols, divisions, per_region):
    """CPU indices for disjoint rectangular regions, including uneven edge regions."""
    grid = torch.arange(rows * cols).view(rows, cols)
    regions = [
        tile.flatten() for band in grid.tensor_split(min(rows, divisions), dim=0)
        for tile in band.tensor_split(min(cols, divisions), dim=1)
    ]
    candidates = pad_sequence(regions, batch_first=True, padding_value=-1)
    k = min(per_region, candidates.shape[1])
    sizes = torch.tensor([region.numel() for region in regions])
    slots = (torch.arange(k) < sizes[:, None]).flatten().nonzero().flatten()
    # The uniform control uses a repeatable, line-independent sample without replacement.
    random_scores = torch.rand(candidates.shape, generator=torch.Generator().manual_seed(42))
    uniform = random_scores.masked_fill(candidates < 0, -torch.inf).topk(k).indices.sort().values
    uniform = candidates.gather(1, uniform).flatten()[slots]
    return candidates, slots, uniform


def _line_maps(lines, rows, cols, device):
    """Rasterize segment coverage and endpoints onto the candidate patch grid."""
    padded = pad_sequence([line.to(device=device, dtype=torch.float32) for line in lines],
                          batch_first=True, padding_value=-2)
    endpoints = padded.reshape(*padded.shape[:2], 2, 2)
    steps = torch.linspace(0, 1, max(rows, cols) + 1, device=device)
    points = torch.lerp(endpoints[:, :, :1], endpoints[:, :, 1:], steps[:, None])

    def occupancy(xy):
        valid = ((xy >= 0) & (xy <= 1)).all(-1)
        x = (xy[..., 0] * cols).long().clamp(0, cols - 1)
        y = (xy[..., 1] * rows).long().clamp(0, rows - 1)
        indices = (y * cols + x).masked_fill(~valid, rows * cols)
        canvas = padded.new_zeros(len(lines), rows * cols + 1)
        canvas.scatter_(1, indices.flatten(1), 1.)
        return canvas[:, :-1].reshape(-1, rows, cols)

    return torch.stack((occupancy(points), occupancy(endpoints)), dim=1)


class RegionalPatchSelector(nn.Module):
    def __init__(self, divisions, per_region, mode, samples=8, sigma=0.1):
        super().__init__()
        if any(type(n) is not int or n < 1 for n in (divisions, per_region)):
            raise ValueError('Region divisions and patches per region must be positive integers')
        if mode not in ('learned', 'uniform'):
            raise ValueError("sparse_patch_selection must be 'learned' or 'uniform'")
        if type(samples) is not int or samples < 2 or samples % 2 or not (math.isfinite(sigma) and sigma > 0):
            raise ValueError('Use an even positive perturbation count and finite positive noise scale')
        self.divisions = divisions
        self.per_region = per_region
        self.samples = samples
        self.sigma = sigma
        self.scorer = (nn.Sequential(nn.Conv2d(5, 24, 3, padding=1), nn.GELU(),
                                     nn.Conv2d(24, 1, 3, padding=1)) if mode == 'learned' else None)

    def forward(self, image, lines, patches, rows, cols):
        candidates, slots, uniform = _region_layout(rows, cols, self.divisions, self.per_region)
        batch = torch.arange(len(image), device=image.device)[:, None]
        if self.scorer is None:
            indices = uniform.to(image.device).expand(len(image), -1)
            return patches[batch, indices], indices

        rgb = F.adaptive_avg_pool2d(image, (rows, cols))
        geometry = _line_maps(lines, rows, cols, image.device)
        scores = self.scorer(torch.cat((rgb, geometry), dim=1)).flatten(1).float()
        candidates, slots = candidates.to(image.device), slots.to(image.device)
        safe_indices = candidates.clamp_min(0)
        scores = scores[:, safe_indices].masked_fill(candidates < 0, -torch.inf)
        k = min(self.per_region, candidates.shape[-1])
        ranked = scores.topk(k).indices.sort().values
        indices = candidates.expand(len(image), -1, -1).gather(2, ranked).flatten(1)[:, slots]
        selected = patches[batch, indices]

        if self.training and torch.is_grad_enabled():
            # Forward is a hard gather. Backpropagate the Jacobian of Gaussian-smoothed
            # index-sorted top-k, estimated using antithetic score perturbations.
            with torch.no_grad():
                noise = torch.randn(*scores.shape[:2], self.samples // 2, scores.shape[2], device=image.device)
                noise = torch.cat((noise, -noise), dim=2)
                perturbed = scores.unsqueeze(2) + self.sigma * noise
                winners = perturbed.topk(k).indices.sort().values.transpose(2, 3)
            finite_scores = scores.masked_fill(candidates < 0, 0)
            # This term is zero in the forward pass. Its derivative supplies the
            # score gradient, while patch gradients flow only through the hard gather.
            delta = finite_scores - finite_scores.detach()
            direction = (delta.unsqueeze(2) * noise).sum(-1) / (self.samples * self.sigma)
            assignment = scores.new_zeros(*scores.shape[:2], k, scores.shape[-1])
            assignment.scatter_add_(-1, winners, direction.unsqueeze(2).expand_as(winners))
            surrogate = assignment.to(patches.dtype) @ patches.detach()[:, safe_indices]
            selected = selected + surrogate.flatten(1, 2)[:, slots]
        return selected, indices


def _restore_patch_grid(shallow, indices, deep):
    # CUDA autocast can accumulate the selected-token projections in FP32 while
    # the fallback grid is BF16. Scatter requires matching source and grid dtypes.
    return shallow.scatter(1, indices.unsqueeze(-1).expand_as(deep), deep.to(shallow.dtype))


class SparseDepthDetector(MoGeGTLineDepth):
    def __init__(self, base, *, divisions, per_region, mode, samples, sigma):
        super().__init__(base.backbone, base.encoder, base.depth_head)
        image_encoder = self.backbone.backbone.encoder
        self.fallback = nn.Sequential(nn.Linear(image_encoder.dim_features, 32), nn.GELU(),
                                      nn.Linear(32, image_encoder.out_channels))
        self.selector = RegionalPatchSelector(divisions, per_region, mode, samples, sigma)

    def forward(self, images, targets=None, *, lines2d=None):
        if lines2d is None:
            if targets is None or any('lines' not in t for t in targets):
                raise ValueError('Supply normalized lines2d or targets containing lines')
            lines2d = [t['lines'] for t in targets]
        if len(lines2d) != len(images) or any(t.ndim != 2 or t.shape[-1] != 4 for t in lines2d):
            raise ValueError('Expected one [N, 4] line tensor per image')

        moge = self.backbone.backbone
        image_encoder = moge.encoder
        vit = image_encoder.backbone
        aspect = images.shape[-1] / images.shape[-2]
        budget = self.backbone.token_budget(images.device)
        rows = max(1, round(math.sqrt(budget / aspect)))
        cols = max(1, round(math.sqrt(budget * aspect)))
        rgb = image_encoder.prepare_image(images, rows, cols)
        tokens = vit.prepare_tokens_with_masks(rgb)
        prefix_size = 1 + vit.num_register_tokens
        patches = tokens[:, prefix_size:]
        selected, indices = self.selector(images, lines2d, patches, rows, cols)
        compact = torch.cat((tokens[:, :prefix_size], selected), dim=1)
        layers = vit.intermediate_token_sequences(compact, image_encoder.intermediate_layers)

        # The pretrained pointwise projections only need to run at retained locations.
        projected = [
            projection(layer[:, prefix_size:].transpose(1, 2).unsqueeze(-1)).squeeze(-1).transpose(1, 2)
            for layer, projection in zip(layers, image_encoder.output_projections)
        ]
        deep = torch.stack(projected).sum(0)
        grid = _restore_patch_grid(self.fallback(patches), indices, deep)
        base = grid.transpose(1, 2).reshape(len(images), -1, rows, cols)
        pyramid = moge.neck_features(base, aspect, images.dtype)[::-1]
        return self.depth_head(self.encoder(pyramid), targets, lines2d=lines2d)


@MODULE_BUILD_FUNCS.registe_with_name(module_name='SparseDepthDetector')
def build_sparse_depth_detector(args):
    if args.backbone != 'mogev2bb':
        raise ValueError('SparseDepthDetector requires a MoGe DINOv2 backbone')
    base, post = build_moge_gt_line_depth(args)
    model = SparseDepthDetector(
        base, divisions=getattr(args, 'sparse_region_divisions', 8),
        per_region=getattr(args, 'sparse_patches_per_region', 4),
        mode=getattr(args, 'sparse_patch_selection', 'learned'),
        samples=getattr(args, 'sparse_selection_samples', 8), sigma=getattr(args, 'sparse_selection_sigma', 0.1),
    )
    return model, post
