"""Separate line features and dense-reference endpoint depth for joint LINEA."""

import torch
import torch.nn.functional as F
from torch import nn

from .joint_geometry import _extent


class LineFeatureNeck(nn.Module):
    """Build three LINEA feature levels from the shared DINO token grid."""

    def __init__(self, encoder_channels, neck_channels, decoder_channels):
        super().__init__()
        self.stem = nn.Conv2d(encoder_channels, neck_channels, 1, bias=False)
        self.levels = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(neck_channels, neck_channels, 3, padding=1, bias=False),
                nn.Conv2d(neck_channels, decoder_channels, 1, bias=False)
                if neck_channels != decoder_channels else nn.Identity(),
                nn.GroupNorm(32, decoder_channels),
                nn.SiLU(),
            )
            for _ in range(3)
        ])

    def forward(self, features):
        if isinstance(features, (list, tuple)):
            features, = features  # LINEA backbones return their feature maps as a sequence.
        base = self.stem(features)
        height, width = base.shape[-2:]
        return [
            block(F.interpolate(base, (height * scale, width * scale),
                                mode='bilinear', align_corners=False) if scale > 1 else base)
            for scale, block in zip((4, 2, 1), self.levels)
        ]


class EndpointDepthHead(nn.Module):
    """Correct sampled MoGe Z using local features and the final line query."""

    def __init__(self, query_channels, neck_channels, feature_indices, *, feature_source='moge_neck'):
        super().__init__()
        self.feature_source = feature_source
        self.feature_indices = tuple(feature_indices)
        feature_channels = sum(neck_channels[index] for index in self.feature_indices)
        self.correction = nn.Sequential(
            nn.Linear(query_channels + 2 * feature_channels + 1, query_channels),
            nn.GELU(),
            nn.Linear(query_channels, 1),
        )
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    @staticmethod
    def _sample(features, grid):
        # Grids have shape [B, Q, 2 * samples_per_endpoint, 2].
        return F.grid_sample(features.float(), grid, mode='bilinear',
                             padding_mode='border', align_corners=False).permute(0, 2, 3, 1)

    def forward(self, queries, lines, neck_features, depth, targets):
        # The dense baseline and the location of each sample are fixed for the
        # 3D loss. Only samples taken from the trainable line pyramid carry gradients.
        depth = depth.detach()
        with torch.autocast(device_type=depth.device.type, enabled=False):
            height, width = depth.shape[-2:]
            canvas = depth.new_tensor((width, height))
            extent = [_extent(target, height, width) for target in targets]
            last_pixel = depth.new_tensor([(w - 1, h - 1) for h, w in extent])[:, None, None, :]
            # LINEA normalizes integer-center pixel coordinates by canvas size.
            # Sample inside each image's content even for proposals in padding.
            pixels = lines.detach().reshape(*lines.shape[:-1], 2, 2).float() * canvas
            pixels = torch.minimum(pixels.clamp_min(0), last_pixel)
            centers = (pixels + 0.5) * (2 / canvas) - 1
            base_depth = self._sample(depth[:, None], centers).squeeze(-1).clamp_min(1e-6)

            lower = 1 / canvas - 1
            upper = (last_pixel + 0.5) * (2 / canvas) - 1
            offsets = depth.new_tensor(((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)))
            context = [queries.detach().float()[:, :, None, :].expand(-1, -1, 2, -1),
                       base_depth.log().unsqueeze(-1)]
            for index in self.feature_indices:
                features = neck_features[index]
                if self.feature_source == 'moge_neck':
                    features = features.detach()
                feature_h, feature_w = features.shape[-2:]
                step = depth.new_tensor((2 / feature_w, 2 / feature_h))
                grid = centers.unsqueeze(-2) + offsets * step
                grid = torch.minimum(torch.maximum(grid, lower), upper.unsqueeze(-2))
                neighbors = self._sample(features, grid.flatten(2, 3)).unflatten(2, (2, len(offsets)))
                context.extend((neighbors[..., 0, :], neighbors[..., 1:, :].mean(dim=-2)))

        inputs = torch.cat(context, dim=-1).to(self.correction[0].weight.dtype)
        log_correction = self.correction(inputs).squeeze(-1).float()
        return base_depth * log_correction.exp(), base_depth


class LineScaleHead(nn.Module):
    """Predict one log multiplier that puts the sparse lines in dense depth units."""

    def __init__(self, feature_channels):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(feature_channels + 1, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        nn.init.zeros_(self.projection[-1].weight)
        nn.init.zeros_(self.projection[-1].bias)

    def forward(self, features, lines3d, logits, dense_depth):
        with torch.no_grad(), torch.autocast(device_type=features.device.type, enabled=False):
            pooled = features.float().mean(dim=(-2, -1))
            # A confidence-weighted sparse depth summary and the dense geometric
            # mean give the regressor a cue about their relative magnitudes.
            line_scores = logits[..., 0].float().sigmoid()
            line_log_depth = lines3d[..., 2::3].float().clamp_min(1e-6).log().mean(dim=-1)
            sparse_log_depth = (
                (line_scores * line_log_depth).sum(dim=-1) / line_scores.sum(dim=-1).clamp_min(1e-6)
            )
            dense_depth = dense_depth.float()
            valid = dense_depth > 0
            dense_log_depth = (
                dense_depth.clamp_min(1e-6).log().masked_fill(~valid, 0).sum(dim=(-2, -1))
                / valid.sum(dim=(-2, -1)).clamp_min(1)
            )
            inputs = torch.cat((pooled, (dense_log_depth - sparse_log_depth)[:, None]), dim=1)

        return self.projection(inputs.to(self.projection[0].weight.dtype)).squeeze(-1).float()
