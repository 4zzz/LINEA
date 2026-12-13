"""
Modified from D-FINE (https://github.com/Peterande/D-FINE)
Copyright (c) 2024 The D-FINE Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from RT-DETR (https://github.com/lyuwenyu/RT-DETR)
Copyright (c) 2023 lyuwenyu. All Rights Reserved.
"""

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from ..registry import MODULE_BUILD_FUNCS
from .attention_mechanism import MSDeformAttn, split_deformable_values
from .linea_head import AttnTransformerDecoderLayer, LINEAPostProcess, MLP
from .linea_utils import decode_line_depths, line_sine_embedding, unproject_line_endpoints


class DepthHead(nn.Module):
    """Estimate depth for supplied 2D segments on a multi-scale image feature pyramid."""

    def __init__(self, d_model=256, nhead=8, num_decoder_layers=6, dim_feedforward=2048,
                 dropout=0.0, activation="relu", dec_n_points=4, eval_idx=-1,
                 num_feature_levels=3, line_depth_parameterization='endpoints',
                 value_projection='per_layer'):
        super().__init__()
        if d_model % 4:
            raise ValueError('Endpoint sine encoding requires d_model divisible by 4')
        if num_decoder_layers < 1 or not -num_decoder_layers <= eval_idx < num_decoder_layers:
            raise ValueError('eval_idx must select one of the decoder layers')
        if num_feature_levels < 1:
            raise ValueError('DepthHead needs at least one feature level')
        if line_depth_parameterization not in ('endpoints', 'midpoint_inverse_depth_slope'):
            raise ValueError(f'Unknown line_depth_parameterization: {line_depth_parameterization!r}')
        if value_projection not in ('per_layer', 'shared', 'identity'):
            raise ValueError(f'Unknown depth_head_value_projection: {value_projection!r}')

        self.num_feature_levels = num_feature_levels
        self.eval_idx = eval_idx % num_decoder_layers
        self.line_depth_parameterization = line_depth_parameterization
        self.nhead = nhead
        self.value_projection = value_projection
        self.shared_value_proj = None
        if value_projection == 'shared':
            self.shared_value_proj = nn.Linear(d_model, d_model)
            nn.init.xavier_uniform_(self.shared_value_proj.weight)
            nn.init.zeros_(self.shared_value_proj.bias)
        self.query_embed = nn.Linear(4, d_model)
        self.position_embed = MLP(2 * d_model, d_model, d_model, 2)
        self.layers = nn.ModuleList([
            AttnTransformerDecoderLayer(
                MSDeformAttn(d_model, num_feature_levels, nhead, dec_n_points,
                             precomputed_values=value_projection != 'per_layer'),
                d_model=d_model, d_ffn=dim_feedforward, dropout=dropout,
                activation=activation, n_heads=nhead,
            )
            for _ in range(num_decoder_layers)
        ])
        self.depth_head = MLP(d_model, d_model, 2, 2)

    def forward(self, feat_levels, targets=None, *, lines2d=None):
        """Use targets[b]['lines'] or pass detector segments explicitly via lines2d.

        Each [N, 4] tensor contains (x1, y1, x2, y2) normalized by the width and
        height of the image canvas used by the features. A [B, N, 4] tensor also
        works. Feature levels have shape [B, d_model, H, W].

        Returns pred_lines [B, Q, 4], pred_line_depths [B, Q, 2], and boolean
        line_valid_mask [B, Q] in input order, padded to the largest line count Q.
        Providing camera_K and size=(H, W) in the targets also returns camera-space
        pred_lines3d [B, Q, 6]. Explicit detector lines take precedence over GT lines.
        """
        if len(feat_levels) != self.num_feature_levels:
            raise ValueError(f'Expected {self.num_feature_levels} feature levels')
        batch_size = feat_levels[0].shape[0]
        channels = self.query_embed.out_features
        if any(f.ndim != 4 or f.shape[:2] != (batch_size, channels) for f in feat_levels):
            raise ValueError('All feature levels must have shape [B, d_model, H, W]')
        if targets is not None and len(targets) != batch_size:
            raise ValueError('Expected one target dictionary per image')
        if lines2d is None:
            if targets is None:
                raise ValueError("Supply lines2d or targets containing 'lines'")
            lines2d = [t['lines'] for t in targets]
        if len(lines2d) != batch_size or any(line.ndim != 2 or line.shape[-1] != 4 for line in lines2d):
            raise ValueError('Expected one [N, 4] line tensor per image')

        device = feat_levels[0].device
        lines = lines2d if isinstance(lines2d, torch.Tensor) else pad_sequence(lines2d, batch_first=True)
        lines = lines.to(device=device, dtype=self.query_embed.weight.dtype)
        num_queries = lines.shape[1]
        lengths = torch.tensor([len(line) for line in lines2d], device=device)
        # Self-attention needs at least one visible key, even for an empty image.
        # Its dummy output is removed before returning predictions.
        if num_queries == 0:
            lines = F.pad(lines, (0, 0, 0, 1))
        slots = torch.arange(lines.shape[1], device=device)
        padding = slots >= lengths.clamp_min(1)[:, None]
        valid = slots[:num_queries] < lengths[:, None]

        spatial_shapes = [f.shape[-2:] for f in feat_levels]
        if self.value_projection == 'identity':
            memory = tuple(f.reshape(batch_size * self.nhead, channels // self.nhead, -1) for f in feat_levels)
        else:
            memory = torch.cat([f.flatten(2).transpose(1, 2) for f in feat_levels], dim=1)
            if self.shared_value_proj is not None:
                memory = split_deformable_values(self.shared_value_proj(memory), spatial_shapes, self.nhead)
        queries = self.query_embed(lines).transpose(0, 1)
        positions = self.position_embed(line_sine_embedding(lines, channels).to(lines.dtype)).transpose(0, 1)
        midpoints = (lines[..., :2] + lines[..., 2:]) * 0.5
        references = midpoints.transpose(0, 1).unsqueeze(2)  # [Q, B, 1, 2], shared across levels
        for index, layer in enumerate(self.layers):
            queries = layer(queries, positions, references, memory, spatial_shapes, query_padding_mask=padding)
            if not self.training and index == self.eval_idx:
                break

        raw = self.depth_head(queries.transpose(0, 1)[:, :num_queries])
        depths = decode_line_depths(raw, self.line_depth_parameterization).masked_fill(~valid[..., None], 0)
        lines = lines[:, :num_queries]
        out = {'pred_lines': lines, 'pred_line_depths': depths, 'line_valid_mask': valid}
        if targets is not None and any('camera_K' in t for t in targets):
            if not all('camera_K' in t and 'size' in t for t in targets):
                raise ValueError('Camera-space predictions require camera_K and size for every image')
            with torch.autocast(device_type=device.type, enabled=False):
                out['pred_lines3d'] = unproject_line_endpoints(lines.float(), depths.float(), targets)
        return out


def build_head(args):
    head = DepthHead(
        d_model=args.hidden_dim, nhead=args.nheads, num_decoder_layers=args.dec_layers,
        dim_feedforward=args.dim_feedforward, dropout=args.dropout, activation=args.transformer_activation,
        num_feature_levels=args.num_feature_levels, dec_n_points=args.dec_n_points,
        eval_idx=getattr(args, 'eval_idx', -1),
        line_depth_parameterization=getattr(args, 'line_depth_parameterization', 'endpoints'),
        value_projection=getattr(args, 'depth_head_value_projection', 'per_layer'),
    )
    if getattr(args, 'line_branch_gradient_checkpointing', False):
        from ..moge.utils.checkpointing import wrap_module_with_gradient_checkpointing
        for layer in head.layers:
            wrap_module_with_gradient_checkpointing(layer)
    return head


class MoGeGTLineDepth(nn.Module):
    """Lift supplied image segments using MoGe's UV-conditioned feature pyramid."""

    def __init__(self, backbone, encoder, depth_head):
        super().__init__()
        self.backbone = backbone
        self.encoder = encoder
        self.depth_head = depth_head

    def forward(self, images, targets=None, *, lines2d=None):
        if lines2d is None and (targets is None or any('lines' not in t for t in targets)):
            raise ValueError("MoGeGTLineDepth requires targets with 'lines' or explicit normalized lines2d")
        # MoGeV2BB returns the neck outputs ordered from finest to coarsest.
        pyramid = self.backbone(images)['feat_maps']
        return self.depth_head(self.encoder(pyramid), targets, lines2d=lines2d)

    def deploy(self):
        return self.eval()


@MODULE_BUILD_FUNCS.registe_with_name(module_name='MoGeGTLineDepth')
def build_moge_gt_line_depth(args):
    from .hybrid_encoder import build_feature_encoder
    from .mogev2_backbone import build_mogev2_backbone

    if args.num_feature_levels != 3 or not args.mogev2bb_use_neck:
        raise ValueError('MoGeGTLineDepth requires a three-level MoGe neck')
    if any(getattr(args, f'mogev2bb_use_{name}_head', False) for name in ('points', 'mask', 'normal', 'scale')):
        raise ValueError('MoGeGTLineDepth uses only the sparse line-depth head')
    backbone = build_mogev2_backbone(args)
    channels = tuple(backbone.backbone.neck.out_channels)[::-1]
    if len(channels) != 3 or tuple(args.in_channels_encoder) != channels:
        raise ValueError(f'Set in_channels_encoder to the three fine-to-coarse neck widths {channels}')
    return MoGeGTLineDepth(backbone, build_feature_encoder(args), build_head(args)), LINEAPostProcess()
