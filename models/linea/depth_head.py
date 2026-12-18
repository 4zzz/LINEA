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
from .attention_mechanism import MSDeformAttn, MSDeformLineAttn, split_deformable_values
from .linea_head import AttnTransformerDecoderLayer, LINEAPostProcess, MLP
from .linea_utils import decode_line_depths, line_sine_embedding, unproject_line_endpoints


def _centered_log_depths(raw, valid):
    """Decode relative camera Z with geometric mean one over each image's valid endpoints."""
    logits = raw.float()
    if logits.shape[1] == 0:
        return logits
    valid = valid.unsqueeze(-1)
    count = (2 * valid.sum(dim=1, keepdim=True)).clamp_min(1)
    mean = logits.masked_fill(~valid, 0).sum(dim=(1, 2), keepdim=True) / count
    centered = (logits - mean).masked_fill(~valid, 0)
    # Only compress extreme log ranges. A common factor preserves the zero mean
    # while keeping exp and downstream XYZ arithmetic in float32 range.
    radius = centered.abs().amax(dim=(1, 2), keepdim=True)
    return (centered / (radius / 30).clamp_min(1)).exp().masked_fill(~valid, 0)


class _DepthLineAttention(MSDeformLineAttn):
    """Use LINEA's sampling ratios with the depth decoder's usual projections."""

    def __init__(self, d_model, n_levels, n_heads, n_points, *, precomputed_values):
        counts = [n_points] * n_levels if isinstance(n_points, int) else list(n_points)
        if len(counts) != n_levels or any(type(n) is not int or n < 1 for n in counts):
            raise ValueError('n_points must specify a positive integer for each feature level')
        super().__init__(d_model, n_levels, n_heads, counts)
        self.value_proj = None if precomputed_values else nn.Linear(d_model, d_model)
        self.output_proj = nn.Linear(d_model, d_model)
        for projection in (self.value_proj, self.output_proj):
            if projection is not None:
                nn.init.xavier_uniform_(projection.weight)
                nn.init.zeros_(projection.bias)

    def forward(self, query, reference_points, value, value_spatial_shapes):
        if self.value_proj is not None:
            value = split_deformable_values(self.value_proj(value), value_spatial_shapes, self.n_heads)
        return self.output_proj(super().forward(query, reference_points, value, value_spatial_shapes))


class DepthHead(nn.Module):
    """Estimate depth for supplied 2D segments on a multi-scale image feature pyramid."""

    def __init__(self, d_model=256, nhead=8, num_decoder_layers=6, dim_feedforward=2048,
                 dropout=0.0, activation="relu", dec_n_points=4, eval_idx=-1,
                 num_feature_levels=3, line_depth_parameterization='endpoints',
                 value_projection='per_layer', query_init='coordinates', aux_loss=False,
                 iterative_refinement=False, cross_attention='deformable'):
        super().__init__()
        if d_model % 4:
            raise ValueError('Endpoint sine encoding requires d_model divisible by 4')
        if num_decoder_layers < 1 or not -num_decoder_layers <= eval_idx < num_decoder_layers:
            raise ValueError('eval_idx must select one of the decoder layers')
        if num_feature_levels < 1:
            raise ValueError('DepthHead needs at least one feature level')
        if line_depth_parameterization not in ('endpoints', 'centered_log_endpoints', 'midpoint_inverse_depth_slope'):
            raise ValueError(f'Unknown line_depth_parameterization: {line_depth_parameterization!r}')
        if query_init not in ('coordinates', 'endpoint_midpoint_features'):
            raise ValueError(f'Unknown depth_head_query_init: {query_init!r}')
        if value_projection not in ('per_layer', 'shared', 'identity'):
            raise ValueError(f'Unknown depth_head_value_projection: {value_projection!r}')
        if cross_attention not in ('deformable', 'linear'):
            raise ValueError(f'Unknown depth_head_cross_attention: {cross_attention!r}')

        self.cross_attention = cross_attention
        attention_cls = _DepthLineAttention if cross_attention == 'linear' else MSDeformAttn
        self.num_feature_levels = num_feature_levels
        self.eval_idx = eval_idx % num_decoder_layers
        self.aux_loss = aux_loss
        self.iterative_refinement = iterative_refinement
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
                attention_cls(d_model, num_feature_levels, nhead, dec_n_points,
                              precomputed_values=value_projection != 'per_layer'),
                d_model=d_model, d_ffn=dim_feedforward, dropout=dropout,
                activation=activation, n_heads=nhead,
            )
            for _ in range(num_decoder_layers)
        ])
        depth_input_dim = d_model + 2 if iterative_refinement else d_model
        self.depth_head = MLP(depth_input_dim, d_model, 2, 2)
        self.appearance_embed = (MLP(3 * d_model, d_model, d_model, 2)
                                 if query_init == 'endpoint_midpoint_features' else None)

    def forward(self, feat_levels, targets=None, *, lines2d=None):
        """Use targets[b]['lines'] or pass detector segments explicitly via lines2d.

        Each [N, 4] tensor contains (x1, y1, x2, y2) normalized by the width and
        height of the image canvas used by the features. A [B, N, 4] tensor also
        works. Feature levels have shape [B, d_model, H, W].

        Returns pred_lines [B, Q, 4], pred_line_depths [B, Q, 2], and boolean
        line_valid_mask [B, Q] in input order, padded to the largest line count Q.
        Providing camera_K and size=(H, W) in the targets also returns camera-space
        pred_lines3d [B, Q, 6]. Explicit detector lines take precedence over GT lines.
        With aux_loss enabled, training also returns one prediction dictionary per
        intermediate layer in aux_outputs, using the same depth MLP at every layer.
        Iterative refinement adds a correction to the previous detached pair of
        logits. The decoder query itself remains connected across layers.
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
        midpoints = (lines[..., :2] + lines[..., 2:]) * 0.5
        queries = self.query_embed(lines)
        if self.appearance_embed is not None:
            # [B,Q,3,2], in the same normalized canvas coordinates as cross-attention.
            locations = torch.stack((lines[..., :2], midpoints, lines[..., 2:]), dim=2)
            finest = feat_levels[0]
            if finest.dtype in (torch.float16, torch.bfloat16):
                finest = finest.float()
            samples = F.grid_sample(finest, (2 * locations - 1).to(finest.dtype),
                                    mode='bilinear', padding_mode='border', align_corners=False)
            appearance = samples.permute(0, 2, 3, 1).flatten(2)  # [B,Q,3*C]
            queries = queries + self.appearance_embed(appearance.to(queries.dtype))
        queries = queries.transpose(0, 1)
        positions = self.position_embed(line_sine_embedding(lines, channels).to(lines.dtype)).transpose(0, 1)
        # LINEA learns scalar offsets along the supplied line. Deformable attention
        # learns free 2D offsets from its midpoint. Both share references across levels.
        references = lines if self.cross_attention == 'linear' else midpoints
        references = references.transpose(0, 1).unsqueeze(2)  # [Q, B, 1, 4 or 2]
        lines = lines[:, :num_queries]
        aux_outputs = []
        return_aux = self.training and self.aux_loss
        last_layer = len(self.layers) - 1 if self.training else self.eval_idx
        if self.iterative_refinement:
            state = lines.new_zeros((*valid.shape, 2), dtype=torch.float32)
        for index, layer in enumerate(self.layers):
            queries = layer(queries, positions, references, memory, spatial_shapes, query_padding_mask=padding)
            if index != last_layer and not (self.iterative_refinement or return_aux):
                continue
            features = queries.transpose(0, 1)[:, :num_queries]
            if self.iterative_refinement:
                # Refine in unconstrained parameter space, before softplus, exp or
                # the slope bound. Accumulate in FP32 even under mixed precision.
                previous = state.detach()
                update = self.depth_head(torch.cat((features, previous.to(features.dtype)), dim=-1))
                state = previous + update.float()
            else:
                state = self.depth_head(features)
            if index == last_layer:
                break
            if return_aux:
                aux_outputs.append(self._predict(state, lines, valid, targets))

        out = self._predict(state, lines, valid, targets)
        if aux_outputs:
            out['aux_outputs'] = aux_outputs
        return out

    def _predict(self, raw, lines, valid, targets):
        if self.line_depth_parameterization == 'centered_log_endpoints':
            depths = _centered_log_depths(raw, valid)
        else:
            depths = decode_line_depths(raw, self.line_depth_parameterization).masked_fill(~valid[..., None], 0)
        out = {'pred_lines': lines, 'pred_line_depths': depths, 'line_valid_mask': valid}
        if targets is not None and any('camera_K' in t for t in targets):
            if not all('camera_K' in t and 'size' in t for t in targets):
                raise ValueError('Camera-space predictions require camera_K and size for every image')
            with torch.autocast(device_type=lines.device.type, enabled=False):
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
        cross_attention=getattr(args, 'depth_head_cross_attention', 'deformable'),
        query_init=getattr(args, 'depth_head_query_init', 'coordinates'),
        aux_loss=getattr(args, 'aux_loss', False),
        iterative_refinement=getattr(args, 'depth_head_iterative_refinement', False),
    )
    if getattr(args, 'line_branch_gradient_checkpointing', False):
        from ..moge.utils.checkpointing import wrap_module_with_gradient_checkpointing
        for layer in head.layers:
            wrap_module_with_gradient_checkpointing(layer)
    return head


class MoGeGTLineDepth(nn.Module):
    """Lift supplied image segments using a fine-to-coarse image feature pyramid."""

    def __init__(self, backbone, encoder, depth_head):
        super().__init__()
        self.backbone = backbone
        self.encoder = encoder
        self.depth_head = depth_head

    def forward(self, images, targets=None, *, lines2d=None):
        if lines2d is None and (targets is None or any('lines' not in t for t in targets)):
            raise ValueError("MoGeGTLineDepth requires targets with 'lines' or explicit normalized lines2d")
        pyramid = self.backbone(images)['feat_maps']
        return self.depth_head(self.encoder(pyramid), targets, lines2d=lines2d)

    def deploy(self):
        return self.eval()


@MODULE_BUILD_FUNCS.registe_with_name(module_name='MoGeGTLineDepth')
def build_moge_gt_line_depth(args):
    from .hybrid_encoder import build_feature_encoder

    name = getattr(args, 'backbone', 'mogev2bb')
    if name == 'midas_swin2_base_384':
        from .midas_swin_backbone import MidasSwinBackbone
        if not args.mono3d_do_not_normalize_images:
            raise ValueError('MiDaS expects RGB in [0,1]. Set mono3d_do_not_normalize_images=True')
        backbone = MidasSwinBackbone(
            pretrained=getattr(args, 'midas_pretrained', True),
            checkpoint=getattr(args, 'midas_checkpoint', None),
            gradient_checkpointing=getattr(args, 'midas_gradient_checkpointing', False),
            input_pixels=getattr(args, 'midas_input_pixels', None),
        )
        channels = backbone.out_channels
    elif name == 'mogev2bb':
        from .mogev2_backbone import build_mogev2_backbone
        if not args.mogev2bb_use_neck:
            raise ValueError('MoGeGTLineDepth requires a three-level MoGe neck')
        if any(getattr(args, f'mogev2bb_use_{name}_head', False) for name in ('points', 'mask', 'normal', 'scale')):
            raise ValueError('MoGeGTLineDepth uses only the sparse line-depth head')
        backbone = build_mogev2_backbone(args)
        channels = tuple(backbone.backbone.neck.out_channels)[::-1]
    else:
        raise ValueError(f'Unsupported supplied-line depth backbone {name!r}')
    if args.num_feature_levels != 3 or len(channels) != 3 or tuple(args.in_channels_encoder) != channels:
        raise ValueError(f'Set num_feature_levels=3 and in_channels_encoder={channels}')
    return MoGeGTLineDepth(backbone, build_feature_encoder(args), build_head(args)), LINEAPostProcess()
