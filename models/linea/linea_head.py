"""
Modified from D-FINE (https://github.com/Peterande/D-FINE)
Copyright (c) 2024 The D-FINE Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from RT-DETR (https://github.com/lyuwenyu/RT-DETR)
Copyright (c) 2023 lyuwenyu. All Rights Reserved.
"""

import copy
import math
from typing import Optional
from collections import OrderedDict

import torch 
from torch import nn, Tensor
import torch.nn.functional as F 
import torch.nn.init as init 

from .dn_components import prepare_for_cdn
from .attention_mechanism import MSDeformAttn, MSDeformLineAttn
from .linea_utils import weighting_function, distance2bbox, inverse_sigmoid, get_activation

class MLP(nn.Module):
    """ Very simple multi-layer perceptron (also called FFN)"""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x

def _get_clones(module, N, layer_share=False):
    if layer_share:
        return nn.ModuleList([module for i in range(N)])
    else:
        return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


class AttnTransformerDecoderLayer(nn.Module):
    def __init__(self, cross_attn, d_model=256, d_ffn=1024,
                 dropout=0.1, activation="relu",
                 n_levels=4, n_heads=8, n_points=4,
                 ):
        super().__init__()
        # cross attention
        self.cross_attn = cross_attn
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        # self attention
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)

        # ffn
        self.linear1 = nn.Linear(d_model, d_ffn)
        self.activation = get_activation(activation)
        self.dropout3 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ffn, d_model)
        self.dropout4 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(d_model)

    def rm_self_attn_modules(self):
        self.self_attn = None
        self.dropout2 = None
        self.norm2 = None

    @staticmethod
    def with_pos_embed(tensor, pos):
        return tensor if pos is None else tensor + pos

    def forward(self,
                # for tgt
                tgt: Optional[Tensor],  # nq, bs, d_model
                tgt_query_pos: Optional[Tensor] = None, # pos for query. MLP(Sine(pos))
                tgt_reference_points: Optional[Tensor] = None, # nq, bs, 4

                # for memory
                memory: Optional[Tensor] = None, # hw, bs, d_modelmemory_spatial_shapes: Optional[Tensor] = None, # bs, num_levels, 2
                memory_spatial_shapes: Optional[Tensor] = None, # bs, num_levels, 2

                # sa
                self_attn_mask: Optional[Tensor] = None, # mask used for self-attention
            ):
        # self attention
        q = k = self.with_pos_embed(tgt, tgt_query_pos)
        tgt2 = self.self_attn(q, k, tgt, attn_mask=self_attn_mask, need_weights=False)[0]
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)

        # cross attention
        tgt2 = self.cross_attn(self.with_pos_embed(tgt, tgt_query_pos).transpose(0, 1),
                               tgt_reference_points.transpose(0, 1),
                               memory,
                               memory_spatial_shapes, 
                               ).transpose(0, 1)
        tgt = tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)

        # feed forward network
        tgt2 = self.linear2(self.dropout3(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout4(tgt2)
        tgt = self.norm3(tgt)

        return tgt


class Integral(nn.Module):
    """
    A static layer that calculates integral results from a distribution.

    This layer computes the target location using the formula: `sum{Pr(n) * W(n)}`,
    where Pr(n) is the softmax probability vector representing the discrete
    distribution, and W(n) is the non-uniform Weighting Function.

    Args:
        reg_max (int): Max number of the discrete bins. Default is 32.
                       It can be adjusted based on the dataset or task requirements.
    """

    def __init__(self, reg_max=32):
        super(Integral, self).__init__()
        self.reg_max = reg_max

    def forward(self, x, project):
        shape = x.shape
        x = F.softmax(x.reshape(-1, self.reg_max + 1), dim=1)
        x = F.linear(x, project.to(x.device)).reshape(-1, 4)
        return x.reshape(list(shape[:-1]) + [-1])


class LQE(nn.Module):
    def __init__(self, k, hidden_dim, num_layers, reg_max):
        super(LQE, self).__init__()
        self.k = k
        self.reg_max = reg_max
        self.reg_conf = MLP(4 * (k + 1), hidden_dim, 1, num_layers)
        init.constant_(self.reg_conf.layers[-1].bias, 0)
        init.constant_(self.reg_conf.layers[-1].weight, 0)

    def forward(self, scores, offset_logits):
        B, L, _ = offset_logits.size()
        prob = F.softmax(offset_logits.reshape(B, L, 4, self.reg_max+1), dim=-1)
        prob_topk, _ = prob.topk(self.k, dim=-1)
        stat = torch.cat([prob_topk, prob_topk.mean(dim=-1, keepdim=True)], dim=-1)
        quality_score = self.reg_conf(stat.reshape(B, L, -1))
        return scores + quality_score


class LINEATransformerDecoder(nn.Module):
    def __init__(
        self, 
        decoder_layer, 
        num_layers, 
        d_model=256, 
        query_dim=4, 
        aux_loss=False,
        eval_idx=5,
        # from D-FINE
        reg_max=32,
        reg_scale=4,
        depth_attention=None,
        line_depth_parameterization='endpoints',
        slope_head='depth_shared',
        slope_features='depth',
        ):
        super().__init__()

        self.aux_loss = aux_loss
        self.depth_attention = depth_attention
        self.line_depth_parameterization = line_depth_parameterization
        self.slope_features = slope_features

        if num_layers > 0:
            self.layers = _get_clones(decoder_layer, num_layers)
        else:
            self.layers = []
        self.num_layers = num_layers
        # self.norm = norm
        self.query_dim = query_dim
        
        self.ref_point_head = MLP(query_dim // 2 * d_model, d_model, d_model, 2)

        self.reg_max = reg_max
        self.up = nn.Parameter(torch.tensor([0.5]), requires_grad=False)
        self.reg_scale = nn.Parameter(torch.tensor([reg_scale]), requires_grad=False)
        self.d_model = d_model

        # prediction layers
        _class_embed = nn.Linear(d_model, 2)
        _enc_bbox_embed = MLP(d_model, d_model, 4, 3)
        # init the two embed layers
        prior_prob = 0.01
        bias_value = -math.log((1 - prior_prob) / prior_prob)
        _class_embed.bias.data = torch.ones(2) * bias_value
        nn.init.constant_(_enc_bbox_embed.layers[-1].weight.data, 0)
        nn.init.constant_(_enc_bbox_embed.layers[-1].bias.data, 0)

        _bbox_embed = MLP(d_model, d_model, 4 * (self.reg_max + 1), 3)

        self.bbox_embed = nn.ModuleList([copy.deepcopy(_bbox_embed) for i in range(num_layers)])
        self.class_embed = nn.ModuleList([copy.deepcopy(_class_embed) for i in range(num_layers)])
        self.lqe_layers = nn.ModuleList([copy.deepcopy(LQE(4, 64, 2, reg_max)) for _ in range(num_layers)])
        self.integral = Integral(self.reg_max)
        
        if line_depth_parameterization not in ('endpoints', 'midpoint_inverse_depth_slope'):
            raise ValueError(f'Unknown line_depth_parameterization: {line_depth_parameterization!r}')
        if depth_attention is None and line_depth_parameterization != 'endpoints':
            raise ValueError('midpoint_inverse_depth_slope requires line_depth_attention=True')
        if slope_head not in ('depth_shared', 'separate'):
            raise ValueError(f'Unknown slope_head: {slope_head!r}')
        if slope_features not in ('depth', 'line'):
            raise ValueError(f'Unknown slope_features: {slope_features!r}')
        if line_depth_parameterization == 'endpoints' and (slope_head, slope_features) != ('depth_shared', 'depth'):
            raise ValueError('Slope options require line_depth_parameterization=midpoint_inverse_depth_slope')
        self.slope_head = None
        if depth_attention is not None:
            self.depth_norm = nn.LayerNorm(d_model)
            if slope_head == 'separate':
                # Two half-width heads keep the parameter count close to the shared MLP.
                self.depth_head = MLP(d_model, d_model // 2, 1, 2)
                self.slope_head = MLP(d_model, d_model // 2, 1, 2)
            else:
                self.depth_head = MLP(d_model, d_model, 2, 2)

        # inference
        self.eval_idx = eval_idx

    def sine_embedding(self, tensor, hidden_dim):
        hidden_dim_ = hidden_dim // 2
        scale = 2 * math.pi
        dim_t = torch.arange(hidden_dim_, dtype=torch.float32, device=tensor.device)
        dim_t = 10000 ** (2 * (dim_t // 2) / hidden_dim_)
        x_embed = tensor[:, :, 0] * scale
        y_embed = tensor[:, :, 1] * scale
        pos_x = x_embed[:, :, None] / dim_t
        pos_y = y_embed[:, :, None] / dim_t
        pos_x = torch.stack((pos_x[:, :, 0::2].sin(), pos_x[:, :, 1::2].cos()), dim=3).flatten(2)
        pos_y = torch.stack((pos_y[:, :, 0::2].sin(), pos_y[:, :, 1::2].cos()), dim=3).flatten(2)

        w_embed = tensor[:, :, 2] * scale
        pos_w = w_embed[:, :, None] / dim_t
        pos_w = torch.stack((pos_w[:, :, 0::2].sin(), pos_w[:, :, 1::2].cos()), dim=3).flatten(2)

        h_embed = tensor[:, :, 3] * scale
        pos_h = h_embed[:, :, None] / dim_t
        pos_h = torch.stack((pos_h[:, :, 0::2].sin(), pos_h[:, :, 1::2].cos()), dim=3).flatten(2)

        pos = torch.cat((pos_y, pos_x, pos_w, pos_h), dim=2)
        return pos

    def convert_to_deploy(self):
        self.project = weighting_function(self.reg_max, self.up, self.reg_scale, deploy=True)

    def _decode_line_depths(self, raw):
        if self.line_depth_parameterization == 'endpoints':
            return F.softplus(raw) + 1e-3

        # Use FP32 under AMP so the slope bound stays strictly below one in BF16.
        if raw.dtype in (torch.float16, torch.bfloat16):
            raw = raw.float()
        mid_logit, slope_logit = raw.unbind(dim=-1)
        z_mid = F.softplus(mid_logit) + 1e-3
        slope = 0.999 * slope_logit.tanh()
        # At image coordinate t along the segment, 1/z(t) = (1 + t*slope)/z_mid.
        # The two endpoints correspond to t=-1 and t=+1.
        return torch.stack((z_mid / (1 - slope), z_mid / (1 + slope)), dim=-1)

    def forward(self, 
        tgt,
        memory,
        tgt_mask: Optional[Tensor] = None,
        refpoints_unsigmoid: Optional[Tensor] = None, # num_queries, bs, 2
        # for memory
        spatial_shapes: Optional[Tensor] = None, # bs, num_levels, 2
        depth_memory: Optional[Tensor] = None,  # batch, sum(H * W), d_model
        ):
        """
        Input:
            - tgt: nq, bs, d_model
            - memory: hw, bs, d_model
            - pos: hw, bs, d_model
            - initial_line_proposals_detached: nq, bs, 2/4
        """
        
        initial_line_queries = tgt
        initial_line_queries_mask = tgt_mask
        initial_line_proposals_detached = refpoints_unsigmoid

        dec_out_bboxes = []
        dec_out_logits = []

        if not hasattr(self, 'project'):
            project = weighting_function(self.reg_max, self.up, self.reg_scale)
        else:
            project = self.project

        output = initial_line_queries
        output_prev_detach = 0
        previous_offset_logits = 0

        lines_sigmoid = initial_line_proposals_detached.sigmoid()
        lines_sigmoid_start = lines_sigmoid
        for layer_id, layer in enumerate(self.layers):
            query_sine_embed = self.sine_embedding(lines_sigmoid, self.d_model) # nq, bs, 256*2
            query_pos = self.ref_point_head(query_sine_embed) # nq, bs, 256

            output = layer(
                tgt = output,
                tgt_query_pos = query_pos,
                tgt_reference_points = lines_sigmoid[:, :, None],  # nq, bs, nlevel, 4
                memory = memory,
                memory_spatial_shapes = spatial_shapes,
                self_attn_mask = initial_line_queries_mask,
            )

            offset_logits = self.bbox_embed[layer_id](output + output_prev_detach) + previous_offset_logits
            inter_ref_bbox = distance2bbox(lines_sigmoid_start, self.integral(offset_logits, project), self.reg_scale) 

            if self.training or layer_id == self.eval_idx:
                scores = self.class_embed[layer_id](output)
                scores = self.lqe_layers[layer_id](scores, offset_logits)
                dec_out_logits.append(scores)
                dec_out_bboxes.append(inter_ref_bbox)
                line_features = output.transpose(0, 1)  # [batch, queries, d_model]

            previous_offset_logits = offset_logits
            if self.training:
                lines_sigmoid = inter_ref_bbox.detach()
                output_prev_detach = output.detach()
            else:
                lines_sigmoid = inter_ref_bbox
                output_prev_detach = output

        out_coords = torch.stack(dec_out_bboxes).permute(0, 2, 1, 3)
        out_class = torch.stack(dec_out_logits).permute(0, 2, 1, 3)

        if self.depth_attention is None:
            return out_coords, out_class

        final_lines = out_coords[-1]  # [B, Q, 4], already in normalized image coordinates
        line_pos = self.sine_embedding(final_lines, self.d_model)
        depth_queries = line_features + self.ref_point_head(line_pos)  # [B, Q, C]
        midpoints = 0.5 * (final_lines[..., :2] + final_lines[..., 2:])

        context = self.depth_attention(
            depth_queries, midpoints.unsqueeze(2), depth_memory, spatial_shapes,
        )

        depth_features = self.depth_norm(depth_queries + context)
        raw = self.depth_head(depth_features)
        if self.slope_head is not None:
            slope_input = line_features if self.slope_features == 'line' else depth_features
            raw = torch.cat((raw, self.slope_head(slope_input)), dim=-1)
        elif self.slope_features == 'line':
            # Share the MLP weights, reading each output from its own feature source.
            raw = torch.cat((raw[..., :1], self.depth_head(line_features)[..., 1:]), dim=-1)
        pred_line_depths = self._decode_line_depths(raw)
        return out_coords, out_class, pred_line_depths

class LINEAHead(nn.Module):
    def __init__(
        self,
        feat_strides=[8, 16, 32],
        d_model=256, 
        num_classes=2,
        nhead=8, 
        num_queries=300, 
        num_decoder_layers=6, 
        dim_feedforward=2048, 
        dropout=0.0,
        activation="relu", 
        query_dim=4,
        aux_loss=False,
        # for deformable encoder
        num_feature_levels=1,
        dec_n_points=4,
        # from D-FINE
        reg_max=32,
        reg_scale=4,
        # denoising
        dn_number=100,
        dn_label_noise_ratio=0.5,
        dn_line_noise_scale=0.5,
        # for inference
        eval_spatial_size=None,
        eval_idx=5,
        line_depth_parameterization='endpoints',
        slope_head='depth_shared',
        slope_features='depth',
        supervise_final_dn_depth=False,
        estimate_3d=False,
        ):
        super().__init__()

        # init learnable queries
        self.tgt_embed = nn.Embedding(num_queries, d_model)
        nn.init.normal_(self.tgt_embed.weight.data)

        # line segment detection parameters
        self.num_classes = num_classes
        self.num_queries = num_queries
        self.supervise_final_dn_depth = supervise_final_dn_depth

        # anchor selection at the output of encoder
        self.enc_output = nn.Linear(d_model, d_model)
        self.enc_output_norm = nn.LayerNorm(d_model) 
        self._reset_parameters()

        # prediction layers
        _class_embed = nn.Linear(d_model, num_classes)
        _bbox_embed = MLP(d_model, d_model, 4, 3)

        # init the two embed layers
        prior_prob = 0.01
        bias_value = -math.log((1 - prior_prob) / prior_prob)
        _class_embed.bias.data = torch.ones(2) * bias_value
        nn.init.constant_(_bbox_embed.layers[-1].weight.data, 0)
        nn.init.constant_(_bbox_embed.layers[-1].bias.data, 0)
        self.enc_out_bbox_embed  = copy.deepcopy(_bbox_embed)
        self.enc_out_class_embed  = copy.deepcopy(_class_embed)

        # decoder parameters
        self.d_model = d_model
        self.n_heads = nhead
        decoder_layer = AttnTransformerDecoderLayer(
            cross_attn=MSDeformLineAttn(d_model, num_feature_levels, nhead, dec_n_points),
            d_model=d_model, 
            d_ffn=dim_feedforward,
            dropout=dropout, 
            activation=activation,
            n_levels=num_feature_levels, 
            n_heads=nhead, 
            n_points=dec_n_points
        )

        depth_attention = None
        if estimate_3d is True:
            depth_attention = MSDeformAttn(d_model, num_feature_levels, nhead, n_points=4)

        self.decoder = LINEATransformerDecoder(
            decoder_layer=decoder_layer, 
            num_layers=num_decoder_layers,
            d_model=d_model, 
            query_dim=query_dim,
            aux_loss=aux_loss,
            eval_idx=eval_idx, 
            reg_max=reg_max, 
            reg_scale=reg_scale,
            depth_attention=depth_attention,
            line_depth_parameterization=line_depth_parameterization,
            slope_head=slope_head,
            slope_features=slope_features,
        )

        # for inference mode
        self.eval_spatial_size = eval_spatial_size
        if eval_spatial_size is not None:
            spatial_shapes = [[int(self.eval_spatial_size[0] / s), int(self.eval_spatial_size[1] / s)]
                for s in feat_strides
            ]
            self._proposal_spatial_shapes = tuple(map(tuple, spatial_shapes))
            output_proposals, output_proposals_valid = self.generate_anchors(spatial_shapes)
            self.register_buffer('output_proposals', output_proposals)
            self.register_buffer('output_proposals_mask', ~output_proposals_valid)


        # denoising parameters
        self.dn_number = dn_number
        self.dn_label_noise_ratio = dn_label_noise_ratio
        self.dn_line_noise_scale = dn_line_noise_scale
        self.label_enc = nn.Embedding(90 + 1, d_model)

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        for m in self.modules():
            if isinstance(m, MSDeformAttn): # or isinstance(m, MSDeformLineAttn):
                m._reset_parameters()

    def generate_anchors(self, spatial_shapes):
        proposals = []
        for lvl, (H_, W_) in enumerate(spatial_shapes):

            grid_y, grid_x = torch.meshgrid(torch.linspace(0, H_ - 1, H_, dtype=torch.float32),
                                            torch.linspace(0, W_ - 1, W_, dtype=torch.float32), indexing='ij')
            grid = torch.cat([grid_x.unsqueeze(-1), grid_y.unsqueeze(-1)], -1) # H_, W_, 2

            scale = torch.tensor([W_, H_], dtype=torch.float32,).view(1, 1, 1, 2)
            grid = (grid.unsqueeze(0) + 0.5) / scale

            proposal = torch.cat((grid, grid), -1).view(1, -1, 4)
            proposals.append(proposal)
        output_proposals = torch.cat(proposals, 1)
        output_proposals_valid = ((output_proposals > 0.01) & (output_proposals < 0.99)).all(-1, keepdim=True)
        output_proposals = torch.log(output_proposals / (1 - output_proposals))
        output_proposals = output_proposals.masked_fill(~output_proposals_valid, float('inf'))

        return output_proposals, output_proposals_valid


    def forward(self, feats, targets):
        # flatten feature maps 
        memory = []
        spatial_shapes = []
        split_sizes = []
        for feat in feats:
            bs, c, h, w = feat.shape
            memory.append(feat.flatten(2).permute(0, 2, 1))
            spatial_shape = (h, w)
            spatial_shapes.append(spatial_shape)
            split_sizes.append(h*w)

        # spatial_shapes = torch.as_tensor(spatial_shapes, dtype=torch.long, device=feats[0].device)
        memory = torch.cat(memory, 1) # bs, \sum{hxw}, c 

        # two-stage
        if (self.training or self.eval_spatial_size is None
                or tuple(spatial_shapes) != self._proposal_spatial_shapes):
            output_proposals, output_proposals_valid = self.generate_anchors(spatial_shapes)
            output_proposals = output_proposals.to(memory.device).repeat(bs, 1, 1)
            output_memory = memory.masked_fill(~output_proposals_valid.to(memory.device), float(0))
        else:
            output_proposals = self.output_proposals.repeat(bs, 1, 1)
            output_memory = memory.masked_fill(self.output_proposals_mask, float(0))

        output_memory = self.enc_output_norm(self.enc_output(output_memory))

        enc_outputs_class_unselected = self.enc_out_class_embed(output_memory)
        topk = self.num_queries
        topk_proposals = torch.topk(enc_outputs_class_unselected.max(-1)[0], topk, dim=1)[1] # bs, nq

        # gathering memory and proposals
        selected_output_memory = torch.gather(output_memory, 1, topk_proposals.unsqueeze(-1).repeat(1, 1, output_memory.shape[-1]))
        selected_output_proposals = torch.gather(output_proposals, 1, topk_proposals.unsqueeze(-1).repeat(1, 1, output_proposals.shape[-1]))
        refpoint_embed_undetach = self.enc_out_bbox_embed(selected_output_memory) + selected_output_proposals # (bs, \sum{hw}, 4) unsigmoid
        refpoint_embed = refpoint_embed_undetach.detach()

        # gather tgt
        tgt_undetach = torch.gather(output_memory, 1, topk_proposals.unsqueeze(-1).repeat(1, 1, self.d_model)) if self.training else None
        tgt = self.tgt_embed.weight[:, None, :].repeat(1, bs, 1)  # nq, bs, d_model

        # denoise (only for training)
        if self.training and targets is not None:
            dn_tgt, dn_refpoint_embed, dn_attn_mask, dn_meta =\
                prepare_for_cdn(dn_args=(targets, self.dn_number, self.dn_label_noise_ratio, self.dn_line_noise_scale),
                                training=self.training,num_queries=self.num_queries, num_classes=self.num_classes,
                                hidden_dim=self.d_model, label_enc=self.label_enc)
            tgt = torch.cat([dn_tgt, tgt.transpose(0, 1)], dim=1).transpose(0, 1)
            refpoint_embed = torch.cat([dn_refpoint_embed, refpoint_embed], dim=1)
        else:
            dn_attn_mask = dn_meta = None

        # preprocess memory for MSDeformableLineAttention
        value = memory.unflatten(2, (self.n_heads, -1)) # (bs, \sum{hxw}, n_heads, d_model//n_heads)
        value = value.permute(0, 2, 3, 1).flatten(0, 1).split(split_sizes, dim=-1)
        decoder_outputs = self.decoder(
                tgt=tgt, 
                memory=value, #memory.transpose(0, 1), 
                refpoints_unsigmoid=refpoint_embed.transpose(0, 1), 
                spatial_shapes=spatial_shapes,
                tgt_mask=dn_attn_mask,
                depth_memory=memory)
        out_coords, out_class = decoder_outputs[:2]

        # output
        if self.training:
            if dn_meta is not None:
                dn_out_coords, out_coords = torch.split(out_coords, [dn_meta['pad_size'], self.num_queries], dim=2)
                dn_out_class, out_class = torch.split(out_class, [dn_meta['pad_size'], self.num_queries], dim=2)

            out = {'pred_logits': out_class[-1], 'pred_lines': out_coords[-1]}

            if self.decoder.aux_loss:
                out['aux_outputs'] = self._set_aux_loss(out_class[:-1], out_coords[:-1])

            # for encoder output
            out_coords_enc = refpoint_embed_undetach.sigmoid()
            out_class_enc = self.enc_out_class_embed(tgt_undetach)
            out['aux_interm_outputs'] = {'pred_logits': out_class_enc, 'pred_lines': out_coords_enc}

            if dn_meta is not None:
                dn_out = {}
                dn_out['aux_outputs'] = self._set_aux_loss(dn_out_class, dn_out_coords)
                if self.supervise_final_dn_depth:
                    dn_out['aux_outputs'][-1]['pred_line_depths'] = decoder_outputs[2][:, :dn_meta['pad_size']]
                out['aux_denoise'] = dn_out
        else:
            out = {'pred_logits': out_class[0], 'pred_lines': out_coords[0]}

        if self.decoder.depth_attention is not None:
            # Denoising queries occupy the leading slots during training.
            out['pred_line_depths'] = decoder_outputs[2][:, -self.num_queries:]
        out['dn_meta'] = dn_meta

        return out

    @torch.jit.unused
    def _set_aux_loss(self, outputs_class, outputs_coord):
        # this is a workaround to make torchscript happy, as torchscript
        # doesn't support dictionary with non-homogeneous values, such
        # as a dict having both a Tensor and a list.
        return [{'pred_logits': a, 'pred_lines': b}
                for a, b in zip(outputs_class, outputs_coord)]

    @torch.jit.unused
    def _set_aux_loss2(self, outputs_class, outputs_coord, outputs_corners, outputs_ref,
                      teacher_corners=None, teacher_class=None):
        # this is a workaround to make torchscript happy, as torchscript
        # doesn't support dictionary with non-homogeneous values, such
        # as a dict having both a Tensor and a list.
        return [{'pred_logits': a, 'pred_lines': b, 'pred_corners': c, 'ref_points': d,
                     'teacher_corners': teacher_corners, 'teacher_logits': teacher_class}
                for a, b, c, d in zip(outputs_class, outputs_coord, outputs_corners, outputs_ref)]


class LINEAPostProcess(nn.Module):
    """ This module converts the model's output into the format expected by the coco api"""
    def __init__(self) -> None:
        super().__init__()
        self.deploy_mode = False

    @torch.no_grad()
    def forward(self, outputs, target_sizes, *, image_sizes=None, padded_sizes=None):
        """ Perform the computation
        Parameters:
            outputs: raw outputs of the model
            target_sizes: tensor of dimension [batch_size x 2] containing the size of each images of the batch
                          For evaluation, this must be the original image size (before any data augmentation)
                          For visualization, this should be the image size after data augment, but before padding
        """
        out_logits, out_line = outputs['pred_logits'], outputs['pred_lines']

        scores = out_logits[..., 0].sigmoid()

        # convert to [x0, y0, x1, y1] format
        if (image_sizes is None) != (padded_sizes is None):
            raise ValueError('image_sizes and padded_sizes must be supplied together')
        scale = target_sizes.to(out_line)
        if image_sizes is not None:
            scale = scale * (padded_sizes.to(out_line) / image_sizes.to(out_line))
        lines = out_line * scale.repeat(1, 2).unsqueeze(1)

        if self.deploy_mode:
            return lines, scores

        results = [{'lines': l, 'scores': s} for s, l in zip(scores, lines)]

        return results

    def deploy(self, ):
        self.eval()
        self.deploy_mode = True
        return self

def build_head(args):
    head = LINEAHead(
            feat_strides=args.feat_strides,
            num_classes=args.num_classes,
            d_model=args.hidden_dim, 
            nhead=args.nheads, 
            num_queries=args.num_queries, 
            num_decoder_layers=args.dec_layers, 
            dim_feedforward=args.dim_feedforward, 
            dropout=args.dropout,
            activation=args.transformer_activation, 
            query_dim=args.query_dim,
            aux_loss=True,
            estimate_3d=getattr(args, 'estimate_3d', False),
            supervise_final_dn_depth=getattr(args, 'weight_dict', {}).get('loss_line3d_dn_final', 0) > 0,
            line_depth_parameterization=getattr(args, 'line_depth_parameterization', 'endpoints'),
            slope_head=getattr(args, 'slope_head', 'depth_shared'),
            slope_features=getattr(args, 'slope_features', 'depth'),
            # for deformable encoder
            num_feature_levels=args.num_feature_levels,
            dec_n_points=args.dec_n_points,
            # for D-FINE layers
            reg_max=args.reg_max,
            reg_scale=args.reg_scale,
            # for inference
            eval_spatial_size=args.eval_spatial_size,
            eval_idx=args.eval_idx,
            # for denoising
            dn_number=args.dn_number,
            dn_label_noise_ratio=args.dn_label_noise_ratio,
            dn_line_noise_scale=args.dn_line_noise_scale,
            )
    if getattr(args, 'line_branch_gradient_checkpointing', False):
        from ..moge.utils.checkpointing import wrap_module_with_gradient_checkpointing
        for layer in head.decoder.layers:
            wrap_module_with_gradient_checkpointing(layer)
        if head.decoder.depth_attention is not None:
            wrap_module_with_gradient_checkpointing(head.decoder.depth_attention)
    return head


