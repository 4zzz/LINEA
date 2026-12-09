import torch
from torch import Tensor, nn

from util.misc import sample_shared_int
from ..linea.endpoint_depth import LineFeatureNeck
from ..linea.linea_head import build_head as build_linea_head
from ..linea.linea_utils import unproject_line_endpoints
from ..moge.mogev2 import MoGeV2, MoGeV2Neck, create_moge_components_from_pretrained
from ..moge.utils.checkpointing import wrap_module_with_gradient_checkpointing
from ..registry import MODULE_BUILD_FUNCS
from .postprocess import JointDepthLinesPostProcess


class JointDepthLines(nn.Module):
    """Predict MoGe dense geometry and 2D lines from one MoGe backbone pass."""

    def __init__(self, moge: MoGeV2, linea_neck, linea_head, *, num_tokens=1200, val_num_tokens=None,
                 train_sample_token_range=False, num_tokens_range=None, freeze_moge=True, dense_loss_enabled=False):
        super().__init__()
        self.moge = moge
        self.linea_neck = linea_neck
        self.linea_head = linea_head
        self.num_tokens = num_tokens
        if val_num_tokens == 'max':
            val_num_tokens = moge.backbone.num_tokens_range[1]
        if val_num_tokens is not None and (type(val_num_tokens) is not int or val_num_tokens < 1):
            raise ValueError("mogev2bb_val_num_tokens must be a positive integer, 'max', or None")
        self.val_num_tokens = val_num_tokens
        self.train_sample_token_range = train_sample_token_range
        self.train_num_tokens_range = None
        if train_sample_token_range:
            supported = moge.backbone.num_tokens_range
            bounds = supported if num_tokens_range is None else num_tokens_range
            if (not isinstance(bounds, (tuple, list)) or len(bounds) != 2
                    or any(type(n) is not int for n in bounds)
                    or not supported[0] <= bounds[0] <= bounds[1] <= supported[1]):
                raise ValueError(f'Training token range {bounds} must lie within {supported}')
            self.train_num_tokens_range = tuple(bounds)
        self.freeze_moge = freeze_moge
        self.dense_loss_enabled = dense_loss_enabled
        if freeze_moge:
            self.moge.requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_moge:
            self.moge.eval()
        return self

    def forward(self, samples: Tensor, targets=None):
        num_tokens = self.num_tokens
        if self.training and self.train_sample_token_range:
            num_tokens = sample_shared_int(*self.train_num_tokens_range, device=samples.device)
        elif not self.training and self.val_num_tokens is not None:
            num_tokens = self.val_num_tokens
        encoded = self.moge.backbone(samples, num_tokens=num_tokens)
        grid = encoded['feat_maps']
        height, width = samples.shape[-2:]
        if isinstance(self.linea_neck, MoGeV2Neck):
            # MoGe builds coarse-to-fine; LINEA consumes fine-to-coarse.
            features = self.linea_neck(grid, width, height, uv_dtype=samples.dtype)[::-1]
        else:
            features = self.linea_neck(grid)
        lines = self.linea_head(features, targets)
        if 'pred_line_depths' in lines and targets is not None:
            with torch.autocast(device_type=samples.device.type, enabled=False):
                lines['pred_lines3d'] = unproject_line_endpoints(
                    lines['pred_lines'].float(), lines['pred_line_depths'].float(), targets)
        if self.training and self.freeze_moge and not self.dense_loss_enabled:
            return lines

        dense_features = self.moge.neck(grid, width, height, uv_dtype=samples.dtype)
        dense = self.moge.head(dense_features, encoded['cls_token'], width, height)
        return {**lines, **dense}

    def deploy(self):
        self.eval()
        for module in self.linea_head.modules():
            if hasattr(module, 'convert_to_deploy'):
                module.convert_to_deploy()
        return self


@MODULE_BUILD_FUNCS.registe_with_name(module_name='JointDepthLines')
def build_joint_depth_lines_model(args):
    """Build the pretrained dense branch and the independent three-level LINEA branch."""
    if args.num_feature_levels != 3:
        raise ValueError('JointDepthLines uses three LINEA feature levels.')

    moge = MoGeV2(*create_moge_components_from_pretrained(args.mogev2bb_base_model))
    encoder_channels = moge.backbone.encoder.out_channels
    neck_type = getattr(args, 'line_neck_type', 'line_feature')
    if neck_type == 'line_feature':
        linea_neck = LineFeatureNeck(encoder_channels, getattr(args, 'line_neck_channels', 128), args.hidden_dim)
    elif neck_type == 'moge_3level':
        linea_neck = MoGeV2Neck(dict(
            dim_in=[encoder_channels + 2, 2, 2],
            dim_res_blocks=[encoder_channels, 256, 128],
            dim_out=args.hidden_dim,
            num_res_blocks=[0, 1, 1],
            res_block_in_norm='none',
            res_block_hidden_norm='none',
            resamplers=['conv_transpose', 'conv_transpose'],
        ))
    else:
        raise ValueError(f'Unknown line_neck_type: {neck_type}')
    linea_head = build_linea_head(args)
    if getattr(args, 'line_branch_gradient_checkpointing', False):
        linea_neck = wrap_module_with_gradient_checkpointing(linea_neck)
    model = JointDepthLines(
        moge, linea_neck, linea_head,
        num_tokens=getattr(args, 'mogev2bb_num_tokens', 1200),
        val_num_tokens=getattr(args, 'mogev2bb_val_num_tokens', None),
        train_sample_token_range=getattr(args, 'mogev2bb_train_sample_token_range', False),
        num_tokens_range=getattr(args, 'mogev2bb_num_tokens_range', None),
        freeze_moge=getattr(args, 'mogev2bb_freeze_backbone', True),
        dense_loss_enabled=any(
            name.startswith('loss_moge_') and weight != 0
            for name, weight in getattr(args, 'weight_dict', {}).items()
        ),
    )
    return model, JointDepthLinesPostProcess(
        getattr(args, 'line3d_lift_method', 'endpoints'),
        getattr(args, 'line3d_lift_max_free_space_fraction', None),
    )
