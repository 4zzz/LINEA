from torch import nn

from util.misc import sample_shared_int
from .moge.model.mogev2bb import MoGeV2BB

def build_mogev2_backbone(args, *, return_encoder_features=False):

    class Adapter(nn.Module):
        def __init__(self):
            super().__init__()

            self.num_tokens = getattr(args, 'mogev2bb_num_tokens', 1200)
            self.num_tokens_range = getattr(args, 'mogev2bb_num_tokens_range', None)
            if self.num_tokens_range is not None:
                if (not isinstance(self.num_tokens_range, (list, tuple))
                    or len(self.num_tokens_range) != 2
                    or any(not isinstance(v, int) or isinstance(v, bool) or v <= 0
                           for v in self.num_tokens_range)
                    or self.num_tokens_range[0] > self.num_tokens_range[1]):
                    raise ValueError('mogev2bb_num_tokens_range must be an inclusive positive integer (min, max) range')
            self.freeze_backbone = getattr(args, 'mogev2bb_freeze_backbone', False)
            self.freeze_encoder = getattr(args, 'mogev2bb_freeze_encoder', False)
            moge_args = {
                'pretrained_model_name_or_path': args.mogev2bb_base_model,
                'use_heads': {
                    'points_head': getattr(args, 'mogev2bb_use_points_head', False),
                    'mask_head': getattr(args, 'mogev2bb_use_mask_head', False),
                    'normal_head': getattr(args, 'mogev2bb_use_normal_head', False),
                    'scale_head': getattr(args, 'mogev2bb_use_scale_head', False),
                },
                'model_kwargs': {
                    'use_neck': args.mogev2bb_use_neck,
                    'fp32_output_projection': getattr(args, 'mogev2bb_fp32_output_projection', False),
                }
            }

            revision = getattr(args, 'mogev2bb_revision', None)
            if revision is not None:
                moge_args['revision'] = revision

            neck_cfg = getattr(args, 'mogev2bb_neck_config_override', None)
            if neck_cfg is not None:
                moge_args['neck_config_override'] = neck_cfg

            self.backbone = MoGeV2BB.from_pretrained(**moge_args)
            if return_encoder_features:
                if not hasattr(self.backbone, 'points_head'):
                    raise ValueError('The selected MoGe checkpoint must provide a points head')
                self.encoder_channels = self.backbone.encoder.out_channels
                self.neck_channels = self.backbone.neck.out_channels[::-1]
            if self.freeze_backbone:
                self.backbone.requires_grad_(False)
                self.backbone.eval()
            elif self.freeze_encoder:
                self.backbone.encoder.requires_grad_(False)
                self.backbone.encoder.eval()
            if not self.freeze_backbone and getattr(args, 'mogev2bb_gradient_checkpointing', False):
                self.backbone.enable_gradient_checkpointing(
                    last_n_encoder_blocks=getattr(args, 'mogev2bb_checkpoint_last_encoder_blocks', None)
                )
            # TODO: temporary workaround
            self.backbone.encoder.backbone.mask_token.requires_grad = False

        def train(self, mode=True):
            super().train(mode)
            if self.freeze_backbone:
                self.backbone.eval()
            elif self.freeze_encoder:
                self.backbone.encoder.eval()
            return self

        def token_budget(self, device):
            if self.training and self.num_tokens_range is not None:
                return sample_shared_int(*self.num_tokens_range, device=device)
            return self.num_tokens

        def forward(self, images):
            num_tokens = self.token_budget(images.device)
            if return_encoder_features:
                return self.backbone(images, num_tokens=num_tokens, return_encoder_features=True)
            return self.backbone(images, num_tokens=num_tokens)

    return Adapter()
