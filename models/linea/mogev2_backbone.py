from typing import List
import torch
import torch.distributed as dist
from torch import nn

from .moge.model.mogev2bb import MoGeV2BB

def build_mogev2_backbone(args):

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
            moge_args = {
                'pretrained_model_name_or_path': args.mogev2bb_base_model,
                'model_kwargs': {
                    'use_neck': args.mogev2bb_use_neck
                }
            }

            neck_cfg = getattr(args, 'mogev2bb_neck_config_override', None)
            if neck_cfg is not None:
                moge_args['neck_config_override'] = neck_cfg

            self.backbone = MoGeV2BB.from_pretrained(**moge_args)
            if self.freeze_backbone:
                self.backbone.requires_grad_(False)
                self.backbone.eval()
            elif getattr(args, 'mogev2bb_gradient_checkpointing', False):
                self.backbone.enable_gradient_checkpointing()
            # TODO: temporary workaround
            self.backbone.encoder.backbone.mask_token.requires_grad = False

        def train(self, mode=True):
            super().train(mode)
            if self.freeze_backbone:
                self.backbone.eval()
            return self

        def forward(self, images) -> List[torch.Tensor]:
            num_tokens = self.num_tokens
            if self.training and self.num_tokens_range is not None:
                count = torch.randint(self.num_tokens_range[0], self.num_tokens_range[1] + 1,
                                      (), device=images.device)
                if dist.is_available() and dist.is_initialized():
                    # Keep compute budgets equal across DDP ranks despite different RNG seeds.
                    dist.broadcast(count, src=0)
                num_tokens = count.item()
            features, _ = self.backbone(images, num_tokens=num_tokens)
            return features

    return Adapter()
