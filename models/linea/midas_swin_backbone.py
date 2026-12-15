"""MiDaS v3.1 Swin V2-B encoder for supplied-line depth estimation."""

import torch
from torch import nn
from torch.nn import functional as F


class MidasSwinBackbone(nn.Module):
    out_channels = (256, 512, 1024)
    weights_url = 'https://github.com/isl-org/MiDaS/releases/download/v3_1/dpt_swin2_base_384.pt'

    def __init__(self, *, pretrained=True, checkpoint=None, gradient_checkpointing=False, input_pixels=None):
        super().__init__()
        import timm
        from timm.models.swin_transformer_v2 import checkpoint_filter_fn

        if input_pixels is not None and (type(input_pixels) is not int or input_pixels <= 0):
            raise ValueError('midas_input_pixels must be a positive integer or None')
        self.input_pixels = input_pixels
        self.encoder = timm.create_model(
            'swinv2_base_window12to24_192to384', pretrained=False, strict_img_size=input_pixels is None,
        )
        if pretrained:
            if checkpoint is None:
                weights = torch.hub.load_state_dict_from_url(
                    self.weights_url, model_dir='.cache', map_location='cpu', weights_only=True,
                )
            else:
                weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
            prefix = 'pretrained.model.'
            state = {k.removeprefix(prefix): v for k, v in weights.items() if k.startswith(prefix)}
            # MiDaS uses the older timm layout with patch merging at the end of each stage.
            self.encoder.load_state_dict(checkpoint_filter_fn(state, self.encoder), strict=True)
        # MiDaS taps the last block of each stage, before the final classification norm.
        self.encoder.prune_intermediate_layers(indices=[1, 2, 3], prune_norm=True, prune_head=True)
        self.encoder.set_grad_checkpointing(gradient_checkpointing)

    def forward(self, images):
        # Warp the entire RGB [0,1] canvas. Normalized line endpoints still index
        # the same rays, so unprojection can use the original canvas size and K.
        size = (384, 384)
        if self.input_pixels is not None:
            height, width = images.shape[-2:]
            scale = (self.input_pixels / (height * width)) ** 0.5
            # Keep complete stride-32 cells at every level of the line pyramid.
            size = tuple(32 * max(1, round(length * scale / 32)) for length in (height, width))
        rgb = F.interpolate(images, size=size, mode='bicubic', align_corners=False, antialias=True)
        features = self.encoder.forward_intermediates(
            2 * rgb - 1, indices=[1, 2, 3], intermediates_only=True,
        )
        return {'feat_maps': features}
