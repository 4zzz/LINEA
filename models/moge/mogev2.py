from pathlib import Path
from typing import IO, Any, Dict, Literal, Optional, Sequence, Union

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from torch import nn

from .modules.conv_stack import ConvStack
from .modules.dinov2_encoder import DINOv2Encoder
from .modules.mlp import MLP
from .utils.geometry_torch import normalized_view_plane_uv


def create_moge_components_from_pretrained(
    pretrained_model_name_or_path: Union[str, Path, IO[bytes]],
    model_kwargs: Optional[Dict[str, Any]] = None,
    **hf_kwargs,
) -> tuple["MoGeV2VitBackbone", "MoGeV2Neck", "MoGeV2Head"]:
    """Load (backbone, neck, head) from a MoGe V2 model.pt or Hugging Face model ID.

    All available heads are loaded by default. Override a head config with None
    to omit it. Every retained module must load all of its pretrained weights.
    """
    source = pretrained_model_name_or_path
    if isinstance(source, (str, Path)):
        path = Path(source).expanduser()
        if path.is_file():
            source = path
        elif isinstance(source, Path) or source.startswith(('/', './', '../', '~')) or path.suffix in {'.pt', '.pth', '.ckpt'}:
            raise FileNotFoundError(f'MoGe checkpoint file does not exist: {path}')
        else:
            source = hf_hub_download(repo_id=source, filename='model.pt', **hf_kwargs)

    checkpoint = torch.load(source, map_location='cpu', weights_only=True)
    config = {**checkpoint['model_config'], **(model_kwargs or {})}
    backbone = MoGeV2VitBackbone(config.pop('encoder'), config.pop('num_tokens_range', (1200, 3600)))
    neck = MoGeV2Neck(config.pop('neck'))
    head = MoGeV2Head(**config)

    state = checkpoint['model']
    backbone.load_state_dict({k: v for k, v in state.items() if k.startswith('encoder.')})
    neck.load_state_dict({k: v for k, v in state.items() if k.startswith('neck.')})
    omitted = tuple(f'{name}.' for name in ('points_head', 'normal_head', 'mask_head', 'scale_head')
                    if name in config and config[name] is None)
    head.load_state_dict({k: v for k, v in state.items() if not k.startswith(('encoder.', 'neck.', *omitted))})
    return backbone, neck, head


class MoGeV2VitBackbone(nn.Module):
    def __init__(self, encoder: Dict[str, Any], num_tokens_range: Sequence[int] = (1200, 3600)):
        super().__init__()
        self.num_tokens_range = num_tokens_range
        self.encoder = DINOv2Encoder(**encoder)

    def forward(self, image, num_tokens: Union[int, torch.LongTensor] = 1200):
        _, _, img_h, img_w = image.shape

        aspect_ratio = img_w / img_h
        base_h, base_w = (num_tokens / aspect_ratio) ** 0.5, (num_tokens * aspect_ratio) ** 0.5
        if isinstance(base_h, torch.Tensor):
            base_h, base_w = base_h.round().long(), base_w.round().long()
        else:
            base_h, base_w = round(base_h), round(base_w)

        features, cls_token = self.encoder(image, base_h, base_w, return_class_token=True)
        return {'feat_maps': features, 'cls_token': cls_token}


class MoGeV2Neck(nn.Module):
    def __init__(self, neck_config: Dict[str, Any]):
        super().__init__()
        self.neck = ConvStack(**neck_config)
        self.neck_num_levels = len(self.neck.res_blocks)

    def forward(self, features_in, img_width: int, img_height: int, *, uv_dtype=None):
        """Return the feature pyramid ordered from coarsest to finest."""
        batch_size = features_in.shape[0]
        base_h, base_w = features_in.shape[-2:]
        features = []
        for level in range(self.neck_num_levels):
            uv = normalized_view_plane_uv(
                width=base_w * 2 ** level, height=base_h * 2 ** level,
                aspect_ratio=img_width / img_height,
                dtype=uv_dtype or features_in.dtype, device=features_in.device,
            )
            uv = uv.permute(2, 0, 1).unsqueeze(0).expand(batch_size, -1, -1, -1)
            features.append(torch.cat((features_in, uv), dim=1) if level == 0 else uv)

        return self.neck(features)


class MoGeV2Head(nn.Module):
    def __init__(self,
        points_head: Dict[str, Any] = None,
        mask_head: Dict[str, Any] = None,
        normal_head: Dict[str, Any] = None,
        scale_head: Dict[str, Any] = None,
        remap_output: Literal['linear', 'sinh', 'exp', 'sinh_exp'] = 'linear',
        fp32_output_projection: bool = True,
    ):
        super().__init__()

        if not isinstance(fp32_output_projection, bool):
            raise ValueError('fp32_output_projection must be a boolean')
        self.remap_output = remap_output

        if points_head is not None:
            self.points_head = ConvStack(**points_head)
            if fp32_output_projection:
                self.points_head.fp32_output_projection = True
        if mask_head is not None:
            self.mask_head = ConvStack(**mask_head)
        if normal_head is not None:
            self.normal_head = ConvStack(**normal_head)
            if fp32_output_projection:
                self.normal_head.fp32_output_projection = True
        if scale_head is not None:
            self.scale_head = MLP(**scale_head)

    def _remap_points(self, points: torch.Tensor) -> torch.Tensor:
        if self.remap_output == 'linear':
            pass
        elif self.remap_output =='sinh':
            points = torch.sinh(points)
        elif self.remap_output == 'exp':
            xy, z = points.split([2, 1], dim=-1)
            z = torch.exp(z)
            points = torch.cat([xy * z, z], dim=-1)
        elif self.remap_output =='sinh_exp':
            xy, z = points.split([2, 1], dim=-1)
            points = torch.cat([torch.sinh(xy), torch.exp(z)], dim=-1)
        else:
            raise ValueError(f"Invalid remap output type: {self.remap_output}")
        return points

    def forward(self, feature_maps, cls_token, img_width, img_height):
        def image_map(head):
            finest = head(feature_maps)[-1]
            return F.interpolate(finest, (img_height, img_width), mode='bilinear', align_corners=False)

        outputs = {}
        if hasattr(self, 'points_head'):
            points = image_map(self.points_head).permute(0, 2, 3, 1)
            outputs['points'] = self._remap_points(points)
        if hasattr(self, 'normal_head'):
            normal = image_map(self.normal_head).permute(0, 2, 3, 1)
            outputs['normal'] = F.normalize(normal, dim=-1)
        if hasattr(self, 'mask_head'):
            outputs['mask'] = image_map(self.mask_head).squeeze(1).sigmoid()
        if hasattr(self, 'scale_head'):
            outputs['metric_scale'] = self.scale_head(cls_token).squeeze(1).exp()
        return outputs


class MoGeV2(nn.Module):
    """Compose the three components for MoGe's raw dense forward pass on batched RGB in [0, 1]."""

    def __init__(self, backbone: MoGeV2VitBackbone, neck: MoGeV2Neck, head: MoGeV2Head):
        super().__init__()
        self.backbone = backbone
        self.neck = neck
        self.head = head

    def forward(self, image: torch.Tensor, num_tokens: Union[int, torch.LongTensor] = 1200):
        height, width = image.shape[-2:]
        encoded = self.backbone(image, num_tokens)
        pyramid = self.neck(encoded['feat_maps'], img_width=width, img_height=height, uv_dtype=image.dtype)
        return self.head(pyramid, encoded['cls_token'], img_width=width, img_height=height)
