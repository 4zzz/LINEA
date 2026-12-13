"""Use OpenCV LSD or pretrained DeepLSD to supply queries to a trained line-depth model."""

from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch import nn

from datasets.transforms import LINE_IMAGE_MEAN, LINE_IMAGE_STD, order_line_endpoints


class LSDLineDepth(nn.Module):
    """Accept the same [B,3,H,W] float RGB tensors as the wrapped depth model.

    forward(images) returns pred_lines (normalized by the input canvas),
    pred_line_depths (camera Z), and line_valid_mask. Supplying camera_K in
    each target additionally returns pred_lines3d in the camera frame.
    image_size_before_padding specifies the real (height, width) at the top
    left of a padded canvas. Annotated lines are never used as queries.
    """

    def __init__(self, depth_model, *, normalized_images=False, deeplsd_weights=None):
        super().__init__()
        self.depth_model = depth_model
        self.normalized_images = normalized_images
        self.deeplsd = None
        if deeplsd_weights is not None:
            from deeplsd.models.deeplsd_inference import DeepLSD

            # The official checkpoint also contains OmegaConf training metadata.
            weights = torch.load(Path(deeplsd_weights).expanduser(), map_location='cpu', weights_only=False)
            self.deeplsd = DeepLSD({'detect_lines': True, 'multiscale': False})
            self.deeplsd.load_state_dict(weights['model'])
            self.deeplsd.requires_grad_(False).eval()
        self.register_buffer('mean', torch.tensor(LINE_IMAGE_MEAN).view(3, 1, 1), persistent=False)
        self.register_buffer('std', torch.tensor(LINE_IMAGE_STD).view(3, 1, 1), persistent=False)

    @torch.no_grad()
    def _detect(self, images, targets, source_grays):
        import cv2

        canvas_h, canvas_w = images.shape[-2:]
        # A local instance can be reused across the batch without sharing mutable
        # OpenCV state between forward calls or storing it in a checkpoint.
        if self.deeplsd is None:
            detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
        else:
            self.deeplsd.eval()
        detections = []
        for i, image in enumerate(images):
            h, w = (canvas_h, canvas_w) if targets is None else targets[i].get(
                'image_size_before_padding', (canvas_h, canvas_w))
            h, w = int(h), int(w)
            if not (0 < h <= canvas_h and 0 < w <= canvas_w):
                raise ValueError('image_size_before_padding must fit inside the input canvas')
            gray = None if source_grays is None else source_grays[i]
            if gray is None:
                rgb = image[:, :h, :w].float()
                if self.normalized_images:
                    rgb = rgb * self.std + self.mean
                rgb = rgb.mul(255).round().clamp_(0, 255).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
                gray = np.asarray(Image.fromarray(rgb).convert('L'))
            sh, sw = gray.shape
            if self.deeplsd is None:
                segments = detector.detect(gray)[0]
            else:
                gray_tensor = torch.tensor(gray, device=images.device, dtype=torch.float32)
                segments = self.deeplsd({'image': gray_tensor[None, None] / 255.})['lines'][0]
            lines = (torch.empty((0, 4), dtype=torch.float32) if segments is None
                     else torch.from_numpy(np.ascontiguousarray(segments.reshape(-1, 4), dtype=np.float32)))
            # Map source pixels to the unpadded image, then normalize by the full canvas.
            lines = lines / lines.new_tensor([sw, sh, sw, sh])
            lines, _ = order_line_endpoints(lines)
            lines = lines * lines.new_tensor([w / canvas_w, h / canvas_h] * 2)
            detections.append(lines.to(images.device))
        return detections

    def forward(self, images, targets=None, *, source_grays=None):
        """Optional source_grays preserves native-resolution LSD when the CLI resizes images."""
        if images.ndim != 4 or images.shape[1] != 3 or not images.is_floating_point():
            raise ValueError('Expected floating-point RGB images of shape [B, 3, H, W]')
        if targets is not None and len(targets) != len(images):
            raise ValueError('Expected one target dictionary per image')
        if source_grays is not None and len(source_grays) != len(images):
            raise ValueError('Expected one source grayscale image per batch item')
        lines = self._detect(images, targets, source_grays)
        geometry = None
        if targets is not None and any('camera_K' in t for t in targets):
            if not all('camera_K' in t for t in targets):
                raise ValueError('Camera-space predictions require camera_K for every image in the batch')
            size = torch.tensor(images.shape[-2:], device=images.device)
            geometry = [dict(camera_K=t['camera_K'], size=size) for t in targets]
        return self.depth_model(images, geometry, lines2d=lines)

    def deploy(self):
        self.depth_model.deploy()
        return self.eval()
