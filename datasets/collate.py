import torch
import torch.nn.functional as F
from torchvision.transforms.functional import resize
import random

# This only for printing
RED, GREEN, RESET = "\033[91m", "\033[92m", "\033[0m"

# __all__ = [
#     BatchImageCollateFunction,
# ]

class BaseCollateFunction(object):
    def set_epoch(self, epoch):
        self._epoch = epoch

    @property
    def epoch(self):
        return self._epoch if hasattr(self, '_epoch') else -1

    def __call__(self, items):
        raise NotImplementedError('')


def generate_scales(base_size, base_size_repeat):
    scale_repeat = (base_size - int(base_size * 0.75 / 32) * 32) // 32
    scales = [int(base_size * 0.75 / 32) * 32 + i * 32 for i in range(scale_repeat)]
    scales += [base_size] * base_size_repeat
    scales += [int(base_size * 1.25 / 32) * 32 - i * 32 for i in range(scale_repeat)]
    return scales


class NoPaddingCollateFunction(BaseCollateFunction):
    """Batch a single evaluation image without changing its pixels or geometry."""

    def __call__(self, items):
        if len(items) != 1:
            raise ValueError('no_padding evaluation requires batch_size_val=1')
        image, target = items[0]
        if not torch.is_tensor(image) or image.ndim != 3:
            raise ValueError('no_padding evaluation requires an image tensor [C,H,W]')
        target = target.copy()
        target['size'] = torch.tensor(image.shape[-2:], dtype=torch.int64)
        target['image_size_before_padding'] = target['size'].clone()
        return image.unsqueeze(0), [target]


class BatchImageCollateFunction(BaseCollateFunction):
    def __init__(
        self,
        stop_epoch=None,
        ema_restart_decay=0.9999,
        base_size=640,
        base_size_repeat=None,
    ) -> None:
        super().__init__()
        self.base_size = base_size
        self.scales = generate_scales(base_size, base_size_repeat) if base_size_repeat is not None else None
        if self.scales is not None:
            self.scales.sort()
            print(GREEN  + "Multi-scaling uses the following size: " + RESET, self.scales)
        self.stop_epoch = stop_epoch if stop_epoch is not None else 100000000
        self.ema_restart_decay = ema_restart_decay
        # self.interpolation = interpolation

    def __call__(self, items):
        images = [x[0] for x in items]
        targets = [x[1].copy() for x in items]

        if self.scales is not None: # and self.epoch < self.stop_epoch:
            sz = random.choice(self.scales)
            original_sizes = [image.shape[-2:] for image in images]
            images = resize(torch.cat([img[None] for img in images], dim=0), [sz, sz])
            for target, (original_h, original_w) in zip(targets, original_sizes):
                if "camera_K" in target:
                    camera_k = target["camera_K"].clone()
                    camera_k[0, 0] *= sz / original_w
                    camera_k[0, 2] *= sz / original_w
                    camera_k[1, 1] *= sz / original_h
                    camera_k[1, 2] *= sz / original_h
                    target["camera_K"] = camera_k
                target["size"] = torch.tensor([sz, sz])
                target["image_size_before_padding"] = torch.tensor([sz, sz])
        else:
            max_h = max(img.shape[-2] for img in images)
            max_w = max(img.shape[-1] for img in images)
            target_h = max(max_h, 640)
            target_w = max(max_w, 640)
            target_h += (32 - target_h % 32) % 32
            target_w += (32 - target_w % 32) % 32
            for image, target in zip(images, targets):
                original_h, original_w = image.shape[-2:]
                target["image_size_before_padding"] = torch.tensor([original_h, original_w])
                if "lines" in target:
                    line_scale = target["lines"].new_tensor([
                        original_w / target_w,
                        original_h / target_h,
                        original_w / target_w,
                        original_h / target_h,
                    ])
                    target["lines"] = target["lines"] * line_scale
                target["size"] = torch.tensor([target_h, target_w])
            images = torch.stack([
                F.pad(img, (0, target_w - img.shape[-1], 0, target_h - img.shape[-2]))
                for img in images
            ], dim=0)

        return images, targets
