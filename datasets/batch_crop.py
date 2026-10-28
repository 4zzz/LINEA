"""Bucketed, bounded resize/crop batches for Monolines3D training."""

from dataclasses import dataclass
import math
import random

from PIL import Image
import torch
from torch.utils.data import Sampler

from .transforms import _clip_lines3d_to_projected_lines


@dataclass(frozen=True)
class CropSample:
    index: int
    height: int
    width: int
    seed: int
    max_upscale: float


class ResizeCropBatchSampler(Sampler):
    """Group similarly sized images; send geometry to workers before ToTensor.

    Leftovers from buckets are combined, so bucketing does not discard extra
    samples. Even a mixed leftover batch respects the smallest image's limit.
    The underlying DistributedSampler gives every rank equal batch counts.
    """

    def __init__(self, dataset, sampler, batch_size, sizes=None, max_upscale=1.25, seed=0,
                 pixel_range=(262144, 409600), aspect_range=(0.5, 2.0)):
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError('batch_size_train must be a positive integer')
        if not math.isfinite(max_upscale) or max_upscale <= 0:
            raise ValueError('batch_crop_max_upscale must be positive and finite')
        if sizes is not None:
            if not isinstance(sizes, (list, tuple)) or not sizes or any(
                not isinstance(size, (list, tuple)) or len(size) != 2 or any(
                    not isinstance(v, int) or isinstance(v, bool) or v < 32 or v % 32
                    for v in size) for size in sizes):
                raise ValueError('batch_crop_sizes must contain (height, width) multiples of 32')
        else:
            for name, bounds in (('batch_crop_pixel_range', pixel_range),
                                 ('batch_crop_aspect_range', aspect_range)):
                if (not isinstance(bounds, (list, tuple)) or len(bounds) != 2
                    or any(not isinstance(v, (int, float)) or isinstance(v, bool)
                           or not math.isfinite(v) or v <= 0 for v in bounds)
                    or bounds[0] > bounds[1]):
                    raise ValueError(f'{name} must be a finite positive (minimum, maximum) range')
            if pixel_range[0] * min(aspect_range[0], 1 / aspect_range[1]) < 32**2:
                raise ValueError('batch_crop ranges must allow both dimensions to reach 32 pixels')
        self.dataset, self.sampler = dataset, sampler
        self.batch_size = batch_size
        self.sizes = [tuple(size) for size in sizes] if sizes is not None else None
        self.pixel_range, self.aspect_range = pixel_range, aspect_range
        self.resolution_cap = (max(max(size) for size in self.sizes) if self.sizes is not None
                               else math.sqrt(pixel_range[1] * max(aspect_range[1], 1 / aspect_range[0])))
        self.max_upscale, self.seed, self.epoch = max_upscale, seed, 0
        # Read cached image headers, never decode images in the sampler.
        if hasattr(dataset.entries, 'image_sizes'):
            self.image_sizes = dataset.entries.image_sizes
        else:
            self.image_sizes = [entry['image_size'] for entry in dataset.entries]
        for width, height in self.image_sizes:
            if min(width, height) * max_upscale < 32:
                raise ValueError('Image too small for a 32-pixel crop at batch_crop_max_upscale')

    def __len__(self):
        return len(self.sampler) // self.batch_size

    def set_epoch(self, epoch):
        self.epoch = epoch
        self.sampler.set_epoch(epoch)

    def _bucket(self, index):
        width, height = self.image_sizes[index]
        # Above the largest requested canvas, native megapixels no longer matter.
        resolution = min(math.sqrt(width * height), self.resolution_cap)
        return round(math.log2(width / height) * 2), math.floor(math.log2(resolution / 128) * 2)

    def _batch(self, indices, rng):
        widths, heights = zip(*(self.image_sizes[index] for index in indices))
        max_h, max_w = min(heights) * self.max_upscale, min(widths) * self.max_upscale
        if self.sizes is None:
            # MoGe's aspect/area sampling, independent of native image size.
            area = rng.uniform(*self.pixel_range)
            aspect = rng.uniform(*self.aspect_range)
            height, width = int(math.sqrt(area / aspect)), int(math.sqrt(area * aspect))
        else:
            candidates = [size for size in self.sizes if size[0] <= max_h and size[1] <= max_w]
            aspect = sum(math.log(w / h) for w, h in zip(widths, heights)) / len(indices)
            if candidates:
                weights = [math.exp(-4 * abs(math.log(w / h) - aspect)) for h, w in candidates]
                height, width = rng.choices(candidates, weights=weights)[0]
            else:
                height, width = min(self.sizes, key=lambda size: abs(math.log(size[1] / size[0]) - aspect))
        scale = min(1., max_h / height, max_w / width)
        height = max(32, math.floor(height * scale / 32) * 32)
        width = max(32, math.floor(width * scale / 32) * 32)
        return [CropSample(index, height, width, rng.randrange(2**63), self.max_upscale) for index in indices]

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch * 1000003 + getattr(self.sampler, 'rank', 0))
        buckets = {}
        for index in self.sampler:
            bucket = buckets.setdefault(self._bucket(index), [])
            bucket.append(index)
            if len(bucket) == self.batch_size:
                yield self._batch(bucket, rng)
                bucket.clear()
        remaining = [index for bucket in buckets.values() for index in bucket]
        rng.shuffle(remaining)
        for start in range(0, len(remaining) - self.batch_size + 1, self.batch_size):
            yield self._batch(remaining[start:start + self.batch_size], rng)


def resize_crop_sample(image, target, request, max_upscale, normalization=None):
    """Transform PIL pixels, intrinsics and paired segments in pixel space."""
    rng = random.Random(request.seed)
    height, width = request.height, request.width
    original_w, original_h = image.size
    scale = max(height / original_h, width / original_w)
    resized_h = min(math.floor(original_h * max_upscale), max(height, round(original_h * scale)))
    resized_w = min(math.floor(original_w * max_upscale), max(width, round(original_w * scale)))
    if resized_h < height or resized_w < width:
        raise ValueError('Requested crop exceeds batch_crop_max_upscale')
    image = image.resize((resized_w, resized_h), Image.Resampling.BILINEAR)
    top, left = rng.randrange(resized_h - height + 1), rng.randrange(resized_w - width + 1)
    image = image.crop((left, top, left + width, top + height))
    target = target.copy()
    sx, sy = resized_w / original_w, resized_h / original_h
    if 'camera_K' in target:
        affine = target['camera_K'].new_tensor([[sx, 0, -left], [0, sy, -top], [0, 0, 1]])
        target['camera_K'] = affine @ target['camera_K']

    lines = target['lines'] * target['lines'].new_tensor([sx, sy, sx, sy])
    lines = lines - lines.new_tensor([left, top, left, top])
    points = lines.reshape(-1, 2, 2)
    delta = points[:, 1] - points[:, 0]
    lower = lines.new_zeros(len(lines))
    upper = lines.new_ones(len(lines))
    keep = torch.isfinite(lines).all(dim=1)
    # Parametric rectangle clipping also handles vertical/reversed segments.
    for axis, maximum in ((0, width - 1), (1, height - 1)):
        start, direction = points[:, 0, axis], delta[:, axis]
        parallel = direction == 0
        keep &= ~parallel | ((start >= 0) & (start <= maximum))
        denominator = torch.where(parallel, torch.ones_like(direction), direction)
        t0, t1 = -start / denominator, (maximum - start) / denominator
        lower = torch.maximum(lower, torch.where(parallel, lower, torch.minimum(t0, t1)))
        upper = torch.minimum(upper, torch.where(parallel, upper, torch.maximum(t0, t1)))
    clipped = (points[:, :1] + torch.stack((lower, upper), dim=1)[..., None] * delta[:, None]).reshape(-1, 4)
    keep &= (upper > lower) & ((clipped[:, 2:] - clipped[:, :2]).norm(dim=1) > 1e-6)
    if 'lines3d' in target and len(target['lines3d']):
        if len(target['lines3d']) != len(lines):
            raise ValueError('Resize/crop requires paired 2D/3D line targets')
        xyz = target['lines3d'][keep]
        if normalization is not None:
            mean, std = (xyz.new_tensor(normalization[key]).repeat(2) for key in ('mean', 'std'))
            xyz = xyz * std + mean
        xyz = _clip_lines3d_to_projected_lines(xyz, lines[keep], clipped[keep])
        if normalization is not None:
            xyz = (xyz - mean) / std
        target['lines3d'] = xyz
    target['lines'] = clipped[keep]
    for field in ('labels', 'area', 'iscrowd'):
        if field in target:
            target[field] = target[field][keep]
    target['size'] = torch.tensor([height, width])
    target['image_size_before_padding'] = target['size'].clone()
    return image, target


def stack_crop_batch(items):
    images, targets = zip(*items)
    return torch.stack(images), list(targets)
