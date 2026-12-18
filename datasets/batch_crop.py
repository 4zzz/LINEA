"""Bucketed, bounded camera-centred crop batches for Monolines3D training."""

from dataclasses import dataclass
import math
import random

from PIL import Image
import torch
from torch.utils.data import Sampler

from .transforms import _clip_lines3d_to_projected_lines
from .depth import DEPTH_FIELDS, resize_depth_target


def camera_crop_center(image_size, camera_k=None):
    """Native principal point, or image centre when no calibration is available."""
    width, height = image_size
    if camera_k is None:
        return width / 2., height / 2.
    k = torch.as_tensor(camera_k, dtype=torch.float64)
    if (k.shape != (3, 3) or not torch.isfinite(k).all()
            or not torch.allclose(k[2], k.new_tensor([0., 0., 1.]), atol=1e-6, rtol=0)):
        raise ValueError('Camera-centred crops require finite pinhole camera_K [3,3]')
    cx, cy = float(k[0, 2]), float(k[1, 2])
    if not (0 < cx < width and 0 < cy < height):
        raise ValueError('Camera principal point must lie inside the source image for an in-bounds centred crop')
    return cx, cy


def centered_extent(image_size, center, max_upscale):
    """Largest symmetric footprint about the principal point at the resize cap."""
    width, height = image_size
    cx, cy = center
    max_width, max_height = math.floor(width * max_upscale), math.floor(height * max_upscale)
    # Calibration/image-size scaling often introduces sub-millipixel roundoff.
    # Integer crop offsets already allow half a pixel of centring error; do not
    # shrink a whole 32-pixel block because a boundary misses by a few ulps.
    tolerance = 1e-3
    return (min(max_width, 2 * min(cx, width - cx) * max_width / width + tolerance),
            min(max_height, 2 * min(cy, height - cy) * max_height / height + tolerance))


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
                 pixel_range=(262144, 409600), aspect_range=(0.5, 2.0), drop_last=True):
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
        self.drop_last = drop_last
        self.sizes = [tuple(size) for size in sizes] if sizes is not None else None
        self.pixel_range, self.aspect_range = pixel_range, aspect_range
        self.resolution_cap = (max(max(size) for size in self.sizes) if self.sizes is not None
                               else math.sqrt(pixel_range[1] * max(aspect_range[1], 1 / aspect_range[0])))
        self.max_upscale, self.seed, self.epoch = max_upscale, seed, 0
        self._crop_centers = {}
        self._indexed_centers = (dataset.entries.load_crop_centers()
                                 if hasattr(dataset.entries, 'load_crop_centers') else None)
        # Read cached image headers, never decode images in the sampler.
        if hasattr(dataset.entries, 'image_sizes'):
            self.image_sizes = dataset.entries.image_sizes
        else:
            self.image_sizes = [entry['image_size'] for entry in dataset.entries]
        for width, height in self.image_sizes:
            if min(width, height) * max_upscale < 32:
                raise ValueError('Image too small for a 32-pixel crop at batch_crop_max_upscale')

    def __len__(self):
        full, leftover = divmod(len(self.sampler), self.batch_size)
        return full + int(bool(leftover) and not self.drop_last)

    def set_epoch(self, epoch):
        self.epoch = epoch
        self.sampler.set_epoch(epoch)

    def _bucket(self, index):
        width, height = self.image_sizes[index]
        # Above the largest requested canvas, native megapixels no longer matter.
        resolution = min(math.sqrt(width * height), self.resolution_cap)
        return round(math.log2(width / height) * 2), math.floor(math.log2(resolution / 128) * 2)

    def _crop_center(self, index):
        if self._indexed_centers is not None:
            return self._indexed_centers[index]
        # Read only this batch's calibration on first use, retaining two scalars
        # per image. Lazy annotations never need a full startup scan for cropping.
        if index not in self._crop_centers:
            if hasattr(self.dataset, 'get_image_camera_K'):
                camera_k = self.dataset.get_image_camera_K(index)
            else:
                camera_k = self.dataset.entries[index].get('camera_K')
            self._crop_centers[index] = camera_crop_center(self.image_sizes[index], camera_k)
        return self._crop_centers[index]

    def _batch(self, indices, rng):
        widths, heights = zip(*(self.image_sizes[index] for index in indices))
        extents = [centered_extent(self.image_sizes[index], self._crop_center(index), self.max_upscale)
                   for index in indices]
        max_w, max_h = min(extent[0] for extent in extents), min(extent[1] for extent in extents)
        if min(max_w, max_h) < 32:
            raise ValueError('Insufficient image content around the principal point for a 32-pixel centred crop at batch_crop_max_upscale')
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
        stop = len(remaining) - self.batch_size + 1 if self.drop_last else len(remaining)
        for start in range(0, stop, self.batch_size):
            yield self._batch(remaining[start:start + self.batch_size], rng)


def resize_crop_sample(image, target, request, max_upscale, normalization=None):
    """Centre on the principal point and transform paired pixel/camera geometry.

    Integer crop offsets preserve the existing RGB/depth sampling convention;
    the resulting principal point is within half a pixel of the canvas centre.
    CropSample.seed is retained for replay compatibility, not crop translation.
    """
    height, width = request.height, request.width
    original_w, original_h = image.size
    cx, cy = camera_crop_center(image.size, target.get('camera_K'))
    scale = max(height / (2 * min(cy, original_h - cy)),
                width / (2 * min(cx, original_w - cx)))
    # Ceil avoids losing the symmetric footprint to integer resize rounding.
    resized_h = min(math.floor(original_h * max_upscale), max(height, math.ceil(original_h * scale - 1e-9)))
    resized_w = min(math.floor(original_w * max_upscale), max(width, math.ceil(original_w * scale - 1e-9)))
    sx, sy = resized_w / original_w, resized_h / original_h
    left, top = round(cx * sx - width / 2), round(cy * sy - height / 2)
    if not (0 <= left <= resized_w - width and 0 <= top <= resized_h - height):
        raise ValueError('Requested camera-centred crop exceeds the in-bounds footprint at batch_crop_max_upscale')
    image = image.resize((resized_w, resized_h), Image.Resampling.BILINEAR)
    image = image.crop((left, top, left + width, top + height))
    target = target.copy()
    resize_depth_target(target, (resized_h, resized_w))
    for field in DEPTH_FIELDS:
        if field in target:
            target[field] = target[field][top:top + height, left:left + width]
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
