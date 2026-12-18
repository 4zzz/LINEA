import os
import argparse
from bisect import bisect_right
from dataclasses import replace
from pathlib import Path
import warnings
import json
import math
import zipfile
from typing import Tuple, List
import numpy as np
import numpy.typing as npt
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from PIL import Image
import torchvision.transforms.functional as F

import datasets.transforms as T

def save_json(file, data):
    f = open(file, "w")
    json.dump(data, f, indent = 6)
    f.close()

DEFAULT_SCENE_IMAGES_DIR = "images"
DEFAULT_SCENE_ANNOTATIONS_DIR = "limap_annotations"
DEFAULT_SCENE_ANNOTATIONS_FILE = "limap_annotations.zip"

class DirectoryAnnotationSource:
    def __init__(self, annotations_dir: Path):
        self.annotations_dir = Path(annotations_dir)

    def info(self):
        if self.annotations_dir.is_symlink():
            return {
                "symlink": str(self.annotations_dir.resolve(strict=True))
            }

        return "regular_dir"

    def iter_annotations(self):
        """
        Yields:
            rel_annotation_path: Path
            load_annotation: callable returning parsed JSON
            debug_path: printable source path
        """
        for annotation_json_path in self.annotations_dir.rglob("*.json"):
            rel_annotation_path = annotation_json_path.relative_to(self.annotations_dir)

            def load_annotation(path=annotation_json_path):
                with path.open("r", encoding="utf-8") as f:
                    return json.load(f)

            yield rel_annotation_path, load_annotation, annotation_json_path


class ZipAnnotationSource:
    def __init__(self, zip_path: Path, scene_annotations_dir=DEFAULT_SCENE_ANNOTATIONS_DIR):
        self.zip_path = Path(zip_path)
        self.scene_annotations_dir = scene_annotations_dir

    def info(self):
        return {
            "zip": str(self.zip_path.resolve(strict=True))
        }

    def iter_annotations(self):
        """
        Supports zip layouts like:

            foo.jpg.json
            subdir/foo.jpg.json

        and also:

            limap_annotations/foo.jpg.json
            limap_annotations/subdir/foo.jpg.json
        """
        with zipfile.ZipFile(self.zip_path, "r") as zf:
            names = zf.namelist()

            for name in names:
                if name.endswith("/"):
                    continue

                if not name.endswith(".json"):
                    continue

                if name.startswith("__MACOSX/"):
                    continue

                rel_annotation_path = self._normalize_zip_member_name(name)

                if rel_annotation_path is None:
                    continue

                def load_annotation(member_name=name):
                    with zf.open(member_name, "r") as f:
                        return json.load(f)

                debug_path = f"{self.zip_path}!{name}"

                yield rel_annotation_path, load_annotation, debug_path

    def _normalize_zip_member_name(self, name: str) -> Path | None:
        path = Path(name)

        parts = path.parts

        # Handle zips that contain:
        #   limap_annotations/foo.jpg.json
        if len(parts) >= 2 and parts[0] == self.scene_annotations_dir:
            path = Path(*parts[1:])

        # Safety / cleanup: ignore weird absolute or parent-relative paths
        if path.is_absolute():
            return None

        if ".." in path.parts:
            return None

        return path


class H5AnnotationSource:
    """Read the packed JSON layout used by rgblines3d.annotations H5 files."""

    def __init__(self, h5_path: Path):
        self.h5_path = Path(h5_path)

    def info(self):
        return {"h5": str(self.h5_path.resolve(strict=True))}

    def iter_annotations(self):
        import h5py

        with h5py.File(self.h5_path, "r") as file:
            image_names = file["image_names"].asstr()[:]
            offsets = file["offsets"][:]
            json_bytes = file["json_bytes"]
            if (image_names.ndim != 1 or offsets.shape != (len(image_names) + 1,)
                    or json_bytes.ndim != 1):
                raise ValueError(f"Invalid H5 annotation index: {self.h5_path}")

            for index, image_name in enumerate(image_names):
                image_path = Path(image_name)
                if image_path.is_absolute() or ".." in image_path.parts or not image_path.parts:
                    continue

                # Match the logical paths yielded by directory and ZIP sources.
                rel_annotation_path = Path(f"{image_name}.json")

                def load_annotation(record_index=index):
                    start, end = map(int, offsets[record_index:record_index + 2])
                    if not 0 <= start <= end <= len(json_bytes):
                        raise ValueError(f"Invalid H5 annotation offsets: {start}, {end}")
                    return json.loads(json_bytes[start:end].tobytes())

                yield rel_annotation_path, load_annotation, f"{self.h5_path}!{image_name}"


class ProjectedLineAnnotations:
    """Look up supplemental H5 records by image path, independently of split order."""

    def __init__(self, scenes, images_dir, filename, max_open):
        from .lazy_annotations import AnnotationReader, _records

        self.reader = AnnotationReader(max_open)
        self.records = {}
        for scene in scenes:
            source = {'kind': 'h5', 'path': str(scene / filename)}
            for name, row in _records(source):
                image_path = str(scene / images_dir / name)
                if image_path in self.records:
                    raise ValueError(f'Duplicate projected annotation for {image_path}')
                self.records[image_path] = source, row

    def load(self, image_path):
        if image_path not in self.records:
            raise KeyError(f'Missing projected annotation for {image_path}')
        return self.reader.load(*self.records[image_path])


def build_args(parser, required=None):
    required_arg = {}
    if required is not None:
        required_arg['required'] = required

    parser.add_argument('--mono3d_dataset_root', type=str, **required_arg)
    parser.add_argument('--mono3d_extra_train_roots', nargs='+', default=None,
                        help='Additional datasets whose eligible images are all used for training only.')
    validation_group = parser.add_mutually_exclusive_group()
    validation_group.add_argument(
        '--mono3d_validation_samples',
        nargs='*',
        default=None,
        metavar='IMAGE_PATH',
        help='Validation image paths relative to the dataset root; defaults to every fifth sample per scene.',
    )
    validation_group.add_argument(
        '--mono3d_validation_samples_file',
        type=str,
        default=None,
        metavar='JSON_PATH',
        help='JSON list of validation image paths; the JSON file path may be absolute or relative to the dataset root.',
    )
    parser.add_argument(
        '--mono3d_validation_scene_sample_count', type=int, default=None,
        help='Number of leading paths in the validation list drawn from fully held-out scenes.',
    )
    parser.add_argument('--mono3d_single_scene_root', type=bool, default=False)
    parser.add_argument('--mono3d_preload_images', type=bool, default=False)
    parser.add_argument('--mono3d_load_depth', action='store_true', default=False,
                        help='Lazily load per-image MoGe depth/mask NPZ targets before augmentation.')
    parser.add_argument('--mono3d_scene_depth_dir', type=str, default='depth',
                        help='Depth directory relative to each scene; may be a symlink.')
    parser.add_argument('--mono3d_scene_images_dir', type=str, default=DEFAULT_SCENE_IMAGES_DIR)
    parser.add_argument('--mono3d_scene_annotations_dir', type=str, default=DEFAULT_SCENE_ANNOTATIONS_DIR)
    parser.add_argument('--mono3d_train_projected_annotations_file', type=str, default=None,
                        help='Per-scene H5 containing additional from_projected_limap_tracks for training images.')
    parser.add_argument(
        '--mono3d_scene_annotations_file', type=str, default=DEFAULT_SCENE_ANNOTATIONS_FILE,
        help='Scene annotation ZIP or H5 file; a missing ZIP also tries the same stem with .h5 or .hdf5.',
    )
    parser.add_argument(
        '--mono3d_use_image_normalized_target_line_coords',
        action='store_true',
        default=False,
        help='Deprecated compatibility option; 2D lines are normalized once after geometric transforms.',
    )
    parser.add_argument('--mono3d_normalize_line_space', action='store_true', default=False)
    parser.add_argument('--mono3d_do_not_normalize_images', action='store_true', default=False)
    parser.add_argument('--mono3d_train2d', action='store_true', default=False)
    parser.add_argument('--mono3d_strict', action='store_true', default=False)
    parser.add_argument(
        '--mono3d_invalid_line_filter',
        choices=('none', 'lines', 'samples'),
        default='none',
        help='Keep invalid geometry, remove invalid lines, or remove their entire samples.',
    )
    parser.add_argument('--mono3d_invalid_line_min_depth', type=float, default=1e-6)
    parser.add_argument('--mono3d_invalid_line_min_length', type=float, default=1e-8)
    parser.add_argument('--mono3d_invalid_line_max_abs_coordinate', type=float, default=1e6)
    parser.add_argument('--mono3d_trim_3d_lines_to_2d', action='store_true', default=False)
    parser.add_argument('--mono3d_record_3d_line_trimming', action='store_true', default=False)


class Monolines3D(torch.utils.data.Dataset):
    def __init__(
        self,
        root_dir,
        split,
        train2d,
        use_image_normalized_target_line_coords,
        normalize_3d_line_space,
        do_not_normalize_images,
        preload,
        strict,
        single_scene_root=False,
        invalid_line_filter='none',
        invalid_line_min_depth=1e-6,
        invalid_line_min_length=1e-8,
        invalid_line_max_abs_coordinate=1e6,
        trim_3d_lines_to_2d=False,
        record_3d_line_trimming=False,
        transforms=None,
        experiment_dir=None,
        scene_images_dir=DEFAULT_SCENE_IMAGES_DIR,
        scene_annotations_dir=DEFAULT_SCENE_ANNOTATIONS_DIR,
        scene_annotations_file=DEFAULT_SCENE_ANNOTATIONS_FILE,
        validation_samples=None,
        validation_samples_file=None,
        lazy_annotations=False,
        index_cache_dir=None,
        index_workers=0,
        lazy_max_open_files=8,
        index_require_cache=False,
        load_depth=False,
        scene_depth_dir='depth',
        train_projected_annotations_file=None,
        validation_scene_sample_count=None,
    ):
        self.split = split
        self.train2d = train2d
        self.use_image_normalized_target_line_coords = use_image_normalized_target_line_coords
        self.normalize_3d_line_space = normalize_3d_line_space
        self.do_not_normalize_images = do_not_normalize_images
        self.preload = preload
        self.transforms = transforms
        self.lazy_annotations = lazy_annotations
        self.load_depth = load_depth
        self.scene_depth_dir = Path(scene_depth_dir)
        if self.scene_depth_dir.is_absolute() or '..' in self.scene_depth_dir.parts or not self.scene_depth_dir.parts:
            raise ValueError('scene_depth_dir must be a path relative to each scene')
        if invalid_line_filter not in {'none', 'lines', 'samples'}:
            raise ValueError(
                "invalid_line_filter must be one of 'none', 'lines', or 'samples', "
                f"got {invalid_line_filter!r}"
            )
        self.invalid_line_filter = invalid_line_filter
        self.invalid_line_min_depth = invalid_line_min_depth
        self.invalid_line_min_length = invalid_line_min_length
        self.invalid_line_max_abs_coordinate = invalid_line_max_abs_coordinate
        self.trim_3d_lines_to_2d = trim_3d_lines_to_2d
        self.record_3d_line_trimming = record_3d_line_trimming

        self.scene_images_dir = scene_images_dir
        self.scene_annotations_dir = scene_annotations_dir
        self.scene_annotations_file = scene_annotations_file

        if not os.path.isdir(root_dir):
            raise FileNotFoundError(f"Dataset root '{root_dir}' is not a directory.")

        root_dir = Path(root_dir)
        if validation_samples is not None and validation_samples_file is not None:
            raise ValueError('Specify only one of validation_samples and validation_samples_file.')
        if validation_samples_file is not None and split in {'train', 'val'}:
            samples_file = Path(validation_samples_file)
            if not samples_file.is_absolute():
                samples_file = root_dir / samples_file
            with samples_file.open('r', encoding='utf-8') as file:
                validation_samples = json.load(file)
            if not isinstance(validation_samples, list) or not all(
                isinstance(sample, str) for sample in validation_samples
            ):
                raise ValueError(
                    f'Validation samples JSON file must contain a list of image path strings: {samples_file}'
                )

        self.validation_samples = None
        self.validation_groups = {}
        if validation_samples is not None:
            if isinstance(validation_samples, (str, os.PathLike)):
                validation_samples = [validation_samples]
            ordered_paths = []
            for sample in validation_samples:
                path = Path(sample)
                if path.is_absolute() or '..' in path.parts or not path.parts:
                    raise ValueError(f'Validation sample must be an image path relative to the dataset root: {sample!r}')
                ordered_paths.append(path)
            self.validation_samples = set(ordered_paths)
        if split == 'val' and validation_scene_sample_count is not None:
            if (self.validation_samples is None or type(validation_scene_sample_count) is not int
                    or not 0 < validation_scene_sample_count < len(ordered_paths)):
                raise ValueError('mono3d_validation_scene_sample_count must split an ordered validation list '
                                 'into two nonempty parts')
            if len(ordered_paths) != len(self.validation_samples):
                raise ValueError('Grouped validation requires unique image paths')
            datasets = {'megadepth': 'megadepth', 'scannetpp': 'scannet'}
            for index, path in enumerate(ordered_paths):
                dataset = datasets.get(path.parts[0])
                if dataset is None:
                    raise ValueError(f'Unsupported dataset in grouped validation: {path}')
                subset = 'scenes' if index < validation_scene_sample_count else 'samples'
                self.validation_groups[str(root_dir / path)] = f'{dataset}_{subset}'
        missing_validation_samples = set(self.validation_samples or ())

        if single_scene_root:
            self.scenes = [Path(root_dir)]
        else:
            print("Looking for scenes in '", root_dir, "'...")
            self.scenes = self.find_scene_roots(root_dir)

        # Scale is lightweight scene metadata, independent of annotation
        # eligibility. Read it once per constructor, including warm lazy loads.
        self.scene_scale_metadata = {
            str(scene): self._load_scene_scale(scene) for scene in self.scenes
        }
        self.used_data = []
        self.entries = []
        self.projected_annotations_file = train_projected_annotations_file if split == 'train' else None
        self.projected_annotations = None
        if self.projected_annotations_file is not None:
            self.projected_annotations = ProjectedLineAnnotations(
                self.scenes, self.scene_images_dir, self.projected_annotations_file, lazy_max_open_files)

        # Optional: set args.mono3d_strict = True if you want missing files to crash
        self.strict = strict

        if self.lazy_annotations:
            from .lazy_annotations import initialize_lazy_dataset
            initialize_lazy_dataset(self, root_dir, index_cache_dir, index_workers,
                                    lazy_max_open_files, index_require_cache, experiment_dir)
            return

        sample_id_counter = 0
        for scene_root in self.scenes:
            print('Loading scene', scene_root)
            images_dir = scene_root / self.scene_images_dir
            annotations_dir = scene_root / self.scene_annotations_dir

            if not images_dir.exists():
                self._problem(f"Missing images dir: {images_dir}")
                continue

            try:
                annotation_source = self._get_annotation_source(scene_root)
            except Exception as e:
                self._problem(f"Cannot load annotations for: {scene_root} ({e})")
                continue

            scene_info = {
                "scene_root": str(scene_root),
                "images": self._dir_info(images_dir),
                "annotations": annotation_source.info(),
                "scene_scale": self.scene_scale_metadata[str(scene_root)],
                "used_images": [],
                "missing_images": [],
                "bad_annotations": [],
                "filtered_lines": [],
                "trimmed_lines": [],
                "line_filtering": {
                    "mode": self.invalid_line_filter,
                    "thresholds": {
                        "min_depth": self.invalid_line_min_depth,
                        "min_length": self.invalid_line_min_length,
                        "max_abs_coordinate": self.invalid_line_max_abs_coordinate,
                    },
                    "summary": {
                        "affected_views": 0,
                        "skipped_lines": 0,
                        "skipped_views": 0,
                    },
                },
                "line_trimming": {
                    "enabled": self.trim_3d_lines_to_2d,
                    "record_line_details": self.record_3d_line_trimming,
                    "summary": {
                        "affected_views": 0,
                        "trimmed_lines": 0,
                        "unchanged_lines": 0,
                        "untrimmable_lines": 0,
                    },
                },
            }

            scene_image_counter = -1
            if self.projected_annotations is not None:
                scene_info['projected_annotations'] = str(scene_root / self.projected_annotations_file)
            for rel_annotation_path, load_annotation, debug_annotation_path in annotation_source.iter_annotations():
                scene_image_counter += 1
                #rel_annotation_path = annotation_json_path.relative_to(annotations_dir)

                # Example:
                #   limap_annotations/subdir/img_001.jpg.json
                # maps to:
                #   images/subdir/img_001.jpg
                #rel_image_path = rel_annotation_path.with_suffix("")
                rel_image_path = rel_annotation_path.with_suffix("")

                image_path = images_dir / rel_image_path

                if not image_path.exists():
                    msg = (
                        f"Missing image for annotation:\n"
                        f"  annotation: {debug_annotation_path}\n"
                        f"  expected image: {image_path}"
                    )
                    scene_info["missing_images"].append(str(rel_image_path))
                    self._problem(msg)
                    continue

                is_validation_sample = scene_image_counter % 5 == 0
                if self.validation_samples is not None:
                    sample_path = image_path.relative_to(root_dir)
                    is_validation_sample = sample_path in self.validation_samples
                    missing_validation_samples.discard(sample_path)

                if split == 'train' and is_validation_sample:
                    continue
                elif split == 'val' and not is_validation_sample:
                    continue

                try:
                    annotation = load_annotation()
                except Exception as e:
                    scene_info["bad_annotations"].append(str(rel_annotation_path))
                    self._problem(f"Could not load annotation: {debug_annotation_path} ({e})")
                    continue

                # This path should be directly loadable by cv2/PIL/etc.
                # resolve() is nice here because it also resolves images_dir symlink.
                loadable_image_path = image_path #image_path.resolve()

                try:
                    # Read only the header; target pixels must match the image
                    # that will actually be decoded, even if file metadata is stale.
                    with Image.open(loadable_image_path) as image:
                        image_size = image.size
                except Exception as e:
                    scene_info["missing_images"].append(str(rel_image_path))
                    self._problem(f"Could not read image size for {image_path} ({e})")
                    continue

                try:
                    pixel_scale = self._annotation_to_image_scale(annotation, image_size)
                except Exception as e:
                    scene_info["bad_annotations"].append(str(rel_annotation_path))
                    self._problem(f"Invalid annotation image dimensions: {debug_annotation_path} ({e})")
                    continue

                entry = {
                    "sample_id": sample_id_counter,
                    "image_path": str(loadable_image_path),
                    "image_size": image_size,
                    "scene_metres_per_unit": self.scene_scale_metadata[str(scene_root)]["metres_per_unit"],
                }
                if self.load_depth:
                    from .depth import depth_file
                    entry['depth_path'] = str(depth_file(scene_root, self.scene_depth_dir, rel_image_path))

                try:
                    lines2d, lines3d, filtering, trimming = self.resolve_target_lines(annotation, pixel_scale)

                    if filtering['skipped_lines']:
                        filtered_view = {
                            "annotation": str(rel_annotation_path),
                            "image": str(rel_image_path),
                            **filtering,
                        }
                        scene_info["filtered_lines"].append(filtered_view)
                        summary = scene_info["line_filtering"]["summary"]
                        summary["affected_views"] += 1
                        summary["skipped_lines"] += filtering['removed_line_count']
                        summary["skipped_views"] += int(filtering['sample_skipped'])

                    if self.trim_3d_lines_to_2d:
                        summary = scene_info["line_trimming"]["summary"]
                        summary["trimmed_lines"] += trimming['trimmed_line_count']
                        summary["unchanged_lines"] += trimming['unchanged_line_count']
                        summary["untrimmable_lines"] += trimming['untrimmable_line_count']

                    if trimming['trimmed_line_count'] or trimming['untrimmable_line_count']:
                        trimmed_view = {
                            "annotation": str(rel_annotation_path),
                            "image": str(rel_image_path),
                            "trimmed_line_count": trimming['trimmed_line_count'],
                            "unchanged_line_count": trimming['unchanged_line_count'],
                            "untrimmable_line_count": trimming['untrimmable_line_count'],
                        }
                        if self.record_3d_line_trimming:
                            trimmed_view["lines"] = trimming['lines']
                        scene_info["trimmed_lines"].append(trimmed_view)
                        summary = scene_info["line_trimming"]["summary"]
                        summary["affected_views"] += 1

                    if filtering['sample_skipped']:
                        continue

                    entry['target_lines2d'] = lines2d
                    entry['target_lines3d'] = lines3d
                except Exception as e:
                    msg = f"Could not resolve line targets for {image_path} ({e})"
                    scene_info["bad_annotations"].append(str(rel_annotation_path))
                    self._problem(msg)

                try:
                    entry['camera_K'] = self.resolve_target_camera(annotation, pixel_scale)
                except Exception as e:
                    msg = f"Could not resolve target camera for {image_path} ({e})"
                    scene_info["bad_annotations"].append(str(rel_annotation_path))
                    self._problem(msg)

                if self.preload:
                    print('Preloading image', loadable_image_path)
                    try:
                        img = self.load_image(loadable_image_path)
                        entry['img'] = img
                    except Exception as e:
                        msg = f"Could not load image {image_path} ({e})"
                        scene_info["missing_images"].append(str(rel_image_path))
                        self._problem(msg)
                        continue

                if self.projected_annotations is not None:
                    self._append_projected_targets(entry)
                self.entries.append(entry)
                sample_id_counter += 1

                scene_info["used_images"].append(str(rel_image_path))

            self.used_data.append(scene_info)

        if split in {'train', 'val'} and missing_validation_samples:
            missing = ', '.join(sorted(path.as_posix() for path in missing_validation_samples))
            raise ValueError(f'Validation samples were not found as image/annotation pairs under {root_dir}: {missing}')

        if self.normalize_3d_line_space:
            print('Computing normalization constants...')
            mean, std = self.line_space_normalization_constants()
            scene_info['line_space_normalization'] = {
                "mean": mean.tolist(),
                "std": std.tolist(),
            }
            self.line_space_normalization = scene_info['line_space_normalization']
            print('Normalizing lines...')
            for i in range(len(self.entries)):
                if 'target_lines3d' in self.entries[i]:
                    self.entries[i]['target_lines3d'] = self.normalize_lines(self.entries[i]['target_lines3d'], std, mean).numpy()

        if experiment_dir is not None and os.path.isdir(experiment_dir):
            path = os.path.join(experiment_dir, f'scene_info_{split}.json')
            save_json(path, self.used_data)


        print('Split:', split)
        print(f"\tFound {len(self.scenes)} scenes")
        print(f"\tLoaded {len(self.entries)} image/annotation pairs")

    def normalize_lines(self, lines, std, mean):
        div = torch.tensor(std.tolist() + std.tolist())
        sub = torch.tensor(mean.tolist() + mean.tolist()) / div
        #print('sub:', sub)
        #print('div:', div)
        return (lines / div) - sub

    def line_space_normalization_constants(self):
        endpoints = []
        for entry in self.entries:
            if 'target_lines3d' not in entry:
                continue
            lines = entry['target_lines3d']
            for line in lines:
                #print(line.shape)
                dim = line.shape[0] // 2
                endpoints.append(line[:dim])
                endpoints.append(line[dim:])
        endpoints = np.array(endpoints)
        mean = endpoints.mean(axis=0)
        std = endpoints.std(axis=0)
        return mean, std

    @staticmethod
    def _load_scene_scale(scene_root):
        """Load one native-unit-to-metre factor; absent files preserve unit scale."""
        path = Path(scene_root) / 'scene_scale.json'
        try:
            with path.open(encoding='utf-8') as file:
                record = json.load(file)
        except FileNotFoundError:
            return {'metres_per_unit': 1.0, 'file': None}
        except (OSError, ValueError) as error:
            raise ValueError(f'Cannot read scene scale {path}: {error}') from error
        value = record.get('metres_per_unit') if isinstance(record, dict) else None
        limits = np.finfo(np.float32)
        numeric = isinstance(value, (int, float)) and not isinstance(value, bool)
        if numeric:
            try:
                value = float(value)
            except OverflowError:
                numeric = False
        if (not numeric or not math.isfinite(value) or value <= 0
                or value < float(limits.smallest_subnormal) or value > float(limits.max)):
            raise ValueError(
                f'Invalid metres_per_unit in {path}: expected a positive finite float32 scalar')
        return {'metres_per_unit': float(value), 'file': str(path)}

    def _get_annotation_source(self, scene_root: Path):
        annotation_path = scene_root / self.scene_annotations_file
        annotations_dir = scene_root / self.scene_annotations_dir
        candidates = [annotation_path]
        if annotation_path.suffix.lower() == '.zip':
            candidates.extend(annotation_path.with_suffix(suffix) for suffix in ('.h5', '.hdf5'))

        for path in candidates:
            if path.is_file():
                if path.suffix.lower() in {'.h5', '.hdf5'}:
                    return H5AnnotationSource(path)
                return ZipAnnotationSource(path, scene_annotations_dir=self.scene_annotations_dir)

        if annotations_dir.is_dir():
            return DirectoryAnnotationSource(annotations_dir)

        raise FileNotFoundError(
            f"Scene has none of {[path.name for path in candidates]} "
            f"or '{self.scene_annotations_dir}' directory: {scene_root}"
        )

    def load_image(self, image_path):
        with Image.open(str(image_path)) as image:
            return image.convert("RGB")

    def _invalid_line_reasons(self, line2d, line3d):
        reasons = []
        if line2d.shape != (2, 2) or not np.isfinite(line2d).all():
            reasons.append({
                "code": "invalid_line2d",
                "shape": list(line2d.shape),
            })
        if line3d.shape != (2, 3) or not np.isfinite(line3d).all():
            reasons.append({
                "code": "invalid_camera_line3d",
                "shape": list(line3d.shape),
            })
            return reasons

        length = float(np.linalg.norm(line3d[1] - line3d[0]))
        if length <= self.invalid_line_min_length:
            reasons.append({
                "code": "degenerate_line3d",
                "length": length,
                "min_length": self.invalid_line_min_length,
            })

        invalid_depth_indices = np.flatnonzero(line3d[:, 2] <= self.invalid_line_min_depth)
        if len(invalid_depth_indices):
            reasons.append({
                "code": "nonpositive_depth",
                "endpoint_indices": invalid_depth_indices.tolist(),
                "depths": line3d[invalid_depth_indices, 2].tolist(),
                "min_depth": self.invalid_line_min_depth,
            })

        max_abs_coordinate = float(np.abs(line3d).max())
        if max_abs_coordinate > self.invalid_line_max_abs_coordinate:
            reasons.append({
                "code": "extreme_camera_coordinate",
                "max_abs_coordinate": max_abs_coordinate,
                "limit": self.invalid_line_max_abs_coordinate,
            })
        return reasons

    def _trim_3d_line_to_2d(self, line2d, line3d, camera_K):
        projected_h = (camera_K @ line3d.T).T
        projected = projected_h[:, :2] / projected_h[:, 2:3]
        projected_delta = projected[1] - projected[0]
        projected_length_squared = float(projected_delta @ projected_delta)
        if not np.isfinite(projected_length_squared) or projected_length_squared <= 1e-12:
            return line3d, {
                "status": "untrimmable",
                "reason": "degenerate_projected_line",
            }

        segment_parameters = np.array([
            np.clip(
                float((endpoint - projected[0]) @ projected_delta) / projected_length_squared,
                0.0,
                1.0,
            )
            for endpoint in line2d
        ], dtype=np.float64)
        closest_projected = projected[0] + segment_parameters[:, None] * projected_delta

        # Image interpolation is not affine in 3D under perspective projection.
        # Convert each image-segment parameter to its matching parameter on X(t).
        z0, z1 = (float(line3d[0, 2]), float(line3d[1, 2]))
        denominators = (1.0 - segment_parameters) * z1 + segment_parameters * z0
        if not np.isfinite(denominators).all() or np.any(np.abs(denominators) <= 1e-12):
            return line3d, {
                "status": "untrimmable",
                "reason": "invalid_perspective_parameter",
                "segment_parameters": segment_parameters.tolist(),
            }

        line_parameters = segment_parameters * z0 / denominators
        trimmed = line3d[0] + line_parameters[:, None] * (line3d[1] - line3d[0])
        endpoint_errors = np.linalg.norm(closest_projected - line2d, axis=1)
        trimmed_length = float(np.linalg.norm(trimmed[1] - trimmed[0]))
        if trimmed_length <= getattr(self, 'invalid_line_min_length', 1e-8):
            return line3d, {
                "status": "untrimmable",
                "reason": "collapsed_trim",
                "segment_parameters": segment_parameters.tolist(),
                "line_parameters": line_parameters.tolist(),
                "endpoint_reprojection_distances": endpoint_errors.tolist(),
            }

        endpoint_movements = np.array([
            min(np.linalg.norm(point - line3d[0]), np.linalg.norm(point - line3d[1]))
            for point in trimmed
        ])
        changed = not np.allclose(np.sort(line_parameters), [0.0, 1.0], atol=1e-8)
        return trimmed.astype(np.float32), {
            "status": "trimmed" if changed else "unchanged",
            "segment_parameters": segment_parameters.tolist(),
            "line_parameters": line_parameters.tolist(),
            "endpoint_3d_movements": endpoint_movements.tolist(),
            "endpoint_reprojection_distances": endpoint_errors.tolist(),
        }

    @staticmethod
    def _annotation_to_image_scale(annotation, image_size):
        """Map annotation camera pixels to actual image pixels, with legacy fallbacks."""
        annotation_size = []
        for axis, actual_size in zip(('width', 'height'), image_size):
            camera_key = f'img_cam_{axis}'
            file_key = f'img_file_{axis}'
            key = camera_key if camera_key in annotation else file_key
            value = annotation.get(key, actual_size)
            try:
                dimension = float(value)
            except (TypeError, ValueError) as e:
                raise ValueError(f'{key} must be a finite positive dimension, got {value!r}') from e
            if isinstance(value, bool) or not np.isfinite(dimension) or dimension <= 0:
                raise ValueError(f'{key} must be a finite positive dimension, got {value!r}')
            annotation_size.append(dimension)
        return np.asarray(np.asarray(image_size) / annotation_size, dtype=np.float32)

    def resolve_target_camera(
            self,
            annotation,
            pixel_scale=None,
        ):
        camera_K = np.array(annotation['camera']['K'], dtype=np.float32)
        if pixel_scale is not None:
            # Scale both full rows, including any skew/off-diagonal entries.
            camera_K[:2] *= np.asarray(pixel_scale, dtype=np.float32)[:, None]
        return camera_K

    def resolve_target_lines(
        self,
        annotation,
        pixel_scale=None,
        *,
        line_group='from_limap_tracks',
        line2d_key='line2d',
    ) -> Tuple[npt.NDArray[any], npt.NDArray[any], npt.NDArray[any], dict, dict] | None:
        camera_K = self.resolve_target_camera(annotation, pixel_scale)

        if line_group in annotation['lines']:
            lines = annotation['lines'][line_group]
            lines2d = []
            lines3d = []
            skipped_lines = []
            trimming_lines = []
            trimming_counts = {
                "trimmed": 0,
                "unchanged": 0,
                "untrimmable": 0,
            }
            for line_index, line in enumerate(lines):
                line2d = np.asarray(line[line2d_key], dtype=np.float32)
                line3d = np.asarray(line['camera']['track3d_trimmed'], dtype=np.float32)
                if pixel_scale is not None and line2d.shape == (2, 2):
                    line2d = line2d * pixel_scale

                if self.invalid_line_filter != 'none':
                    reasons = self._invalid_line_reasons(line2d, line3d)
                    if reasons:
                        skipped_lines.append({
                            "line_index": line_index,
                            "reasons": reasons,
                        })
                        continue

                if self.trim_3d_lines_to_2d:
                    line3d, trimming = self._trim_3d_line_to_2d(line2d, line3d, camera_K)
                    trimming_counts[trimming['status']] += 1
                    if self.record_3d_line_trimming:
                        trimming_lines.append({
                            "line_index": line_index,
                            **trimming,
                        })

                    if trimming['status'] != 'untrimmable' and self.invalid_line_filter != 'none':
                        reasons = self._invalid_line_reasons(line2d, line3d)
                        if reasons:
                            skipped_lines.append({
                                "line_index": line_index,
                                "stage": "after_trimming",
                                "reasons": reasons,
                            })
                            continue

                if not self.trim_3d_lines_to_2d or trimming['status'] == 'untrimmable':
                    projected = (camera_K @ line3d.T).T
                    projected = projected[:, :2] / projected[:, 2:3]
                    direct_error = np.abs(projected - line2d).sum()
                    swapped_error = np.abs(projected[::-1] - line2d).sum()
                    if swapped_error < direct_error:
                        line3d = line3d[::-1].copy()

                # Keep pixel coordinates through geometric transforms. Normalize once
                # in the shared final Normalize transform.
                lines2d.append(np.concatenate([line2d[0], line2d[1]]))
                lines3d.append(np.concatenate([line3d[0], line3d[1]]))

            sample_skipped = bool(skipped_lines) and self.invalid_line_filter == 'samples'
            sample_skip_reason = 'invalid_lines' if sample_skipped else None
            if not lines2d and self.invalid_line_filter != 'none':
                sample_skipped = True
                sample_skip_reason = 'no_valid_lines_after_filtering'

            filtering = {
                "original_line_count": len(lines),
                "valid_line_count": len(lines2d),
                "kept_line_count": 0 if sample_skipped else len(lines2d),
                "removed_line_count": len(lines) if sample_skipped else len(skipped_lines),
                "skipped_lines": skipped_lines,
                "sample_skipped": sample_skipped,
                "sample_skip_reason": sample_skip_reason,
            }
            trimming = {
                "trimmed_line_count": trimming_counts['trimmed'],
                "unchanged_line_count": trimming_counts['unchanged'],
                "untrimmable_line_count": trimming_counts['untrimmable'],
                "lines": trimming_lines,
            }
            return (
                np.asarray(lines2d, dtype=np.float32).reshape(-1, 4),
                np.asarray(lines3d, dtype=np.float32).reshape(-1, 6),
                filtering,
                trimming,
            )
        raise KeyError(f'Missing annotation line group {line_group!r}')

    def _append_projected_targets(self, entry):
        annotation = self.projected_annotations.load(entry['image_path'])
        scale = self._annotation_to_image_scale(annotation, entry['image_size'])
        # The projected track covers the trimmed portion of the 2D detection.
        xy, xyz, filtering, _ = self.resolve_target_lines(
            annotation, scale, line_group='from_projected_limap_tracks', line2d_key='line2d_trimmed')
        if not filtering['sample_skipped'] and len(xy):
            entry['target_lines2d'] = np.concatenate((entry['target_lines2d'], xy))
            entry['target_lines3d'] = np.concatenate((entry['target_lines3d'], xyz))

    def __len__(self):
        return len(self.entries)

    def get_image_camera_K(self, index):
        """Resolve just one calibration for camera-aware batch-size selection.

        The sampler caches principal points after first use. Reuse the bounded,
        per-process annotation reader without materializing line/depth targets.
        """
        entry = self.entries[index]
        if not self.lazy_annotations:
            return entry.get('camera_K')
        source = self._annotation_sources[entry['annotation_source']]
        annotation = self._annotation_reader.load(source, entry['annotation_record'])
        if 'camera' not in annotation or 'K' not in annotation['camera']:
            return None
        pixel_scale = self._annotation_to_image_scale(annotation, entry['image_size'])
        return self.resolve_target_camera(annotation, pixel_scale)

    def __getitem__(self, idx):
        from .batch_crop import CropSample, resize_crop_sample

        crop_request = idx if isinstance(idx, CropSample) else None
        if crop_request is not None:
            idx = crop_request.index
        entry = self.entries[idx]
        if self.lazy_annotations:
            entry = self._load_lazy_entry(entry)

        if self.preload:
            img = entry['img']
        else:
            img = self.load_image(entry['image_path'])

        if self.lazy_annotations and img.size != tuple(entry['image_size']):
            raise RuntimeError(f"Indexed image dimensions changed: {entry['image_path']}. Rebuild the annotation index.")

        w, h = img.size
        target = {}
        lines2d = entry['target_lines2d'].reshape(-1, 4) if 'target_lines2d' in entry else np.empty((0, 4), dtype=np.float32)
        target['labels'] = np.array([0 for _ in lines2d], dtype=np.int64)
        target['area'] = np.array([1 for _ in lines2d])
        target['iscrowd'] = np.array([0 for _ in lines2d])
        target['lines'] = lines2d.astype(np.float32)
        lines3d = entry['target_lines3d'].reshape(-1, 6) if 'target_lines3d' in entry else np.empty((0, 6), dtype=np.float32)
        target['lines3d'] = lines3d.astype(np.float32)

        if 'camera_K' in entry:
            target['camera_K'] = entry['camera_K'].astype(np.float32)
        
        target['image_id'] = np.array([entry['sample_id']])
        target['orig_size'] = np.array([h, w])
        target['size'] = np.array([h, w])

        target = {k: torch.from_numpy(v) for k, v in target.items()}
        target['scene_metres_per_unit'] = torch.tensor(
            entry['scene_metres_per_unit'], dtype=torch.float32)

        target['image_path'] = entry['image_path']

        if self.load_depth:
            from .depth import load_depth_target
            target.update(load_depth_target(entry['depth_path'], img.size, entry.get('camera_K')))

        if crop_request is not None:
            img, target = resize_crop_sample(
                img, target, crop_request, crop_request.max_upscale,
                normalization=getattr(self, 'line_space_normalization', None),
            )

        if self.transforms is not None:
            #img = Image.fromarray(img*255)
            img, target = self.transforms(img, target)

        return img, target

    def _load_lazy_entry(self, reference):
        """Use the same geometry/filtering resolver as eager loading, per sample."""
        entry = reference.copy()
        source = self._annotation_sources[entry['annotation_source']]
        entry['scene_metres_per_unit'] = self.scene_scale_metadata[source['scene_root']]['metres_per_unit']
        if self.load_depth:
            from .depth import depth_file
            relative_image = Path(entry['image_path']).relative_to(source['images_dir'])
            entry['depth_path'] = str(depth_file(source['scene_root'], self.scene_depth_dir, relative_image))
        try:
            annotation = self._annotation_reader.load(source, entry['annotation_record'])
            pixel_scale = self._annotation_to_image_scale(annotation, entry['image_size'])
        except Exception as error:
            raise RuntimeError(f"Cannot read indexed annotation for {entry['image_path']}; "
                               f"rebuild the annotation index if data changed: {error}") from error
        try:
            lines2d, lines3d, filtering, _ = self.resolve_target_lines(annotation, pixel_scale)
        except Exception as error:
            self._problem(f"Could not resolve line targets for {entry['image_path']} ({error})")
        else:
            if filtering['sample_skipped']:
                raise RuntimeError(f"Indexed sample is no longer eligible: {entry['image_path']}. Rebuild the index.")
            entry['target_lines2d'], entry['target_lines3d'] = lines2d, lines3d
        try:
            entry['camera_K'] = self.resolve_target_camera(annotation, pixel_scale)
        except Exception as error:
            self._problem(f"Could not resolve target camera for {entry['image_path']} ({error})")
        if self.projected_annotations is not None:
            self._append_projected_targets(entry)
        return entry

    def find_scene_roots(self, dataset_root: str | Path) -> list[Path]:
        scene_roots = []
        dataset_root = Path(dataset_root)
        for dirpath, dirnames, filenames in os.walk(dataset_root):
            if ".scene_root" in filenames:
                print("Found scene at:", dirpath)
                scene_roots.append(Path(dirpath))

                # Do not search inside this scene further
                dirnames.clear()

        return scene_roots

    def _dir_info(self, path: Path):
        """
        Returns either:
            "regular_dir"

        or:
            {"symlink": "/absolute/resolved/symlink/path"}
        """
        if path.is_symlink():
            return {
                "symlink": str(path.resolve(strict=True))
            }

        return "regular_dir"

    def _problem(self, msg: str):
        if self.strict:
            raise RuntimeError(msg)
        else:
            warnings.warn(msg)


def make_coco_transforms(image_set, args=None):
    ts = [
        T.ToTensor(),
    ]
    if args.mono3d_do_not_normalize_images is False:
        ts.append(T.Normalize(T.LINE_IMAGE_MEAN, T.LINE_IMAGE_STD))
    else:
        ts.append(T.Normalize([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]))
    normalize = T.Compose(ts)



    # update args from config files
    scales = args.data_aug_scales
    #max_size = args.data_aug_max_size
    #scales2_resize = args.data_aug_scales2_resize
    #scales2_crop = args.data_aug_scales2_crop
    #test_size = args.eval_spatial_size

    if image_set == 'train':
        if getattr(args, 'batch_collate_strategy', 'default') == 'resize_crop':
            # The batch sampler supplies geometry before float tensor conversion.
            return normalize
        if scales is None:
            return normalize
        else:
            max_size = args.data_aug_max_size
            return T.Compose([T.RandomResize(scales, max_size=max_size), normalize])

        return T.Compose([
            T.RandomSelect(
                    T.RandomHorizontalFlip(),
                    T.RandomVerticalFlip(),
                ),
            T.RandomSelect(
                T.RandomResize(scales, max_size=max_size),
                T.Compose([
                    T.RandomResize(scales2_resize),
                    T.RandomSizeCrop(384, 600),
                    T.RandomResize(scales, max_size=max_size),
                ])
            ),
            T.ColorJitter(),
            normalize,
        ])

    if image_set in ['val', 'test']:
        test_size = args.eval_spatial_size
        if test_size is None:
            return normalize
        else:
            max_size = args.data_aug_max_size
            return T.Compose([
                T.RandomResize([test_size], max_size=max_size),
                normalize,
            ])



    raise ValueError(f'unknown {image_set}')

def build_mono3d_from_conf(conf):
    return Monolines3D(**conf)


class _TrainingEntries(ConcatDataset):
    """Keep the per-root lazy indices and their camera caches available to the crop sampler."""

    def __init__(self, datasets):
        super().__init__(datasets)
        sizes = []
        for entries in self.datasets:
            if hasattr(entries, 'image_sizes'):
                sizes.append(entries.image_sizes)
            else:
                sizes.append(np.asarray([e['image_size'] for e in entries]).reshape(-1, 2))
        self.image_sizes = np.concatenate(sizes)

    def load_crop_centers(self):
        centers = []
        for entries in self.datasets:
            cached = entries.load_crop_centers() if hasattr(entries, 'load_crop_centers') else None
            if cached is None:
                return None
            centers.append(cached)
        return np.concatenate(centers)

    def __getitem__(self, index):
        return dict(super().__getitem__(index), sample_id=index % len(self))


class MixedMonolines3D(ConcatDataset):
    """One shuffled training pool with global sample IDs and per-root annotation readers."""

    split = 'train'

    def __init__(self, datasets):
        super().__init__(datasets)
        self.scenes = [scene for dataset in datasets for scene in dataset.scenes]
        if len({scene.resolve() for scene in self.scenes}) != len(self.scenes):
            raise ValueError('Overlapping Monolines3D scenes in training roots')
        self.used_data = [scene for dataset in datasets for scene in dataset.used_data]
        self.entries = _TrainingEntries([dataset.entries for dataset in datasets])

    def _locate(self, index):
        if not -len(self) <= index < len(self):
            raise IndexError(index)
        index %= len(self)
        root = bisect_right(self.cumulative_sizes, index)
        return self.datasets[root], index - (self.cumulative_sizes[root - 1] if root else 0)

    def get_image_camera_K(self, index):
        dataset, local_index = self._locate(index)
        return dataset.get_image_camera_K(local_index)

    def __getitem__(self, request):
        from .batch_crop import CropSample

        crop = isinstance(request, CropSample)
        index = request.index if crop else request
        dataset, local_index = self._locate(index)
        image, target = dataset[replace(request, index=local_index) if crop else local_index]
        target['image_id'].fill_(index % len(self))
        return image, target


def extra_train_roots(args):
    roots = getattr(args, 'mono3d_extra_train_roots', None)
    if isinstance(roots, (str, os.PathLike)):
        return [roots]
    return roots or []


def build_mono3d_from_args(image_set, args, experiment_dir=None):

    transforms = make_coco_transforms(image_set, args)

    conf = {
        "root_dir": args.mono3d_dataset_root,
        "single_scene_root": getattr(args, 'mono3d_single_scene_root', False),
        "scene_images_dir": getattr(args, 'mono3d_scene_images_dir', DEFAULT_SCENE_IMAGES_DIR),
        "scene_annotations_dir": getattr(args, 'mono3d_scene_annotations_dir', DEFAULT_SCENE_ANNOTATIONS_DIR),
        "scene_annotations_file": getattr(args, 'mono3d_scene_annotations_file', DEFAULT_SCENE_ANNOTATIONS_FILE),
        "train_projected_annotations_file": getattr(args, 'mono3d_train_projected_annotations_file', None),
        "split": image_set,
        "validation_samples": getattr(args, 'mono3d_validation_samples', None),
        "validation_samples_file": getattr(args, 'mono3d_validation_samples_file', None),
        "validation_scene_sample_count": getattr(args, 'mono3d_validation_scene_sample_count', None),
        "train2d": args.mono3d_train2d,
        "use_image_normalized_target_line_coords": args.mono3d_use_image_normalized_target_line_coords,
        "normalize_3d_line_space": args.mono3d_normalize_3d_line_space,
        "preload": args.mono3d_preload_images,
        "load_depth": getattr(args, 'mono3d_load_depth', False),
        "scene_depth_dir": getattr(args, 'mono3d_scene_depth_dir', 'depth'),
        "lazy_annotations": getattr(args, 'mono3d_lazy_annotations', False),
        "index_cache_dir": getattr(args, 'mono3d_index_cache_dir', None),
        "index_workers": getattr(args, 'mono3d_index_workers', 0),
        "lazy_max_open_files": getattr(args, 'mono3d_lazy_max_open_files', 8),
        "index_require_cache": getattr(args, 'mono3d_index_require_cache', False),
        "strict": args.mono3d_strict,
        "do_not_normalize_images": args.mono3d_do_not_normalize_images,
        "invalid_line_filter": getattr(args, 'mono3d_invalid_line_filter', 'none'),
        "invalid_line_min_depth": getattr(args, 'mono3d_invalid_line_min_depth', 1e-6),
        "invalid_line_min_length": getattr(args, 'mono3d_invalid_line_min_length', 1e-8),
        "invalid_line_max_abs_coordinate": getattr(
            args,
            'mono3d_invalid_line_max_abs_coordinate',
            1e6,
        ),
        "trim_3d_lines_to_2d": getattr(args, 'mono3d_trim_3d_lines_to_2d', False),
        "record_3d_line_trimming": getattr(args, 'mono3d_record_3d_line_trimming', False),
        "transforms": transforms,
        "experiment_dir": experiment_dir,
    }
    extra_roots = extra_train_roots(args)
    if image_set != 'train' or not extra_roots:
        return Monolines3D(**conf)

    conf['experiment_dir'] = None
    datasets = [Monolines3D(**conf)]
    # An explicit empty holdout disables the default every-fifth-image split.
    conf.update(validation_samples=[], validation_samples_file=None, validation_scene_sample_count=None)
    for root in extra_roots:
        dataset = Monolines3D(**{**conf, 'root_dir': root})
        if not len(dataset):
            raise ValueError(f'No eligible training samples in {root}')
        datasets.append(dataset)
    combined = MixedMonolines3D(datasets)
    if experiment_dir and Path(experiment_dir).is_dir() and int(os.environ.get('RANK', '0')) == 0:
        save_json(Path(experiment_dir) / 'scene_info_train.json', combined.used_data)
    print(f'Combined training: {len(combined):,} samples, {len(combined.scenes):,} scenes', flush=True)
    return combined


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    build_args(parser, required=True)
    args = parser.parse_args()

    print('Creating Monolines3D dataset')
    dataset = Monolines3D(args, 'train', train2d=True, preload=True)
