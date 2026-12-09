# Dataset Inference

`tools/infer_dataset.py` runs a checkpoint on its configured dataset. The dataset
type and loading settings come from the checkpoint; use `--dataset-arg KEY=VALUE`
to override dataset settings for inference.

For a loss-only evaluation using the same FP32 model and criterion as training
validation, use `tools/eval_dataset.py`:

```bash
python tools/eval_dataset.py --checkpoint path/to/checkpoint.pth \
    --model-arg mogev2bb_base_model=Ruicheng/moge-2-vitb-normal \
    --dataset-arg mono3d_dataset_root=data/monolines3d_imw2020_val_only \
    --split test --output output/imw2020_test_loss.json
```

`test` evaluates every eligible sample exactly once, with one image per batch.
The model stays in its native validation form, without inference deployment,
training crops, or denoising. The report includes weighted and raw loss averages,
sample counts, checkpoint epoch, precision, loss settings and elapsed time.
Use `--device cpu` if no GPU is available. Results are published only after the
complete dataset pass succeeds with finite metrics.

For a paired comparison, use `tools/compare_dataset_loss.py --checkpoint first.pth
--compare-checkpoint second.pth` with the same model/dataset override flags and
`--output comparison.json`. Both models receive each image/target batch from one
shared loader. The default comparison scores both under `scale_only` and
`xyz_shift` alignment, using the first checkpoint's common criterion settings.
It rejects incompatible pixel preprocessing and records the ordered sample list,
its SHA-256 digest, checkpoint epochs, and available saved train/validation split
overlap. This avoids comparing losses with different 3D alignment freedoms.

Use `--model-arg KEY=VALUE` to override model settings before construction. For a
checkpoint imported from a cluster whose saved MoGe path is unavailable locally:

```bash
python tools/infer_dataset.py --checkpoint path/to/checkpoint.pth \
    --model-arg mogev2bb_base_model=Ruicheng/moge-2-vitb-normal \
    --dataset-arg mono3d_dataset_root=data/monolines3d_imw2020_val_only \
    --split test --output-dir output/inference --prediction-record
```

The base model supplies MoGe's architecture; the full LINEA checkpoint then
restores the trained weights strictly. An existing local MoGe file can also be
used as the override. A missing `.pt`/`.pth` path raises a local-file error instead
of being treated as a Hugging Face repository ID. `--model-arg` is also supported
by `tools/infer_images.py`.

Lazy dataset inference prepares or reuses a local index under
`.cache/annotation_indices` in this repository, without requiring the training
cluster's index. Explicit `mono3d_index_cache_dir`, `mono3d_index_require_cache`,
and `mono3d_index_workers` values supplied with `--dataset-arg` take precedence.

## Monolines3D dataset structure

By default, the loader recursively searches `mono3d_dataset_root` for scenes
marked by a `.scene_root` file (which can be empty). Each scene contains images
and corresponding annotations:

```text
dataset_root/
|-- scene_001/
|   |-- .scene_root
|   |-- images/
|   |   |-- image_001.jpg
|   |   `-- subdirectory/
|   |       `-- image_002.jpg
|   `-- limap_annotations/
|       |-- image_001.jpg.json
|       `-- subdirectory/
|           `-- image_002.jpg.json
`-- scene_002/
    |-- .scene_root
    |-- images/
    |   `-- image_003.jpg
    `-- limap_annotations/
        `-- image_003.jpg.json
```

Annotation paths must mirror image paths, with `.json` appended to the complete
image filename. For example, `limap_annotations/subdirectory/image_002.jpg.json`
maps to `images/subdirectory/image_002.jpg`.

A scene may contain `limap_annotations.zip` instead of the `limap_annotations/`
directory. The ZIP takes precedence if both exist. ZIP members can be relative
annotation paths such as `subdirectory/image_002.jpg.json`, or include the
`limap_annotations/` prefix. Images remain outside the ZIP.

A scene may also contain `limap_annotations.h5` (or `.hdf5`). When the configured
ZIP is absent, the loader tries the same filename stem with `.h5`, then `.hdf5`,
before falling back to the annotation directory. An explicit H5 filename can be
set with `mono3d_scene_annotations_file`. The H5 layout uses `image_names` (UTF-8
image paths relative to `images/`), `offsets` (N + 1 byte offsets), and `json_bytes`
(the concatenated JSON annotations as uint8 bytes). Annotations are read one at a
time, in stored image order; images remain outside the H5 file.

The annotation JSON contains `camera.K` (the 3 x 3 intrinsic matrix). Ground-truth
lines, when present, are loaded from `lines.from_limap_tracks`, with each line's
`line2d` and `camera.track3d_trimmed` coordinates. For images with only camera
intrinsics, see [infer_annotated_images.md](infer_annotated_images.md).

`line2d` and `camera.K` use the annotation's camera pixel dimensions
(`img_cam_width`, `img_cam_height`), which may differ from the image file's size.
The loader scales both to the actual image dimensions read from its header,
before filtering, trimming, resizing, or normalization. The camera-space 3D
coordinates are unchanged. Missing camera dimensions fall back to
`img_file_width`/`img_file_height`; when neither dimension is provided, that axis
is assumed to already match the image. Invalid source dimensions raise an error
in strict mode, or warn and skip the sample otherwise. This applies to directory,
ZIP, and H5 annotations.

The layout can be customized with these dataset overrides:

| Setting | Default | Purpose |
| --- | --- | --- |
| `mono3d_dataset_root` | From checkpoint | Directory to search for scenes |
| `mono3d_validation_samples` | `None` | Inline list of validation image paths relative to the dataset root |
| `mono3d_validation_samples_file` | `None` | JSON file containing the validation image path list; file path may be absolute or relative to the dataset root |
| `mono3d_single_scene_root` | `False` | Treat the root itself as one scene; no marker is needed |
| `mono3d_scene_images_dir` | `images` | Image directory within each scene |
| `mono3d_load_depth` | `False` | Lazily load per-image depth/mask NPZ targets before augmentation |
| `mono3d_scene_depth_dir` | `depth` | Depth directory relative to each scene; symlinks are supported |
| `mono3d_scene_annotations_dir` | `limap_annotations` | Annotation directory within each scene |
| `mono3d_scene_annotations_file` | `limap_annotations.zip` | Annotation ZIP or H5 within each scene; a missing ZIP also tries `.h5` and `.hdf5` |

`--split test` (the default) loads all eligible pairs. By default, Monolines3D `val`
selects every fifth annotation within each scene, starting with the first;
`train` selects the remaining annotations. These splits depend on annotation
iteration order rather than separate split directories.

To choose validation samples explicitly, set this in the training config:

```python
mono3d_validation_samples = [
    'scene_001/images/image_001.jpg',
    'scene_002/images/image_003.jpg',
]
```

Alternatively, put the list in a JSON file, such as
`mono3d_dataset_root/splits/validation.json`:

```json
[
    "scene_001/images/image_001.jpg",
    "scene_002/images/image_003.jpg"
]
```

Then set `mono3d_validation_samples_file = 'splits/validation.json'` in the config,
leaving `mono3d_validation_samples = None`. The file path may be absolute or
relative to `mono3d_dataset_root`; image paths inside the file are always relative
to the dataset root. Specify either the inline list or the JSON file, not both.
The file must contain a JSON array of strings. For `train` and `val`, a missing or
malformed file raises an error; an empty array selects no validation samples.
`test` loads all eligible pairs without reading the validation file.

With this list, `val` loads only the listed samples and `train` loads all other
samples. Paths refer to images, including the scene and image directories, relative
to `mono3d_dataset_root`. For a single scene root, use paths such as
`images/image_001.jpg`. Matching uses these paths even when image directories are
symlinks, and works with annotation directories, ZIPs, and H5 files. Unmatched paths
raise an error when building `train` or `val` so typos cannot silently change the
split. An empty list selects no validation samples. Leave both validation options
unset or set to `None` to keep the default split. `test` continues to load all
eligible pairs.

For inference, override the list with, for example,
`--dataset-arg mono3d_validation_samples=scene_001/images/image_001.jpg,scene_002/images/image_003.jpg --split val`.
A single path is also accepted. Training accepts the same override through
`--options mono3d_validation_samples=scene_001/images/image_001.jpg,scene_002/images/image_003.jpg`.
To use a JSON file, pass
`--options mono3d_validation_samples_file=splits/validation.json` for training or
`--dataset-arg mono3d_validation_samples_file=splits/validation.json --split val`
for inference.

## Run inference

Run from the repository root using your Python environment and a Monolines3D
checkpoint:

```bash
python tools/infer_dataset.py \
  --checkpoint output/experiment/checkpoint0009.pth \
  --dataset-arg mono3d_dataset_root=/absolute/path/to/dataset_root \
  --split test \
  --prediction-record \
  --simple-json \
  --glb-model \
  --lines-2d-png \
  --output-dir output/dataset_inference \
  --output-naming seq_flat
```

Select the outputs you need:

| Option | Output |
| --- | --- |
| `--prediction-record` | One detailed prediction record per sample; default format is `.json.gz` |
| `--simple-json` | JSON with scores, line arrays, and available predicted depth |
| `--glb-model` | 3D line model in GLB format; requires 3D predictions |
| `--lines-2d-png` | Image with predicted and available ground-truth 2D lines |
| `--single-prediction-record PATH` | One combined record containing all samples |

At least one output option is required. All per-sample outputs require
`--output-dir`. `--prediction-record` and `--single-prediction-record` are
mutually exclusive. Use `--prediction-record-backend json`, `json.gz`, or `h5`
to select the record format.

Combined models that return camera-space depth automatically include these
fields in simple JSON and in each record's `prediction` dictionary:

- `depth`: a `[height][width]` camera-Z map in the model's predicted scale
  (not necessarily metres).
- `depth_mask`: a boolean validity map. Nonfinite/nonpositive depths and pixels
  rejected by the predicted mask (`mask <= 0.5`) are saved as depth zero.
- `depth_metadata`: `image_size`, `padded_image_size`, `orig_size`, and
  pixel-space `camera_K` when available, plus coordinate and scale information.
- `depth_fitted`: available for joint camera-space models when a positive,
  scale-only ground-truth alignment exists. `depth_metadata.fitted_scale` is
  the same scale applied to `lines3d_fitted`.

Depth maps retain the model input resolution, with bottom/right batch padding
removed; they are not resized to `orig_size`. Use the exported `camera_K` with
this depth grid to reconstruct camera-space points. Line confidence thresholds
only filter lines. Sparse-only checkpoints keep their existing output fields;
native affine point Z is not exported as camera depth. Detailed records also
retain the original padded model outputs in `raw_data.output_raw`.

### Filtering lifted lines by visible depth

For joint MoGe models, pass `--model-arg line3d_lift_max_free_space_fraction=0.5`
to reject a lift when more than half of 32 samples along its 3D length lie in
front of the observed surface. At each sample all three depth pixels (center
and ±2 pixels perpendicular to the line) must be valid and farther away by
more than 5% of the sample's camera Z. Missing depth and occlusion are
inconclusive. The default `None` disables the filter.

`lift_support_fraction` and `lift_free_space_fraction` are per-query diagnostics.
The endpoint alternative for `near_side_fit` has its own `lift_endpoints_*`
diagnostics and validity mask. Simple JSON keeps parallel arrays and marks
rejected lifts invalid with zero coordinates. Prediction records omit rejected
3D entries from their display layers and give retained lifts a `line2d_index`
into the score-filtered 2D detections. Learned sparse lines keep their own geometry.
Validation scores all matched lifts so the historical loss remains comparable.

## Output naming

The following examples show all four per-sample outputs enabled, using the
default prediction-record backend. Only selected outputs are written.

### `seq_flat` (default)

Files are placed directly in the output directory. Each sample receives a
sequential base name, starting at `eval_000`:

```text
output/dataset_inference/
|-- eval_000.json.gz
|-- eval_000_simple.json
|-- eval_000.glb
|-- eval_000.png
|-- eval_001.json.gz
|-- eval_001_simple.json
|-- eval_001.glb
`-- eval_001.png
```

The number follows dataset iteration order, not the image filename.

### `images_structure`

Paths mirror the image paths relative to `--dataset-root`. The complete image
filename is retained and `_infer` is appended before each output suffix:

```text
output/dataset_inference/
`-- scene_001/
    `-- images/
        |-- image_001.jpg_infer.json.gz
        |-- image_001.jpg_infer_simple.json
        |-- image_001.jpg_infer.glb
        |-- image_001.jpg_infer.png
        `-- subdirectory/
            |-- image_002.jpg_infer.json.gz
            |-- image_002.jpg_infer_simple.json
            |-- image_002.jpg_infer.glb
            `-- image_002.jpg_infer.png
```

To use this mode, replace `--output-naming seq_flat` in the command above with:

```bash
--output-naming images_structure \
--dataset-root /absolute/path/to/dataset_root
```

`--dataset-root` controls output paths; it does not change the dataset loading
root. Set `mono3d_dataset_root` through `--dataset-arg` to change what is loaded.
All resolved image paths must be inside `--dataset-root`, including when image
directories are symlinks.

Both naming modes affect per-sample files. A combined record is saved at the
path supplied to `--single-prediction-record`.

## Other useful options

Use `--max-samples 10` to limit inference, `--pred-threshold 0.5` to retain
predictions with scores greater than 0.5, and `--device cpu` to run on the CPU.
The default device is `cuda`, with automatic CPU fallback when CUDA is
unavailable. `--batch-size` and `--num-workers` control data loading.

See all options with:

```bash
python tools/infer_dataset.py --help
```
