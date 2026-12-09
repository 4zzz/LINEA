# Dense MoGe supervision in LINEA

`LINEACriterion` and `DFINESetCriterion` compute dense backbone losses once per
batch, separately from line matching, intermediate decoder outputs and denoising.
The existing `losses` list continues to select decoder losses. Enable dense losses
through `weight_dict`; omitted or zero-weight terms require no dense supervision.

For example, add these settings to a config that inherits the usual line weights:

```python
mono3d_load_depth = True
mono3d_scene_depth_dir = 'depth'
mogev2bb_use_neck = True
mogev2bb_use_points_head = True
mogev2bb_freeze_backbone = False
weight_dict = {'loss_moge_global': 1.0}
```

The MoGe neck and enabled head configurations must be compatible. Trainable
parameters in the enabled heads are picked up by the existing optimizer builder.
`LINEA.forward()` passes dense predictions through with their original keys.

| Weight key | Prediction | Required target fields | Native MoGe function |
| --- | --- | --- | --- |
| `loss_moge_global` | `points` | `moge_points`, `moge_mask` | `affine_invariant_global_loss` |
| `loss_moge_local` | `points` | Same as global, plus `moge_focal` or `camera_K` | `affine_invariant_local_loss` |
| `loss_moge_edge` | `points` | Same as global | `edge_loss` |
| `loss_moge_local_<name>` | `points` | Same as local | `affine_invariant_local_loss`, configured separately per name |
| `loss_moge_normal` | `normal` | `moge_normal`, `moge_mask` | `normal_map_loss` |
| `loss_moge_mask` | `mask` | `moge_mask_pos`, `moge_mask_neg` | `mask_bce_loss` |
| `loss_moge_scale` | `metric_scale` | `moge_metric_scale` | `metric_scale_loss` |

Enable the corresponding `mogev2bb_use_normal_head`, `mogev2bb_use_mask_head` or
`mogev2bb_use_scale_head` flags when supervising those heads. A nonzero weight
requires its prediction and target fields; missing fields raise an error.

## Targets and image geometry

Monolines3D depth loading is disabled by default. With `mono3d_load_depth=True`,
`scene/images/subdir/view.jpg` loads `scene/depth/subdir/view.jpg.npz`; the depth
directory may be a symlink. `mono3d_scene_depth_dir` selects a different path
relative to each scene. This works with eager/lazy JSON, ZIP and H5 annotations
and does not change annotation index eligibility or require rebuilding the index.

The NPZ must contain `depth` (floating-point `[H,W]`), `mask` (boolean `[H,W]`),
`image_size` (`[height,width]`) and `camera_K` (pixel-space `[3,3]`). Each file is
opened and closed on sample access, before augmentation. Dimensions and camera
metadata must match the current image and image-scaled annotation intrinsics;
missing or invalid GT raises an error even if annotation strict mode is disabled.
The loader exposes `moge_depth` and `moge_mask` as tensors.

Depth/mask maps follow crops, flips, rotations and resizes, including resize/crop
training batches and multiscale collation. Depth resizing uses masked bilinear
interpolation and discrete validity sampling; camera-Z values keep their units.
Batch-padding collation keeps the maps unpadded and supplies their content extent
to the criterion. When running inference without GT files, override
`mono3d_load_depth=False` through the dataset arguments.

Each entry in `targets` contains per-image tensors:

* `moge_points`: `[H, W, 3]` XYZ coordinates in the camera frame, with positive Z.
* `moge_depth`: `[H, W]` camera Z depth, accepted instead of `moge_points` when
  `camera_K` is present. It is unprojected using pixel-space intrinsics and integer
  pixel centers `(x, y)`. It is not radial distance.
* `moge_mask`: `[H, W]` boolean validity mask for point and normal supervision.
* `moge_normal`: `[H, W, 3]` camera-frame normal vectors.
* `moge_mask_pos`, `moge_mask_neg`: `[H, W]` boolean, disjoint mask-head labels.
  Pixels in neither mask are ignored. `moge_mask` is not automatically interpreted
  as positive/negative mask-head labels.
* `moge_metric_scale`: scalar target for the scale head. Nonpositive or nonfinite
  values are ignored. Metric depth is not automatically converted into this target.
* `moge_focal`: optional scalar focal length relative to half the image diagonal.
  Otherwise local loss derives it as `2 * sqrt(abs(det(K[:2, :2]))) / hypot(H, W)`
  from the current pixel-space `camera_K`.

The dataset/teacher pipeline supplies these fields. Spatial maps must already
match the augmented input image; this code does not load teacher files or resize
targets. With `image_size_before_padding = [H, W]`, maps can have either that shape
or the full prediction canvas shape. Predictions and targets are cropped to this
extent, excluding bottom/right batch padding before calculating losses.

GT tensors are detached. Nonfinite or nonpositive-Z GT points and invalid normals
are excluded. Invalid values outside the mask are sanitized before native MoGe
arithmetic. Empty masks and local neighborhoods produce differentiable zeros.

## Loss settings and reduction

```python
moge_global_loss_kwargs = {
    'align_resolution': 64,
    'beta': 0.0,
    'trunc': 1.0,
}
moge_local_loss_kwargs = {
    'align_resolution': 32,
    'num_patches': 16,
    'beta': 0.0,
    'trunc': 1.0,
}
moge_local_levels = (4, 16, 64)
```

Both kwargs dictionaries also accept `sparsity_aware` and `improve_weighting`.
Unspecified options retain the defaults of the native loss functions. Local loss
averages its configured levels and shares one global alignment per image, even
when only the local term is enabled. By default, this dense alignment is
independent of sparse line alignment. The opt-in combined mode below shares
their global scale.

Geometry loss arithmetic runs in FP32 under AMP. Native per-image losses are
averaged over the batch, including images without valid supervision, independently
of the number of line annotations. `_weight_losses()` applies configured weights
and records unscaled losses for the existing training/validation logs and backward
pass. No teacher model is constructed by the criterion.

## Full MoGe-style supervision (opt-in)

The ready-to-use four-level sparse / five-level dense config is
[`joint_dense_sparse_vitb_4lvls_independent_full_moge_supervision.py`](../../../configs/monolines3d/mono3d_imw2020_optimized_model/joint_dense_sparse_vitb_4lvls_independent_full_moge_supervision.py).
It initializes a fresh combined model from the existing pretrained MoGe, enables
point, normal and mask heads, and retains the existing sparse line losses.
It does not resume the previously degraded checkpoint or start a training job.

The dense weights follow MoGe-2's fullest geometry recipe (training label group A):

| Term | Weight | Patch level | Alignment resolution | Patches/image |
| --- | ---: | ---: | ---: | ---: |
| `loss_moge_global` | 1.0 | global | 48 | — |
| `loss_moge_local_patch4` | 1.0 | 4 | 24 | 16 |
| `loss_moge_local_patch16` | 1.0 | 16 | 12 | 256 |
| `loss_moge_local_patch64` | 1.0 | 64 | 6 | 4096 |
| `loss_moge_edge` | 1.0 | adjacent point directions | — | — |
| `loss_moge_normal` | 0.1 | normal head | — | — |
| `loss_moge_mask` | 0.1 | mask head | — | — |

Named local terms let each scale keep its original sampling budget and weight:

```python
moge_local_terms = {
    'patch4': {'level': 4, 'align_resolution': 24, 'num_patches': 16},
    'patch16': {'level': 16, 'align_resolution': 12, 'num_patches': 256},
    'patch64': {'level': 64, 'align_resolution': 6, 'num_patches': 4096},
}
```

Enable each corresponding `loss_moge_local_<name>` in `weight_dict`. These terms
are independent; the existing `loss_moge_local` continues to average its levels.
Enabling both intentionally adds both sets of losses. Native local patches need
at least 32 valid 3D neighbors; the finest term can be zero on small images
(e.g. 512-square views) while activating on larger training crops.
`loss_moge_edge` compares
adjacent 3D point directions using the original MoGe edge loss, ignoring invalid
neighbors and empty axes. It supervises the point map separately from the normal
prediction head. Original MoGe uses fewer local terms for some real-data groups;
this config intentionally requests the full recipe for the teacher pseudo-GT.

Existing depth caches require no regeneration. Set:

```python
moge_normal_target_source = 'depth'
moge_mask_target_source = 'teacher_validity'
```

The criterion derives missing normal GT from **already augmented** camera-Z
depth and the current pixel-space `camera_K`, using four neighboring triangles
and MoGe's 88-degree grazing-edge rejection. Normals face the camera, including
flipped/rotated images with signed intrinsics. Unsupported normals are ignored.
This differs slightly from original MoGe's derive-before-warp pipeline, but keeps
all targets in the current camera frame and excludes batch padding.

`teacher_validity` explicitly distills the cached binary teacher mask: finite,
positive depths marked valid are positive labels; cached-invalid pixels inside
the image are negative labels. Invalid depths incorrectly marked valid are
ignored. The cache does **not** distinguish true infinite depth from unknown
labels, so this is binary teacher-validity supervision, not recovery of those
original MoGe label categories. Explicit `moge_normal` or paired
`moge_mask_pos`/`moge_mask_neg` targets take precedence. Both source options
are disabled by default and the input target dictionary is never mutated.

Metric-scale supervision remains disabled: the aligned teacher depths use
arbitrary reconstruction units, not metres. A normal head derived from teacher
depth is also not a separately precomputed teacher normal-head prediction.

The config enables `mogev2bb_fp32_output_projection=True` to retain point/normal
projection precision under BF16 autocast, as in original MoGe. The old default
remains unchanged and no checkpoint tensors are added by this option.
MoGe encoder LR is 1e-6, dense neck/head LR is 1e-5; sparse LINEA keeps its
inherited LR. The shared scale is differentiable in this new config. This
supervision config does not implement the separately discussed staged freezing
schedule, and a short backward smoke check does not establish long-run stability.

## Combined camera-space line and point predictions (opt-in)

Set `joint_line_point_alignment = True` in a combined model config to use a
shared camera frame and scale. The default is `False`; existing configurations,
raw MoGe outputs, and independent loss alignment keep their existing behavior.
No existing configuration files are changed by this feature.

The combined model needs a 3D line head, the MoGe neck and points head, dense GT
loading, `lines3d` in `losses`, and positive `loss_line3d` and `loss_moge_global`
weights. Keep the existing line loss weights when adding dense supervision:

```python
joint_line_point_alignment = True
mogev2bb_use_neck = True
mogev2bb_use_points_head = True
mono3d_load_depth = True
# Add a positive loss_moge_global weight to the existing weight_dict.
```

Dense GT and line GT must use the same camera frame and reconstruction units.
Select a scene depth directory containing reconstruction-aligned depths through
`mono3d_scene_depth_dir`. The original independently metric-scaled teacher cache
is unsuitable for this shared fit until it is aligned to the reconstruction.

`LINEA.forward` recovers the dense affine Z origin using only predicted geometry,
predicted confidence when available, and the supplied pixel-space `camera_K`.
The solve uses differentiable Torch operations and excludes image padding. It
then unprojects positive depth onto the calibrated image rays. No GT depths,
line targets, teacher metric scale, or fitted GT transform enter this conversion.
The same conversion runs during training and inference. Calibration supports
zero-skew PINHOLE intrinsics, crops/resizes, flips, and quarter-turn rotations;
genuine sensor skew/shear raises a clear error.

In this mode, `points` and `depth` are in camera coordinates, `points_affine`
retains the native MoGe output, and `points_z_shift` records the internal origin
recovery. Optional normals are transformed to the same camera axes. The native
`metric_scale` output is retained but is not applied to either branch. Targets
at inference need camera metadata and, for UV-depth lines, image size; dense GT
is not required for model prediction.

After final-layer matching, the criterion fits one positive scale per image to
both matched line endpoints and valid dense points. It fits no final XYZ or Z
translation. The scale objective uses relative-XYZ L1 errors, normalizing line
and point contributions independently. Optional settings are:

```python
joint_line_point_weights = (1.0, 1.0)  # line, point contributions to the fit
joint_line_point_align_resolution = 64  # at most 64**2 valid dense samples
```

The final scale is reused by dense global loss and all line regression losses,
including auxiliary, intermediate, pre-decoder, and denoising predictions.
Neither branch can independently refit its global alignment to hide a relative
scale error. Dense local/detail losses retain their local shape alignment;
the required dense global loss establishes the common scale.

Both inference branches share a learned scale, with one unresolved global
scale per image. They are not automatically in metres or reconstruction units
without reference geometry. Exporting fitted lines can use the shared fit when
dense GT is available; otherwise the alignment-only export fits its scale from
matched lines. Apply that same exported scale to camera points when displaying
both fitted branches in reconstruction coordinates.


### Dense predictions define the reference scale

To fit scale from dense geometry only while supervising sparse lines in the same
units, use:

```python
joint_line_point_alignment = True
joint_line_point_weights = (0.0, 1.0)  # line fit weight, dense point fit weight
joint_line_point_detach_scale = False
```

Use the ready-to-use
[`joint_dense_sparse_vitb_4lvls_independent_full_moge_dense_reference.py`](../../../configs/monolines3d/mono3d_imw2020_optimized_model/joint_dense_sparse_vitb_4lvls_independent_full_moge_dense_reference.py)
for all point/normal/mask supervision with this reference policy. This inherits
the full-supervision config and leaves older experiment configs intact.

Both fit weights may be nonnegative, but at least one must be positive; `(0,0)`
is invalid. These coefficients control **scale fitting**, not loss weights:
`loss_line3d` and the other sparse losses remain enabled normally. In `(0,1)`
mode the fitted scale is independent of predicted line values, line endpoint
order, and matching. The preliminary line-only fit is bypassed.

The dense geometry loss retains gradients through its fitted scale. All sparse
geometry losses automatically use a detached copy of the same scale, including
main, local, projection, Z-only, auxiliary, intermediate, pre-decoder and DN
losses. This makes the sparse branch learn the dense branch's units without
letting sparse losses move the dense **scale fit**. The old
`joint_line_point_detach_scale=True` option still detaches all consumers if
explicitly selected.

This does not freeze MoGe or implement a two-stage schedule. Line gradients may
still update shared backbone/neck features; freeze that branch separately when
a fixed pretrained reference is required.

If an image has no GT in any branch allowed to define the fit, its fitted-scale
validity is false and aligned geometry supervision is skipped. Normal and mask
head losses still use their independent valid targets. With `(0,1)`, an empty
dense validity mask cannot silently fall back to line fitting. Training with
missing dense GT still raises an error. During alignment-only inference exports,
missing or empty dense GT yields no fitted lines/depth for that image; raw
predictions remain available. Both branches' fitted exports use the same dense
scale whenever it is available.

### Selecting levels for the sparse line branch

`line_feature_indices` selects entries from the backbone's `feat_maps` before
LINEA's feature encoder. Indices are zero-based, in finest-to-coarsest order
for MoGe. The dense heads still receive the complete neck pyramid. Omitting
this option keeps every level, preserving existing configurations.

To skip the finest of the original five MoGe levels, use:

```python
line_feature_indices = [1, 2, 3, 4]
in_channels_encoder = [64, 128, 256, 768]
feat_strides = [4, 8, 16, 32]
num_feature_levels = 4
feat_channels_decoder = [256, 256, 256, 256]
dec_n_points = [1, 1, 1, 1]
```

`joint_line_point_detach_scale = True` treats the one common fitted scale as a
constant during backward. Both heads and all decoder layers still share its
forward value and receive direct regression gradients. This avoids propagating
the auxiliary losses through the fit's median-selected prediction component.
Its default is `False` to preserve existing experiment configurations.
