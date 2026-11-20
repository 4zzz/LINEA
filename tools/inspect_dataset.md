# Dataset batch inspector

Run the desktop GUI from the repository root in your training Python environment:

```bash
python tools/inspect_dataset.py
```

Select a dataset root and batch size, optionally select your training config,
choose `train`, `val`, or `test`, then click **Build dataset + loader**.
Without a config the tool uses Monolines3D, with its default scene layout and
ZIP, H5, or loose JSON annotations. With a config it loads the inherited dataset
settings, augmentations, filtering, and trimming through `SLConfig`, just as
training does. The root field overrides the config's dataset root when supplied.

You can also prefill the GUI from the command line:

```bash
python tools/inspect_dataset.py \
  --config configs/monolines3d/linea3d_hgnet_minibatches/hgnetv2_n_direct_xyz.py \
  --dataset-root /mnt/data3-linux-500gb/eth3d_megadepth \
  --batch-size 4 --split train
```

To load a single scene without searching for `.scene_root` markers:

```bash
python tools/inspect_dataset.py \
  --dataset-root /path/to/scene --batch-size 2 --split test \
  --overrides 'mono3d_single_scene_root=True'
```

The GUI needs Python's Tk support (`tkinter`) and Pillow, alongside the project's
training dependencies. Run it in a graphical desktop session; no browser or GPU
is needed.

## Check target alignment

Select a sample in the batch list. The preview shows the actual transformed and
collated image tensor, with image normalization reversed for display. It includes
the batch's resizing and padding. A gray rectangle marks the image area before
padding when padding is present.

- **Green solid:** the batch's 2D line targets, converted to final canvas pixels.
- **Magenta dashed:** the batch's 3D line targets projected with its `camera_K`.
- **Line indices:** label corresponding targets with their shared array index.
- **Line (-1 = all):** isolate a paired target by entering its zero-based index
  and pressing Enter. The sidebar shows its coordinates and endpoint error.
- **Worst line:** select the pair with the largest endpoint error in this sample.

Toggle either overlay to see coincident segments clearly. Use the zoom menu and
scrollbars to inspect endpoints. **Save overlay** exports the current overlays
and line selection at full batch-image resolution.

The sidebar reports median and maximum paired mean endpoint error in pixels.
Each pair uses the better endpoint order; the tool never fits, shifts, or rescales
3D targets to match 2D targets. It only reverses configured 3D normalization before
projection. The metric includes differences in segment length, so lines lying on
the same image line can still have a large endpoint error. Nonfinite projections
and lines with either endpoint at depth ≤ 1e-6 are hidden and counted. Missing
intrinsics and unequal 2D/3D target counts are reported explicitly.

Config filtering and trimming still apply because the purpose is to inspect the
targets training receives. To compare with unfiltered, untrimmed annotations,
enter these **Config overrides** and rebuild:

```text
mono3d_invalid_line_filter=none mono3d_trim_3d_lines_to_2d=False
```

## Browse batches

**Next batch**, **Previous batch**, and **Go** use zero-based batch indices.
Training and the inspector share `datasets.loader.build_training_dataloader`:
training uses a random sampler, drops incomplete batches, and enables the same
multiscale collator when the config specifies a sequence for `eval_spatial_size`.
With `batch_collate_strategy='resize_crop'`, training instead uses resolution and
aspect ratio buckets, random area/aspect sampling (or an explicit canvas list),
bounded resizing, and crops centred on the camera principal point (within half a
pixel). The preview includes those crops and the updated 2D/3D targets. See
[training batch configuration](../configs/monolines3d/README.md#training-batch-geometry)
for the available settings; select the `train` split to inspect this strategy.
The inspector does not run the model, so it previews crop geometry rather than
the backbone's separately configurable training token budget.
Validation/test use a sequential sampler, retain incomplete batches, and use
the validation collator. Test uses the dataset's test split with validation loader
settings. This is a single-process inspection of training's loader construction;
workers are set to zero so loading can run in a background thread while the GUI
stays responsive. No model is created and no training outputs are written.

The seed fixes sample order and augmentation choices for a session. Three recent
batches are cached. Revisiting an older batch replays the loader from the seed;
jumping forward loads intervening batches through the real DataLoader. Loading a
large dataset or jumping far ahead can therefore take some time. A train split
smaller than the requested batch size produces no complete batches: reduce the
batch size or choose validation/test to inspect it.
