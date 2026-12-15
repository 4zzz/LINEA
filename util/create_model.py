from pathlib import Path
import copy

import torch


SUPPLIED_LINE_MODELS = {'MoGeGTLineDepth', 'SparseDepthDetector'}

class LineaModel(torch.nn.Module):
    def __init__(self, model, postprocessor, raw_outputs: bool):
        super().__init__()
        self.model = model.deploy()
        self.postprocessor = postprocessor.deploy()
        self.raw_outputs = raw_outputs

    def forward(self, images, orig_target_sizes, targets=None, *, lines2d=None, **model_inputs):
        if lines2d is not None:
            model_inputs['lines2d'] = lines2d
        raw_outputs = self.model(images, targets, **model_inputs)
        if self.raw_outputs and hasattr(self.postprocessor, 'prepare_outputs'):
            raw_outputs = self.postprocessor.prepare_outputs(raw_outputs, targets)
        geometry = {}
        if targets is not None and all('image_size_before_padding' in target for target in targets):
            geometry = {
                'image_sizes': torch.stack([
                    target['image_size_before_padding'].flip(0) for target in targets
                ]),
                'padded_sizes': torch.stack([target['size'].flip(0) for target in targets]),
            }
        lines, scores = self.postprocessor(raw_outputs, orig_target_sizes, **geometry)
        if self.raw_outputs:
            return raw_outputs, lines, scores
        return lines, scores


def _create_model(model_args):
    from models.registry import MODULE_BUILD_FUNCS

    class_module = getattr(model_args, "modelname")
    if class_module not in MODULE_BUILD_FUNCS._module_dict:
        raise Exception(f"Unknown model module {class_module!r}.")
    return MODULE_BUILD_FUNCS.get(class_module)(model_args)

def update_model_args(model_args):
    if not hasattr(model_args, "linea3d"):
        model_args.linea3d = False
    if not hasattr(model_args, "line3d_pred_strategy"):
        model_args.line3d_pred_strategy = "direct"
    if str(getattr(model_args, "backbone", "")).startswith("HGNetv2"):
        model_args.pretrained = False
    if getattr(model_args, 'backbone', None) == 'midas_swin2_base_384':
        # The LINEA checkpoint already contains the complete fine-tuned encoder.
        model_args.midas_pretrained = False
    # for safety output_dir is removed so training info is overwritten by dataset loader
    model_args.output_dir = None

def load_checkpoint_model(checkpoint_path: Path | str, *, model_args_overrides=None, use_lsd=False,
                          deeplsd_weights=None):
    """Optionally wrap a supplied-line depth checkpoint with OpenCV LSD or pretrained DeepLSD."""
    if use_lsd and deeplsd_weights is not None:
        raise ValueError('Select one 2D line detector')
    checkpoint_path = Path(checkpoint_path).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )
    model_args = copy.deepcopy(checkpoint["args"])

    model_meta = {
        'training_output_dir': getattr(model_args, "output_dir", None),
        'checkpoint_epoch': checkpoint.get('epoch'),
    }

    for name, value in (model_args_overrides or {}).items():
        setattr(model_args, name, value)

    detect_lines = use_lsd or deeplsd_weights is not None
    if detect_lines and model_args.modelname not in SUPPLIED_LINE_MODELS:
        raise ValueError('LSD line-depth inference requires a supplied-line depth checkpoint.')
    update_model_args(model_args)
    model_meta['needs_camera_k'] = (
        (model_args.linea3d and model_args.line3d_pred_strategy == "uv_depth")
        or getattr(model_args, 'joint_line_point_alignment', False)
    )

    model, postprocessor = _create_model(model_args)

    if "ema" in checkpoint:
        state = checkpoint["ema"]["module"]
        model_meta['weights_source'] = 'ema'
    else:
        state = checkpoint["model"]
        model_meta['weights_source'] = 'model'

    model.load_state_dict(state)

    if detect_lines:
        from models.linea.lsd_line_depth import LSDLineDepth
        normalized_images = not getattr(model_args, 'mono3d_do_not_normalize_images', False)
        model = LSDLineDepth(model, normalized_images=normalized_images, deeplsd_weights=deeplsd_weights)
        model_meta.update(line_detector='opencv_lsd' if use_lsd else 'deeplsd', needs_camera_k=False)
        if deeplsd_weights is not None:
            model_meta['deeplsd_weights'] = str(Path(deeplsd_weights).expanduser().resolve())

    return model.eval(), postprocessor, model_args, model_meta


def create_eval_model_from_checkpoint(checkpoint_path: Path | str, raw_outputs: bool = False,
                                      *, model_args_overrides=None, use_lsd=False, deeplsd_weights=None):
    model, postprocessor, model_args, model_meta = load_checkpoint_model(
        checkpoint_path, model_args_overrides=model_args_overrides, use_lsd=use_lsd, deeplsd_weights=deeplsd_weights,
    )
    return LineaModel(model, postprocessor, raw_outputs).eval(), model_args, model_meta
