#!/usr/bin/env python3
"""Produce resumable, image-aligned MoGe-2/3 depth pseudo-GT for IMW2020."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from PIL import Image
from filelock import FileLock


REPO = Path(__file__).resolve().parents[1]


def atomic_json(path, data):
    temporary = path.with_name(path.name + '.partial')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    os.replace(temporary, path)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_input(image_path, camera_source='annotation'):
    with Image.open(image_path) as image:
        rgb = np.asarray(image.convert('RGB')).copy()
    height, width = rgb.shape[:2]
    if camera_source == 'predicted':
        return rgb, None, None
    image_dir = next(parent for parent in image_path.parents if parent.name == 'images')
    annotation_path = image_dir.parent / 'limap_annotations' / (str(image_path.relative_to(image_dir)) + '.json')
    annotation = json.loads(annotation_path.read_text())
    k = np.asarray(annotation['camera']['K'], dtype=np.float32)
    source_width = float(annotation.get('img_cam_width', annotation.get('img_file_width', width)))
    source_height = float(annotation.get('img_cam_height', annotation.get('img_file_height', height)))
    if not (math.isfinite(source_width) and source_width > 0 and math.isfinite(source_height) and source_height > 0):
        raise ValueError(f'Invalid annotation camera size: {annotation_path}')
    k = k.copy()
    k[0] *= width / source_width
    k[1] *= height / source_height
    if k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0:
        raise ValueError(f'Invalid camera intrinsics: {annotation_path}')
    fov = math.degrees(2 * math.atan(width / (2 * float(k[0, 0]))))
    return rgb, k, fov


def destination(output_root, relative):
    return output_root / relative.parent / (relative.name + '.npz')


def existing_valid(output_path, image_path, relative):
    if not output_path.exists():
        return False
    stat = image_path.stat()
    try:
        with np.load(output_path, allow_pickle=False) as stored:
            return ({'depth', 'mask', 'camera_K', 'teacher_intrinsics', 'image_size'} <= set(stored.files)
                    and stored['source_relative_path'].item() == str(relative)
                    and stored['source_size_bytes'].item() == stat.st_size
                    and stored['source_mtime_ns'].item() == stat.st_mtime_ns)
    except (OSError, ValueError, KeyError, EOFError):
        return False


def run(args):
    import torch

    root = args.dataset_root.resolve()
    output = args.output_dir.resolve()
    if output == root or root in output.parents:
        raise ValueError('Keep generated GTs outside the source image dataset')
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / '.generation.lock'), timeout=0):
        images = []
        extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}
        scan_root = root
        if args.scene is not None:
            relative_scene = Path(args.scene)
            if relative_scene.is_absolute() or '..' in relative_scene.parts:
                raise ValueError('--scene must be relative to the dataset root')
            scan_root = root / relative_scene
            if not (scan_root / 'images').is_dir():
                raise ValueError(f'Scene images directory not found: {scan_root}')
        for image_dir in scan_root.rglob('images'):
            if image_dir.is_dir():
                images.extend(path for path in image_dir.rglob('*') if path.is_file() and path.suffix.lower() in extensions)
        priorities = {'train': 0, 'validation': 1, 'test': 2}
        images.sort(key=lambda path: (priorities.get(path.relative_to(root).parts[0], 3), str(path.relative_to(root))))
        if not images:
            raise ValueError(f'No dataset images found under {root}')
        relative_names = [str(path.relative_to(root)) for path in images]
        source_files = {str(path.relative_to(args.moge_repo)): digest(path)
                        for path in (args.moge_repo / 'moge').rglob('*.py')}
        vendor = REPO / 'models/linea/moge/_vendor'
        vendor_files = {str(path.relative_to(vendor)): digest(path) for path in vendor.rglob('*.py')}
        manifest = {
            'format_version': 1, 'model': args.model_id,
            'checkpoint': str(args.checkpoint), 'checkpoint_sha256': digest(args.checkpoint),
            'teacher_source_sha256': source_files, 'utils3d_source_sha256': vendor_files,
            'dataset_root': str(root), 'images': len(images),
            'image_list_sha256': hashlib.sha256('\n'.join(relative_names).encode()).hexdigest(),
            'num_tokens': args.num_tokens, 'precision': f'{"float16" if args.precision == "fp16" else "float32"}_forward_float32_geometry',
            'depth_dtype': 'float32', 'mask_dtype': 'bool', 'compression': 'npz_deflate_lossless',
            'resolution': 'original_image_size', 'camera': 'annotation_K_scaled_to_image_file',
            'teacher_fov': 'horizontal_fov_from_annotation_K', 'pixel_centers': 'integer',
            'invalid_depth': 0, 'depth_units': 'teacher_metric_camera_z',
            'torch_version': torch.__version__,
        }
        if args.camera_source == 'predicted':
            manifest.update(camera='teacher_predicted_K_scaled_to_image_file',
                            teacher_fov='estimated_by_teacher', camera_source='predicted')
        if args.scene is not None:
            manifest['scene'] = args.scene
        if args.model_version == 'v3':
            manifest.update(model_version='v3', refine_steps=args.refine_steps)
            if args.flex_gemm_path is not None:
                manifest['flex_gemm_source_sha256'] = {
                    str(path.relative_to(args.flex_gemm_path)): digest(path)
                    for path in (args.flex_gemm_path / 'flex_gemm').rglob('*.py')}
        manifest_path = output / 'manifest.json'
        if manifest_path.exists():
            previous = json.loads(manifest_path.read_text())
            if previous != manifest:
                changed = [key for key in manifest if previous.get(key) != manifest[key]]
                raise ValueError(f'Output manifest differs; refusing to mix teacher runs: {changed}')
        else:
            atomic_json(manifest_path, manifest)
            (output / 'images.jsonl').write_text(''.join(json.dumps(name) + '\n' for name in relative_names))
        pending = [path for path in images if not existing_valid(destination(output, path.relative_to(root)), path, path.relative_to(root))]
        completed_before = len(images) - len(pending)
        requested = pending[:args.max_images] if args.max_images is not None else pending
        started = time.monotonic()
        processing_started = None
        generated = 0
        current = None

        def progress(state, **extra):
            elapsed = time.monotonic() - started
            processing_elapsed = time.monotonic() - processing_started if processing_started is not None else 0
            result = {'state': state, 'pid': os.getpid(), 'total_images': len(images),
                      'completed_images': completed_before + generated, 'generated_this_run': generated,
                      'remaining_images': len(images) - completed_before - generated,
                      'elapsed_seconds': elapsed, 'last_image': current,
                      'images_per_second': generated / processing_elapsed if generated and processing_elapsed else None,
                      'eta_seconds': ((len(images) - completed_before - generated) * processing_elapsed / generated) if generated else None,
                      'free_disk_gib': shutil.disk_usage(output).free / 2**30, **extra}
            atomic_json(output / 'progress.json', result)
            print(json.dumps(result), flush=True)

        progress('loading_model')
        if not requested:
            progress('complete' if not pending else 'partial')
            return
        sys.path.insert(0, str(vendor))
        sys.path.insert(0, str(args.moge_repo))
        if args.flex_gemm_path is not None:
            sys.path.insert(0, str(args.flex_gemm_path))
        MoGeModel = importlib.import_module(f'moge.model.{args.model_version}').MoGeModel
        torch.set_num_threads(args.cpu_threads)
        torch.manual_seed(42)
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True, mmap=True)
        if args.model_version == 'v3' and args.refine_steps > 0 and not checkpoint['model_config'].get('refiner'):
            raise ValueError('MoGe-3 refinement requires a checkpoint containing trained refiner weights')
        model = MoGeModel(**checkpoint['model_config'])
        model.load_state_dict(checkpoint['model'], strict=True)
        model = model.to(args.device).eval()
        del checkpoint
        print(json.dumps({'teacher_module': sys.modules[MoGeModel.__module__].__file__,
                          'device': torch.cuda.get_device_name(args.device),
                          'token_range': model.num_tokens_range}), flush=True)
        processing_started = time.monotonic()
        futures = {}
        inference_options = dict(num_tokens=args.num_tokens, use_fp16=args.precision == 'fp16',
                                 apply_mask=False, force_projection=False)
        if args.model_version == 'v3':
            inference_options['refine_steps'] = args.refine_steps
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                for index in range(min(4, len(requested))):
                    futures[index] = pool.submit(load_input, requested[index], args.camera_source)
                for index, image_path in enumerate(requested):
                    relative = image_path.relative_to(root)
                    current = str(relative)
                    if shutil.disk_usage(output).free < 2 * 2**30:
                        raise OSError('Less than 2 GiB free disk space; stopping before filling the disk')
                    rgb, k, fov = futures.pop(index).result()
                    if index + 4 < len(requested):
                        futures[index + 4] = pool.submit(load_input, requested[index + 4], args.camera_source)
                    image = torch.from_numpy(rgb).permute(2, 0, 1).to(args.device, dtype=torch.float32) / 255.
                    with torch.inference_mode():
                        prediction = model.infer(image, fov_x=fov, **inference_options)
                    teacher_intrinsics = prediction['intrinsics'].float().cpu().numpy()
                    if args.camera_source == 'predicted':
                        if (teacher_intrinsics.shape != (3, 3) or not np.isfinite(teacher_intrinsics).all()
                                or teacher_intrinsics[0, 0] <= 0 or teacher_intrinsics[1, 1] <= 0):
                            raise ValueError(f'Invalid predicted intrinsics for {relative}')
                        k = teacher_intrinsics.copy()
                        k[0] *= rgb.shape[1]
                        k[1] *= rgb.shape[0]
                        fov = math.degrees(2 * math.atan(rgb.shape[1] / (2 * float(k[0, 0]))))
                    depth = prediction['depth'].float().cpu().numpy()
                    mask = prediction['mask'].cpu().numpy().astype(bool)
                    mask &= np.isfinite(depth) & (depth > 0)
                    if depth.shape != rgb.shape[:2] or mask.shape != depth.shape or not mask.any():
                        raise ValueError(f'No valid depth or unexpected output dimensions for {relative}')
                    depth = np.where(mask, depth, 0).astype(np.float32)
                    target = destination(output, relative)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    temporary = target.with_name(target.name + '.partial')
                    stat = image_path.stat()
                    with temporary.open('wb') as stream:
                        np.savez_compressed(stream, depth=depth, mask=mask, camera_K=k,
                                            teacher_intrinsics=teacher_intrinsics,
                                            image_size=np.asarray(depth.shape, dtype=np.int32),
                                            teacher_fov_x_degrees=np.float32(fov), source_relative_path=np.asarray(str(relative)),
                                            source_size_bytes=np.int64(stat.st_size), source_mtime_ns=np.int64(stat.st_mtime_ns))
                    os.replace(temporary, target)
                    generated += 1
                    if generated <= 3 or generated % 10 == 0:
                        progress('running', valid_fraction=float(mask.mean()),
                                 depth_min=float(depth[mask].min()), depth_median=float(np.median(depth[mask])),
                                 depth_max=float(depth[mask].max()), output_bytes=target.stat().st_size,
                                 peak_gpu_allocated_gib=torch.cuda.max_memory_allocated() / 2**30)
                    del prediction, image
            progress('complete' if completed_before + generated == len(images) else 'partial')
        except BaseException as error:
            progress('failed', error=f'{type(error).__name__}: {error}')
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--moge-repo', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--model-version', choices=('v2', 'v3'), default='v2')
    parser.add_argument('--model-id', help='Teacher repository ID recorded in the manifest')
    parser.add_argument('--scene', help='Optional scene path relative to the dataset root')
    parser.add_argument('--camera-source', choices=('annotation', 'predicted'), default='annotation',
                        help='Use annotation FoV, or estimate FoV and save predicted pixel intrinsics')
    parser.add_argument('--precision', choices=('fp16', 'fp32'))
    parser.add_argument('--refine-steps', type=int, default=3)
    parser.add_argument('--flex-gemm-path', type=Path, help='Optional pinned FlexGEMM source checkout')
    parser.add_argument('--num-tokens', type=int, default=3600)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--cpu-threads', type=int, default=4)
    parser.add_argument('--max-images', type=int)
    args = parser.parse_args()
    if args.num_tokens <= 0 or args.cpu_threads <= 0 or args.refine_steps < 0 or (args.max_images is not None and args.max_images < 0):
        parser.error('Token count, thread count, and image limit must be valid positive values')
    args.checkpoint = args.checkpoint.expanduser().absolute()
    args.moge_repo = args.moge_repo.resolve()
    args.model_id = args.model_id or ('Ruicheng/moge-2-vitl-normal' if args.model_version == 'v2' else 'Ruicheng/moge-3-vitg')
    args.precision = args.precision or ('fp16' if args.model_version == 'v2' else 'fp32')
    if args.flex_gemm_path is not None:
        args.flex_gemm_path = args.flex_gemm_path.resolve()
    run(args)


if __name__ == '__main__':
    main()
