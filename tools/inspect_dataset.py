#!/usr/bin/env python3
"""Inspect training batches and compare 2D targets with projected 3D targets."""

from __future__ import annotations

import argparse
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import random
import shlex
import sys
import traceback

import numpy as np
from PIL import Image, ImageDraw
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from datasets import build_dataset
from datasets.loader import build_training_dataloader
from datasets.transforms import Normalize
from util.slconfig import DictAction, SLConfig

COLOR_2D = '#40ff70'
COLOR_3D = '#ff60df'


def parse_overrides(text):
    parser = argparse.ArgumentParser(exit_on_error=False, add_help=False)
    parser.add_argument('--options', nargs='+', action=DictAction, default={})
    try:
        args, unknown = parser.parse_known_args(['--options', *shlex.split(text)] if text.strip() else [])
    except argparse.ArgumentError as error:
        raise ValueError(f'Invalid config overrides: {error}') from error
    if unknown:
        raise ValueError('Config overrides must be KEY=VALUE pairs, without command-line flags.')
    options = args.options
    # DictAction parses the valid filter choice "none" as Python None.
    if 'mono3d_invalid_line_filter' in options and options['mono3d_invalid_line_filter'] is None:
        options['mono3d_invalid_line_filter'] = 'none'
    return options


def load_settings(config=None, dataset_root=None, batch_size=4, seed=42, overrides=None):
    settings = dict(
        dataset_name='monolines3d', mono3d_dataset_root='',
        mono3d_train2d=False, mono3d_use_image_normalized_target_line_coords=False,
        mono3d_normalize_3d_line_space=False, mono3d_preload_images=False,
        mono3d_do_not_normalize_images=False, mono3d_strict=False,
        data_aug_scales=None, data_aug_max_size=1333, eval_spatial_size=None,
        coco_path='data/wireframe_processed', use_lmap=False,
    )
    if config:
        cfg = SLConfig.fromfile(str(config))
        if overrides:
            cfg.merge_from_dict(overrides)
        settings.update(cfg._cfg_dict.to_dict())
    elif overrides:
        settings.update(overrides)
    if dataset_root:
        key = 'mono3d_dataset_root' if settings['dataset_name'] == 'monolines3d' else 'coco_path'
        settings[key] = str(Path(dataset_root).expanduser())
    if batch_size < 1:
        raise ValueError('Batch size must be at least 1.')
    settings.update(batch_size_train=batch_size, batch_size_val=batch_size,
                    batch_size_test=batch_size, seed=seed, distributed=False,
                    num_workers=0, prefetch_factor=None)
    return argparse.Namespace(**settings)


def _normalizer(transform):
    if isinstance(transform, Normalize):
        return transform
    for child in getattr(transform, 'transforms', []):
        found = _normalizer(child)
        if found is not None:
            return found
    return None


@dataclass
class SampleView:
    image: Image.Image
    lines2d: np.ndarray
    projected3d: np.ndarray
    valid3d: np.ndarray
    errors: np.ndarray
    lines3d: np.ndarray
    camera_k: np.ndarray | None
    content_size: tuple[int, int]
    path: str


def prepare_sample(image, target, dataset):
    """Convert batch coordinates for display, preserving all geometric discrepancies."""
    transform = getattr(dataset, 'transforms', None) or getattr(dataset, '_transforms', None)
    normalize = _normalizer(transform)
    pixels = image.detach().cpu().float().permute(1, 2, 0).numpy().copy()
    if normalize is not None:
        pixels = pixels * np.asarray(normalize.std) + np.asarray(normalize.mean)
    rgb = Image.fromarray((np.clip(pixels, 0, 1) * 255).round().astype(np.uint8))
    height, width = image.shape[-2:]

    def array(key, columns):
        value = target.get(key, torch.empty(0, columns))
        return value.detach().cpu().numpy().astype(np.float64).reshape(-1, columns).copy()

    lines2d = array('lines', 4)
    # The training Normalize transform and collator express 2D targets relative
    # to the final canvas. K already includes geometric transforms and resizing.
    if normalize is not None and normalize.normalize_lines:
        lines2d *= [width, height, width, height]
    lines3d = array('lines3d', 6)
    if getattr(dataset, 'normalize_3d_line_space', False):
        metadata = next((scene['line_space_normalization'] for scene in dataset.used_data
                         if 'line_space_normalization' in scene), None)
        if metadata is None:
            raise ValueError('Cannot project normalized 3D targets: normalization constants are missing.')
        lines3d = (lines3d.reshape(-1, 2, 3) * np.asarray(metadata['std'])
                   + np.asarray(metadata['mean'])).reshape(-1, 6)
    projected = np.full((len(lines3d), 4), np.nan)
    valid = np.zeros(len(lines3d), dtype=bool)
    camera_k = None
    if 'camera_K' in target:
        camera_k = target['camera_K'].detach().cpu().numpy().astype(np.float64)
        points = lines3d.reshape(-1, 2, 3)
        homogeneous = points @ camera_k.T
        valid = (np.isfinite(points).all(axis=(1, 2))
                 & (points[..., 2] > 1e-6).all(axis=1)
                 & np.isfinite(homogeneous).all(axis=(1, 2))
                 & (np.abs(homogeneous[..., 2]) > 1e-12).all(axis=1))
        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            projected[valid] = (homogeneous[valid, :, :2]
                                / homogeneous[valid, :, 2:3]).reshape(-1, 4)
        valid &= np.isfinite(projected).all(axis=1)

    errors = np.full(len(lines2d), np.nan)
    if len(lines2d) == len(projected):
        paired = valid & np.isfinite(lines2d).all(axis=1)
        a = lines2d[paired].reshape(-1, 2, 2)
        b = projected[paired].reshape(-1, 2, 2)
        # Compare each paired segment in either endpoint order; never fit or align.
        errors[paired] = np.minimum(np.linalg.norm(a - b, axis=2).mean(axis=1),
                                    np.linalg.norm(a - b[:, ::-1], axis=2).mean(axis=1))
    content_h, content_w = target.get('image_size_before_padding', target['size']).tolist()
    return SampleView(rgb, lines2d, projected, valid, errors, lines3d, camera_k,
                      (int(content_w), int(content_h)),
                      str(target.get('image_path', f"Image ID {target.get('image_id', '?')}")))


def _clip_segment(points, width, height):
    """Clip in image space so offscreen projections cannot overflow PIL coordinates."""
    start, end = np.asarray(points).reshape(2, 2)
    if not np.isfinite([start, end]).all():
        return None
    delta = end - start
    lower, upper = 0., 1.
    for axis, limit in enumerate((width - 1, height - 1)):
        if abs(delta[axis]) < 1e-12:
            if not 0 <= start[axis] <= limit:
                return None
        else:
            bounds = sorted((-start[axis] / delta[axis], (limit - start[axis]) / delta[axis]))
            lower, upper = max(lower, bounds[0]), min(upper, bounds[1])
    if lower > upper:
        return None
    return start + lower * delta, start + upper * delta


def render_overlay(sample, *, show_2d=True, show_3d=True, line_index=-1, labels=False, scale=1.):
    size = tuple(max(1, round(value * scale)) for value in sample.image.size)
    image = sample.image.resize(size, Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(image)
    cw, ch = sample.content_size
    if sample.content_size != sample.image.size:
        draw.rectangle((0, 0, min(size[0] - 1, cw * scale), min(size[1] - 1, ch * scale)),
                       outline='#aaaaaa', width=1)
    for lines, enabled, color, dashed in (
        (sample.lines2d, show_2d, COLOR_2D, False),
        (sample.projected3d, show_3d, COLOR_3D, True),
    ):
        if not enabled:
            continue
        indices = range(len(lines)) if line_index < 0 else [line_index]
        for index in indices:
            if not 0 <= index < len(lines):
                continue
            points = lines[index].reshape(2, 2) * scale
            clipped = _clip_segment(points, *size)
            if clipped is None:
                continue
            a, b = clipped
            if dashed:
                length = np.linalg.norm(b - a)
                for distance in np.arange(0, length, 10):
                    p = a + (b - a) * distance / max(length, 1e-12)
                    q = a + (b - a) * min(distance + 6, length) / max(length, 1e-12)
                    draw.line((*p, *q), fill=color, width=2)
            else:
                draw.line((*a, *b), fill=color, width=2)
            for x, y in points:
                if 0 <= x < size[0] and 0 <= y < size[1]:
                    draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=color)
            if labels:
                draw.text(tuple(a + [3, 3 if not dashed else -12]), str(index), fill=color,
                          stroke_width=1, stroke_fill='black')
    return image


class InspectionSession:
    """Keep one real loader iterator and a small cache for browsing recent batches."""

    def __init__(self, settings, split):
        self.settings = settings
        self._seed()
        self.dataset = build_dataset(split, settings, write_dataset_info=False)
        if len(self.dataset) == 0:
            raise ValueError('No samples loaded. Check the dataset root, scene markers, split, and annotations.')
        self.loader = build_training_dataloader(self.dataset, settings, split)
        if len(self.loader) == 0:
            raise ValueError('Training drops incomplete batches. Use a smaller batch size or select val/test.')
        self.cache = OrderedDict()
        self.iterator = None
        self.position = -1

    def _seed(self):
        random.seed(self.settings.seed)
        np.random.seed(self.settings.seed)
        torch.manual_seed(self.settings.seed)

    def batch(self, index):
        if not 0 <= index < len(self.loader):
            raise ValueError(f'Batch index must be between 0 and {len(self.loader) - 1}.')
        if index in self.cache:
            return self.cache[index]
        if self.iterator is None or index <= self.position:
            self._seed()
            self.iterator = iter(self.loader)
            self.position = -1
        while self.position < index:
            images, targets = next(self.iterator)
            self.position += 1
        views = [prepare_sample(image, target, self.dataset) for image, target in zip(images, targets)]
        self.cache[index] = views
        while len(self.cache) > 3:
            self.cache.popitem(last=False)
        return views


class InspectorApp:
    def __init__(self, root, args):
        import tkinter as tk
        from tkinter import ttk

        self.root, self.tk, self.ttk = root, tk, ttk
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.session = None
        self.views = []
        self.sample_index = 0
        self.batch_index = 0
        self.future = None
        root.title('Dataset batch inspector — target alignment')
        root.geometry('1320x900')
        root.minsize(960, 650)
        self.config = tk.StringVar(value=str(args.config or ''))
        self.dataset_root = tk.StringVar(value=str(args.dataset_root or ''))
        self.batch_size = tk.StringVar(value=str(args.batch_size))
        self.split = tk.StringVar(value=args.split)
        self.seed = tk.StringVar(value=str(args.seed))
        self.overrides = tk.StringVar(value=args.overrides)
        self.batch_number = tk.StringVar(value='0')
        self.show_2d = tk.BooleanVar(value=True)
        self.show_3d = tk.BooleanVar(value=True)
        self.labels = tk.BooleanVar(value=False)
        self.line = tk.StringVar(value='-1')
        self.zoom = tk.StringVar(value='Fit')
        self.status = tk.StringVar(value='Choose a dataset root or a training config, then build the dataset.')
        form = ttk.Frame(root, padding=10)
        form.pack(fill='x')
        form.columnconfigure(1, weight=1)
        for row, (label, variable, directory) in enumerate((
            ('Training config (optional)', self.config, False),
            ('Dataset root', self.dataset_root, True),
        )):
            ttk.Label(form, text=label).grid(row=row, column=0, sticky='w', padx=(0, 10), pady=3)
            ttk.Entry(form, textvariable=variable).grid(row=row, column=1, sticky='ew')
            ttk.Button(form, text='Browse…', command=lambda v=variable, d=directory: self._browse(v, d)).grid(
                row=row, column=2, padx=(6, 0))
        ttk.Label(form, text='Config overrides').grid(row=2, column=0, sticky='w')
        ttk.Entry(form, textvariable=self.overrides).grid(row=2, column=1, columnspan=2, sticky='ew', pady=3)
        options = ttk.Frame(form)
        options.grid(row=3, column=0, columnspan=3, sticky='ew', pady=(6, 0))
        for label, variable, values in (('Split', self.split, ('train', 'val', 'test')),
                                        ('Batch size', self.batch_size, None), ('Seed', self.seed, None)):
            ttk.Label(options, text=label).pack(side='left', padx=(0, 6))
            widget = (ttk.Combobox(options, textvariable=variable, values=values, state='readonly', width=7)
                      if values else ttk.Entry(options, textvariable=variable, width=7))
            widget.pack(side='left', padx=(0, 16))
        self.build_button = ttk.Button(options, text='Build dataset + loader', command=self.build)
        self.build_button.pack(side='left')
        navigation = ttk.Frame(root, padding=(10, 0, 10, 8))
        navigation.pack(fill='x')
        self.actions = []
        for label, callback in (('Previous batch', lambda: self.load_batch(self.batch_index - 1)),
                                ('Next batch', lambda: self.load_batch(self.batch_index + 1))):
            button = ttk.Button(navigation, text=label, command=callback, state='disabled')
            button.pack(side='left', padx=(0, 6))
            self.actions.append(button)
        ttk.Label(navigation, text='Batch index (from 0)').pack(side='left', padx=(10, 4))
        ttk.Entry(navigation, textvariable=self.batch_number, width=8).pack(side='left')
        go = ttk.Button(navigation, text='Go', command=lambda: self.load_batch(self.batch_number.get()), state='disabled')
        go.pack(side='left', padx=6)
        self.actions.append(go)
        save = ttk.Button(navigation, text='Save overlay…', command=self.save, state='disabled')
        save.pack(side='right')
        self.actions.append(save)
        overlays = ttk.Frame(root, padding=(10, 0, 10, 6))
        overlays.pack(fill='x')
        for label, variable in (('2D targets: green solid', self.show_2d),
                                 ('Projected 3D: magenta dashed', self.show_3d), ('Line indices', self.labels)):
            ttk.Checkbutton(overlays, text=label, variable=variable, command=self.redraw).pack(side='left', padx=(0, 12))
        ttk.Label(overlays, text='Line (-1 = all)').pack(side='left')
        spin = ttk.Spinbox(overlays, from_=-1, to=100000, textvariable=self.line, width=7, command=self.redraw)
        spin.pack(side='left', padx=6)
        spin.bind('<Return>', lambda event: self.redraw())
        ttk.Button(overlays, text='Worst line', command=self.worst_line).pack(side='left', padx=6)
        zoom = ttk.Combobox(overlays, textvariable=self.zoom, values=('Fit', '50%', '100%', '200%'),
                            state='readonly', width=7)
        zoom.pack(side='right')
        zoom.bind('<<ComboboxSelected>>', lambda event: self.redraw())
        body = ttk.Panedwindow(root, orient='horizontal')
        body.pack(fill='both', expand=True, padx=10)
        sidebar = ttk.Frame(body, width=290)
        body.add(sidebar, weight=0)
        ttk.Label(sidebar, text='Samples in this batch').pack(anchor='w')
        sample_list = ttk.Frame(sidebar)
        sample_list.pack(fill='x', pady=6)
        self.samples = tk.Listbox(sample_list, exportselection=False, height=6, width=34)
        sample_scroll = ttk.Scrollbar(sample_list, command=self.samples.yview)
        self.samples.configure(yscrollcommand=sample_scroll.set)
        sample_scroll.pack(side='right', fill='y')
        self.samples.pack(side='left', fill='both', expand=True)
        self.samples.bind('<<ListboxSelect>>', self.select_sample)
        detail_frame = ttk.Frame(sidebar)
        detail_frame.pack(fill='both', expand=True)
        self.details = tk.Text(detail_frame, width=34, wrap='word', state='disabled', background='#f1f2f3')
        detail_scroll = ttk.Scrollbar(detail_frame, command=self.details.yview)
        self.details.configure(yscrollcommand=detail_scroll.set)
        detail_scroll.pack(side='right', fill='y')
        self.details.pack(side='left', fill='both', expand=True)
        preview = ttk.Frame(body)
        body.add(preview, weight=1)
        preview.rowconfigure(0, weight=1)
        preview.columnconfigure(0, weight=1)
        self.canvas = tk.Canvas(preview, background='#202328', highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky='nsew')
        horizontal = ttk.Scrollbar(preview, orient='horizontal', command=self.canvas.xview)
        vertical = ttk.Scrollbar(preview, orient='vertical', command=self.canvas.yview)
        horizontal.grid(row=1, column=0, sticky='ew')
        vertical.grid(row=0, column=1, sticky='ns')
        self.canvas.configure(xscrollcommand=horizontal.set, yscrollcommand=vertical.set)
        self.canvas.bind('<Configure>', lambda event: self.redraw())
        status = ttk.Label(root, textvariable=self.status, padding=10, wraplength=1250)
        status.pack(side='bottom', fill='x', before=body)
        status.bind('<Configure>', lambda event: status.configure(wraplength=max(200, event.width - 20)))
        root.protocol('WM_DELETE_WINDOW', self.close)

    def _browse(self, variable, directory):
        from tkinter import filedialog
        path = (filedialog.askdirectory() if directory else
                filedialog.askopenfilename(filetypes=[('Python config', '*.py'), ('All files', '*')]))
        if path:
            variable.set(path)

    def _busy(self, busy):
        self.build_button.configure(state='disabled' if busy else 'normal')
        for button in self.actions:
            button.configure(state='disabled' if busy or not self.views else 'normal')

    def _run(self, work, done, status):
        if self.future is not None:
            return
        self.status.set(status)
        self._busy(True)
        self.future = self.executor.submit(work)

        def poll():
            if not self.future.done():
                self.root.after(80, poll)
                return
            future, self.future = self.future, None
            try:
                done(future.result())
            except Exception as error:
                self._error(error)
            finally:
                self._busy(False)
        self.root.after(80, poll)

    def _error(self, error):
        from tkinter import messagebox
        traceback.print_exception(error)
        self.status.set(str(error))
        messagebox.showerror('Dataset inspector', str(error), parent=self.root)

    def build(self):
        try:
            settings = load_settings(self.config.get().strip(), self.dataset_root.get().strip(),
                                     int(self.batch_size.get()), int(self.seed.get()),
                                     parse_overrides(self.overrides.get()))
            split = self.split.get()
        except Exception as error:
            self._error(error)
            return

        def work():
            session = InspectionSession(settings, split)
            return session, session.batch(0)

        def done(result):
            self.session, views = result
            self._show_batch(0, views)
        self._run(work, done, 'Building dataset and training DataLoader…')

    def load_batch(self, index):
        if self.session is None or self.future is not None:
            return
        try:
            index = int(index)
            if not 0 <= index < len(self.session.loader):
                raise ValueError(f'Batch index must be between 0 and {len(self.session.loader) - 1}.')
        except ValueError as error:
            self._error(error)
            return
        self._run(lambda: self.session.batch(index), lambda views: self._show_batch(index, views),
                  f'Loading batch {index} through the DataLoader…')

    def _show_batch(self, index, views):
        self.views, self.batch_index = views, index
        self.batch_number.set(str(index))
        self.samples.delete(0, 'end')
        for i, view in enumerate(views):
            self.samples.insert('end', f'{i}: {Path(view.path).name} ({len(view.lines2d)} lines)')
        self.samples.selection_set(0)
        self.sample_index = 0
        self.line.set('-1')
        self.canvas.xview_moveto(0)
        self.canvas.yview_moveto(0)
        self.status.set(f'{self.session.settings.dataset_name}: {len(self.session.dataset)} samples, '
                        f'{len(self.session.loader)} batches. Batch {index}: {len(views)} images. '
                        'Compare green 2D targets with magenta projections; select a line to isolate it.')
        self.redraw()

    def select_sample(self, event=None):
        selection = self.samples.curselection()
        if selection:
            self.sample_index = selection[0]
            self.line.set('-1')
            self.redraw()

    def _line_index(self):
        try:
            return int(self.line.get())
        except ValueError:
            return -1

    def worst_line(self):
        if self.views and np.isfinite(self.views[self.sample_index].errors).any():
            self.line.set(str(int(np.nanargmax(self.views[self.sample_index].errors))))
            self.redraw()

    def redraw(self):
        if not self.views:
            return
        from PIL import ImageTk
        sample = self.views[self.sample_index]
        width, height = sample.image.size
        scale = (min(max(1, self.canvas.winfo_width() - 4) / width,
                     max(1, self.canvas.winfo_height() - 4) / height) if self.zoom.get() == 'Fit'
                 else float(self.zoom.get().strip('%')) / 100)
        image = render_overlay(sample, show_2d=self.show_2d.get(), show_3d=self.show_3d.get(),
                               labels=self.labels.get(), line_index=self._line_index(), scale=scale)
        self.photo = ImageTk.PhotoImage(image, master=self.root)
        self.canvas.delete('all')
        self.canvas.create_image(0, 0, image=self.photo, anchor='nw')
        self.canvas.configure(scrollregion=(0, 0, *image.size))
        self._details(sample)

    def _details(self, sample):
        errors = sample.errors[np.isfinite(sample.errors)]
        text = [sample.path, '', f'Batch canvas: {sample.image.width} × {sample.image.height}',
                f'Image before padding: {sample.content_size[0]} × {sample.content_size[1]}',
                f'2D targets: {len(sample.lines2d)}', f'3D targets: {len(sample.lines3d)}',
                f'Projectable 3D: {int(sample.valid3d.sum())} / {len(sample.lines3d)}']
        if sample.camera_k is None:
            text.append('No camera_K: 3D projection unavailable.')
        elif not sample.valid3d.all():
            text.append('Hidden projections have nonfinite geometry or depth ≤ 1e-6.')
        if len(sample.lines2d) != len(sample.lines3d):
            text.append('2D/3D counts differ: paired errors unavailable.')
        if len(errors):
            text += ['', 'Paired mean endpoint error (pixels):',
                     f'Median {np.median(errors):.3f}',
                     f'Max {np.max(errors):.3f} (line {int(np.nanargmax(sample.errors))})',
                     'Uses the better endpoint order; no fitting.']
        if sample.camera_k is not None:
            text += ['', 'Batch camera K:', np.array2string(sample.camera_k, precision=3)]
        index = self._line_index()
        if index >= 0:
            text += ['', f'Line {index}:']
            for name, values in (('2D pixels', sample.lines2d), ('Projected pixels', sample.projected3d),
                                 ('3D camera coordinates', sample.lines3d)):
                if index < len(values):
                    text += [name, np.array2string(values[index], precision=4)]
            if index < len(sample.errors):
                text.append(f'Endpoint error: {sample.errors[index]:.4f} px')
        settings = self.session.settings
        if settings.dataset_name == 'monolines3d':
            text += ['', f"Line filter: {getattr(settings, 'mono3d_invalid_line_filter', 'none')}",
                     f"Trim 3D to 2D: {getattr(settings, 'mono3d_trim_3d_lines_to_2d', False)}"]
        self.details.configure(state='normal')
        self.details.delete('1.0', 'end')
        self.details.insert('1.0', '\n'.join(text))
        self.details.configure(state='disabled')

    def save(self):
        from tkinter import filedialog
        if not self.views:
            return
        path = filedialog.asksaveasfilename(defaultextension='.png', filetypes=[('PNG image', '*.png')],
                                           initialfile=f'batch_{self.batch_index}_sample_{self.sample_index}.png')
        if path:
            try:
                render_overlay(self.views[self.sample_index], show_2d=self.show_2d.get(),
                               show_3d=self.show_3d.get(), labels=self.labels.get(),
                               line_index=self._line_index()).save(path)
                self.status.set(f'Saved full resolution overlay: {path}')
            except Exception as error:
                self._error(error)

    def close(self):
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', '-c', type=Path, help='Training config; optional for Monolines3D.')
    parser.add_argument('--dataset-root', type=Path)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--split', choices=('train', 'val', 'test'), default='train')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--overrides', default='', help='Config overrides, e.g. "mono3d_single_scene_root=True".')
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    import tkinter as tk
    try:
        root = tk.Tk()
    except tk.TclError as error:
        raise SystemExit(f'Cannot open the GUI: {error}. Run this tool in a graphical desktop session.') from error
    InspectorApp(root, args)
    root.mainloop()


if __name__ == '__main__':
    main()
