"""Shared, atomic metadata/eligibility index and worker-local annotation readers.

Only paths, source records, image sizes, eligibility and optional crop centres are cached.
Targets are materialized on demand, never retained for the whole dataset.
"""
from collections import OrderedDict
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from functools import partial
import fcntl
import hashlib
from itertools import islice
import json
import multiprocessing
import os
from pathlib import Path
import sqlite3
import tempfile
import time
import zipfile

import numpy as np
from PIL import Image

INDEX_VERSION = 1


def _safe_name(name):
    path = Path(name)
    return bool(path.parts) and not path.is_absolute() and '..' not in path.parts


def source_catalog(dataset):
    from .monolines3d import DirectoryAnnotationSource, H5AnnotationSource
    sources = []
    for scene in dataset.scenes:
        images = scene / dataset.scene_images_dir
        if not images.is_dir():
            dataset._problem(f'Missing images dir: {images}')
            continue
        try:
            source = dataset._get_annotation_source(scene)
        except Exception as error:
            dataset._problem(f'Cannot load annotations for: {scene} ({error})')
            continue
        if isinstance(source, H5AnnotationSource):
            kind, path = 'h5', source.h5_path
        elif isinstance(source, DirectoryAnnotationSource):
            kind, path = 'json', source.annotations_dir
        else:
            kind, path = 'zip', source.zip_path
        stat = path.stat()
        fingerprint = [str(path.resolve()), stat.st_size, stat.st_mtime_ns,
                       images.stat().st_mtime_ns]
        if kind == 'json':
            digest = hashlib.sha256()
            for file in path.rglob('*.json'):
                stat = file.stat()
                digest.update(str((str(file.relative_to(path)), stat.st_size, stat.st_mtime_ns)).encode())
            fingerprint.append(digest.hexdigest())
        sources.append({'scene_root': str(scene), 'images_dir': str(images), 'kind': kind,
                        'path': str(path), 'fingerprint': fingerprint,
                        'info': source.info(), 'zip_prefix': dataset.scene_annotations_dir})
    return sources


def _records(source):
    if source['kind'] == 'h5':
        import h5py
        with h5py.File(source['path'], 'r') as file:
            names = file['image_names']
            if names.ndim != 1 or file['offsets'].shape != (len(names) + 1,) or file['json_bytes'].ndim != 1:
                raise ValueError(f"Invalid H5 annotation index: {source['path']}")
            for row, name in enumerate(names.asstr()[:]):
                if _safe_name(name):
                    yield name, str(row)
    elif source['kind'] == 'zip':
        from .monolines3d import ZipAnnotationSource
        normalizer = ZipAnnotationSource(Path(source['path']), source['zip_prefix'])
        with zipfile.ZipFile(source['path']) as file:
            for name in file.namelist():
                if not name.endswith('.json') or name.startswith('__MACOSX/'):
                    continue
                normalized = normalizer._normalize_zip_member_name(name)
                if normalized is not None:
                    yield str(normalized.with_suffix('')), name
    else:
        for path in Path(source['path']).rglob('*.json'):
            yield str(path.relative_to(source['path']).with_suffix('')), str(path.relative_to(source['path']))


class AnnotationReader:
    """Bound open archives per process; no live handles are pickled or reused after fork."""
    def __init__(self, max_open=8):
        self.max_open = max_open
        self._pid = os.getpid()
        self._handles = OrderedDict()

    def close(self):
        for handle in self._handles.values():
            handle.close()
        self._handles.clear()

    def __getstate__(self):
        return {'max_open': self.max_open, '_pid': None, '_handles': OrderedDict()}

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def load(self, source, record):
        if self._pid != os.getpid():
            self.close()
            self._pid = os.getpid()
        if source['kind'] == 'json':
            with (Path(source['path']) / record).open(encoding='utf-8') as file:
                return json.load(file)
        key = (source['kind'], source['path'])
        if key in self._handles:
            handle = self._handles.pop(key)
        elif source['kind'] == 'h5':
            import h5py
            handle = h5py.File(source['path'], 'r')
        else:
            handle = zipfile.ZipFile(source['path'])
        self._handles[key] = handle
        while len(self._handles) > self.max_open:
            self._handles.popitem(last=False)[1].close()
        if source['kind'] == 'h5':
            row = int(record)
            start, end = map(int, handle['offsets'][row:row + 2])
            data = handle['json_bytes']
            if not 0 <= start <= end <= len(data):
                raise ValueError(f'Invalid H5 annotation offsets: {start}, {end}')
            return json.loads(data[start:end].tobytes())
        with handle.open(record) as file:
            return json.load(file)


_SCAN_STATE = None


def _init_scanner(sources, options):
    global _SCAN_STATE
    _SCAN_STATE = _scanner_state(sources, options)


def _scanner_state(sources, options):
    from .monolines3d import Monolines3D
    resolver = Monolines3D.__new__(Monolines3D)
    resolver.__dict__.update(options)
    return sources, resolver, AnnotationReader()


def _scan_record(record, state=None):
    source_id, ordinal, image_name, locator = record
    sources, resolver, reader = _SCAN_STATE if state is None else state
    source = sources[source_id]
    path = Path(source['images_dir']) / image_name
    base = source_id, ordinal, image_name, locator
    try:
        with Image.open(path) as image:
            width, height = image.size
        annotation = reader.load(source, locator)
        scale = resolver._annotation_to_image_scale(annotation, (width, height))
    except Exception as error:
        present = int(path.exists())
        return (*base, 0, 0, 0, present), f'{path}: {error}'
    try:
        if resolver.invalid_line_filter == 'lines' and not resolver.trim_3d_lines_to_2d and not resolver.strict:
            # The common training mode only needs one valid line for eligibility.
            # Avoid assembling/projecting every target just to discard it again.
            resolver.resolve_target_camera(annotation, scale)
            eligible = False
            for line in annotation['lines']['from_limap_tracks']:
                line2d = np.asarray(line['line2d'], dtype=np.float32)
                line3d = np.asarray(line['camera']['track3d_trimmed'], dtype=np.float32)
                if line2d.shape == (2, 2):
                    line2d = line2d * scale
                if not resolver._invalid_line_reasons(line2d, line3d):
                    eligible = True
                    break
        else:
            _, _, filtering, _ = resolver.resolve_target_lines(annotation, scale)
            eligible = not filtering['sample_skipped']
        if not eligible:
            return (*base, width, height, 0, 1), None
    except Exception as error:
        if resolver.strict:
            return (*base, width, height, 0, 1), f'Could not resolve line targets for {path}: {error}'
    try:
        resolver.resolve_target_camera(annotation, scale)
    except Exception as error:
        if resolver.strict:
            return (*base, width, height, 0, 1), f'Could not resolve target camera for {path}: {error}'
    return (*base, width, height, 1, 1), None


def _build_index(path, sources, options, workers):
    fd, temporary = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    os.close(fd)
    scanned = accepted = errors = 0
    examples = []
    connection = None
    started = time.monotonic()
    try:
        connection = sqlite3.connect(temporary)
        connection.execute('PRAGMA journal_mode=OFF')
        connection.execute('CREATE TABLE samples (id INTEGER PRIMARY KEY, scene INTEGER, ordinal INTEGER, name TEXT, record TEXT, width INTEGER, height INTEGER, eligible INTEGER, present INTEGER)')
        connection.execute('CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT)')
        def records():
            for source_id, source in enumerate(sources):
                for ordinal, (name, locator) in enumerate(_records(source)):
                    yield source_id, ordinal, name, locator
        iterator = records()
        pool = None
        if workers:
            pool = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
                                       initializer=_init_scanner, initargs=(sources, options))
        else:
            scanner_state = _scanner_state(sources, options)
        try:
            while chunk := list(islice(iterator, 2048)):
                results = (pool.map(_scan_record, chunk, chunksize=32) if pool
                           else map(partial(_scan_record, state=scanner_state), chunk))
                rows = []
                for row, error in results:
                    scanned += 1
                    if error:
                        errors += 1
                        if len(examples) < 10:
                            examples.append(error)
                    rows.append(row)
                connection.executemany('INSERT INTO samples(scene,ordinal,name,record,width,height,eligible,present) VALUES(?,?,?,?,?,?,?,?)', rows)
                accepted += sum(row[6] for row in rows)
                connection.commit()
                print(f'Annotation index: scanned {scanned:,}; eligible {accepted:,}; '
                      f'errors {errors:,}; elapsed {time.monotonic()-started:.0f}s', flush=True)
        finally:
            if pool:
                pool.shutdown(wait=True, cancel_futures=True)
            else:
                scanner_state[2].close()
        connection.execute('CREATE INDEX source_names ON samples(scene,name)')
        metadata = {'version': INDEX_VERSION, 'sources': sources, 'scanned': scanned,
                    'eligible': accepted, 'errors': errors, 'error_examples': examples}
        connection.execute('INSERT INTO metadata VALUES (?,?)', ('index', json.dumps(metadata)))
        connection.commit()
        connection.close()
        connection = None
        # Publish only complete indices; readers never see a partially built DB.
        with open(temporary, 'rb') as file:
            os.fsync(file.fileno())
        os.replace(temporary, path)
    finally:
        if connection is not None:
            connection.close()
        if os.path.exists(temporary):
            os.unlink(temporary)


def _connect(path):
    return sqlite3.connect(path.resolve().as_uri() + '?mode=ro&immutable=1', uri=True)


class LazyEntries(Sequence):
    def __init__(self, path, sources, root, split, validation_samples):
        self.path, self.sources = Path(path), sources
        self._connection, self._pid = None, None
        with closing(_connect(self.path)) as connection:
            if validation_samples is not None and split in {'train', 'val'}:
                prefixes = {Path(source['images_dir']).relative_to(root): i for i, source in enumerate(sources)}
                selected = []
                missing = []
                for sample in validation_samples:
                    for prefix in sample.parents:
                        if prefix in prefixes:
                            rows = connection.execute('SELECT id FROM samples WHERE scene=? AND name=? AND present=1',
                                                      (prefixes[prefix], str(sample.relative_to(prefix)))).fetchall()
                            selected.extend(row[0] for row in rows)
                            if not rows:
                                missing.append(str(sample))
                            break
                    else:
                        missing.append(str(sample))
                if missing:
                    raise ValueError('Validation samples were not found as image/annotation pairs: ' + ', '.join(sorted(missing)))
                connection.execute('CREATE TEMP TABLE validation_ids(id INTEGER PRIMARY KEY)')
                connection.executemany('INSERT OR IGNORE INTO validation_ids VALUES (?)', ((i,) for i in selected))
                condition = 'id IN (SELECT id FROM validation_ids)' if split == 'val' else 'id NOT IN (SELECT id FROM validation_ids)'
            else:
                condition = {'train': 'ordinal % 5 != 0', 'val': 'ordinal % 5 = 0', 'test': '1'}[split]
            condition = 'eligible=1 AND (' + condition + ')'
            count = connection.execute('SELECT count(*) FROM samples WHERE ' + condition).fetchone()[0]
            self.ids = np.empty(count, dtype=np.int64)
            self.image_sizes = np.empty((count, 2), dtype=np.uint32)
            cursor = connection.execute('SELECT id,width,height FROM samples WHERE ' + condition + ' ORDER BY id')
            offset = 0
            while rows := cursor.fetchmany(8192):
                data = np.asarray(rows, dtype=np.int64)
                self.ids[offset:offset + len(rows)] = data[:, 0]
                self.image_sizes[offset:offset + len(rows)] = data[:, 1:]
                offset += len(rows)
            self.scene_counts = connection.execute('SELECT scene,count(*) FROM samples WHERE ' + condition + ' GROUP BY scene').fetchall()

    def __len__(self):
        return len(self.ids)

    def load_crop_centers(self):
        """Select this split's camera centres from the optional, index-specific cache."""
        path = self.path.with_suffix('.crop_centers.npy')
        try:
            if path.stat().st_mtime_ns < self.path.stat().st_mtime_ns:
                return None
            centers = np.load(path, mmap_mode='r', allow_pickle=False)
        except (OSError, EOFError, ValueError):
            # Missing or incomplete cache: resolve cameras on first use as usual.
            return None
        if centers.ndim != 2 or centers.shape[1] != 2 or centers.dtype != np.float64:
            return None
        if len(self) and self.ids[-1] >= len(centers):
            return None
        selected = centers[self.ids]
        if not ((selected > 0) & (selected < self.image_sizes)).all():
            return None
        return selected

    def __getstate__(self):
        return {**self.__dict__, '_connection': None, '_pid': None}

    def __del__(self):
        try:
            if self._connection is not None:
                self._connection.close()
        except Exception:
            pass

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        index = int(index)
        # NumPy does the bounds check, including Python's negative indexing.
        row_id = int(self.ids[index])
        if self._pid != os.getpid():
            if self._connection is not None:
                self._connection.close()
            self._connection = _connect(self.path)
            self._pid = os.getpid()
        scene, name, locator, width, height = self._connection.execute(
            'SELECT scene,name,record,width,height FROM samples WHERE id=?', (row_id,)).fetchone()
        return {'sample_id': index % len(self), 'image_path': str(Path(self.sources[scene]['images_dir']) / name),
                'image_size': (width, height), 'annotation_source': scene, 'annotation_record': locator}


def cache_crop_centers(dataset):
    """Prepare all eligible cameras once, without changing a live SQLite index."""
    from .batch_crop import camera_crop_center

    entries = dataset.entries
    if not isinstance(entries, LazyEntries) or dataset.split != 'test':
        raise ValueError('Crop centres require the full lazy test split')
    path = entries.path.with_suffix('.crop_centers.npy')
    # SQLite IDs are one-based and can have gaps after eligibility filtering.
    centers = np.full((int(entries.ids[-1]) + 1 if len(entries) else 0, 2), np.nan)
    for i, row_id in enumerate(entries.ids):
        centers[row_id] = camera_crop_center(entries.image_sizes[i], dataset.get_image_camera_K(i))
    fd, temporary = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as file:
            np.save(file, centers, allow_pickle=False)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return path


def initialize_lazy_dataset(dataset, root, cache_dir, workers, max_open, require_cache, experiment_dir):
    if dataset.preload or dataset.normalize_3d_line_space or dataset.record_3d_line_trimming:
        raise ValueError('Lazy annotations require preload=False, normalize_3d_line_space=False, '
                         'and record_3d_line_trimming=False; use eager mode for these options')
    if not isinstance(workers, int) or workers < 0 or not isinstance(max_open, int) or max_open < 1:
        raise ValueError('Index workers must be nonnegative and lazy max_open_files must be positive')
    sources = source_catalog(dataset)
    options = {key: getattr(dataset, key) for key in ('strict', 'invalid_line_filter',
               'invalid_line_min_depth', 'invalid_line_min_length', 'invalid_line_max_abs_coordinate',
               'trim_3d_lines_to_2d', 'record_3d_line_trimming')}
    payload = {'version': INDEX_VERSION, 'root': str(root.resolve()), 'sources': sources, 'options': options}
    key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    cache_dir = Path(cache_dir) if cache_dir is not None else root / '.linea_index'
    path = cache_dir / f'{key}.sqlite'
    if require_cache and not path.is_file():
        raise FileNotFoundError(f'Annotation index not prepared: {path}. Run tools/build_dataset_index.py with this config before training.')
    cache_dir.mkdir(parents=True, exist_ok=True)
    with (cache_dir / f'{key}.lock').open('a') as lock:
        if not path.is_file():
            print(f'Waiting to build shared annotation index: {path}', flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not path.is_file():
            print(f'Building annotation index with {workers} workers: {path}', flush=True)
            _build_index(path, sources, options, workers)
    with closing(_connect(path)) as connection:
        metadata = json.loads(connection.execute('SELECT value FROM metadata WHERE key=?', ('index',)).fetchone()[0])
    if metadata['errors']:
        message = f"Annotation index skipped {metadata['errors']} unreadable samples: " + '; '.join(metadata['error_examples'])
        dataset._problem(message)
    dataset.entries = LazyEntries(path, sources, root, dataset.split, dataset.validation_samples)
    dataset._annotation_sources = sources
    dataset._annotation_reader = AnnotationReader(max_open)
    dataset.annotation_index_path = str(path)
    counts = dict(dataset.entries.scene_counts)
    dataset.used_data = [{'scene_root': source['scene_root'], 'annotations': source['info'],
                          'scene_scale': dataset.scene_scale_metadata[source['scene_root']],
                          'lazy_annotations': True, 'used_images_count': counts.get(i, 0),
                          'annotation_index': str(path), 'target_details': 'resolved on access'}
                         for i, source in enumerate(sources)]
    if dataset.projected_annotations_file is not None:
        for scene in dataset.used_data:
            scene['projected_annotations'] = str(Path(scene['scene_root']) / dataset.projected_annotations_file)
    if experiment_dir is not None and Path(experiment_dir).is_dir():
        # Only rank zero publishes shared experiment metadata.
        if int(os.environ.get('RANK', '0')) == 0:
            (Path(experiment_dir) / f'scene_info_{dataset.split}.json').write_text(json.dumps(dataset.used_data, indent=2))
    print(f'Lazy {dataset.split}: {len(dataset):,} samples, {len(sources):,} scenes; index {path}', flush=True)
