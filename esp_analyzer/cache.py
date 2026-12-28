"""Disk cache for computed ESP isosurfaces, values, statistics, and extrema."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import zipfile

import numpy as np

from . import PLUGIN_VERSION

_LOG = logging.getLogger(__name__)

DEFAULT_CACHE_DIR = os.path.join(
    os.path.expanduser("~"), ".moleditpy", "esp_analyzer", "cache"
)


def cache_key(wfn_path, isovalue, spacing, padding, version=PLUGIN_VERSION):
    """Return a SHA-256 hex digest keying *wfn_path* contents, parameters, and *version*."""
    digest = hashlib.sha256()
    with open(wfn_path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    meta = (
        f"|isovalue={float(isovalue):.8g}"
        f"|spacing={float(spacing):.8g}"
        f"|padding={float(padding):.8g}"
        f"|version={version}"
    )
    digest.update(meta.encode("utf-8"))
    return digest.hexdigest()


def load_cached_result(
    wfn_path,
    isovalue,
    spacing,
    padding,
    version=PLUGIN_VERSION,
    cache_dir=None,
):
    """Load a cached ESP result dict for (*wfn_path*, parameters, *version*), or None."""
    if not wfn_path or not os.path.isfile(wfn_path):
        return None
    directory = cache_dir if cache_dir is not None else DEFAULT_CACHE_DIR
    try:
        key = cache_key(wfn_path, isovalue, spacing, padding, version=version)
    except OSError:
        return None
    cache_path = os.path.join(directory, f"{key}.npz")
    if not os.path.isfile(cache_path):
        return None

    import pyvista as pv

    try:
        with np.load(cache_path, allow_pickle=False) as data:
            points = np.asarray(data["points"], dtype=float)
            faces = np.asarray(data["faces"], dtype=int)
            values_au = np.asarray(data["values_au"], dtype=float)
            stats = json.loads(str(data["stats_json"]))
            extrema = json.loads(str(data["extrema_json"]))
            iso = float(data["isovalue"])
            spc = float(data["spacing"])
            pad = float(data["padding"])
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as exc:
        _LOG.debug(
            "ESP Analyzer: ignoring unreadable cache entry %s: %s", cache_path, exc
        )
        return None

    for key_pt in ("min_point_ang", "max_point_ang"):
        if key_pt in stats and isinstance(stats[key_pt], list):
            stats[key_pt] = tuple(float(v) for v in stats[key_pt])

    surface = pv.PolyData(points, faces)
    return {
        "surface": surface,
        "values_au": values_au,
        "stats": stats,
        "extrema": extrema,
        "isovalue": iso,
        "spacing": spc,
        "padding": pad,
    }


def save_cached_result(wfn_path, result, version=PLUGIN_VERSION, cache_dir=None):
    """Persist an ESP result dict to disk atomically; returns the cache path or None."""
    if not wfn_path or not os.path.isfile(wfn_path):
        return None
    directory = cache_dir if cache_dir is not None else DEFAULT_CACHE_DIR
    tmp_path = None
    try:
        key = cache_key(
            wfn_path,
            result["isovalue"],
            result["spacing"],
            result["padding"],
            version=version,
        )
        os.makedirs(directory, exist_ok=True)
        cache_path = os.path.join(directory, f"{key}.npz")
        surface = result["surface"]
        with tempfile.NamedTemporaryFile(
            dir=directory, prefix=f".{key[:8]}_", suffix=".npz", delete=False
        ) as handle:
            tmp_path = handle.name
        np.savez_compressed(
            tmp_path,
            points=np.asarray(surface.points, dtype=float),
            faces=np.asarray(surface.faces, dtype=int),
            values_au=np.asarray(result["values_au"], dtype=float),
            stats_json=np.array(json.dumps(result["stats"])),
            extrema_json=np.array(json.dumps(result["extrema"])),
            isovalue=np.array(float(result["isovalue"])),
            spacing=np.array(float(result["spacing"])),
            padding=np.array(float(result["padding"])),
        )
        os.replace(tmp_path, cache_path)
        return cache_path
    except OSError as exc:
        _LOG.warning("ESP Analyzer: could not write cache file: %s", exc)
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        return None
