from __future__ import annotations

import contextlib
import functools
import json
import os
import zipfile
from collections.abc import Iterator
from pathlib import Path


### Data-source helpers: local/GCS zip access and frame-id matching
#
# Shared version of the DATA_SOURCE / open_zip / frame_id blocks that the notebooks each used
# to define themselves. open_zip builds its own gcsfs filesystem instead of reading a global
# `fs`, so local-only callers never need gcsfs installed.
#

def frame_id(path: str, suffix: str = "") -> str:
    """
    Extract the shared numeric timestamp id from an image/label/npz zip entry or filename.

    :param path: Zip entry name or path whose basename (without extension) is the frame id,
                 optionally followed by a fixed suffix.
    :param suffix: Suffix to strip from the stem, if present. Pass "" for files whose stem is
                   already the bare frame id, e.g. cached npz files.
    :return: The bare frame id, e.g. "1759321181479764270".
    """
    stem = os.path.splitext(os.path.basename(path))[0]
    return stem[: -len(suffix)] if suffix and stem.endswith(suffix) else stem


@functools.lru_cache(maxsize=None)
def _get_gcs_filesystem(gcs_project: str | None):
    """Build and cache a gcsfs.GCSFileSystem per project id. Imported on use so local-only
    callers never need gcsfs installed."""
    import gcsfs

    return gcsfs.GCSFileSystem(project=gcs_project)


@contextlib.contextmanager
def open_zip(path: str, gcs_project: str | None = None) -> Iterator[zipfile.ZipFile]:
    """
    Open a zip file for reading, handling both local paths and gs:// URIs.

    The GCS filesystem is built on first use and cached per project id, so callers don't have
    to construct one and pass it around.

    :param path: Local filesystem path, or a "gs://bucket/key" URI.
    :param gcs_project: GCP project id, forwarded to gcsfs.GCSFileSystem(project=...). Only
                        needed the first time a gs:// path is opened for that project, ignored
                        for local paths. Auth goes through Application Default Credentials; no
                        keys or tokens are read here.
    :yields: An open zipfile.ZipFile.
    :raises FileNotFoundError: If a local path does not exist.
    """
    if str(path).startswith("gs://"):
        fs = _get_gcs_filesystem(gcs_project)
        with fs.open(path, "rb") as f, zipfile.ZipFile(f) as zf:
            yield zf
    else:
        # ZipFile already raises FileNotFoundError for a missing local path.
        with zipfile.ZipFile(path, "r") as zf:
            yield zf


def load_label_map(json_path: str) -> dict[int, str]:
    """
    Load the class-id -> class-name map from sam3_label_map.json, with int keys.

    JSON keys are always strings, so a plain json.load gives {"1": "asphalt", ...}. Casting to
    int matches the label_map the pipeline notebooks use and is required by anything that
    indexes the map by key, e.g. build_inverse_label_map below.

    :param json_path: Path to sam3_label_map.json.
    :return: {1: "asphalt", 2: "spaced cobblestone with grass", ..., 11: "cobblestone"}.
    :raises FileNotFoundError: If json_path does not exist.
    """
    with open(json_path, "r") as f:
        raw = json.load(f)
    return {int(class_id): class_name for class_id, class_name in raw.items()}


def build_inverse_label_map(label_map: dict[int, str]) -> dict[str, int]:
    """
    Invert a {class_id: class_name} map into {class_name: class_id}.

    :param label_map: {class_id: class_name}, e.g. the output of load_label_map().
    :return: {class_name: class_id}, e.g. {"asphalt": 1, ..., "cobblestone": 11}.
    """
    return {class_name: class_id for class_id, class_name in label_map.items()}


def parse_frame_path(npz_path: str) -> tuple[str, str, str]:
    """
    Split a cached SAM3 npz path into (run_name, side, frame_id).

    save_outputs() in sam3_pipeline.ipynb writes npz files as
    <npz_dir>/<run_name>/<side>/<frame_id>.npz, so this returns the last three path components
    regardless of what prefix comes before them.

    :param npz_path: Path to a cached .npz file, e.g.
                     "segmentation/outputs/sam3_eval/eval_sparse_playground_.../left/123....npz".
    :return: (run_name, side, frame_id), e.g.
             ("eval_sparse_playground_2025-10-01-14-18-20", "left", "1759321181479764270").
    :raises ValueError: If npz_path has fewer than 3 path components.
    """
    parts = Path(npz_path).parts
    if len(parts) < 3:
        raise ValueError(f"npz_path has fewer than 3 path components: {npz_path!r}")
    run_name, side = parts[-3], parts[-2]
    frame = Path(npz_path).stem
    return run_name, side, frame
