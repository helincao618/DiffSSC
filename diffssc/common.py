"""Shared constants and I/O helpers for SemanticKITTI."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

DATA_ROOT = Path(os.environ.get("SEMKITTI_ROOT", Path.home() / "datasets/semantic_kitti/dataset"))
CACHE_ROOT = Path(os.environ.get("DIFFSSC_CACHE", Path.home() / ".cache" / "diffssc"))

NUM_CLASSES = 19
CLASS_NAMES = [
    "car", "bicycle", "motorcycle", "truck", "other-vehicle", "person", "bicyclist",
    "motorcyclist", "road", "parking", "sidewalk", "other-ground", "building", "fence",
    "vegetation", "trunk", "terrain", "pole", "traffic-sign",
]

_RAW_TO_LEARNING = {
    0: 0, 1: 0, 10: 1, 11: 2, 13: 5, 15: 3, 16: 5, 18: 4, 20: 5, 30: 6, 31: 7, 32: 8,
    40: 9, 44: 10, 48: 11, 49: 12, 50: 13, 51: 14, 52: 0, 60: 9, 70: 15, 71: 16, 72: 17,
    80: 18, 81: 19, 99: 0, 252: 1, 253: 7, 254: 6, 255: 8, 256: 5, 257: 5, 258: 4, 259: 5,
}
LEARNING_LUT = np.zeros(260, dtype=np.uint8)
for _raw, _lrn in _RAW_TO_LEARNING.items():
    LEARNING_LUT[_raw] = _lrn

VOXEL_SIZE = 0.2
GRID_SHAPE = (256, 256, 32)
# Official SemanticKITTI SSC volume in the velodyne frame (front half).
FRONT_MIN = np.array([0.0, -25.6, -2.0])
FRONT_MAX = np.array([51.2, 25.6, 4.4])

TRAIN_SEQS = ["00", "01", "02", "03", "04", "05", "06", "07"]
VAL_SEQS = ["09", "10"]
TEST_SEQS = ["08"]


def seq_dir(seq: str) -> Path:
    """Return the directory of a SemanticKITTI sequence."""
    return DATA_ROOT / "sequences" / seq


def read_scan(seq: str, frame: int) -> np.ndarray:
    """Read a velodyne scan as an (N, 4) float32 array (xyz + intensity)."""
    path = seq_dir(seq) / "velodyne" / f"{frame:06d}.bin"
    return np.fromfile(path, dtype=np.float32).reshape(-1, 4)


def read_labels(seq: str, frame: int) -> tuple[np.ndarray, np.ndarray]:
    """Read point-wise labels, returning (raw semantic label, learning label 0..19)."""
    path = seq_dir(seq) / "labels" / f"{frame:06d}.label"
    raw = np.fromfile(path, dtype=np.uint32) & 0xFFFF
    return raw, LEARNING_LUT[raw]


def num_frames(seq: str) -> int:
    """Return the number of scans of a sequence."""
    return len(list((seq_dir(seq) / "velodyne").glob("*.bin")))


def _parse_calib(path: Path) -> dict[str, np.ndarray]:
    calib = {}
    for line in path.read_text().splitlines():
        if ":" not in line:
            continue
        key, values = line.split(":", 1)
        mat = np.eye(4)
        mat[:3, :4] = np.array([float(v) for v in values.split()]).reshape(3, 4)
        calib[key.strip()] = mat
    return calib


def load_poses(seq: str) -> np.ndarray:
    """Load per-scan poses in the velodyne frame as an (F, 4, 4) array."""
    tr = _parse_calib(seq_dir(seq) / "calib.txt")["Tr"]
    tr_inv = np.linalg.inv(tr)
    raw = np.loadtxt(seq_dir(seq) / "poses.txt").reshape(-1, 3, 4)
    poses = np.tile(np.eye(4), (len(raw), 1, 1))
    poses[:, :3, :4] = raw
    return tr_inv @ poses @ tr


def unpack_bits(packed: np.ndarray) -> np.ndarray:
    """Unpack a SemanticKITTI bit-packed voxel mask into a uint8 array."""
    return np.unpackbits(packed)


def read_ssc_gt(seq: str, frame: int) -> tuple[np.ndarray, np.ndarray]:
    """Read the official SSC labels (learning ids) and invalid mask, both (256, 256, 32)."""
    base = seq_dir(seq) / "voxels" / f"{frame:06d}"
    label = np.fromfile(f"{base}.label", dtype=np.uint16)
    label = LEARNING_LUT[label].reshape(GRID_SHAPE)
    invalid = unpack_bits(np.fromfile(f"{base}.invalid", dtype=np.uint8)).reshape(GRID_SHAPE)
    return label, invalid
