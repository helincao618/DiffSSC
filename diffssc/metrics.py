"""Voxel SSC metrics: completion IoU and semantic mIoU over the 19 classes."""

from __future__ import annotations

import numpy as np

from diffssc.common import CLASS_NAMES, NUM_CLASSES


class SSCMetric:
    """Accumulate a (20, 20) confusion matrix over valid voxels (0 = empty)."""

    def __init__(self) -> None:
        self.conf = np.zeros((NUM_CLASSES + 1, NUM_CLASSES + 1), dtype=np.int64)

    def add(self, pred: np.ndarray, gt: np.ndarray, invalid: np.ndarray) -> None:
        """Add one grid pair; voxels marked invalid are ignored."""
        valid = invalid == 0
        idx = gt[valid].astype(np.int64) * (NUM_CLASSES + 1) + pred[valid].astype(np.int64)
        self.conf += np.bincount(idx, minlength=(NUM_CLASSES + 1) ** 2).reshape(self.conf.shape)

    def merge(self, other: SSCMetric) -> SSCMetric:
        """Return a metric holding the sum of both confusion matrices."""
        out = SSCMetric()
        out.conf = self.conf + other.conf
        return out

    def summary(self) -> dict[str, float]:
        """Return IoU, mIoU and per-class IoU in percent."""
        c = self.conf
        tp_occ = c[1:, 1:].sum()
        fp_occ = c[0, 1:].sum()
        fn_occ = c[1:, 0].sum()
        out = {"IoU": 100.0 * tp_occ / max(tp_occ + fp_occ + fn_occ, 1)}
        ious = []
        for k in range(1, NUM_CLASSES + 1):
            tp = c[k, k]
            denom = c[k, :].sum() + c[:, k].sum() - tp
            # Classes absent from both prediction and ground truth count as 0, as in the
            # common SemanticKITTI SSC evaluation code.
            iou = 100.0 * tp / denom if denom > 0 else 0.0
            out[CLASS_NAMES[k - 1]] = iou
            ious.append(iou)
        out["mIoU"] = float(np.mean(ious))
        return out
