from __future__ import annotations

import numpy as np


### Region-of-interest masks for ROI-restricted IoU

def create_circular_roi_mask(gt_mask, radius_ratio: float = 0.4, center_offset_ratio: float = 0.0) -> np.ndarray:
    """
    Create a circular Region of Interest (ROI) mask centered at the bottom-center of the image.

    Args:
        gt_mask (np.ndarray): Ground truth mask of shape (H, W).
        radius_ratio (float): Ratio of the image height to define the radius of the ROI.
        center_offset_ratio (float): Ratio of the image height to offset the center of the ROI from the bottom edge.
    """
    sample_gt = np.array(gt_mask)
    h, w = sample_gt.shape

    center_y = h - 1 - int(h * center_offset_ratio)
    center_x = int(w / 2)

    radius = int(h * radius_ratio)

    yy, xx = np.ogrid[:h, :w]
    distance_squared = (yy - center_y) ** 2 + (xx - center_x) ** 2

    roi_mask = distance_squared <= (radius ** 2)
    return roi_mask


def create_rectangular_roi_mask(gt_mask, hx_min: float, hx_max: float, hy_min: float, hy_max: float) -> np.ndarray:
    """
    Create a rectangular Region of Interest (ROI) mask centered at the bottom-center of the image.

    Args:
        gt_mask (np.ndarray): Ground truth mask of shape (H, W).
        hx_min (float): Minimum horizontal ratio.
        hx_max (float): Maximum horizontal ratio.
        hy_min (float): Minimum vertical ratio.
        hy_max (float): Maximum vertical ratio.
    """
    sample_gt = np.array(gt_mask)
    h, w = sample_gt.shape

    roi_mask = np.zeros((h, w), dtype=bool)
    roi_mask[int(h * hy_min):int(h * hy_max), int(w * hx_min):int(w * hx_max)] = True
    return roi_mask



def calculate_iou_in_region(pred_mask, gt_mask, roi_mask, class_ids: list[int], min_pixels: int = 100) -> tuple[dict, float]:
    """
    IoU computed only inside a region of interest (ROI).

    Args:
        pred_mask: predicted mask (H, W)
        gt_mask: ground-truth mask (H, W)
        roi_mask: boolean mask (H, W), True = keep pixel
        class_ids: list of class IDs to consider
        min_pixels: minimum pixels for a class to be considered

    Returns:
        dict of per-class IoU, mean IoU over valid classes
    """
    pred = np.array(pred_mask)
    gt = np.array(gt_mask)
    roi = np.array(roi_mask).astype(bool)

    pred = pred[roi].flatten()
    gt = gt[roi].flatten()

    ious = {}
    for class_id in class_ids:
        pred_c = (pred == class_id)
        gt_c = (gt == class_id)

        intersection = np.logical_and(pred_c, gt_c).sum()
        union = np.logical_or(pred_c, gt_c).sum()

        if union == 0 or (pred_c.sum() < min_pixels and gt_c.sum() < min_pixels):
            ious[class_id] = np.nan
        else:
            ious[class_id] = intersection / union

    valid_ious = [score for score in ious.values() if not np.isnan(score)]
    mean_iou = np.mean(valid_ious) if valid_ious else 0.0
    return ious, mean_iou
