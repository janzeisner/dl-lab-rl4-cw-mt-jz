import numpy as np

def calculate_iou(pred_mask, gt_mask, class_ids: list[int], min_pixels=100):
    """
    Calculates Intersection over Union (IoU) for multi-class semantic segmentation.
    
    Args:
        pred_mask (np.ndarray): Predicted mask of shape (H, W) containing class indices.
        gt_mask (np.ndarray): Ground truth mask of shape (H, W) containing class indices.
        class_ids (list[int]): List of class IDs to consider.
        min_pixels (int): Minimum pixels for a class to be considered.

    Returns:
        dict: A dictionary mapping each class ID to its IoU score.
        float: The Mean IoU (mIoU) across all valid classes.
    """
    pred = np.array(pred_mask).flatten()
    gt = np.array(gt_mask).flatten()

    ious = {}

    for class_id in class_ids:
        pred_c = (pred == class_id)
        gt_c = (gt == class_id)

        intersection = np.logical_and(pred_c, gt_c).sum()
        union = np.logical_or(pred_c, gt_c).sum()

        # NaN for classes that are absent (or too small) in both, so they don't skew the mean
        if union == 0 or (pred_c.sum() < min_pixels and gt_c.sum() < min_pixels):
            ious[class_id] = np.nan
        else:
            ious[class_id] = intersection / union

    valid_ious = [score for score in ious.values() if not np.isnan(score)]
    mean_iou = np.mean(valid_ious) if valid_ious else 0.0
    
    return ious, mean_iou