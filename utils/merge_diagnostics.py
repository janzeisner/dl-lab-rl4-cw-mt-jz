from __future__ import annotations

import io
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .data_access import frame_id, open_zip, parse_frame_path


### Merge-loss diagnostics: replay the SAM3 pipeline's score-sorted first-write-wins merge
### and split per-class error into detection failure, merge loss and false positive

@dataclass(frozen=True, eq=False)
class FrameDetection:
    """
    One frame's cached SAM3 output (per-prompt masks/scores) plus its matched ground truth.

    eq=False because the generated __eq__ would compare numpy arrays and raise
    "truth value of an array is ambiguous".

    Attributes:
        run_name: Eval run folder, e.g. "eval_sparse_playground_2025-10-01-14-18-20".
        side: Camera side folder, e.g. "left".
        frame_id: Numeric timestamp shared by the npz and its ground-truth PNG.
        class_names: Prompt strings (length K) in npz order, which is also the merge tie-break order.
        masks: (K, H, W) bool, the raw pre-merge mask for each class.
        scores: (K,) float64, per-frame confidence per class (0.0 if SAM3 found nothing).
        gt_mask: (H, W) uint8 ground-truth ids (0 = background, 1..11 per sam3_label_map.json).
                 Values outside that range occur and are dropped by the aggregation functions.
    """
    run_name: str
    side: str
    frame_id: str
    class_names: tuple[str, ...]
    masks: np.ndarray
    scores: np.ndarray
    gt_mask: np.ndarray


def _resolve_roi(roi_mask: np.ndarray | None, detection: FrameDetection) -> np.ndarray:
    """Return the ROI to apply to one frame, or an all-True mask if roi_mask is None. Shared by
    the accumulation functions so they all reject a mismatched ROI the same way."""
    if roi_mask is None:
        return np.ones(detection.gt_mask.shape, dtype=bool)
    if roi_mask.shape != detection.gt_mask.shape:
        raise ValueError(
            f"roi_mask shape {roi_mask.shape} does not match gt_mask shape "
            f"{detection.gt_mask.shape} for frame {detection.run_name}/{detection.side}/"
            f"{detection.frame_id}"
        )
    return roi_mask


def load_detections(
    npz_dir: str,
    label_zip_path: str,
    *,
    gt_suffix: str = "_gtFine_labelIds",
    gcs_project: str | None = None,
) -> list[FrameDetection]:
    """
    Load every cached SAM3 npz under npz_dir and pair it with its ground-truth mask.

    Walks npz_dir for "**/*.npz" in the layout sam3_pipeline.ipynb writes
    (<npz_dir>/<run_name>/<side>/<frame_id>.npz) and matches each file to a label PNG in
    label_zip_path by frame id. The zip is listed once into a flat {frame_id: entry} dict;
    frame ids are ~19-digit nanosecond timestamps and unique across the whole eval set, so
    there is no need to scope the lookup per run/side folder.

    Frames without a ground-truth match are skipped and printed rather than raising, since
    eval sets are allowed to be partial.

    :param npz_dir: Root directory searched recursively, e.g. "segmentation/outputs/sam3_eval".
    :param label_zip_path: Local path or "gs://..." URI of the ground-truth label zip.
    :param gt_suffix: Suffix before ".png" marking label-id images, stripped to get the frame id.
                      Also excludes the _gtFine_color / _gtFine_instanceIds siblings.
    :param gcs_project: Passed to open_zip() for gs:// URIs, ignored for local paths.
    :return: One FrameDetection per matched npz, sorted by npz path for a stable order.
    :raises FileNotFoundError: If npz_dir holds no npz files, or the label zip can't be opened.
    """
    npz_paths = sorted(Path(npz_dir).glob("**/*.npz"))
    if not npz_paths:
        raise FileNotFoundError(f"No .npz files found under {npz_dir!r}")

    gt_suffix_png = f"{gt_suffix}.png"
    detections: list[FrameDetection] = []
    n_skipped = 0

    with open_zip(label_zip_path, gcs_project=gcs_project) as zf:
        gt_entries = {
            frame_id(name, gt_suffix): name
            for name in zf.namelist()
            if name.endswith(gt_suffix_png)
        }

        for npz_path in npz_paths:
            run_name, side, fid = parse_frame_path(str(npz_path))
            gt_entry = gt_entries.get(fid)
            if gt_entry is None:
                print(f"[load_detections] skipping {npz_path} (frame id {fid!r}): "
                      f"no matching ground-truth entry in {label_zip_path!r}")
                n_skipped += 1
                continue

            with zf.open(gt_entry) as f:
                gt_mask = np.array(Image.open(io.BytesIO(f.read())), dtype=np.uint8)

            with np.load(npz_path, allow_pickle=True) as npz:
                detections.append(FrameDetection(
                    run_name=run_name,
                    side=side,
                    frame_id=fid,
                    class_names=tuple(npz["class_names"].tolist()),
                    masks=npz["masks"],
                    scores=npz["scores"],
                    gt_mask=gt_mask,
                ))

    print(f"[load_detections] loaded {len(detections)} frames, skipped {n_skipped} "
          f"(no ground-truth match)")
    return detections


def merge_first_write_wins(
    masks: np.ndarray,
    scores: np.ndarray,
    class_names: Sequence[str],
    inverse_label_map: dict[str, int],
) -> np.ndarray:
    """
    Vectorized version of sam3_pipeline.ipynb's per-frame merge loop:

        pred_mask = np.zeros(img_np.shape[:2], dtype=np.uint8)
        for prompt in sorted(masks, key=lambda p: scores[p], reverse=True):
            pred_mask = np.where((pred_mask == 0) & masks[prompt], inverse_label_map[prompt], pred_mask)

    Classes are processed by descending score, ties broken by their order in class_names. The
    stable argsort on -scores is what reproduces that; np.argsort(scores)[::-1] would reverse
    ties instead. A pixel claimed by an earlier class is never overwritten by a later one.

    :param masks: (K, H, W) bool, per-class raw masks in class_names/scores order.
    :param scores: (K,) float, per-class confidence.
    :param class_names: Length-K prompt strings, also defining the tie-break order.
    :param inverse_label_map: {class_name: class_id}; must contain every entry of class_names.
    :return: (H, W) uint8 of winning class ids, 0 where no mask covered the pixel.
    :raises KeyError: If a class name is missing from inverse_label_map.
    """
    order = np.argsort(-np.asarray(scores, dtype=float), kind="stable")
    pred_mask = np.zeros(masks.shape[1:], dtype=np.uint8)
    for i in order:
        class_id = inverse_label_map[class_names[i]]
        pred_mask = np.where((pred_mask == 0) & masks[i], class_id, pred_mask)
    return pred_mask


def accumulate_merge_stats(
    detections: Sequence[FrameDetection],
    label_map: dict[int, str],
    inverse_label_map: dict[str, int],
    roi_mask: np.ndarray | None = None,
) -> pd.DataFrame:
    """
    Per-class detection vs. merge outcomes, summed over a whole eval set.

    Runs merge_first_write_wins() on every frame and accumulates eight counts per class, then
    derives the rates classify_failure_mode() works on.

    Raw counts (summed over all frames, and over the pixels inside roi_mask if given):
      - detected_px: True pixels in the class's raw pre-merge mask.
      - won_px: pixels the class kept after the merge (always <= detected_px).
      - gt_px: ground-truth pixels of the class. GT values that aren't 0 or a label_map key
               are excluded, same as calculate_iou/calculate_iou_in_region do.
      - won_correct: won pixels that are also ground truth for this class.
      - won_wrong: won_px - won_correct.
      - zero_score_frames: frames where the class scored exactly 0.0.
      - present_frames: frames where the class has at least one ground-truth pixel in the ROI.
      - zero_score_given_present: of those, how many also scored 0.0.

    Derived columns (NaN, not an error, when the denominator is 0):
      - merge_loss_rate               = 1 - won_px / detected_px
      - precision                     = won_correct / won_px
      - recall                        = won_correct / gt_px
      - zero_score_rate               = zero_score_frames / len(detections)
      - zero_score_rate_given_present = zero_score_given_present / present_frames. Restricting
        the denominator to frames where the class is actually present stops a rare class from
        looking like a detection failure just for being uncommon.
      - over_detection_ratio          = detected_px / gt_px. Above ~1 the class raw-detects more
        pixels than exist in ground truth, i.e. it is over-firing.

    :param detections: Per-frame records from load_detections().
    :param label_map: {class_id: class_name}, defines the full row index.
    :param inverse_label_map: {class_name: class_id}, passed to merge_first_write_wins().
    :param roi_mask: Optional (H, W) bool mask (True = keep), applied to every frame. One ROI
                     for the whole eval set, as in sam3_evaluation.ipynb. Raises if a frame's
                     resolution doesn't match. If None, all pixels count.
    :return: DataFrame indexed by class name in id order, with the raw and derived columns above.
    :raises ValueError: If roi_mask's shape doesn't match some frame's gt_mask shape.
    """
    class_names = list(label_map.values())
    counters = {
        col: {c: 0 for c in class_names}
        for col in (
            "detected_px", "won_px", "gt_px", "won_correct", "won_wrong", "zero_score_frames",
            "present_frames", "zero_score_given_present",
        )
    }

    for det in detections:
        roi = _resolve_roi(roi_mask, det)
        pred_mask = merge_first_write_wins(det.masks, det.scores, det.class_names, inverse_label_map)

        for i, class_name in enumerate(det.class_names):
            if class_name not in counters["detected_px"]:
                continue
            class_id = inverse_label_map[class_name]
            is_zero_score = det.scores[i] == 0.0

            mask_c = det.masks[i] & roi
            counters["detected_px"][class_name] += int(mask_c.sum())
            if is_zero_score:
                counters["zero_score_frames"][class_name] += 1

            won_c = (pred_mask == class_id) & roi
            gt_c = (det.gt_mask == class_id) & roi
            won_correct_c = won_c & gt_c

            if gt_c.any():
                counters["present_frames"][class_name] += 1
                if is_zero_score:
                    counters["zero_score_given_present"][class_name] += 1

            counters["won_px"][class_name] += int(won_c.sum())
            counters["gt_px"][class_name] += int(gt_c.sum())
            counters["won_correct"][class_name] += int(won_correct_c.sum())
            counters["won_wrong"][class_name] += int((won_c & ~gt_c).sum())

    stats = pd.DataFrame(counters).loc[class_names]

    n_frames = len(detections)
    with np.errstate(invalid="ignore", divide="ignore"):
        stats["merge_loss_rate"] = 1 - stats["won_px"] / stats["detected_px"]
        stats["precision"] = stats["won_correct"] / stats["won_px"]
        stats["recall"] = stats["won_correct"] / stats["gt_px"]
        stats["zero_score_rate_given_present"] = stats["zero_score_given_present"] / stats["present_frames"]
        stats["over_detection_ratio"] = stats["detected_px"] / stats["gt_px"]
    stats["zero_score_rate"] = stats["zero_score_frames"] / n_frames if n_frames else np.nan

    return stats


def lost_to_matrix(
    detections: Sequence[FrameDetection],
    label_map: dict[int, str],
    inverse_label_map: dict[str, int],
    roi_mask: np.ndarray | None = None,
) -> pd.DataFrame:
    """
    Count, per class pair (c, c'), how many pixels c detected but c' won instead.

    Pixels where c itself won, or where nobody won, are excluded. The winner is always a class
    that was processed earlier in the score-sorted merge, never background: any pixel of c's
    mask still unclaimed when c's turn comes gets claimed by c. So the diagonal is always 0.

    :param detections: Per-frame records from load_detections().
    :param label_map: {class_id: class_name}, defines rows and columns.
    :param inverse_label_map: {class_name: class_id}, passed to merge_first_write_wins().
    :param roi_mask: Optional (H, W) bool mask (True = keep); same shape rules as
                     accumulate_merge_stats.
    :return: Square DataFrame, rows = losing class, cols = winning class, values = pixel counts.
    :raises ValueError: If roi_mask's shape doesn't match some frame's gt_mask shape.
    """
    class_names = list(label_map.values())
    matrix = pd.DataFrame(0, index=class_names, columns=class_names, dtype=np.int64)

    for det in detections:
        roi = _resolve_roi(roi_mask, det)
        pred_mask = merge_first_write_wins(det.masks, det.scores, det.class_names, inverse_label_map)

        for i, class_name in enumerate(det.class_names):
            if class_name not in inverse_label_map:
                continue
            class_id = inverse_label_map[class_name]

            # Pixels c detected but did not win, and that someone else did win.
            lost_mask = det.masks[i] & roi & (pred_mask != class_id) & (pred_mask != 0)
            if not lost_mask.any():
                continue

            winner_ids, counts = np.unique(pred_mask[lost_mask], return_counts=True)
            for winner_id, count in zip(winner_ids, counts):
                winner_name = label_map.get(int(winner_id))
                if winner_name is None:
                    continue
                matrix.loc[class_name, winner_name] += int(count)

    return matrix


def pixel_confusion_matrix(
    detections: Sequence[FrameDetection],
    label_map: dict[int, str],
    inverse_label_map: dict[str, int],
    roi_mask: np.ndarray | None = None,
    include_background: bool = True,
) -> pd.DataFrame:
    """
    Pixel-level confusion matrix of merged predictions against ground truth.

    GT values that are neither 0 nor a label_map key are dropped, same as
    accumulate_merge_stats's gt_px.

    :param detections: Per-frame records from load_detections().
    :param label_map: {class_id: class_name}, defines rows/cols 1..11.
    :param inverse_label_map: {class_name: class_id}, passed to merge_first_write_wins().
    :param roi_mask: Optional (H, W) bool mask (True = keep); same shape rules as
                     accumulate_merge_stats.
    :param include_background: Add a leading "background" row/column for id 0 (unlabeled or
                               unclaimed pixels). If False, id-0 pixels are dropped instead.
    :return: Square DataFrame, rows = ground truth, cols = prediction, values = pixel counts.
    :raises ValueError: If roi_mask's shape doesn't match some frame's gt_mask shape.
    """
    id_to_name = {0: "background", **label_map}
    valid_ids = list(label_map.keys()) + [0]
    labels = (["background"] if include_background else []) + list(label_map.values())

    matrix = pd.DataFrame(0, index=labels, columns=labels, dtype=np.int64)

    for det in detections:
        roi = _resolve_roi(roi_mask, det)
        pred_mask = merge_first_write_wins(det.masks, det.scores, det.class_names, inverse_label_map)

        gt_flat = det.gt_mask[roi]
        pred_flat = pred_mask[roi]

        # Drop GT values that aren't 0 or a known class id.
        keep = np.isin(gt_flat, valid_ids) & np.isin(pred_flat, valid_ids)
        if not include_background:
            keep &= (gt_flat != 0) & (pred_flat != 0)
        gt_flat, pred_flat = gt_flat[keep], pred_flat[keep]
        if gt_flat.size == 0:
            continue

        pairs, counts = np.unique(np.stack([gt_flat, pred_flat], axis=1), axis=0, return_counts=True)
        for (gt_id, pred_id), count in zip(pairs, counts):
            matrix.loc[id_to_name[int(gt_id)], id_to_name[int(pred_id)]] += int(count)

    return matrix


# A high merge_loss_rate on its own doesn't mean the lost pixels were worth reclaiming. Two
# classes here (medium-height grass, fine gravel) scored high on it only because they raw-detect
# far more pixels than they should; boosting them made mIoU worse (see boost_simulation.csv in
# segmentation/merge_loss_diagnostics.ipynb). These gates catch that before it's called merge_loss:
PRECISION_GATE = 0.5          # won pixels must be mostly correct, otherwise boosting only wins
                              # more wrong pixels
OVER_DETECTION_GATE = 2.0     # detected_px / gt_px above ~2x means the class is over-firing,
                              # not losing a fair fight at merge time


def classify_failure_mode(
    stats: pd.DataFrame,
    zero_score_thr: float = 0.5,
    merge_loss_thr: float = 0.5,
    precision_thr: float = 0.5,
) -> pd.Series:
    """
    Bucket each class from accumulate_merge_stats() into one failure mode.

    Rules, first match wins:
      1. "detection_failure" if zero_score_rate_given_present >= zero_score_thr. SAM3 scores 0
         on most frames where the class is actually present: a prompt problem, not a merge
         problem, so there would be nothing to boost.
      2. "merge_loss" if merge_loss_rate >= merge_loss_thr and both gates pass
         (precision >= PRECISION_GATE, over_detection_ratio <= OVER_DETECTION_GATE). The class
         is detected often enough but keeps losing those pixels to higher-scoring classes.
         This is the boosting candidate.
      3. "false_positive" if precision < precision_thr, or if merge_loss_rate is high but one of
         the gates failed. The class is usually wrong where it wins, so boosting makes it worse.
      4. "ok" otherwise.

    accumulate_merge_stats() yields NaN where a denominator is 0. NaN fails every comparison, so
    such classes fall through the rules without special-casing. One case worth knowing: a class
    with a high merge_loss_rate but won_px == 0 has NaN precision, fails PRECISION_GATE and ends
    up "false_positive" rather than "merge_loss".

    :param stats: Output of accumulate_merge_stats(), or any frame with the same columns.
    :param zero_score_thr: Minimum zero_score_rate_given_present for "detection_failure".
    :param merge_loss_thr: Minimum merge_loss_rate for "merge_loss".
    :param precision_thr: Precision below which rule 3 fires on its own. Distinct from
                          PRECISION_GATE, which gates rule 2.
    :return: Series indexed like `stats`, values in
             {"detection_failure", "merge_loss", "false_positive", "ok"}.
    """
    # Assigned in reverse priority order, so the last write is the highest-priority match.
    result = pd.Series("ok", index=stats.index, dtype=object)
    result[stats["precision"] < precision_thr] = "false_positive"

    merge_loss_candidate = stats["merge_loss_rate"] >= merge_loss_thr
    passes_merge_loss_gates = (
        (stats["precision"] >= PRECISION_GATE) & (stats["over_detection_ratio"] <= OVER_DETECTION_GATE)
    )
    result[merge_loss_candidate & ~passes_merge_loss_gates] = "false_positive"
    result[merge_loss_candidate & passes_merge_loss_gates] = "merge_loss"

    result[stats["zero_score_rate_given_present"] >= zero_score_thr] = "detection_failure"
    return result


def overlap_score_gap(
    detections: Sequence[FrameDetection],
    candidate_class: str,
    inverse_label_map: dict[str, int],
    roi_mask: np.ndarray | None = None,
) -> pd.DataFrame:
    """
    Per-frame score gap between candidate_class and whoever beat it on overlapping pixels.

    Restricts to pixels where both candidate_class's mask and another class's mask are True and
    the other class won, then groups them by winner.

    The gap is the minimal boost that would flip those pixels: scores are per-frame scalars, so
    adding winner_score - candidate_score (plus an epsilon to break the tie) makes the candidate
    sort first in merge_first_write_wins(). That also makes the gap constant across every
    overlapping pixel of a (frame, winner) pair, which is why rows are at that grain.

    The long format lets the caller pick either weighting:
      - pixel-weighted: np.repeat(df["score_gap"], df["n_overlap_px"])
      - one vote per (frame, winner) pair: df["score_gap"]

    :param detections: Per-frame records from load_detections().
    :param candidate_class: Class to analyze, e.g. a "merge_loss" class from classify_failure_mode().
    :param inverse_label_map: {class_name: class_id}, passed to merge_first_write_wins().
    :param roi_mask: Optional (H, W) bool mask (True = keep); same shape rules as
                     accumulate_merge_stats.
    :return: DataFrame [frame_id, winner_class, score_gap, n_overlap_px], one row per
             (frame, winner) pair with at least one lost overlapping pixel. score_gap is >= 0
             (0 only on an exact tie). Empty if the class never lost an overlapping pixel.
    :raises ValueError: If roi_mask's shape doesn't match some frame's gt_mask shape.
    """
    rows = []

    for det in detections:
        if candidate_class not in det.class_names:
            continue
        roi = _resolve_roi(roi_mask, det)

        cand_idx = det.class_names.index(candidate_class)
        cand_mask = det.masks[cand_idx] & roi
        if not cand_mask.any():
            continue
        cand_score = float(det.scores[cand_idx])

        pred_mask = merge_first_write_wins(det.masks, det.scores, det.class_names, inverse_label_map)

        for i, winner_name in enumerate(det.class_names):
            if winner_name == candidate_class:
                continue
            winner_id = inverse_label_map[winner_name]

            overlap = cand_mask & det.masks[i] & (pred_mask == winner_id)
            n_overlap_px = int(overlap.sum())
            if n_overlap_px == 0:
                continue

            rows.append({
                "frame_id": det.frame_id,
                "winner_class": winner_name,
                "score_gap": float(det.scores[i]) - cand_score,
                "n_overlap_px": n_overlap_px,
            })

    return pd.DataFrame(rows, columns=["frame_id", "winner_class", "score_gap", "n_overlap_px"])
