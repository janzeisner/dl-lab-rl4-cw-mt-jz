# dl-lab-rl4 — Terrain Segmentation Without Manual Labels

This is our project for the University of Freiburg's Deep Learning Lab (group RL4). The goal is
to teach a robot to recognize what kind of ground it's driving on — asphalt, grass, gravel,
cobblestone, sand, and so on — without hand-labeling thousands of camera frames.

![Teaser: example frames with terrain segmentation overlays](assets/teaser.png)

## General
**Task:** Traversability estimation needs dense terrain labels — manual annotation
does not scale to robot-scale datasets.

**Data:** 83,900 RGB frames, Boston Dynamics Spot, 60 sequences, 9 terrain classes,
no annotations.

**Idea:** Text-prompted open-vocabulary segmentation (SAM3) generates pseudo-
labels; a compact SegFormer-B0 is trained on them.

**Result:** The student outperforms its own teacher — and no human labels of the
training set.

## Project Structure

The repository is a collection of Jupyter notebooks — one per pipeline stage — on top of a shared
`utils/` package. Notebooks are meant to be run in Google Colab or on a GCP VM; they read their
input from zipped datasets (locally, from Google Drive or from a GCS bucket) and write their
results back into `outputs/` folders next to themselves.

```
dl-lab-rl4/
├── data_processing/   dataset inspection, subsampling and sample preparation
├── segmentation/              teacher: open-vocabulary pseudo-label generation + its evaluation
├── segformer/         student: training, inference and evaluation of SegFormer-B0
├── experiments/       side experiments that are not part of the main pipeline
└── utils/             shared Python helpers imported by all notebooks
```

### `data_processing/` — getting from the raw dump to a workable dataset

| File | Purpose |
| --- | --- |
| [data_exploration.ipynb](data_processing/data_exploration.ipynb) | First look at the raw `silver_otter` zip: directory layout, file types, per-sequence frame counts — without unpacking the archive. |
| [data_reduction.ipynb](data_processing/data_reduction.ipynb) | Subsamples the 83,900-frame dump into the smaller working sets (`very_small`, eval split) that every later notebook consumes. |
| [create_example_image_map.ipynb](data_processing/create_example_image_map.ipynb) | Builds a map from class id to a representative example frame out of the evaluation set. |
| [prepare_llm_samples.ipynb](data_processing/prepare_llm_samples.ipynb) | Picks, per class, the evaluation frame with the largest region of that class and renders it as an overlay — the visual input handed to the LLM during prompt refinement. |

### `segmentation/` — the teacher (pseudo-label generation)

Everything that produces labels *without* human annotation, plus the notebooks used to decide
which teacher variant to keep.

| File | Purpose |
| --- | --- |
| [sam3_pipeline.ipynb](segmentation/sam3_pipeline.ipynb) | Main SAM3 pipeline on the **evaluation** set: prompts SAM3 with one text prompt per terrain class, merges the per-prompt masks into a single class-id mask (score-sorted, first-write-wins), and writes prediction + detection zips. Contains both the naive per-prompt path and the faster vision-embedding-caching path. |
| [sam3_inference.ipynb](segmentation/sam3_inference.ipynb) | The same inference, run over the full unlabeled **training** set to generate the pseudo-labels the student is trained on. |
| [sam3_evaluation.ipynb](segmentation/sam3_evaluation.ipynb) | Scores SAM3's predictions against the ground truth of the evaluation set (plain IoU, IoU with a minimum-pixel threshold, ROI-restricted IoU). |
| [merge_loss_diagnostics.ipynb](segmentation/merge_loss_diagnostics.ipynb) | Explains *why* a class scores badly by splitting its error into detection failure, merge loss (another class overwrote it) and mask-quality problems — the basis for the per-class score boosting. |
| [iterative_sam3_llm_evaluation.ipynb](segmentation/iterative_sam3_llm_evaluation.ipynb) | Closed loop of inference → IoU evaluation → prompt rewriting by an LLM (Gemini) for the worst classes, repeated for a number of iterations. |
| [sam3_clahe_dark_images.ipynb](segmentation/sam3_clahe_dark_images.ipynb) | Tests whether CLAHE contrast enhancement rescues dark frames, comparing original vs. enhanced segmentation side by side. |
| [grounded_sam_pipeline.ipynb](segmentation/grounded_sam_pipeline.ipynb) | Baseline teacher: Grounding DINO boxes → SAM masks, same prompts and output format as the SAM3 pipeline so results are directly comparable. |
| [lang_segment_pipeline.ipynb](segmentation/lang_segment_pipeline.ipynb) | Second baseline teacher based on `lang-segment-anything`, reading data straight from the GCS bucket. |
| [sam3_data_check.ipynb](segmentation/sam3_data_check.ipynb) | Small sanity check on the produced output zips (contents and layout). |
| [boosting/extract_biggest_region.ipynb](segmentation/boosting/extract_biggest_region.ipynb) | Per evaluation frame, determines the class covering the largest area — reference signal for label boosting. |
| [boosting/extract_filename.ipynb](segmentation/boosting/extract_filename.ipynb) | Per training frame, derives the dominant class from the sequence name in the file path — the boosting signal available on unlabeled data. |
| [requirements_sam3.txt](segmentation/requirements_sam3.txt) | Pinned dependencies for the SAM3 notebooks. |

### `segformer/` — the student

| File | Purpose |
| --- | --- |
| [training_pipeline.ipynb](segformer/training_pipeline.ipynb) | Trains SegFormer-B0 on the SAM3 pseudo-labels (or, for comparison, on a part of the labeled evaluation set). |
| [combined_training.ipynb](segformer/combined_training.ipynb) | Two-stage variant: pretrain on the noisy pseudo-labels, then finetune on a slice of the evaluation set, with the same validation split throughout. |
| [inference_pipeline.ipynb](segformer/inference_pipeline.ipynb) | Runs the trained checkpoint over the evaluation set and writes predictions in the same format as the SAM pipelines. |
| [evaluation_pipeline.ipynb](segformer/evaluation_pipeline.ipynb) | Same IoU metrics as the SAM3 evaluation, so teacher and student can be compared on equal terms. |

### `experiments/`

| File | Purpose |
| --- | --- |
| [timing_benchmark/timing_benchmark.ipynb](experiments/timing_benchmark/timing_benchmark.ipynb) | Per-frame GPU latency of Grounded-SAM vs. LangSAM vs. SAM3 vs. SAM3 (cached features) on identical images. |
| [timing_benchmark/requirements_timing_benchmark.txt](experiments/timing_benchmark/requirements_timing_benchmark.txt) | Dependencies for the benchmark, kept separate because the baselines need conflicting versions. |

### `utils/` — shared helpers

Importable as `from utils import ...`; every symbol is re-exported in
[\_\_init\_\_.py](utils/__init__.py), so notebooks one level down only need `sys.path.append("..")`.

| File | Purpose |
| --- | --- |
| [data_access.py](utils/data_access.py) | Reading zips from local paths or `gs://` URIs, matching image/label/prediction files by their timestamp frame id, loading the class-id ↔ class-name map. |
| [load_dataset.py](utils/load_dataset.py) | Loaders that assemble image-only, image+label and image+label+prediction datasets from those zips. |
| [train_test_split.py](utils/train_test_split.py) | Timestamp-aware split into train/validation/test. |
| [iou.py](utils/iou.py) | Multi-class IoU for semantic segmentation. |
| [roi.py](utils/roi.py) | Circular and rectangular region-of-interest masks (the area in front of the robot) and IoU restricted to them. |
| [merge_diagnostics.py](utils/merge_diagnostics.py) | The analysis behind `merge_loss_diagnostics.ipynb`: reimplementation of the mask merge, per-class failure-mode classification, confusion and "lost to" matrices. |
| [visualization.py](utils/visualization.py) | Mask overlays, borders and legend plots used in every notebook. |
| [flush_gpu.py](utils/flush_gpu.py) | Frees GPU memory between models in long notebook sessions. |

### Configuration

| File | Purpose |
| --- | --- |
| [.env.example](.env.example) | Template for the local `.env`: Hugging Face token for SAM3 plus the GCP/Google Drive settings used for data transfer. Copy it to `.env` and fill it in. |
| [.gitignore](.gitignore) | Keeps datasets, run outputs and secrets out of version control — notably `data/`, `output/`, `segmentation/outputs/` and `.env`. |

## References

- https://github.com/IDEA-Research/Grounded-Segment-Anything
- https://github.com/luca-medeiros/lang-segment-anything
- https://github.com/facebookresearch/sam3
- https://github.com/NVlabs/SegFormer