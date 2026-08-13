# ── Dataset loaders for the zipped image/label/prediction sets ────
import os
from tqdm.notebook import tqdm
import zipfile
import io
import contextlib
from PIL import Image
import numpy as np
from dotenv import load_dotenv

load_dotenv()

def frame_id(zip_path: str, suffix: str) -> str:
        """The shared numeric timestamp id of an image/label zip entry."""
        stem = os.path.splitext(os.path.basename(zip_path))[0]
        return stem[: -len(suffix)] if suffix and stem.endswith(suffix) else stem

def load_img_dataset(
    data_source: str = "local", # "local" or "gcs"
    path: str = "../data/very_small/silver_otter_images_very_small.zip",
):
    if data_source == "gcs":
        import gcsfs

        # Same zips as locally, mirrored into the bucket. Note the bucket folder uses a
        # space ("very small") where the local one uses an underscore.
        GCS_PROJECT     = os.environ["GCS_PROJECT_ID"]
        GCS_BUCKET      = os.environ["GCS_BUCKET_NAME"]
        gcs_image_zip_path = f'gs://{GCS_BUCKET}/{path}'

        fs = gcsfs.GCSFileSystem(project=GCS_PROJECT)
        image_zip_path = gcs_image_zip_path
    elif data_source == "local":
        image_zip_path = path
    else:
        raise ValueError(f"Unknown DATA_SOURCE: {data_source!r} (expected 'local' or 'gcs')")

    @contextlib.contextmanager
    def open_zip(path: str):
        """Open a zip file from either a local path or a gs:// URI."""
        if str(path).startswith("gs://"):
            with fs.open(path, "rb") as f, zipfile.ZipFile(f) as zf:
                yield zf
        else:
            with zipfile.ZipFile(path, "r") as zf:
                yield zf

    images = []

    with open_zip(image_zip_path) as zip_ref_image:
        image_folders = sorted(set(os.path.dirname(name) for name in zip_ref_image.namelist()))

        for image_folder in tqdm(image_folders, desc="Folder: "):
            image_folder_files = [f for f in zip_ref_image.namelist() if f.startswith(image_folder) and f.lower().endswith(('.png', '.jpg', '.jpeg'))]

            for image_file in tqdm(image_folder_files, desc="File: ", leave=False):
                # Read the image data from the original zip file
                with zip_ref_image.open(image_file) as img_file:
                    img_data = img_file.read()
                    img = Image.open(io.BytesIO(img_data))
                    images.append((image_file, img))

    return images


def load_img_lbl_dataset(
    data_source: str = "local", # "local" or "gcs"
    image_zip_path: str = "../data/very_small/silver_otter_images_very_small.zip",
    label_zip_path: str = "../data/very_small/silver_otter_predictions_sam3_very_small.zip",
    img_prefix: str = "images/",
    label_prefix: str = "sem_label/",
    label_suffix: str = "_gtFine_labelIds",
    merge_map: dict = {}
):
    if data_source == "gcs":
        import gcsfs

        GCS_PROJECT     = os.environ["GCS_PROJECT_ID"]
        GCS_BUCKET      = os.environ["GCS_BUCKET_NAME"]
        gcs_image_zip_path = f'gs://{GCS_BUCKET}/{image_zip_path}'
        gcs_label_zip_path = f'gs://{GCS_BUCKET}/{label_zip_path}'

        fs = gcsfs.GCSFileSystem(project=GCS_PROJECT)
        image_zip_path = gcs_image_zip_path
        label_zip_path = gcs_label_zip_path
    elif data_source == "local":
        image_zip_path = image_zip_path
        label_zip_path = label_zip_path
    else:
        raise ValueError(f"Unknown DATA_SOURCE: {data_source!r} (expected 'local' or 'gcs')")

    @contextlib.contextmanager
    def open_zip(path: str):
        """Open a zip file from either a local path or a gs:// URI."""
        if str(path).startswith("gs://"):
            with fs.open(path, "rb") as f, zipfile.ZipFile(f) as zf:
                yield zf
        else:
            with zipfile.ZipFile(path, "r") as zf:
                yield zf

    images = []
    labels = []

    with open_zip(image_zip_path) as zip_ref_image, open_zip(label_zip_path) as zip_ref_label:
        image_folders = sorted(set(os.path.dirname(name).replace(img_prefix, "") for name in zip_ref_image.namelist()))
        label_folders = sorted(set(os.path.dirname(name).replace(label_prefix, "") for name in zip_ref_label.namelist()))

        folders = sorted(set(image_folders) & set(label_folders))

        for folder in tqdm(folders, desc="Folder: "):
            # Key by frame id, not namelist() order
            image_files = {
                frame_id(f, ""): f for f in zip_ref_image.namelist()
                if f.startswith(img_prefix + folder) and f.lower().endswith(('.png', '.jpg', '.jpeg'))
            }
            # ignore color and instanceId versions (_gtFine_color.png and _gtFine_instanceIds.png)
            label_files = {
                frame_id(f, label_suffix): f for f in zip_ref_label.namelist()
                if f.startswith(label_prefix + folder) and f.endswith(f'{label_suffix}.png')
            }

            # Use frames only present in every archive, matched by id
            common_ids = sorted(set(image_files) & set(label_files))

            for fid in tqdm(common_ids, desc="File: ", leave=False):
                image_file = image_files[fid]
                label_file = label_files[fid]

                with zip_ref_image.open(image_file) as img_file:
                    img_data = img_file.read()
                    img = Image.open(io.BytesIO(img_data))
                    images.append((image_file, img))

                with zip_ref_label.open(label_file) as lbl_file:
                    lbl_data = lbl_file.read()
                    lbl = Image.open(io.BytesIO(lbl_data))
                    arr = np.array(lbl)
                    for i in merge_map:
                        arr[arr == i] = merge_map[i]
                    lbl = Image.fromarray(arr)
                    labels.append((label_file, lbl))

    return images, labels

def load_img_lbl_pred_dataset(
    data_source: str = "local", # "local" or "gcs"
    image_zip_path: str = "../data/very_small/silver_otter_images_very_small.zip",
    label_zip_path: str = "../data/very_small/silver_otter_predictions_sam3_very_small.zip",
    pred_zip_path: str = "outputs/silver_otter_predictions_sam3_very_small.zip",
    img_prefix: str = "images/",
    label_prefix: str = "sem_label/",
    pred_prefix: str = "detection_masks/",
    label_suffix: str = "_gtFine_labelIds",
    pred_suffix: str = "_pred_labelIds",
    merge_map: dict = {}
):
    if data_source == "gcs":
        import gcsfs

        GCS_PROJECT     = os.environ["GCS_PROJECT_ID"]
        GCS_BUCKET      = os.environ["GCS_BUCKET_NAME"]
        gcs_image_zip_path = f'gs://{GCS_BUCKET}/{image_zip_path}'
        gcs_label_zip_path = f'gs://{GCS_BUCKET}/{label_zip_path}'

        fs = gcsfs.GCSFileSystem(project=GCS_PROJECT)
        image_zip_path = gcs_image_zip_path
        label_zip_path = gcs_label_zip_path
    elif data_source == "local":
        image_zip_path = image_zip_path
        label_zip_path = label_zip_path
    else:
        raise ValueError(f"Unknown DATA_SOURCE: {data_source!r} (expected 'local' or 'gcs')")

    @contextlib.contextmanager
    def open_zip(path: str):
        """Open a zip file from either a local path or a gs:// URI."""
        if str(path).startswith("gs://"):
            with fs.open(path, "rb") as f, zipfile.ZipFile(f) as zf:
                yield zf
        else:
            with zipfile.ZipFile(path, "r") as zf:
                yield zf

    images = []
    labels = []
    predictions = []

    with open_zip(image_zip_path) as zip_ref_image, open_zip(label_zip_path) as zip_ref_label, zipfile.ZipFile(pred_zip_path, 'r') as zip_ref_pred:
        image_folders = sorted(set(os.path.dirname(name).replace(img_prefix, "") for name in zip_ref_image.namelist()))
        label_folders = sorted(set(os.path.dirname(name).replace(label_prefix, "") for name in zip_ref_label.namelist()))
        pred_folders = sorted(set(os.path.dirname(name).replace(pred_prefix, "") for name in zip_ref_pred.namelist()))

        folders = sorted(set(image_folders) & set(label_folders) & set(pred_folders))

        for folder in tqdm(folders, desc="Folder: "):
            # Key by frame id, not namelist() order
            image_files = {
                frame_id(f, ""): f for f in zip_ref_image.namelist()
                if f.startswith(img_prefix + folder) and f.lower().endswith(('.png', '.jpg', '.jpeg'))
            }
            # ignore color and instanceId versions (_gtFine_color.png and _gtFine_instanceIds.png)
            label_files = {
                frame_id(f, label_suffix): f for f in zip_ref_label.namelist()
                if f.startswith(label_prefix + folder) and f.endswith(f'{label_suffix}.png')
            }
            pred_files = {
                frame_id(f, pred_suffix): f for f in zip_ref_pred.namelist()
                if f.startswith(pred_prefix + folder) and f.endswith(f'{pred_suffix}.png')
            }

            # Use frames only present in every archive, matched by id
            common_ids = sorted(set(image_files) & set(label_files) & set(pred_files))

            for fid in tqdm(common_ids, desc="File: ", leave=False):
                image_file = image_files[fid]
                label_file = label_files[fid]
                pred_file = pred_files[fid]

                with zip_ref_image.open(image_file) as img_file:
                    img_data = img_file.read()
                    img = Image.open(io.BytesIO(img_data))
                    images.append((image_file, img))

                with zip_ref_label.open(label_file) as lbl_file:
                    lbl_data = lbl_file.read()
                    lbl = Image.open(io.BytesIO(lbl_data))
                    arr = np.array(lbl)
                    for i in merge_map:
                        arr[arr == i] = merge_map[i]
                    lbl = Image.fromarray(arr)
                    labels.append((label_file, lbl))

                with zip_ref_pred.open(pred_file) as pred_f:
                    pred_data = pred_f.read()
                    pred = Image.open(io.BytesIO(pred_data))
                    predictions.append((pred_file, pred))

    return images, labels, predictions

