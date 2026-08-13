import os

import numpy as np

def extract_timestamp(path):
        """Extract the timestamp from a filename"""
        filename = os.path.basename(path)
        timestamp_str = os.path.splitext(filename)[0]
        return int(timestamp_str)

def train_test_split(
    images, 
    test_fraction=0.1, 
    val_fraction=0.2, 
    split="random", 
    seed=42, 
    metadata_dict=None
):
    """Split the dataset into train, validation, and test sets.
    
    If split="chronological", images are grouped by their terrain `label_id` from 
    `metadata_dict` and sorted by timestamp before splitting each group.
    """
    if len(images) == 0:
        raise ValueError("No examples were provided.")

    if split == "chronological":
        if metadata_dict is None:
            raise ValueError("metadata_dict must be provided when split='chronological'.")

        images_per_label = {}
        
        for i, item in enumerate(images):
            path = item[0] if isinstance(item, (list, tuple)) else item

            # Retrieve label_id for the given path
            meta = metadata_dict.get(path)
            if meta is None:
                raise KeyError(f"Path '{path}' not found in metadata_dict.")
            
            label_id = meta["label_id"]
            images_per_label.setdefault(label_id, []).append((i, path))

        train_list, val_list, test_list = [], [], []

        for label_id, items in images_per_label.items():
            # Chronological within the label, by the timestamp in the filename
            items.sort(key=lambda x: extract_timestamp(x[1]))
            idxs = [x[0] for x in items]
            
            n = len(idxs)
            n_test = int(round(n * test_fraction))
            n_val = int(round(n * val_fraction))
            n_train = n - n_val - n_test

            if n_train < 0:
                n_train = 0
                n_val = max(0, n - n_test)

            train_list.extend(idxs[:n_train])
            val_list.extend(idxs[n_train : n_train + n_val])
            test_list.extend(idxs[n_train + n_val:])

        train_indices = np.array(train_list, dtype=int)
        val_indices = np.array(val_list, dtype=int)
        test_indices = np.array(test_list, dtype=int)

    else:
        rng = np.random.default_rng(seed)
        indices = np.arange(len(images))
        rng.shuffle(indices)
        
        split_index_test = int(round(len(indices) * (1 - test_fraction)))
        split_index_val = int(round(split_index_test * (1 - val_fraction)))
        
        split_index_test = min(max(split_index_test, 1), len(indices) - 1) if len(indices) > 1 else len(indices)
        split_index_val = min(max(split_index_val, 1), split_index_test - 1) if split_index_test > 1 else split_index_test
        
        train_indices = indices[:split_index_val]
        val_indices = indices[split_index_val:split_index_test] if split_index_val < split_index_test else train_indices
        test_indices = indices[split_index_test:] if split_index_test < len(indices) else train_indices

    return train_indices, val_indices, test_indices