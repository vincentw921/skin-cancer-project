"""Nested, seed-matched subsets of an existing single-label training split.

Only the available labelled training pool changes. Existing preprocessing,
validation/test splits, augmentation, and epoch counts remain fixed.
"""
import hashlib
import json

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler, Subset, WeightedRandomSampler


def training_labels(dataset):
    if hasattr(dataset, "dataframe"):
        labels = dataset.dataframe["label"].to_numpy()
    elif hasattr(dataset, "labels"):
        labels = np.asarray(dataset.labels)
    elif hasattr(dataset, "samples"):
        labels = np.asarray([label for _, label in dataset.samples])
    else:
        raise ValueError("This dataset does not expose labels for low-data sampling")
    if labels.ndim == 2 and labels.shape[1] == 1:
        labels = labels[:, 0]
    if labels.ndim != 1 or len(labels) != len(dataset):
        raise ValueError("Low-data sampling requires one class label per training image")
    return labels.astype(np.int64)


def stratified_indices(labels, fraction, seed):
    if not np.isfinite(fraction) or not 0 < fraction <= 1:
        raise ValueError("Training fraction must be in (0, 1]")
    if len(labels) == 0:
        raise ValueError("Empty training split")
    # A fresh generator makes subset membership independent of model RNG use.
    # Per-class prefixes make all fractions nested for the same seed.
    rng = np.random.default_rng(seed)
    selected = []
    for label in np.unique(labels):
        candidates = rng.permutation(np.flatnonzero(labels == label))
        count = max(1, int(np.floor(len(candidates) * fraction + 0.5)))
        selected.extend(candidates[:count].tolist())
    return np.asarray(sorted(selected), dtype=np.int64)


def split_fingerprint(dataset, labels):
    digest = hashlib.sha256(labels.astype("<i8").tobytes())
    if hasattr(dataset, "dataframe"):
        digest.update(json.dumps(dataset.dataframe["image"].astype(str).tolist()).encode())
    elif hasattr(dataset, "samples"):
        digest.update(json.dumps([str(path) for path, _ in dataset.samples]).encode())
    elif hasattr(dataset, "images"):
        images = np.ascontiguousarray(dataset.images)
        digest.update(str((images.shape, images.dtype.str)).encode())
        digest.update(memoryview(images).cast("B"))
    return digest.hexdigest()


def subset_training_loader(loader, fraction, seed, metadata_path):
    labels = training_labels(loader.dataset)
    indices = stratified_indices(labels, fraction, seed)
    classes, full_counts = np.unique(labels, return_counts=True)
    counts = {int(c): int((labels[indices] == c).sum()) for c in classes}
    metadata = {
        "algorithm": "per_class_seeded_permutation_prefix_v1",
        "seed": seed, "requested_fraction": fraction,
        "full_train_count": len(labels), "selected_train_count": len(indices),
        "actual_fraction": len(indices) / len(labels),
        "full_class_counts": dict(zip(map(int, classes), map(int, full_counts))),
        "selected_class_counts": counts,
        "full_split_sha256": split_fingerprint(loader.dataset, labels),
        "indices_sha256": hashlib.sha256(indices.astype("<i8").tobytes()).hexdigest(),
        "indices": indices.tolist(),
        "preprocessing": "unchanged dataset defaults, including full-training-split normalization statistics",
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    if fraction == 1:
        return loader, metadata  # Preserve the original full-data loader exactly.
    if isinstance(loader.sampler, WeightedRandomSampler):
        # All supported low-data loaders use inverse class frequency sampling.
        expected = torch.as_tensor([1.0 / dict(zip(classes, full_counts))[c] for c in labels], dtype=torch.double)
        actual = loader.sampler.weights.double()
        if not loader.sampler.replacement or not torch.allclose(actual / actual.sum(), expected / expected.sum()):
            raise ValueError("Unsupported weighted sampler; refusing to change its sampling policy")
        weights = torch.as_tensor([1.0 / counts[int(c)] for c in labels[indices]], dtype=torch.double)
        sampler = WeightedRandomSampler(weights, len(indices), replacement=True, generator=loader.sampler.generator)
    elif isinstance(loader.sampler, RandomSampler):
        sampler = RandomSampler(range(len(indices)), generator=loader.sampler.generator)
    elif isinstance(loader.sampler, SequentialSampler):
        sampler = SequentialSampler(range(len(indices)))
    else:
        raise ValueError("Unsupported training sampler")
    kwargs = dict(batch_size=loader.batch_size, sampler=sampler, num_workers=loader.num_workers,
                  collate_fn=loader.collate_fn, pin_memory=loader.pin_memory,
                  drop_last=loader.drop_last, timeout=loader.timeout,
                  worker_init_fn=loader.worker_init_fn, generator=loader.generator,
                  persistent_workers=loader.persistent_workers)
    if loader.num_workers:
        kwargs.update(prefetch_factor=loader.prefetch_factor, multiprocessing_context=loader.multiprocessing_context)
    return DataLoader(Subset(loader.dataset, indices.tolist()), **kwargs), metadata
