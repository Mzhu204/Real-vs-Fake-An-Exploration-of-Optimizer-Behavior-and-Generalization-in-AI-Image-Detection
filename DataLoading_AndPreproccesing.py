import os
import random
import torch
import torchvision.transforms as T
from datasets import load_dataset
from torch.utils.data import DataLoader

from Retrieve_Images_From_HF import HFImageDataset, GPUCachedDataset, GPUBatchLoader
from get_transform import JPEGCompress, get_rgb_transform
from get_data import get_binary_train_indices


def balance_binary_split(split, target_gen_idx, seed=42):
    """Downsamples the larger class so Real (0) and target_gen_idx are strictly 50/50."""
    labels = split["generator"]
    real_idx = [i for i, y in enumerate(labels) if y == 0]
    fake_idx = [i for i, y in enumerate(labels) if y == target_gen_idx]

    n = min(len(real_idx), len(fake_idx))
    rng = random.Random(seed)
    sampled_real = rng.sample(real_idx, n)
    sampled_fake = rng.sample(fake_idx, n)

    balanced_idx = sampled_real + sampled_fake
    rng.shuffle(balanced_idx)
    return split.select(balanced_idx)


def get_binary_splits(
    target_generator="Midjourney",   # Exact casing: Real, ADM, BigGAN, GLIDE, Midjourney, SD14, SD15, VQDM, Wukong
    debias=True,
    quick_test=True,
    seed=42,
):
    """Returns balanced (train_split, val_split, test_split, target_gen_idx) without decoding images."""
    dataset = load_dataset("TheKernel01/Tiny-GenImage")
    label_names = dataset["train"].features["generator"].names
    assert target_generator in label_names, f"Choose from: {label_names}"
    target_gen_idx = label_names.index(target_generator)

    # 1. Filter and balance training split (50/50 Real vs. Target Generator)
    train_split = dataset["train"]
    if debias:
        csv_kwargs = {"csv_path": "tiny_genimage_metadata.csv"} if os.path.exists("tiny_genimage_metadata.csv") else {}
        indices = get_binary_train_indices(target_gen_idx, **csv_kwargs)
        valid_indices = [i for i in indices if 0 <= i < len(train_split)]
        selected = train_split.select(valid_indices)
        sel_labels = selected["generator"]
        if (0 in sel_labels) and (target_gen_idx in sel_labels):
            train_split = selected
        else:
            print("WARNING: Metadata CSV indices did not match train labels; using direct Arrow column filter.")
            train_gens = train_split["generator"]
            keep_idx = [i for i, g in enumerate(train_gens) if g in (0, target_gen_idx)]
            train_split = train_split.select(keep_idx)
    else:
        train_gens = train_split["generator"]
        keep_idx = [i for i, g in enumerate(train_gens) if g in (0, target_gen_idx)]
        train_split = train_split.select(keep_idx)

    train_split = balance_binary_split(train_split, target_gen_idx, seed=seed)

    # 2. Filter validation split via Arrow column (instant, no PIL decoding), then split 50/50 into val & test
    val_gens = dataset["validation"]["generator"]
    val_keep_idx = [i for i, g in enumerate(val_gens) if g in (0, target_gen_idx)]
    val_full = dataset["validation"].select(val_keep_idx)
    val_full = balance_binary_split(val_full, target_gen_idx, seed=seed)

    d_val_split = val_full.train_test_split(test_size=0.5, seed=seed, stratify_by_column="generator")
    val_split, test_split = d_val_split["train"], d_val_split["test"]

    if quick_test:
        def small(split, n):
            if len(split) <= n:
                return split
            n = n - (n % 2)
            return split.train_test_split(train_size=n, seed=seed, stratify_by_column="generator")["train"]

        train_split = small(train_split, 640)
        val_split = small(val_split, 320)
        test_split = small(test_split, 320)

    for name, split in [("Train", train_split), ("Val", val_split), ("Test", test_split)]:
        labels = split["generator"]
        n_real = sum(1 for y in labels if y == 0)
        n_fake = len(labels) - n_real
        print(f"{name:5s} | Total: {len(labels):5d} | Real: {n_real:5d} | {target_generator}: {n_fake:5d}")

    return train_split, val_split, test_split, target_gen_idx


def get_binary_gpu_datasets(
    target_generator="Midjourney",
    debias=True,
    quick_test=True,
    device=None,
    seed=42,
):
    """Caches preprocessed uint8 tensors directly in GPU VRAM once (reusable across batch sizes)."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_split, val_split, test_split, target_gen_idx = get_binary_splits(
        target_generator=target_generator,
        debias=debias,
        quick_test=quick_test,
        seed=seed,
    )

    qf = 96 if debias else None
    print(f"Caching preprocessed uint8 tensors directly on {device} (jpeg_qf={qf})...")
    train_gpu_ds = GPUCachedDataset(train_split, target_gen_idx, device, jpeg_qf=qf)
    val_gpu_ds   = GPUCachedDataset(val_split,   target_gen_idx, device, jpeg_qf=qf)
    test_gpu_ds  = GPUCachedDataset(test_split,  target_gen_idx, device, jpeg_qf=qf)
    print("Done GPU caching.")
    return train_gpu_ds, val_gpu_ds, test_gpu_ds


def get_binary_loaders(
    target_generator="Midjourney",
    debias=True,
    quick_test=True,
    batch_size=64,
    device=None,
    num_workers=2,
    seed=42,
):
    # Fast path: GPU VRAM-resident datasets + zero-overhead GPUBatchLoader
    if device is not None:
        train_gpu_ds, val_gpu_ds, test_gpu_ds = get_binary_gpu_datasets(
            target_generator=target_generator,
            debias=debias,
            quick_test=quick_test,
            device=device,
            seed=seed,
        )
        train_loader = GPUBatchLoader(train_gpu_ds, batch_size=batch_size, train=True)
        val_loader   = GPUBatchLoader(val_gpu_ds,   batch_size=batch_size, train=False)
        test_loader  = GPUBatchLoader(test_gpu_ds,  batch_size=batch_size, train=False)
        return train_loader, val_loader, test_loader

    # Fallback CPU RAM path when device=None
    train_split, val_split, test_split, target_gen_idx = get_binary_splits(
        target_generator=target_generator,
        debias=debias,
        quick_test=quick_test,
        seed=seed,
    )

    train_prep = T.Compose([T.Resize(128), JPEGCompress(96)]) if debias else None
    train_rt = get_rgb_transform(train=True, debias=False)
    eval_prep = get_rgb_transform(train=False, debias=debias)

    print("Caching preprocessed data in CPU RAM...")
    train_ds = HFImageDataset(train_split, target_gen_idx, prep_transform=train_prep, transform=train_rt)
    val_ds   = HFImageDataset(val_split,   target_gen_idx, prep_transform=eval_prep,  transform=None)
    test_ds  = HFImageDataset(test_split,  target_gen_idx, prep_transform=eval_prep,  transform=None)
    print("Done caching.")

    use_pin = torch.cuda.is_available()
    persist = num_workers > 0
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=num_workers, pin_memory=use_pin, persistent_workers=persist)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0,           pin_memory=use_pin)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=0,           pin_memory=use_pin)

    return train_loader, val_loader, test_loader