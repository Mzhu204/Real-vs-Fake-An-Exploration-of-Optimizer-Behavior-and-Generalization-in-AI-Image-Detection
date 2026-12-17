import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.transforms as T
from datasets import load_dataset
from torch.utils.data import DataLoader

from Retrieve_Images_From_HF import HFImageDataset
from get_transform import JPEGCompress, IMAGENET_MEAN, IMAGENET_STD
from train_optim_study import build_model, evaluate
from analyze_results import get_best_lrs

# ==================== CONFIG ====================
SUMMARY_CSV = "optim_summary.csv"
CKPT_DIR = "checkpoints"
GEN_PRED_DIR = "gen_predictions"
os.makedirs(GEN_PRED_DIR, exist_ok=True)

OOD_GENERATORS = ["ADM", "BigGAN", "GLIDE", "SD15", "VQDM", "Wukong"]
ID_GENERATOR = "Midjourney"
COMPRESSED_QF = 75         # Slightly more compressed than training QF=96
QUICK_TEST = True          # Set False for full validation split
BATCH_SIZE = 128
SEED = 42
# ================================================


def build_index_map(hf_split):
    """Scans generator labels once and groups row indices by generator ID."""
    idx_map = {}
    for i, g in enumerate(hf_split["generator"]):
        idx_map.setdefault(g, []).append(i)
    return idx_map


def build_eval_loader(hf_val, idx_map, label_names, gen_name, jpeg_qf=96):
    """Builds a strictly 50/50 Real vs. Fake RAM-cached DataLoader for one generator and JPEG QF."""
    gen_idx = label_names.index(gen_name)
    real_idx = idx_map[0]
    fake_idx = idx_map[gen_idx]

    n = min(len(real_idx), len(fake_idx))
    if QUICK_TEST:
        n = min(n, 160)  # 160 real + 160 fake = 320 total

    rng = random.Random(SEED)
    selected = rng.sample(real_idx, n) + rng.sample(fake_idx, n)
    rng.shuffle(selected)

    subset = hf_val.select(selected)
    labels = subset["generator"]
    n_real = sum(1 for y in labels if y == 0)
    n_fake = len(labels) - n_real
    assert n_real == n_fake, f"Imbalanced split for {gen_name}: {n_real} real vs {n_fake} fake"

   # Cache final normalized tensors directly in RAM (skip JPEGCompress when jpeg_qf is None)
    transforms = [T.Resize(128)]
    if jpeg_qf is not None:
        transforms.append(JPEGCompress(jpeg_qf))
    transforms.extend([
        T.CenterCrop(128),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_prep = T.Compose(transforms)

    ds = HFImageDataset(subset, gen_idx, prep_transform=eval_prep, transform=None)
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available())


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    criterion = nn.CrossEntropyLoss()

    summary_df = pd.read_csv(SUMMARY_CSV)
    best_lrs = get_best_lrs(summary_df)
    print(f"Evaluating best-LR checkpoints: {best_lrs}")

    hf_val = load_dataset("TheKernel01/Tiny-GenImage")["validation"]
    label_names = hf_val.features["generator"].names
    idx_map = build_index_map(hf_val)

   eval_suites = {}
    print("Building 50/50 balanced evaluation loaders...")
    eval_suites[f"{ID_GENERATOR} (ID)"] = ("ID", build_eval_loader(hf_val, idx_map, label_names, ID_GENERATOR, jpeg_qf=96))
    eval_suites[f"{ID_GENERATOR} (JPEG-{COMPRESSED_QF})"] = ("Compressed_ID", build_eval_loader(hf_val, idx_map, label_names, ID_GENERATOR, jpeg_qf=COMPRESSED_QF))
    eval_suites[f"{ID_GENERATOR} (Raw_Biased)"] = ("Raw_Biased_ID", build_eval_loader(hf_val, idx_map, label_names, ID_GENERATOR, jpeg_qf=None))
    for g in OOD_GENERATORS:
        eval_suites[g] = ("OOD", build_eval_loader(hf_val, idx_map, label_names, g, jpeg_qf=96))
        
    rows = []
    for opt_name, lr in best_lrs.items():
        ckpt_path = f"{CKPT_DIR}/{opt_name}_lr{lr}_s0.pt"
        if not os.path.exists(ckpt_path):
            print(f"Skipping {opt_name}: checkpoint not found at {ckpt_path}")
            continue

        model = build_model().to(device)
        model.load_state_dict(torch.load(ckpt_path, map_location=device))

        for test_name, (split_type, loader) in eval_suites.items():
            m, y_true, y_prob = evaluate(model, loader, device, criterion)
            rows.append({
                "optimizer": opt_name,
                "lr": lr,
                "test_set": test_name,
                "split_type": split_type,
                "acc": m["acc"],
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "auroc": m["auroc"],
                "auprc": m["auprc"],
                "loss": m["loss"],
            })
            safe_name = test_name.replace(" ", "_").replace("(", "").replace(")", "")
            np.savez(f"{GEN_PRED_DIR}/{opt_name}_{safe_name}.npz", y_true=y_true, y_prob=y_prob)
            print(f"[{opt_name:12s} | {test_name:22s}] Acc: {m['acc']:.3f} | F1: {m['f1']:.3f} | AUROC: {m['auroc']:.3f}")

    pd.DataFrame(rows).to_csv("generalization_results.csv", index=False)
    print("Saved generalization_results.csv and gen_predictions/")