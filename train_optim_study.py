import os
import time
import random
import numpy as np
import pandas as pd
import torch
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")
import torch.nn as nn
import torchvision
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)

from DataLoading_AndPreproccesing import get_binary_loaders


# ==================== EXPERIMENT CONFIG ====================
TARGET_GENERATOR = "Midjourney"
DEBIAS = True
QUICK_TEST = True             # Set False for full experiment
NUM_EPOCHS = 10
BATCH_SIZE = 64
DIAG_EVERY = 5                # Sample gradient diagnostics every k steps to avoid GPU sync stalls

OPTIMIZER_GRID = {
    "sgd":          [1e-3, 1e-2, 1e-1],
    "sgd_momentum": [1e-3, 1e-2, 1e-1],
    "sgd_nag":      [1e-3, 1e-2, 1e-1],
    "rmsprop":      [1e-4, 3e-4, 1e-3],
    "adam":         [1e-4, 3e-4, 1e-3],
}

SEEDS = [0, 1, 2]

CKPT_DIR = "checkpoints"
PRED_DIR = "predictions"
TRAJ_DIR = "trajectories"
for d in (CKPT_DIR, PRED_DIR, TRAJ_DIR):
    os.makedirs(d, exist_ok=True)
# ===========================================================


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(device=None):
    """Pretrained ResNet-18 with a binary classification head (0=Real, 1=Fake)."""
    model = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 2)
    if device is not None:
        mem_fmt = torch.channels_last if device.type == "cuda" else torch.contiguous_format
        model = model.to(device, memory_format=mem_fmt)
    return model


def build_optimizer(name, params, lr):
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr)
    if name == "sgd_momentum":
        return torch.optim.SGD(params, lr=lr, momentum=0.9)
    if name == "sgd_nag":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, nesterov=True)
    if name == "rmsprop":
        return torch.optim.RMSprop(params, lr=lr)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr)
    raise ValueError(f"Unknown optimizer: {name}")


def get_flat_grad(model):
    return torch.cat([p.grad.detach().flatten() for p in model.parameters() if p.grad is not None])


def get_flat_params(model):
    return torch.cat([p.detach().cpu().flatten() for p in model.parameters()]).numpy()


def hutchinson_hessian_trace(model, loader, device, criterion, n_iters=10, max_batches=4):
    """
    Unbiased stochastic estimate of Hessian trace Tr(H) = E[v^T H v] using Rademacher {-1, +1}
    vectors and matrix-free Hessian-vector products in FP32.
    """
    model.eval()
    params = [p for p in model.parameters() if p.requires_grad]
    trace_sum = 0.0
    n_batches = 0

    for b_idx, (xb, yb) in enumerate(loader):
        if b_idx >= max_batches:
            break
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)

        # Full FP32 (no autocast) for numerically stable second-order derivatives
        loss = criterion(model(xb), yb)
        grads = torch.autograd.grad(loss, params, create_graph=True)

        batch_trace = 0.0
        for i in range(n_iters):
            v = [torch.randint_like(p, high=2) * 2.0 - 1.0 for p in params]
            hv = torch.autograd.grad(
                grads, params, grad_outputs=v, retain_graph=(i < n_iters - 1)
            )
            batch_trace += sum((vi * hvi).sum().item() for vi, hvi in zip(v, hv))

        trace_sum += batch_trace / n_iters
        n_batches += 1

    model.zero_grad(set_to_none=True)
    return trace_sum / max(n_batches, 1)


def evaluate(model, loader, device, criterion):
    """Returns binary classification metrics + raw ground-truth labels and P(Fake) probabilities."""
    model.eval()
    all_labels, all_probs = [], []
    total_loss = 0.0
    use_amp = device.type == "cuda"

    with torch.inference_mode():
        for inputs, labels in loader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            total_loss += loss.item()
            probs = torch.softmax(outputs.float(), dim=1)[:, 1]
            all_probs.append(probs.cpu())
            all_labels.append(labels.cpu())
    y_true = torch.cat(all_labels).numpy()
    y_prob = torch.cat(all_probs).numpy()

    # Catch exploded weights / NaN logits caused by an unstable optimizer step
    if not np.all(np.isfinite(y_prob)) or not np.isfinite(total_loss):
        nan_metrics = {
            "loss": float("nan"),
            "acc": 0.0,
            "precision": float("nan"),
            "recall": float("nan"),
            "f1": float("nan"),
            "auroc": float("nan"),
            "auprc": float("nan"),
        }
        return nan_metrics, y_true, y_prob

    y_pred = (y_prob >= 0.5).astype(int)
    has_both_classes = len(np.unique(y_true)) > 1
    metrics = {
        "loss": total_loss / max(len(loader), 1),
        "acc": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "auroc": roc_auc_score(y_true, y_prob) if has_both_classes else float("nan"),
        "auprc": average_precision_score(y_true, y_prob) if has_both_classes else float("nan"),
    }
    return metrics, y_true, y_prob


def compute_2d_trajectory_and_contours(model, snapshots, eval_loader, device, criterion, grid_n=9):
    """
    Projects the optimization path {theta_0, ..., theta_T} onto its top 2 PCA directions via a fast
    (T x T) Gram matrix and evaluates loss on a GPU-resident 2D contour grid around the path.
    """
    W = np.stack(snapshots, axis=0)          # (T, P)
    theta_end = W[-1]
    diffs = W - theta_end                    # (T, P)

    # Exact PCA directions via tiny (T x T) Gram matrix instead of (T x 11M) SVD
    gram = diffs @ diffs.T
    _, eigvecs = np.linalg.eigh(gram)
    top2 = eigvecs[:, -2:][:, ::-1]
    d1 = diffs.T @ top2[:, 0]
    d2 = diffs.T @ top2[:, 1]
    d1 /= (np.linalg.norm(d1) + 1e-12)
    d2 /= (np.linalg.norm(d2) + 1e-12)

    coords_x = diffs @ d1
    coords_y = diffs @ d2

    pad_x = max((coords_x.max() - coords_x.min()) * 0.25, 1e-3)
    pad_y = max((coords_y.max() - coords_y.min()) * 0.25, 1e-3)
    gx = np.linspace(coords_x.min() - pad_x, coords_x.max() + pad_x, grid_n)
    gy = np.linspace(coords_y.min() - pad_y, coords_y.max() + pad_y, grid_n)

    fixed_batches = []
    for i, (x, y) in enumerate(eval_loader):
        fixed_batches.append((x.to(device, non_blocking=True), y.to(device, non_blocking=True)))
        if i >= 1:
            break

    theta_end_t = torch.from_numpy(theta_end).to(device)
    d1_t = torch.from_numpy(d1).to(device)
    d2_t = torch.from_numpy(d2).to(device)
    orig_params = [p.detach().clone() for p in model.parameters()]

    Z = np.zeros((grid_n, grid_n), dtype=np.float32)
    model.eval()
    use_amp = device.type == "cuda"

    with torch.inference_mode():
        for i, xv in enumerate(gx):
            for j, yv in enumerate(gy):
                flat = theta_end_t + float(xv) * d1_t + float(yv) * d2_t
                offset = 0
                for p in model.parameters():
                    n = p.numel()
                    p.copy_(flat[offset:offset + n].view_as(p))
                    offset += n

                loss_sum = 0.0
                for bx, by in fixed_batches:
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        loss_sum += criterion(model(bx), by).item()
                Z[j, i] = loss_sum / len(fixed_batches)

        for p, orig in zip(model.parameters(), orig_params):
            p.copy_(orig)

    return coords_x, coords_y, gx, gy, Z


def run_single_experiment(opt_name, lr, seed, loaders, device, record_traj=False):
    set_seed(seed)
    train_loader, val_loader, test_loader = loaders
    model = build_model(device)
    optimizer = build_optimizer(opt_name, model.parameters(), lr)
    criterion = nn.CrossEntropyLoss()

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    epoch_rows = []
    snapshots = [get_flat_params(model)] if record_traj else []
    start_time = time.perf_counter()
    best_val_acc = 0.0
    best_state = None

    half_step = max(len(train_loader) // 2, 1)
    diag_stride = max(1, min(DIAG_EVERY, max(len(train_loader) // 2, 1)))

    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        running_loss = torch.zeros(1, device=device)
        correct = torch.zeros(1, device=device, dtype=torch.long)
        total = 0
        grad_norms, cos_sims = [], []
        prev_grad = None
        diverged = False

        for step_idx, (inputs, labels) in enumerate(train_loader, start=1):
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(inputs)
                loss = criterion(outputs, labels)

            if not torch.isfinite(loss):
                diverged = True
                break

            scaler.scale(loss).backward()

            if step_idx % diag_stride == 0 or step_idx == 1:
                scaler.unscale_(optimizer)  # Unscale BEFORE inspecting gradients
                g = get_flat_grad(model)
                g_norm = g.norm(2)
                if torch.isnan(g_norm) or torch.isinf(g_norm):
                    diverged = True
                    break
                grad_norms.append(g_norm.item())

                if prev_grad is not None:
                    denom = (prev_grad.norm(2) * g_norm).item() + 1e-12
                    cos_sims.append(torch.dot(prev_grad, g).item() / denom)
                prev_grad = g.clone()

            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.detach()
            correct += (outputs.detach().argmax(dim=1) == labels).sum()
            total += labels.size(0)

            if record_traj and step_idx == half_step:
                snapshots.append(get_flat_params(model))

        if record_traj and not diverged:
            snapshots.append(get_flat_params(model))

        elapsed = time.perf_counter() - start_time
        train_loss = running_loss.item() / max(len(train_loader), 1)
        train_acc = correct.item() / max(total, 1)

        if diverged or not np.isfinite(train_loss):
            diverged = True
            val_m = {k: float("nan") for k in ["loss", "acc", "precision", "recall", "f1", "auroc", "auprc"]}
            val_m["acc"] = 0.0
        else:
            val_m, _, _ = evaluate(model, val_loader, device, criterion)
            if not np.isfinite(val_m["loss"]):
                diverged = True
            elif val_m["acc"] > best_val_acc:
                best_val_acc = val_m["acc"]
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        epoch_rows.append({
            "optimizer": opt_name,
            "lr": lr,
            "seed": seed,
            "epoch": epoch,
            "elapsed_sec": round(elapsed, 2),
            "train_loss": train_loss,
            "val_loss": val_m["loss"],
            "train_acc": train_acc,
            "val_acc": val_m["acc"],
            "val_f1": val_m["f1"],
            "val_auroc": val_m["auroc"],
            "gen_gap_val": train_acc - val_m["acc"],
            "grad_norm_mean": float(np.mean(grad_norms)) if grad_norms else float("nan"),
            "grad_norm_std": float(np.std(grad_norms)) if grad_norms else float("nan"),
            "grad_cos_sim_mean": float(np.mean(cos_sims)) if cos_sims else float("nan"),
            "diverged": diverged,
        })

        print(
            f"[{opt_name} | lr={lr} | s={seed}] Ep {epoch}/{NUM_EPOCHS} | "
            f"Loss: {train_loss:.4f} | Train: {train_acc:.3f} | Val: {val_m['acc']:.3f} | "
            f"F1: {val_m['f1']:.3f} | AUROC: {val_m['auroc']:.3f} | {elapsed:.1f}s"
        )
        if diverged:
            break

    if record_traj and not diverged and len(snapshots) >= 3:
        cx, cy, gx, gy, Z = compute_2d_trajectory_and_contours(
            model, snapshots, train_loader, device, criterion
        )
        np.savez(
            f"{TRAJ_DIR}/{opt_name}_lr{lr}_s{seed}.npz",
            coords_x=cx, coords_y=cy, gx=gx, gy=gy, Z=Z
        )

    final_row = epoch_rows[-1]
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        if hasattr(train_loader, "dataset") and hasattr(train_loader, "channels_last"):
            train_eval_loader = train_loader.__class__(train_loader.dataset, batch_size=128, train=False)
        else:
            train_eval_loader = train_loader

        train_m, _, _ = evaluate(model, train_eval_loader, device, criterion)
        test_m, y_true, y_prob = evaluate(model, test_loader, device, criterion)
        best_train_acc = train_m["acc"]
        hess_trace = hutchinson_hessian_trace(
            model, train_eval_loader, device, criterion, n_iters=10, max_batches=4
        )
        print(f"  -> Best ckpt | Train: {best_train_acc:.3f} | Test: {test_m['acc']:.3f} | Hessian Tr(H): {hess_trace:.1f}")

        np.savez(f"{PRED_DIR}/{opt_name}_lr{lr}_s{seed}.npz", y_true=y_true, y_prob=y_prob)
        if seed == 0:
            torch.save(best_state, f"{CKPT_DIR}/{opt_name}_lr{lr}_s{seed}.pt")
    else:
        best_train_acc = final_row["train_acc"]
        test_m = {k: float("nan") for k in ["loss", "acc", "precision", "recall", "f1", "auroc", "auprc"]}
        test_m["acc"] = 0.0
        hess_trace = float("nan")

    summary = {
        "optimizer": opt_name,
        "lr": lr,
        "seed": seed,
        "best_val_acc": best_val_acc,
        "test_loss": test_m["loss"],
        "test_acc": test_m["acc"],
        "test_precision": test_m["precision"],
        "test_recall": test_m["recall"],
        "test_f1": test_m["f1"],
        "test_auroc": test_m["auroc"],
        "test_auprc": test_m["auprc"],
        "final_train_acc": best_train_acc,
        "gen_gap_test": best_train_acc - test_m["acc"],
        "hessian_trace": hess_trace,
        "mean_cos_sim": float(np.nanmean([r["grad_cos_sim_mean"] for r in epoch_rows])),
        "total_sec": final_row["elapsed_sec"],
        "diverged": final_row["diverged"],
    }
    return epoch_rows, summary


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    loaders = get_binary_loaders(
        target_generator=TARGET_GENERATOR,
        debias=DEBIAS,
        quick_test=QUICK_TEST,
        batch_size=BATCH_SIZE,
        device=device,
    )

    all_epochs, all_summaries = [], []
    for opt_name, lrs in OPTIMIZER_GRID.items():
        for lr in lrs:
            for seed in SEEDS:
                ep_rows, summ = run_single_experiment(
                    opt_name, lr, seed, loaders, device, record_traj=(seed == 0)
                )
                all_epochs.extend(ep_rows)
                all_summaries.append(summ)

    pd.DataFrame(all_epochs).to_csv("optim_epoch_logs.csv", index=False)
    pd.DataFrame(all_summaries).to_csv("optim_summary.csv", index=False)
    print("Saved optim_epoch_logs.csv, optim_summary.csv, checkpoints/, predictions/, trajectories/")