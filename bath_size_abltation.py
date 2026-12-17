import os
import numpy as np
import pandas as pd
import torch
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr

from DataLoading_AndPreproccesing import get_binary_gpu_datasets
from Retrieve_Images_From_HF import GPUBatchLoader
from train_optim_study import (
    TARGET_GENERATOR, DEBIAS, QUICK_TEST, NUM_EPOCHS, SEEDS, DIAG_EVERY,
    set_seed, build_model, build_optimizer, get_flat_grad, evaluate
)

# ==================== CONFIG ====================
BATCH_SIZES = [32, 64, 256, 512]
OPTIMIZERS = ["sgd_momentum", "adam"]
SUMMARY_CSV = "optim_summary.csv"
OUT_DIR = "plots_batch_ablation"
os.makedirs(OUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
# ================================================


def load_best_lrs():
    """Reads best LR for sgd_momentum and adam from optim_summary.csv."""
    defaults = {"sgd_momentum": 1e-2, "adam": 3e-4}
    if not os.path.exists(SUMMARY_CSV):
        print(f"{SUMMARY_CSV} not found; using defaults: {defaults}")
        return defaults
    df = pd.read_csv(SUMMARY_CSV)
    clean = df[~df["diverged"]].dropna(subset=["best_val_acc"])
    grouped = clean.groupby(["optimizer", "lr"], as_index=False)["best_val_acc"].mean()
    best = grouped.sort_values("best_val_acc", ascending=False).drop_duplicates("optimizer")
    lr_map = dict(zip(best["optimizer"], best["lr"]))
    return {opt: lr_map.get(opt, defaults[opt]) for opt in OPTIMIZERS}


def hutchinson_hessian_trace(model, loader, device, criterion, n_iters=10, max_batches=4):
    """
    Unbiased stochastic estimate of Hessian trace Tr(H) = E[v^T H v] using Rademacher {-1, +1}
    vectors and matrix-free Hessian-vector products in FP32. Immune to 1/B batch-averaging decay.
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

        # Run in full FP32 (no autocast) for numerically stable second derivatives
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


def run_batch_experiment(opt_name, lr, batch_size, num_epochs, seed, loaders_for_bs, device):
    set_seed(seed)
    train_loader, val_loader, test_loader = loaders_for_bs

    model = build_model(device)
    optimizer = build_optimizer(opt_name, model.parameters(), lr)
    criterion = nn.CrossEntropyLoss()
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_acc, best_state = 0.0, None
    final_cos = float("nan")
    diverged = False
    diag_stride = max(1, min(DIAG_EVERY, max(len(train_loader) // 2, 1)))

    for epoch in range(1, num_epochs + 1):
        model.train()
        cos_sims = []
        prev_grad = None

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
                scaler.unscale_(optimizer)
                g = get_flat_grad(model)
                g_norm = g.norm(2)
                if not torch.isfinite(g_norm):
                    diverged = True
                    break
                if prev_grad is not None:
                    denom = (prev_grad.norm(2) * g_norm).item() + 1e-12
                    cos_sims.append(torch.dot(prev_grad, g).item() / denom)
                prev_grad = g.clone()

            scaler.step(optimizer)
            scaler.update()

        if diverged:
            break

        final_cos = float(np.mean(cos_sims)) if cos_sims else float("nan")

        val_m, _, _ = evaluate(model, val_loader, device, criterion)
        if not np.isfinite(val_m["loss"]):
            diverged = True
            break
        if val_m["acc"] > best_val_acc:
            best_val_acc = val_m["acc"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if diverged or best_state is None:
        print(f"[{opt_name} | B={batch_size:3d} | s={seed}] DIVERGED")
        return {
            "optimizer": opt_name,
            "lr": lr,
            "batch_size": batch_size,
            "epochs_run": num_epochs,
            "total_steps": num_epochs * len(train_loader),
            "seed": seed,
            "train_acc": float("nan"),
            "test_acc": 0.0,
            "test_f1": float("nan"),
            "test_auroc": float("nan"),
            "gen_gap_test": float("nan"),
            "hessian_trace": float("nan"),
            "mean_cos_sim": float("nan"),
            "diverged": True,
        }, None

    # Restore best checkpoint so train_acc, test_acc, and Hessian trace measure the exact same weights
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    train_eval_loader = GPUBatchLoader(train_loader.dataset, batch_size=256, train=False)
    train_m, _, _ = evaluate(model, train_eval_loader, device, criterion)
    test_m, _, _ = evaluate(model, test_loader, device, criterion)
    best_train_acc = train_m["acc"]
    hess_trace = hutchinson_hessian_trace(model, train_eval_loader, device, criterion, n_iters=10, max_batches=4)

    print(
        f"[{opt_name} | B={batch_size:3d} | s={seed}] "
        f"Train: {best_train_acc:.3f} | Test: {test_m['acc']:.3f} | "
        f"Gap: {best_train_acc - test_m['acc']:.3f} | Hessian Tr(H): {hess_trace:.1f}"
    )

    row = {
        "optimizer": opt_name,
        "lr": lr,
        "batch_size": batch_size,
        "epochs_run": num_epochs,
        "total_steps": num_epochs * len(train_loader),
        "seed": seed,
        "train_acc": best_train_acc,
        "test_acc": test_m["acc"],
        "test_f1": test_m["f1"],
        "test_auroc": test_m["auroc"],
        "gen_gap_test": best_train_acc - test_m["acc"],
        "hessian_trace": hess_trace,
        "mean_cos_sim": final_cos,
        "diverged": False,
    }
    return row, best_state


def plot_batch_size_hypothesis(df):
    """
    SIGNIFICANCE: Directly tests Keskar et al.'s large-batch hypothesis across B in {32, 64, 256, 512}.
    If the hypothesis holds, increasing batch size should increase Hessian Trace Tr(H) (sharper
    minima), widen the Generalization Gap, and reduce Test Accuracy.
    """
    df = df[~df["diverged"]].copy()
    if df.empty:
        print("Warning: No non-diverged runs to plot.")
        return

    all_positive = (df["hessian_trace"] > 0).all()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    sns.lineplot(data=df, x="batch_size", y="test_acc", hue="optimizer", marker="o", errorbar="sd", ax=axes[0])
    axes[0].set_xscale("log", base=2)
    axes[0].set_xticks(BATCH_SIZES)
    axes[0].set_xticklabels(BATCH_SIZES)
    axes[0].set_title("Test Accuracy vs. Batch Size")
    axes[0].set_xlabel("Batch Size")
    axes[0].set_ylabel("Test Accuracy")

    sns.lineplot(data=df, x="batch_size", y="gen_gap_test", hue="optimizer", marker="o", errorbar="sd", ax=axes[1])
    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks(BATCH_SIZES)
    axes[1].set_xticklabels(BATCH_SIZES)
    axes[1].axhline(0, color="black", linestyle="--", lw=0.8, alpha=0.5)
    axes[1].set_title("Generalization Gap vs. Batch Size")
    axes[1].set_xlabel("Batch Size")
    axes[1].set_ylabel("Train Acc − Test Acc")

    sns.lineplot(data=df, x="batch_size", y="hessian_trace", hue="optimizer", marker="o", errorbar="sd", ax=axes[2])
    axes[2].set_xscale("log", base=2)
    if all_positive:
        axes[2].set_yscale("log")
    else:
        axes[2].set_yscale("symlog", linthresh=10.0)
    axes[2].set_xticks(BATCH_SIZES)
    axes[2].set_xticklabels(BATCH_SIZES)
    axes[2].set_title("Sharpness (Hessian Trace) vs. Batch Size")
    axes[2].set_xlabel("Batch Size")
    axes[2].set_ylabel("Hutchinson Hessian Trace Tr(H)")

    fig.suptitle("Batch-Size Ablation: Generalization & Curvature Dynamics (Mean ± 1 SD)", y=1.03, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/batch_1_metrics_vs_batch_size.png", dpi=200, bbox_inches="tight")
    plt.close()

    # Plot 2: Direct Curvature vs. Generalization Gap scatter with Pearson correlation
    fig, axes = plt.subplots(1, len(OPTIMIZERS), figsize=(6.2 * len(OPTIMIZERS), 4.8))
    if len(OPTIMIZERS) == 1:
        axes = [axes]

    for ax, opt in zip(axes, OPTIMIZERS):
        sub = df[df["optimizer"] == opt].dropna(subset=["hessian_trace", "gen_gap_test"])
        pos_sub = sub[sub["hessian_trace"] > 0]
        if len(pos_sub) >= 3 and pos_sub["hessian_trace"].nunique() > 1:
            r, p = pearsonr(np.log10(pos_sub["hessian_trace"]), pos_sub["gen_gap_test"])
            verdict = "Supports" if (r > 0 and p < 0.05) else "Does not strongly support"
            stat_str = f"r={r:.2f}, p={p:.3f} ({verdict})"
        else:
            stat_str = "Insufficient positive variance for r"

        sns.scatterplot(
            data=sub, x="hessian_trace", y="gen_gap_test",
            hue="batch_size", palette="viridis", s=95, ax=ax
        )
        if (sub["hessian_trace"] > 0).all():
            ax.set_xscale("log")
        else:
            ax.set_xscale("symlog", linthresh=10.0)
        ax.axhline(0, color="black", linestyle="--", lw=0.8, alpha=0.5)
        ax.set_title(f"{opt.upper()} | {stat_str}", fontweight="bold")
        ax.set_xlabel("Hutchinson Hessian Trace Tr(H) (higher = sharper)")
        ax.set_ylabel("Generalization Gap (Train − Test)")
        ax.legend(title="Batch Size")

    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/batch_2_sharpness_vs_generalization.png", dpi=200, bbox_inches="tight")
    plt.close()


def plot_keskar_1d_slice(state_small, state_large, opt_name, train_loader, test_loader, device):
    """
    SIGNIFICANCE: Reproduces Keskar et al. (2017) Figure 1. Evaluates train and test loss along
    the 1D line theta(alpha) = (1 - alpha)*theta_B32 + alpha*theta_B512.
    A wider, flatter bowl around alpha=0 (B=32) compared to a narrower valley around alpha=1
    (B=512) visually confirms that smaller batches find flatter minima.
    """
    alphas = np.linspace(-0.4, 1.4, 19)
    train_losses, test_losses = [], []
    model = build_model(device)
    criterion = nn.CrossEntropyLoss()

    for alpha in alphas:
        interp = {
            k: ((1.0 - alpha) * state_small[k].float() + alpha * state_large[k].float()).to(device)
            if state_small[k].is_floating_point() else state_small[k].to(device)
            for k in state_small
        }
        model.load_state_dict(interp)
        tr_m, _, _ = evaluate(model, train_loader, device, criterion)
        te_m, _, _ = evaluate(model, test_loader, device, criterion)
        train_losses.append(tr_m["loss"])
        test_losses.append(te_m["loss"])

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(alphas, train_losses, marker="o", label="Train Loss", color="#1f77b4")
    ax.plot(alphas, test_losses, marker="s", label="Test Loss", color="#d62728")
    ax.axvline(0.0, color="green", linestyle="--", alpha=0.7, label="B=32 Minimum (α=0)")
    ax.axvline(1.0, color="purple", linestyle="--", alpha=0.7, label="B=512 Minimum (α=1)")
    ax.set_title(f"Keskar 1D Loss Slice: B=32 vs. B=512 ({opt_name.upper()})", fontweight="bold")
    ax.set_xlabel("Interpolation Coefficient α")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/batch_3_keskar_1d_slice_{opt_name}.png", dpi=200, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    best_lrs = load_best_lrs()
    print(f"Running batch-size ablation with best LRs: {best_lrs}")

    # Cache datasets in GPU VRAM once; reuse across all batch sizes and seeds
    train_gpu_ds, val_gpu_ds, test_gpu_ds = get_binary_gpu_datasets(
        target_generator=TARGET_GENERATOR, debias=DEBIAS, quick_test=QUICK_TEST, device=device
    )

    # Evaluation batch size does not affect training dynamics; keep fixed at 128 for speed
    val_loader = GPUBatchLoader(val_gpu_ds, batch_size=128, train=False)
    test_loader = GPUBatchLoader(test_gpu_ds, batch_size=128, train=False)

    loaders_by_bs = {
        bs: (
            GPUBatchLoader(train_gpu_ds, batch_size=bs, train=True),
            val_loader,
            test_loader,
        )
        for bs in BATCH_SIZES
    }

    target_steps = NUM_EPOCHS * len(loaders_by_bs[64][0])

    rows = []
    saved_states = {}  # (opt_name, batch_size) -> state_dict for seed 0
    for opt_name in OPTIMIZERS:
        lr = best_lrs[opt_name]
        for bs in BATCH_SIZES:
            steps_per_epoch = len(loaders_by_bs[bs][0])
            num_epochs = max(1, round(target_steps / steps_per_epoch))
            for seed in SEEDS:
                print(f"[Batch Ablation] {opt_name:12s} | bs={bs:3d} | epochs={num_epochs:2d} | lr={lr:.1e} | seed={seed}")
                row, best_state = run_batch_experiment(
                    opt_name, lr, bs, num_epochs, seed, loaders_by_bs[bs], device
                )
                rows.append(row)
                if seed == 0 and best_state is not None:
                    saved_states[(opt_name, bs)] = best_state

    df = pd.DataFrame(rows)
    df.to_csv("batch_ablation_summary.csv", index=False)
    plot_batch_size_hypothesis(df)

    fast_tr = GPUBatchLoader(train_gpu_ds, batch_size=256, train=False)
    fast_te = GPUBatchLoader(test_gpu_ds, batch_size=256, train=False)
    for opt_name in OPTIMIZERS:
        if (opt_name, 32) in saved_states and (opt_name, 512) in saved_states:
            plot_keskar_1d_slice(
                saved_states[(opt_name, 32)], saved_states[(opt_name, 512)],
                opt_name, fast_tr, fast_te, device
            )

    print(f"Saved batch_ablation_summary.csv and plots in ./{OUT_DIR}/")