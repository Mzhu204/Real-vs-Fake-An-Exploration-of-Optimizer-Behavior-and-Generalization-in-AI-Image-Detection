import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, precision_recall_curve, auc

# ==================== CONFIG ====================
EPOCH_CSV = "optim_epoch_logs.csv"
SUMMARY_CSV = "optim_summary.csv"
PRED_DIR = "predictions"
TRAJ_DIR = "trajectories"
OUT_DIR = "plots"
os.makedirs(OUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
OPT_ORDER = ["sgd", "sgd_momentum", "sgd_nag", "rmsprop", "adam"]
PALETTE = dict(zip(OPT_ORDER, sns.color_palette("tab10", n_colors=len(OPT_ORDER))))
# ================================================


def get_best_lrs(summary_df):
    """Selects the learning rate with the highest mean validation accuracy per optimizer."""
    clean = summary_df[~summary_df["diverged"]].dropna(subset=["best_val_acc"])
    grouped = clean.groupby(["optimizer", "lr"], as_index=False)["best_val_acc"].mean()
    best = grouped.sort_values("best_val_acc", ascending=False).drop_duplicates("optimizer")
    return dict(zip(best["optimizer"], best["lr"]))


def plot_step_size_stability(epoch_df):
    """
    SIGNIFICANCE: Tests how sensitive each optimizer is to learning rate choice across epochs.
    Smoothly decaying curves indicate stable descent; flat curves indicate under-stepping;
    spikes or missing lines indicate divergence / overshoot.
    """
    opts = [o for o in OPT_ORDER if o in epoch_df["optimizer"].unique()]
    fig, axes = plt.subplots(1, len(opts), figsize=(4.0 * len(opts), 4), sharey=False)
    if len(opts) == 1:
        axes = [axes]

    for ax, opt in zip(axes, opts):
        sub = epoch_df[(epoch_df["optimizer"] == opt) & (~epoch_df["diverged"])].copy()
        sub["lr_str"] = sub["lr"].astype(str)
        sns.lineplot(
            data=sub, x="epoch", y="train_loss", hue="lr_str",
            errorbar="sd", marker="o", ax=ax
        )
        ax.set_title(opt.upper(), fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Train Loss" if ax == axes[0] else "")
        ax.legend(title="LR", fontsize=9, title_fontsize=9)

    fig.suptitle("Step-Size Stability Across Learning Rates (Mean ± 1 SD)", y=1.03, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/1_step_size_stability.png", dpi=200, bbox_inches="tight")
    plt.close()


def plot_lr_vs_performance(summary_df):
    """
    SIGNIFICANCE: Directly quantifies the effect of learning rate on held-out test performance
    (Accuracy, F1, AUROC). A sharp peak means the optimizer is brittle and requires careful LR
    tuning; a broad plateau indicates robustness across step sizes.
    """
    opts = [o for o in OPT_ORDER if o in summary_df["optimizer"].unique()]
    fig, axes = plt.subplots(1, len(opts), figsize=(4.0 * len(opts), 4.2), sharey=True)
    if len(opts) == 1:
        axes = [axes]

    for ax, opt in zip(axes, opts):
        sub = summary_df[summary_df["optimizer"] == opt].copy()
        agg = sub.groupby("lr", as_index=False).agg(
            acc_m=("test_acc", "mean"), acc_s=("test_acc", "std"),
            f1_m=("test_f1", "mean"), f1_s=("test_f1", "std"),
            auc_m=("test_auroc", "mean"), auc_s=("test_auroc", "std"),
        ).fillna(0.0)

        ax.errorbar(agg["lr"], agg["acc_m"], yerr=agg["acc_s"], marker="o", capsize=3, label="Accuracy")
        ax.errorbar(agg["lr"], agg["f1_m"], yerr=agg["f1_s"], marker="s", capsize=3, label="F1 Score")
        ax.errorbar(agg["lr"], agg["auc_m"], yerr=agg["auc_s"], marker="^", capsize=3, label="AUROC")
        ax.set_xscale("log")
        ax.set_ylim(0.45, 1.02)
        ax.set_title(opt.upper(), fontweight="bold")
        ax.set_xlabel("Learning Rate (log scale)")
        if ax == axes[0]:
            ax.set_ylabel("Test Score (Mean ± 1 SD)")
        if ax == axes[-1]:
            ax.legend(loc="lower right", fontsize=8.5)

    fig.suptitle("Effect of Learning Rate on Test Performance", y=1.03, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/2_lr_vs_performance.png", dpi=200, bbox_inches="tight")
    plt.close()


def plot_2d_convergence_trajectories(best_lrs):
    """
    SIGNIFICANCE: Visualizes the 2D PCA-projected optimization trajectory over local loss contours.
    Sharp back-and-forth zigzags indicate high oscillation across steep valley walls;
    a direct, smooth path toward the star (final iterate) indicates well-damped convergence.
    """
    opts = [o for o in OPT_ORDER if o in best_lrs]
    fig, axes = plt.subplots(1, len(opts), figsize=(4.3 * len(opts), 4.2))
    if len(opts) == 1:
        axes = [axes]

    last_cf = None
    for ax, opt in zip(axes, opts):
        lr = best_lrs[opt]
        path = f"{TRAJ_DIR}/{opt}_lr{lr}_s0.npz"
        if not os.path.exists(path):
            ax.set_title(f"{opt.upper()} (no traj)")
            continue

        data = np.load(path)
        cx, cy, gx, gy, Z = data["coords_x"], data["coords_y"], data["gx"], data["gy"], data["Z"]

        last_cf = ax.contourf(gx, gy, Z, levels=16, cmap="jet_r", alpha=0.75)
        ax.contour(gx, gy, Z, levels=16, colors="black", linewidths=0.35, alpha=0.35)

        ax.plot(cx, cy, color="black", linewidth=1.6, marker="o", markersize=4, zorder=3)
        for i in range(len(cx) - 1):
            ax.annotate(
                "", xy=(cx[i + 1], cy[i + 1]), xytext=(cx[i], cy[i]),
                arrowprops=dict(arrowstyle="->", color="black", lw=1.1), zorder=4
            )

        ax.scatter(cx[0], cy[0], color="white", edgecolor="black", s=65, zorder=5, label="Start")
        ax.scatter(cx[-1], cy[-1], color="yellow", edgecolor="black", marker="*", s=130, zorder=6, label="End")

        ax.set_title(f"{opt.upper()} (lr={lr})", fontweight="bold")
        ax.set_xlabel("PCA Direction 1")
        ax.set_ylabel("PCA Direction 2" if ax == axes[0] else "")
        if ax == axes[0]:
            ax.legend(fontsize=8, loc="upper right")

    if last_cf is not None:
        fig.colorbar(last_cf, ax=axes, shrink=0.82, pad=0.02, label="Cross-Entropy Loss")

    fig.suptitle("2D Loss-Contour Convergence Paths (More Zigzag = More Oscillation)", y=1.03, fontweight="bold")
    plt.savefig(f"{OUT_DIR}/3_convergence_trajectories_2d.png", dpi=200, bbox_inches="tight")
    plt.close()


def plot_oscillation_damping(epoch_df, best_lrs):
    """
    SIGNIFICANCE: Quantitative companion to the 2D trajectory plot.
    Left: Cosine similarity between sampled gradients — values near +1 mean consistent descent
    direction; values near 0 or negative mean zigzagging.
    Right: Within-epoch gradient norm SD — lower values mean smoother step magnitudes.
    """
    mask = epoch_df.apply(lambda r: best_lrs.get(r["optimizer"]) == r["lr"], axis=1)
    sub = epoch_df[mask & (~epoch_df["diverged"])].copy()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    opts = [o for o in OPT_ORDER if o in sub["optimizer"].unique()]

    sns.lineplot(
        data=sub, x="epoch", y="grad_cos_sim_mean", hue="optimizer",
        hue_order=opts, palette=PALETTE, errorbar="sd", marker="o", ax=axes[0]
    )
    axes[0].axhline(0, color="black", linestyle="--", linewidth=0.8, alpha=0.6)
    axes[0].set_title("Gradient Direction Consistency (Cosine Sim)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Mean cos(g_prev, g_curr)")

    sns.lineplot(
        data=sub, x="epoch", y="grad_norm_std", hue="optimizer",
        hue_order=opts, palette=PALETTE, errorbar="sd", marker="o", ax=axes[1]
    )
    axes[1].set_title("Gradient Norm Volatility (Within-Epoch SD)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("SD of ||∇L||_2")

    fig.suptitle("Quantitative Oscillation Diagnostics at Best LR (Mean ± 1 SD)", y=1.03, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/4_oscillation_damping.png", dpi=200, bbox_inches="tight")
    plt.close()


def plot_roc_and_pr_curves(best_lrs):
    """
    SIGNIFICANCE: Evaluates threshold-independent discriminative power on the held-out test set.
    - ROC Curve (AUROC): Trade-off between True Positive Rate and False Positive Rate.
    - PR Curve (AUPRC): Trade-off between Precision and Recall for detecting AI-generated images.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for opt in OPT_ORDER:
        if opt not in best_lrs:
            continue
        lr = best_lrs[opt]
        ys, ps = [], []
        for s in [0, 1, 2]:
            p = f"{PRED_DIR}/{opt}_lr{lr}_s{s}.npz"
            if os.path.exists(p):
                d = np.load(p)
                ys.append(d["y_true"])
                ps.append(d["y_prob"])
        if not ys:
            continue
        y_true = np.concatenate(ys)
        y_prob = np.concatenate(ps)

        fpr, tpr, _ = roc_curve(y_true, y_prob)
        axes[0].plot(fpr, tpr, color=PALETTE[opt], lw=2, label=f"{opt} (AUROC={auc(fpr, tpr):.3f})")

        prec, rec, _ = precision_recall_curve(y_true, y_prob)
        axes[1].plot(rec, prec, color=PALETTE[opt], lw=2, label=f"{opt} (AUPRC={auc(rec, prec):.3f})")

    axes[0].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Random (0.500)")
    axes[0].set_title("ROC Curve (Test Set)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(loc="lower right", fontsize=9)

    axes[1].axhline(0.5, color="k", linestyle="--", lw=1, alpha=0.5, label="Baseline (0.500)")
    axes[1].set_title("Precision-Recall Curve (Test Set)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left", fontsize=9)

    fig.suptitle("Threshold-Independent Classification Performance (Best LR, Pooled Seeds)", y=1.03, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/5_roc_and_pr_curves.png", dpi=200, bbox_inches="tight")
    plt.close()


def plot_wall_clock_convergence(epoch_df, best_lrs):
    """
    SIGNIFICANCE: Compares practical computational efficiency — how fast each optimizer reaches
    high validation accuracy in real wall-clock seconds, not just epoch count.
    """
    mask = epoch_df.apply(lambda r: best_lrs.get(r["optimizer"]) == r["lr"], axis=1)
    sub = epoch_df[mask & (~epoch_df["diverged"])].copy()

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for opt in OPT_ORDER:
        opt_df = sub[sub["optimizer"] == opt]
        if opt_df.empty:
            continue
        agg = opt_df.groupby("epoch", as_index=False).agg(
            sec_mean=("elapsed_sec", "mean"),
            acc_mean=("val_acc", "mean"),
            acc_sd=("val_acc", "std"),
        ).fillna(0.0)

        ax.plot(agg["sec_mean"], agg["acc_mean"], marker="o", label=f"{opt} (lr={best_lrs[opt]})", color=PALETTE[opt])
        ax.fill_between(
            agg["sec_mean"], agg["acc_mean"] - agg["acc_sd"], agg["acc_mean"] + agg["acc_sd"],
            color=PALETTE[opt], alpha=0.18
        )

    ax.set_title("Wall-Clock Convergence (Mean ± 1 SD)", fontweight="bold")
    ax.set_xlabel("Cumulative Wall-Clock Time (seconds)")
    ax.set_ylabel("Validation Accuracy")
    ax.legend(title="Optimizer (Best LR)")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/6_wall_clock_convergence.png", dpi=200, bbox_inches="tight")
    plt.close()


def plot_implicit_regularization(summary_df, best_lrs):
    """
    SIGNIFICANCE: Tests whether optimizers that settle into flatter basins (lower Hutchinson
    Hessian Trace Tr(H)) exhibit smaller generalization gaps (Train Acc - Test Acc).
    """
    mask = summary_df.apply(lambda r: best_lrs.get(r["optimizer"]) == r["lr"], axis=1)
    sub = summary_df[mask & (~summary_df["diverged"])].dropna(subset=["hessian_trace", "gen_gap_test"]).copy()
    if sub.empty:
        print("Warning: No valid Hessian trace rows to plot in plot_implicit_regularization.")
        return

    agg = sub.groupby(["optimizer", "lr"], as_index=False).agg(
        hessian_mean=("hessian_trace", "mean"),
        hessian_sd=("hessian_trace", "std"),
        gap_mean=("gen_gap_test", "mean"),
        gap_sd=("gen_gap_test", "std"),
        test_acc_mean=("test_acc", "mean"),
    ).fillna(0.0)

    fig, ax = plt.subplots(figsize=(7.5, 5))
    for _, row in agg.iterrows():
        opt = row["optimizer"]
        ax.errorbar(
            row["hessian_mean"], row["gap_mean"],
            xerr=row["hessian_sd"], yerr=row["gap_sd"],
            fmt="o", markersize=8, capsize=4, color=PALETTE.get(opt, "gray"),
            label=f"{opt} (lr={row['lr']}, test={row['test_acc_mean']:.3f})"
        )
        ax.annotate(opt, (row["hessian_mean"], row["gap_mean"]), textcoords="offset points", xytext=(7, 5), fontsize=9)

    if (agg["hessian_mean"] > 0).all() and ((agg["hessian_mean"] - agg["hessian_sd"]) > 0).all():
        ax.set_xscale("log")
    else:
        ax.set_xscale("symlog", linthresh=10.0)

    ax.axhline(0, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.set_title("Implicit Regularization: Gen Gap vs. Hessian Trace", fontweight="bold")
    ax.set_xlabel("Hutchinson Hessian Trace Tr(H) (lower = flatter basin)")
    ax.set_ylabel("Generalization Gap (Train Acc − Test Acc)")
    ax.legend(title="Optimizer (Best LR & Test Acc)", fontsize=8.5, title_fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/7_gen_gap_vs_hessian.png", dpi=200, bbox_inches="tight")
    plt.close()


def export_summary_table(summary_df):
    """Exports mean ± SD across seeds for all performance and optimization metrics."""
    table = summary_df.groupby(["optimizer", "lr"], as_index=False).agg(
        test_acc_mean=("test_acc", "mean"),
        test_acc_sd=("test_acc", "std"),
        precision_mean=("test_precision", "mean"),
        recall_mean=("test_recall", "mean"),
        f1_mean=("test_f1", "mean"),
        auroc_mean=("test_auroc", "mean"),
        auprc_mean=("test_auprc", "mean"),
        gen_gap_mean=("gen_gap_test", "mean"),
        hessian_mean=("hessian_trace", "mean"),
        hessian_sd=("hessian_trace", "std"),
        cos_sim_mean=("mean_cos_sim", "mean"),
        sec_mean=("total_sec", "mean"),
        n_diverged=("diverged", "sum"),
    )
    table.to_csv(f"{OUT_DIR}/summary_table.csv", index=False)
    print("\n=== Optimization Summary Table (saved to plots/summary_table.csv) ===")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    epoch_df = pd.read_csv(EPOCH_CSV)
    summary_df = pd.read_csv(SUMMARY_CSV)

    export_summary_table(summary_df)
    best_lrs = get_best_lrs(summary_df)
    print(f"\nBest LRs by mean val_acc: {best_lrs}")

    plot_step_size_stability(epoch_df)
    plot_lr_vs_performance(summary_df)
    plot_2d_convergence_trajectories(best_lrs)
    plot_oscillation_damping(epoch_df, best_lrs)
    plot_roc_and_pr_curves(best_lrs)
    plot_wall_clock_convergence(epoch_df, best_lrs)
    plot_implicit_regularization(summary_df, best_lrs)

    print(f"\nDone. All plots saved to ./{OUT_DIR}/")