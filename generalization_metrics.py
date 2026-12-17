import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, precision_recall_curve, auc

# ==================== CONFIG ====================
RESULTS_CSV = "generalization_results.csv"
SUMMARY_CSV = "optim_summary.csv"
GEN_PRED_DIR = "gen_predictions"
OUT_DIR = "plots_generalization"
os.makedirs(OUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
OPT_ORDER = ["sgd", "sgd_momentum", "sgd_nag", "rmsprop", "adam"]
OOD_GENERATORS = ["ADM", "BigGAN", "GLIDE", "SD15", "VQDM", "Wukong"]
# ================================================


def export_generalization_summary(df):
    """
    SIGNIFICANCE: Summarizes generalization success with three complementary metrics:
    - ID Acc / AUROC: Baseline performance on unseen Midjourney images.
    - Compression Drop (ID - Compressed): Measures reliance on brittle high-frequency JPEG artifacts.
    - Macro-OOD Acc / AUROC: Unweighted mean across all 6 unseen generators (measures true transfer).
    """
    rows = []
    for opt in OPT_ORDER:
        sub = df[df["optimizer"] == opt]
        if sub.empty:
            continue
        id_row = sub[sub["split_type"] == "ID"].iloc[0]
        comp_row = sub[sub["split_type"] == "Compressed_ID"].iloc[0]
        raw_sub = sub[sub["split_type"] == "Raw_Biased_ID"]
        ood_sub = sub[sub["split_type"] == "OOD"]

        raw_acc = raw_sub.iloc[0]["acc"] if not raw_sub.empty else float("nan")

        rows.append({
            "optimizer": opt,
            "lr": id_row["lr"],
            "id_acc": id_row["acc"],
            "comp_acc": comp_row["acc"],
            "comp_drop_acc": id_row["acc"] - comp_row["acc"],
            "macro_ood_acc": ood_sub["acc"].mean(),
            "ood_drop_acc": id_row["acc"] - ood_sub["acc"].mean(),
            "id_auroc": id_row["auroc"],
            "raw_biased_acc": raw_acc,
            "raw_biased_drop_acc": id_row["acc"] - raw_acc,
            "macro_ood_auroc": ood_sub["auroc"].mean(),
            "macro_ood_auprc": ood_sub["auprc"].mean(),
            "macro_ood_f1": ood_sub["f1"].mean(),
        })

    summary = pd.DataFrame(rows)
    summary.to_csv(f"{OUT_DIR}/generalization_summary.csv", index=False)
    print("\n=== Generalization Summary (saved to plots_generalization/generalization_summary.csv) ===")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    return summary


def plot_generator_heatmaps(df):
    """
    SIGNIFICANCE: Shows which unseen generator families transfer well (e.g., latent diffusion
    models like SD15/Wukong) versus which collapse toward 0.50 (e.g., GANs like BigGAN).
    """
    col_order = [
        "Midjourney (ID)",
        "Midjourney (JPEG-75)",
        "Midjourney (Raw_Biased)",
        *OOD_GENERATORS,
    ]
    col_order = [c for c in col_order if c in df["test_set"].unique()]

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 4.8))

    for ax, metric, title in zip(axes, ["acc", "auroc"], ["Accuracy (50/50 Balanced)", "AUROC"]):
        piv = df.pivot(index="optimizer", columns="test_set", values=metric)
        piv = piv.reindex(index=[o for o in OPT_ORDER if o in piv.index], columns=col_order)
        sns.heatmap(piv, annot=True, fmt=".3f", cmap="YlGnBu", vmin=0.45, vmax=1.0, ax=ax)
        ax.set_title(f"Cross-Generator {title}", fontweight="bold")
        ax.set_xlabel("Evaluation Dataset")
        ax.set_ylabel("Optimizer" if ax == axes[0] else "")
        ax.tick_params(axis="x", rotation=35)

    fig.suptitle("Generalization Matrix: Midjourney-Trained Models Evaluated Across Generators", y=1.03, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/gen_1_heatmap_acc_auroc.png", dpi=200, bbox_inches="tight")
    plt.close()


def plot_id_vs_compressed_vs_ood(summary_df):
    """
    SIGNIFICANCE: Directly compares In-Distribution performance against Compression Robustness
    and Macro-OOD Generalization. Smaller drops between bars indicate stronger generalization.
    """
    val_cols = ["id_acc", "comp_acc"]
    if "raw_biased_acc" in summary_df.columns and summary_df["raw_biased_acc"].notna().any():
        val_cols.append("raw_biased_acc")
    val_cols.append("macro_ood_acc")

    melted = summary_df.melt(
        id_vars="optimizer",
        value_vars=val_cols,
        var_name="Condition", value_name="Accuracy"
    )
    melted["Condition"] = melted["Condition"].map({
        "id_acc": "Midjourney (ID)",
        "comp_acc": "Midjourney (JPEG-75)",
        "raw_biased_acc": "Midjourney (Raw_Biased)",
        "macro_ood_acc": "Macro-OOD (6 Unseen Gens)"
    })

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    sns.barplot(data=melted, x="optimizer", y="Accuracy", hue="Condition", ax=ax)
    ax.axhline(0.5, color="black", linestyle="--", lw=1, alpha=0.6, label="Random Guess (0.50)")
    ax.set_ylim(0.4, 1.02)
    ax.set_title("Generalization Retention: ID vs. Compressed Shift vs. Macro-OOD", fontweight="bold")
    ax.set_xlabel("Optimizer")
    ax.set_ylabel("Accuracy (50/50 Balanced)")
    ax.legend(loc="upper right", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/gen_2_id_vs_ood_bars.png", dpi=200, bbox_inches="tight")
    plt.close()


def plot_macro_ood_roc_pr():
    """
    SIGNIFICANCE: Threshold-independent ROC and PR curves pooled across all 6 unseen generators.
    Reveals whether an optimizer's ranking ability survives out-of-distribution even if its 0.5
    decision threshold shifts.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    palette = dict(zip(OPT_ORDER, sns.color_palette("tab10", n_colors=len(OPT_ORDER))))

    for opt in OPT_ORDER:
        ys, ps = [], []
        for g in OOD_GENERATORS:
            p = f"{GEN_PRED_DIR}/{opt}_{g}.npz"
            if os.path.exists(p):
                d = np.load(p)
                ys.append(d["y_true"])
                ps.append(d["y_prob"])
        if not ys:
            continue
        y_true = np.concatenate(ys)
        y_prob = np.concatenate(ps)

        fpr, tpr, _ = roc_curve(y_true, y_prob)
        axes[0].plot(fpr, tpr, color=palette[opt], lw=2, label=f"{opt} (AUROC={auc(fpr, tpr):.3f})")

        prec, rec, _ = precision_recall_curve(y_true, y_prob)
        axes[1].plot(rec, prec, color=palette[opt], lw=2, label=f"{opt} (AUPRC={auc(rec, prec):.3f})")

    axes[0].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    axes[0].set_title("Pooled OOD ROC Curve (6 Unseen Generators)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right", fontsize=9)

    axes[1].axhline(0.5, color="k", linestyle="--", lw=1, alpha=0.5)
    axes[1].set_title("Pooled OOD Precision-Recall Curve")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left", fontsize=9)

    fig.suptitle("Out-of-Distribution Discriminative Power Across Optimizers", y=1.03, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/gen_3_ood_roc_pr.png", dpi=200, bbox_inches="tight")
    plt.close()


def plot_sharpness_vs_ood(gen_summary_df):
    """
    SIGNIFICANCE: Connects training geometry (Hutchinson Hessian Trace Tr(H)) to cross-generator
    OOD accuracy. Tests whether optimizers converging to flatter minima transfer better to unseen
    AI generators.
    """
    if not os.path.exists(SUMMARY_CSV):
        return
    opt_df = pd.read_csv(SUMMARY_CSV)
    opt_s0 = (
        opt_df[(opt_df["seed"] == 0) & (~opt_df["diverged"])][["optimizer", "lr", "hessian_trace"]]
        .dropna(subset=["hessian_trace"])
    )
    merged = pd.merge(gen_summary_df, opt_s0, on=["optimizer", "lr"], how="inner")
    if merged.empty:
        return

    palette = dict(zip(OPT_ORDER, sns.color_palette("tab10", n_colors=len(OPT_ORDER))))
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for _, row in merged.iterrows():
        opt = row["optimizer"]
        ax.scatter(row["hessian_trace"], row["macro_ood_acc"], s=95, color=palette.get(opt, "gray"), label=opt)
        ax.annotate(opt, (row["hessian_trace"], row["macro_ood_acc"]), textcoords="offset points", xytext=(7, 4), fontsize=9)

    if (merged["hessian_trace"] > 0).all():
        ax.set_xscale("log")
    else:
        ax.set_xscale("symlog", linthresh=10.0)

    ax.axhline(0.5, color="black", linestyle="--", lw=0.8, alpha=0.5)
    ax.set_title("Does Flatness Improve OOD Generalization? (Macro-OOD Acc vs. Hessian Trace)", fontweight="bold")
    ax.set_xlabel("Hutchinson Hessian Trace Tr(H) (lower = flatter basin)")
    ax.set_ylabel("Macro-OOD Accuracy (6 Unseen Generators)")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/gen_4_sharpness_vs_ood.png", dpi=200, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    df = pd.read_csv(RESULTS_CSV)
    summary_df = export_generalization_summary(df)
    plot_generator_heatmaps(df)
    plot_id_vs_compressed_vs_ood(summary_df)
    plot_macro_ood_roc_pr()
    plot_sharpness_vs_ood(summary_df)
    print(f"\nDone. All generalization plots saved to ./{OUT_DIR}/")