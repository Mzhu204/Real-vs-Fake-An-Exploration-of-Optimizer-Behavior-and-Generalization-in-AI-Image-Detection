import pandas as pd

METADATA_CSV = "tiny_genimage_metadata.csv"


def get_binary_train_indices(target_gen_idx, csv_path=METADATA_CSV, min_size=128, max_size=1024):
    """Returns HF train-split row indices for Real (debiased) + ONE target generator."""
    df = pd.read_csv(csv_path)

    real = df["label"] == 0
    keep_real = (
        real
        & (df["format"] == "JPEG")
        & (df["width"] >= min_size) & (df["height"] >= min_size)
        & (df["width"] <= max_size) & (df["height"] <= max_size)
    )
    keep_fake = df["label"] == target_gen_idx

    keep = keep_real | keep_fake
    print(
        f"Binary debiased train set (Real vs. Gen {target_gen_idx}): "
        f"kept {keep_real.sum()} real + {keep_fake.sum()} fake = {keep.sum()} total"
    )
    return df.loc[keep, "idx"].tolist()