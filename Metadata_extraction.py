import pandas as pd
from datasets import load_dataset
from tqdm import tqdm

ds = load_dataset("TheKernel01/Tiny-GenImage", split="train")
gen_names = ds.features["generator"].names

rows = []
for idx, item in enumerate(tqdm(ds)):
    img = item["image"]
    w, h = img.size
    gen_id = int(item["generator"])

    q_table = getattr(img, "quantization", None)
    luma_q0 = int(q_table[0][0]) if q_table and 0 in q_table else None

    rows.append({
        "idx": idx,
        "generator": gen_id,
        "generator_name": gen_names[gen_id],
        "label": int(item["label"]) if "label" in item else int(gen_id != 0),
        "width": w,
        "height": h,
        "format": img.format,      # 'JPEG', 'PNG', or None
        "luma_q0": luma_q0,        # 1 for standard JPEG >= 96, None for PNG
    })

df = pd.DataFrame(rows)
df.to_csv("tiny_genimage_metadata.csv", index=False)
print(df.groupby(["generator_name", "format"]).size())