from pathlib import Path
import numpy as np
import pandas as pd
from src.data.make_dataset import read_signal_file
from src.features.extract import extract_features

INDEX_CSV = Path("data/interim/index.csv")
OUT_CSV   = Path("data/processed/features_fullfile.csv")  # لا يكتب فوق features.csv
FS = 20000            # غيّريه إذا تردد العينة مختلف
PROGRESS_EVERY = 200  # اطبعي تقدم كل N ملف

def main(fs: int = FS, progress_every: int = PROGRESS_EVERY):
    meta = pd.read_csv(INDEX_CSV)
    meta = meta.sort_values(["group", "file"]).reset_index(drop=True)
    meta["t_idx"] = meta.groupby("group").cumcount()
    meta["group_len"] = meta.groupby("group")["file"].transform("count")

    rows = []
    for i, r in meta.iterrows():
        x = read_signal_file(Path(r["path"]))
        feats = extract_features(x, fs=fs)
        feats["group"] = r["group"]
        feats["file"]  = r["file"]
        rows.append(feats)
        if (i + 1) % progress_every == 0:
            print(f"[proc] {i+1}/{len(meta)} files")

    df = pd.DataFrame(rows)
    df = pd.concat([meta[["group","file","t_idx","group_len"]], df], axis=1)

    frac = 0.10
    cutoff = (df["group_len"] * (1 - frac)).astype(int)
    df["RUL"] = 1.0 - (df["t_idx"] / df["group_len"])
    df["label_bin"] = (df["t_idx"] >= cutoff).astype(int)  # 1=Fault, 0=Healthy

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_CSV.with_suffix(".tmp.csv")
    df.to_csv(tmp, index=False)
    tmp.replace(OUT_CSV)
    print(f"Saved features: {OUT_CSV}  shape: {df.shape}")
    print(df['label_bin'].value_counts())

if __name__ == "__main__":
    main()
