# src/data/make_dataset.py
from pathlib import Path
import time
import argparse
import numpy as np
import pandas as pd
from scipy.io import loadmat
from src.features.extract import extract_features

RAW_DIR_DEFAULT = "data/raw"
INTERIM_DIR = "data/interim"
PROCESSED_DIR_DEFAULT = "data/processed"


def read_signal_file(path: Path) -> np.ndarray:
    """
    قراءة ملفات IMS حتى لو كان الامتداد رقمياً (.55) أو بدون امتداد.
    نتجاهل فقط الصيغ غير المناسبة (مثلاً .pdf)، ونتعامل مع .mat بشكل خاص.
    نُفضّل مسارات NumPy السريعة بدلاً من pandas لتجنّب البطء.
    """
    suf = path.suffix.lower()

    # تجاهل ملفات غير بيانات
    if suf == ".pdf":
        raise RuntimeError("Skip non-data file (.pdf)")

    # ملفات MAT
    if suf == ".mat":
        d = loadmat(path)
        for v in d.values():
            a = np.array(v).squeeze()
            if a.ndim == 1 and a.size > 10 and np.issubdtype(a.dtype, np.number):
                return a.astype(float)
        raise RuntimeError(f"No 1D numeric array in {path}")

    # 1) سريع جداً: قراءة نص وتقسيم على أي white-space ثم تحويل إلى float
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            tokens = f.read().split()
        arr = np.fromiter((float(t) for t in tokens), dtype=float, count=-1)
        if arr.size > 10:
            return arr
    except Exception:
        pass

    # 2) سريع: fromfile بمحدد مسافة
    try:
        arr = np.fromfile(path, sep=" ", dtype=float)
        if arr.size > 10:
            return arr
    except Exception:
        pass

    # 3) احتياطي قوي: loadtxt
    arr = np.loadtxt(path, dtype=float)
    if arr.ndim == 2:
        arr = arr[:, 0]
    return arr


def scan_all(raw_dir: str) -> pd.DataFrame:
    """
    إرجاع جدول بكل الملفات داخل data/raw (عدا .pdf).
    group = اسم المجلد العلوي (1st_test/2nd_test/3rd_test).
    """
    raw = Path(raw_dir)
    Path(INTERIM_DIR).mkdir(parents=True, exist_ok=True)

    files = [p for p in raw.rglob("*") if p.is_file() and p.suffix.lower() != ".pdf"]
    if not files:
        raise SystemExit(f"No raw files found under {raw}")

    rows = []
    for p in files:
        rel = p.relative_to(raw)
        top = rel.parts[0] if rel.parts else "root"
        rows.append({"group": top.lower(), "file": str(rel), "path": str(p)})

    meta = pd.DataFrame(rows).sort_values(["group", "file"]).reset_index(drop=True)
    (Path(INTERIM_DIR) / "index.csv").write_text(
        meta.to_csv(index=False, lineterminator="\n"), encoding="utf-8"
    )
    print(f"[scan] files: {len(meta)} -> {Path(INTERIM_DIR) / 'index.csv'}")
    return meta


def sliding_windows(x: np.ndarray, win: int, step: int):
    """توليد نوافذ متداخلة."""
    n = len(x)
    for i in range(0, max(0, n - win + 1), step):
        yield x[i : i + win]


def make_features(
    meta: pd.DataFrame,
    out_dir: str,
    fs=20000,
    win=1024,
    step=None,
    progress_every=50,
) -> Path:
    """
    استخراج الميزات من جميع الملفات إلى out_dir/features.csv.
    - step الافتراضي = win (بدون تداخل) لتسريع التشغيل.
    - طباعة تقدّم كل progress_every ملف.
    """
    if step is None:
        step = win  # بدون تداخل = أسرع بكثير

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows, skipped = [], 0
    t0 = time.time()

    for i, r in meta.iterrows():
        p = Path(r["path"])
        label = r["group"]

        try:
            x = read_signal_file(p)
        except Exception as e:
            skipped += 1
            print(f"[skip] {p.name}: {e}")
            continue

        cnt = 0
        for seg in sliding_windows(x, win, step):
            feats = extract_features(seg, fs=fs)
            feats.update({"label": label, "source": p.name})
            rows.append(feats)
            cnt += 1

        if cnt == 0:
            print(f"[warn] no windows from {p.name} (len={len(x)} < win={win})")

        if (i + 1) % progress_every == 0:
            elapsed = time.time() - t0
            print(f"[proc] {i+1}/{len(meta)} files  |  elapsed {elapsed:.1f}s")

    if not rows:
        raise SystemExit("No segments produced. Try smaller --win/--step.")

    df = pd.DataFrame(rows)
    out_path = out / "features.csv"
    df.to_csv(out_path, index=False)
    print(
        f"[done] saved {out_path} with {len(df)} rows; skipped {skipped} files | total {time.time()-t0:.1f}s"
    )
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=RAW_DIR_DEFAULT)
    ap.add_argument("--output", default=PROCESSED_DIR_DEFAULT)
    ap.add_argument("--fs", type=int, default=20000)
    ap.add_argument("--win", type=int, default=1024, help="window length (samples)")
    ap.add_argument(
        "--step",
        type=int,
        default=None,
        help="hop length (samples). default = --win (no overlap, faster)",
    )
    ap.add_argument("--progress-every", type=int, default=50)
    args = ap.parse_args()

    meta = scan_all(args.input)
    make_features(
        meta,
        args.output,
        fs=args.fs,
        win=args.win,
        step=args.step,
        progress_every=args.progress_every,
    )


if __name__ == "__main__":
    main()
