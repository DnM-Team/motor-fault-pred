# src/inference/predict.py
from __future__ import annotations
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from src.features.extract import extract_features
from src.data.make_dataset import read_signal_file

CLS_PATH = Path("models/cls_rf.joblib")
RUL_PATH = Path("models/rul_rf.joblib")

DEFAULT_FEATURES = [
    "mean","std","rms","pp","skew","kurt",
    "spec_centroid","spec_bw","dom_freq","band_1_3k",
    "crest_factor","impulse_factor","shape_factor",
]

def _load_model(path: Path):
    """حمّل نموذجاً قد يكون قاموساً فيه pipeline/features أو كائن نموذج مباشر."""
    obj = joblib.load(path)
    if isinstance(obj, dict):
        pipe = obj.get("pipeline") or obj.get("model") or obj
        feat_cols = obj.get("features")
        return pipe, feat_cols
    return obj, None

def _vectorize(feats: dict, cols: list[str]) -> pd.DataFrame:
    """أرجِع صفًا واحدًا كـ DataFrame بأسماء أعمدة صحيحة (يزيل التحذيرات)."""
    return pd.DataFrame([{c: float(feats.get(c, np.nan)) for c in cols}])

def predict_one(file_path: str | Path, fs: int = 20000) -> dict:
    # 1) اقرأ الإشارة واحسب الميزات على كامل الملف
    x = read_signal_file(Path(file_path))
    feats = extract_features(x, fs=fs)

    # 2) تصنيف Healthy/Fault
    cls_model, cls_cols = _load_model(CLS_PATH)
    cls_cols = cls_cols or [c for c in DEFAULT_FEATURES if c in feats]
    X_cls = _vectorize(feats, cls_cols)
    y_cls = int(cls_model.predict(X_cls)[0])
    y_prob = None
    if hasattr(cls_model, "predict_proba"):
        try:
            y_prob = float(cls_model.predict_proba(X_cls)[0, 1])
        except Exception:
            y_prob = None

    # 3) تقدير RUL (مُطبَّع 0..1 كما درّبناه)
    rul_model, rul_cols = _load_model(RUL_PATH)
    rul_cols = rul_cols or [c for c in DEFAULT_FEATURES if c in feats]
    X_rul = _vectorize(feats, rul_cols)
    y_rul = float(rul_model.predict(X_rul)[0])
    y_rul = float(np.clip(y_rul, 0.0, 1.0))

    return {
        "label_bin": y_cls,          # 0=Healthy, 1=Fault
        "fault_prob": y_prob,        # احتمال العطل (إن توفر)
        "RUL_est_norm": y_rul,       # عمر متبقٍ مُطبَّع 0..1
        "used_features_cls": cls_cols,
        "used_features_rul": rul_cols,
    }

def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in {"-h", "--help"}:
        print("Usage: python -m src.inference.predict <path_to_signal> [--fs 20000]")
        sys.exit(2)

    fs = 20000
    args = []
    i = 0
    while i < len(argv):
        if argv[i] == "--fs" and i + 1 < len(argv):
            fs = int(argv[i + 1]); i += 2
        else:
            args.append(argv[i]); i += 1

    if not args:
        print("Error: missing <path_to_signal>")
        sys.exit(2)

    file_path = args[0]
    out = predict_one(file_path, fs=fs)
    print(json.dumps(out, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
