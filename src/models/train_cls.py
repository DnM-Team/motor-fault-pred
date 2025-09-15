from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

FEAT = Path("data/processed/features_fullfile.csv")   # ناتج build_features.py
MODEL_DIR = Path("models"); MODEL_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_COLS = [
    "mean","std","rms","pp","skew","kurt",
    "spec_centroid","spec_bw","dom_freq","band_1_3k",
    "crest_factor","impulse_factor","shape_factor",
]

def main():
    df = pd.read_csv(FEAT)

    feat_cols = [c for c in FEATURE_COLS if c in df.columns]
    X = df[feat_cols]
    y = df["label_bin"].astype(int)
    groups = df["group"]

    gss = GroupShuffleSplit(n_splits=1, train_size=0.7, random_state=42)
    tr_idx, te_idx = next(gss.split(X, y, groups))
    Xtr, Xte = X.iloc[tr_idx], X.iloc[te_idx]
    ytr, yte = y.iloc[tr_idx], y.iloc[te_idx]

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("rf", RandomForestClassifier(
            n_estimators=400, random_state=42, n_jobs=-1,
            class_weight="balanced"
        ))
    ])

    pipe.fit(Xtr, ytr)
    y_pred  = pipe.predict(Xte)
    y_prob  = pipe.predict_proba(Xte)[:, 1]

    cm = confusion_matrix(yte, y_pred)
    report = classification_report(yte, y_pred, digits=4)
    auc = roc_auc_score(yte, y_prob)

    print(cm)
    print(report)
    print("ROC-AUC:", round(auc, 4))

    model_path = MODEL_DIR / "cls_rf.joblib"
    joblib.dump({"pipeline": pipe, "features": feat_cols}, model_path)
    print("Saved:", model_path)

    (MODEL_DIR / "cls_rf.metrics.json").write_text(
        json.dumps({"roc_auc": auc, "confusion_matrix": cm.tolist()}, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

if __name__ == "__main__":
    main()
