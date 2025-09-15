from pathlib import Path
import json
import math
import joblib
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# نشتغل على الميزات الكاملة لكل ملف (من build_features.py)
FEAT = Path("data/processed/features_fullfile.csv")
MODEL_DIR = Path("models"); MODEL_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_COLS = [
    "mean","std","rms","pp","skew","kurt",
    "spec_centroid","spec_bw","dom_freq","band_1_3k",
    "crest_factor","impulse_factor","shape_factor",
]

def main():
    df = pd.read_csv(FEAT)

    # اختاري الأعمدة المتوفرة فقط
    feat_cols = [c for c in FEATURE_COLS if c in df.columns]
    if not feat_cols:
        raise SystemExit("No feature columns found!")

    X = df[feat_cols]
    y = df["RUL"].astype(float)   # RUL لدينا بين 0..1 حسب البناء
    groups = df["group"]          # منع تسريب بين مجموعات الاختبار (1st/2nd/3rd_test)

    # تقسيم 70/30 مع احترام المجموعات
    gss = GroupShuffleSplit(n_splits=1, train_size=0.7, random_state=42)
    tr_idx, te_idx = next(gss.split(X, y, groups))
    Xtr, Xte = X.iloc[tr_idx], X.iloc[te_idx]
    ytr, yte = y.iloc[tr_idx], y.iloc[te_idx]

    # RF لا يحتاج تطبيع؛ نفعّل كل الأنوية
    rf = RandomForestRegressor(n_estimators=500, random_state=42, n_jobs=-1)
    rf.fit(Xtr, ytr)

    ypr = rf.predict(Xte)

    mae  = mean_absolute_error(yte, ypr)
    rmse = math.sqrt(mean_squared_error(yte, ypr))
    r2   = r2_score(yte, ypr)

    print(f"MAE : {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R^2 : {r2:.4f}")

    # احفظ النموذج مع أسماء الأعمدة لمرحلة inference
    model_path = MODEL_DIR / "rul_rf.joblib"
    joblib.dump({"model": rf, "features": feat_cols}, model_path)
    print("Saved:", model_path)

    # احفظ المقاييس
    (MODEL_DIR / "rul_rf.metrics.json").write_text(
        json.dumps({"mae": mae, "rmse": rmse, "r2": r2}, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

if __name__ == "__main__":
    main()
