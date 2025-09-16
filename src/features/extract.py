# src/features/extract.py
import numpy as np
from scipy import signal, stats

def extract_features(x, fs=20000):
    x = np.asarray(x, dtype=float)
    feats = {}

    # ===== نطاق الزمن =====
    feats["mean"] = float(np.mean(x))
    feats["std"]  = float(np.std(x))
    feats["rms"]  = float(np.sqrt(np.mean(x**2)))
    feats["pp"]   = float(np.max(x) - np.min(x))
    feats["skew"] = float(stats.skew(x))
    feats["kurt"] = float(stats.kurtosis(x, fisher=False))

    # ===== نطاق التردد (Welch) — أسرع =====
    # نجعل nperseg صغيراً تلقائياً ليسرّع الحساب ويعمل على مقاطع قصيرة
    nper = int(min(512, max(64, len(x))))
    f, Pxx = signal.welch(x, fs=fs, nperseg=nper)
    Pxx = np.maximum(Pxx, 1e-12)

    spec_centroid = float(np.sum(f * Pxx) / np.sum(Pxx))
    spec_bw = float(np.sqrt(np.sum(((f - spec_centroid) ** 2) * Pxx) / np.sum(Pxx)))
    dom_freq = float(f[np.argmax(Pxx)])

    # نطاق طيفي مثالي للمحامل (اضبطيه حسب fs)
    lo, hi = 1000.0, 3000.0
    mask = (f >= lo) & (f <= hi)
    band_1_3k = float(np.trapz(Pxx[mask], f[mask])) if mask.any() else 0.0

    feats.update({
        "spec_centroid": spec_centroid,
        "spec_bw": spec_bw,
        "dom_freq": dom_freq,
        "band_1_3k": band_1_3k,
    })

    # ===== عوامل الحالة =====
    feats["crest_factor"]   = float(np.max(np.abs(x)) / (feats["rms"] + 1e-12))
    feats["impulse_factor"] = float(np.max(np.abs(x)) / (np.mean(np.abs(x)) + 1e-12))
    feats["shape_factor"]   = float((feats["rms"] + 1e-12) / (np.mean(np.abs(x)) + 1e-12))
    return feats


