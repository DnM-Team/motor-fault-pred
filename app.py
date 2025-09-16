import sys, tempfile
from pathlib import Path
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from scipy import signal

# نضيف مجلد src للمسار عشان الاستيراد يشتغل عند التشغيل من الجذر
ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT / "src"))

from src.inference.predict import predict_one
from src.data.make_dataset import read_signal_file

st.set_page_config(page_title="Motor Fault Prediction", page_icon="⚙️", layout="wide")

# ====================== Sidebar ======================
st.sidebar.title("الإعدادات")
fs = st.sidebar.number_input("تردد العينة (Hz)", min_value=1000, max_value=200_000, value=20_000, step=1000)
st.sidebar.markdown("---")
st.sidebar.markdown("**خيارات الإدخال**")
mode = st.sidebar.radio("مصدر الإشارة", ["رفع ملف", "مسار محلي"], index=0)
st.sidebar.caption("الصيغ المدعومة: ملفات IMS بدون امتداد / .txt / .csv / .mat")

st.title("⚙️ التنبؤ بحالة المحمل وتقدير العمر المتبقي (RUL)")

# ====================== Helpers ======================
def _predict_and_plot(path: Path, fs: int):
    # تنبؤ
    out = predict_one(path, fs=fs)

    # قراءة الإشارة للعرض
    x = read_signal_file(path)
    n = len(x)

    # تقليل النقاط للرسم لو الإشارة طويلة
    max_pts = 5000
    if n > max_pts:
        idx = np.linspace(0, n - 1, max_pts).astype(int)
        x_plot = x[idx]
        t_plot = idx / fs
    else:
        x_plot = x
        t_plot = np.arange(n) / fs

    # PSD عبر Welch
    nper = min(1024, max(128, len(x)//10))
    f, Pxx = signal.welch(x, fs=fs, nperseg=nper)

    # ===== KPIs =====
    col1, col2, col3 = st.columns(3)
    label_txt = "🟢 Healthy" if out["label_bin"] == 0 else "🔴 Fault"
    fault_prob = out["fault_prob"]
    rul = out["RUL_est_norm"]

    col1.metric("الحالة", label_txt)
    col2.metric("احتمال العطل", f"{fault_prob:.3f}" if fault_prob is not None else "N/A")
    col3.metric("RUL (0..1)", f"{rul:.3f}")

    # ===== Gauge للرول (0 سيّئ، 1 ممتاز)
    with st.expander("Gauge RUL", expanded=False):
        gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=float(rul),
            gauge={"axis": {"range": [0, 1]},
                   "bar": {"thickness": 0.3},
                   "steps": [
                       {"range": [0, 0.3], "color": "#ffcccc"},
                       {"range": [0.3, 0.7], "color": "#fff4cc"},
                       {"range": [0.7, 1.0], "color": "#ccffcc"},
                   ]},
            domain={"x": [0, 1], "y": [0, 1]},
            title={"text": "RUL (Normalized)"}
        ))
        st.plotly_chart(gauge, use_container_width=True)

    # ===== الرسوم =====
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("الإشارة (الزمن)")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=t_plot, y=x_plot, mode="lines", name="signal"))
        fig.update_layout(xaxis_title="الزمن (s)", yaxis_title="الإزاحة/السرعة (الوحدة)", height=350)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.subheader("الطيف (Welch PSD)")
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=f, y=Pxx, mode="lines", name="PSD"))
        fig2.update_layout(xaxis_title="التردد (Hz)", yaxis_title="كثافة القدرة", height=350)
        st.plotly_chart(fig2, use_container_width=True)

    # تفاصيل الميزات المستخدمة
    with st.expander("الأعمدة المستخدمة للتنبؤ", expanded=False):
        st.write({"clf_cols": out["used_features_cls"], "rul_cols": out["used_features_rul"]})

    return out

# ====================== Inputs & Actions ======================
uploaded_tmp = None
selected_path = None

if mode == "رفع ملف":
    f = st.file_uploader("ارفع ملف الإشارة", type=None)
    if f is not None:
        # نحفظ مؤقتًا على القرص
        tmpdir = Path(tempfile.mkdtemp())
        uploaded_tmp = tmpdir / f.name
        uploaded_tmp.write_bytes(f.read())
        selected_path = uploaded_tmp
        st.success(f"تم حفظ الملف مؤقتًا: {uploaded_tmp}")
else:
    p = st.text_input("اكتب المسار المحلي لملف الإشارة", value="")
    if p:
        selected_path = Path(p)
        if not selected_path.exists():
            st.error("المسار غير موجود")

run = st.button("تشغيل التنبؤ", type="primary", disabled=(selected_path is None))
if run and selected_path is not None and selected_path.exists():
    with st.spinner("جارٍ الحساب..."):
        try:
            out = _predict_and_plot(selected_path, fs)
            st.success("تم!")
        except Exception as e:
            st.error(f"حدث خطأ أثناء التنبؤ: {e}")
elif run and selected_path is not None and not selected_path.exists():
    st.error("المسار المحدد غير موجود.")
