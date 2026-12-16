import streamlit as st
from ultralytics import YOLO
from PIL import Image
from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(page_title="Landmine Detection", layout="wide")

st.title("🪖 Landmine Detection — YOLOv8n Demo")
st.warning(
    "⚠️ **Academic demo only.** Not a certified mine-detection system. "
    "Never use this to decide whether an area is safe or to handle objects."
)

MODEL_PATH   = Path("models/best.pt")
DOCS_DIR     = Path("docs/s1")
CLASS_NAMES  = {0: "Surface", 1: "Shallow", 2: "Deep"}
CLASS_COLORS = {0: "#4C9AFF", 1: "#FFB020", 2: "#FF5C5C"}

@st.cache_resource
def load_model():
    return YOLO(str(MODEL_PATH))

if not MODEL_PATH.exists():
    st.error("❌ `models/best.pt` not found. Put your downloaded best.pt in `models/`.")
    st.stop()

model = load_model()

# ══════════════════════════════════════════════════════════
# 1. UPLOAD IMAGE
# ══════════════════════════════════════════════════════════
st.header("1. Upload Image")

col1, col2 = st.columns(2)
with col1:
    uploaded = st.file_uploader("Upload a thermal image", type=["jpg", "jpeg", "png"])
    conf_thresh = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)

if uploaded is not None:
    img = Image.open(uploaded).convert("RGB")
    with col1:
        st.image(img, caption="Input image", use_container_width=True)

    # ── Run prediction ────────────────────────────────────
    r = model.predict(img, conf=conf_thresh, imgsz=352, verbose=False)[0]
    annotated = r.plot()[..., ::-1]

    with col2:
        st.image(annotated, caption="Detection result", use_container_width=True)

    # ── Extract detections ────────────────────────────────
    detections = []
    if r.boxes is not None and len(r.boxes) > 0:
        for box in r.boxes:
            detections.append({
                "class_id": int(box.cls.item()),
                "class":    CLASS_NAMES[int(box.cls.item())],
                "conf":     float(box.conf.item()),
                "x1": float(box.xyxy[0][0]), "y1": float(box.xyxy[0][1]),
                "x2": float(box.xyxy[0][2]), "y2": float(box.xyxy[0][3]),
            })

    df = pd.DataFrame(detections)

    # ══════════════════════════════════════════════════════
    # 2. PREDICTION SUMMARY (class + confidence)
    # ══════════════════════════════════════════════════════
    st.header("2. Prediction Summary")

    if df.empty:
        st.error("🚫 **No landmine detected** above the confidence threshold. "
                 "Try lowering the confidence slider.")
    else:
        # Main predicted class = class with highest total confidence
        main_class = df.groupby("class")["conf"].sum().idxmax()
        main_conf  = df[df["class"] == main_class]["conf"].max()

        st.success(f"✅ **Landmine detected — Class: {main_class}**")

        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted Class", main_class)
        m2.metric("Highest Confidence", f"{main_conf:.2%}")
        m3.metric("Total Detections", len(df))

        # Per-detection table
        st.subheader("All detections")
        show_df = df[["class", "conf", "x1", "y1", "x2", "y2"]].copy()
        show_df["conf"] = show_df["conf"].apply(lambda x: f"{x:.2%}")
        show_df.columns = ["Class", "Confidence", "x1", "y1", "x2", "y2"]
        st.dataframe(show_df, use_container_width=True)

        # ══════════════════════════════════════════════════════
        # 3. PREDICTION GRAPHS
        # ══════════════════════════════════════════════════════
        st.header("3. Prediction Graphs")

        g1, g2 = st.columns(2)

        # (A) Detections per class
        with g1:
            counts = df["class"].value_counts().reindex(
                ["Surface", "Shallow", "Deep"], fill_value=0
            )
            fig, ax = plt.subplots(figsize=(4, 3))
            bars = ax.bar(counts.index, counts.values,
                          color=[CLASS_COLORS[0], CLASS_COLORS[1], CLASS_COLORS[2]])
            for b, v in zip(bars, counts.values):
                ax.text(b.get_x() + b.get_width()/2, v + 0.05,
                        str(int(v)), ha="center", fontsize=11)
            ax.set_ylabel("Count")
            ax.set_title("Detections per class")
            st.pyplot(fig); plt.close(fig)

        # (B) Confidence per detection
        with g2:
            fig, ax = plt.subplots(figsize=(4, 3))
            colors = [CLASS_COLORS[c] for c in df["class_id"]]
            ax.bar(range(len(df)), df["conf"], color=colors)
            ax.set_ylim(0, 1)
            ax.set_xlabel("Detection #"); ax.set_ylabel("Confidence")
            ax.set_title("Confidence per detected box")
            ax.axhline(conf_thresh, color="gray", ls="--", lw=1,
                       label=f"threshold={conf_thresh:.2f}")
            ax.legend(fontsize=8)
            st.pyplot(fig); plt.close(fig)

        # (C) Avg confidence per class
        avg = df.groupby("class")["conf"].mean().reindex(
            ["Surface", "Shallow", "Deep"], fill_value=0
        )
        fig, ax = plt.subplots(figsize=(6, 2.5))
        bars = ax.barh(avg.index, avg.values,
                       color=[CLASS_COLORS[0], CLASS_COLORS[1], CLASS_COLORS[2]])
        for b, v in zip(bars, avg.values):
            ax.text(v + 0.01, b.get_y() + b.get_height()/2,
                    f"{v:.2f}", va="center", fontsize=10)
        ax.set_xlim(0, 1); ax.set_xlabel("Average confidence")
        ax.set_title("Average confidence per class")
        st.pyplot(fig); plt.close(fig)

# ══════════════════════════════════════════════════════════
# 4. MODEL RESULTS
# ══════════════════════════════════════════════════════════
st.header("4. Model Results")

if DOCS_DIR.exists():
    metrics_file = DOCS_DIR / "s1_metrics.json"
    if metrics_file.exists():
        m = json.loads(metrics_file.read_text())
        tm = m.get("test_metrics", {})
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("mAP@0.5",      f"{tm.get('mAP50', 0):.3f}")
        c2.metric("mAP@0.5:0.95", f"{tm.get('mAP50_95', 0):.3f}")
        c3.metric("Precision",    f"{tm.get('precision', 0):.3f}")
        c4.metric("Recall",       f"{tm.get('recall', 0):.3f}")

        pc = tm.get("per_class_mAP50", {})
        if pc:
            fig, ax = plt.subplots(figsize=(6, 3))
            bars = ax.bar(pc.keys(), pc.values(),
                          color=[CLASS_COLORS[0], CLASS_COLORS[1], CLASS_COLORS[2]])
            for b, v in zip(bars, pc.values()):
                ax.text(b.get_x() + b.get_width()/2, v + 0.02,
                        f"{v:.3f}", ha="center", fontsize=10)
            ax.set_ylim(0, 1); ax.set_ylabel("mAP@0.5")
            ax.set_title("Per-class mAP@0.5")
            st.pyplot(fig); plt.close(fig)

    plot_files = {
        "results.png":          "Training curves",
        "confusion_matrix.png": "Confusion matrix",
        "PR_curve.png":         "Precision-Recall curve",
        "F1_curve.png":         "F1 curve",
    }
    cols = st.columns(2)
    shown = 0
    for fname, caption in plot_files.items():
        p = DOCS_DIR / fname
        if p.exists():
            with cols[shown % 2]:
                st.image(str(p), caption=caption, use_container_width=True)
            shown += 1
    if shown == 0:
        st.info("Add plots in `docs/s1/` to show model results here.")
else:
    st.info("Add `docs/s1/` folder to show training results here.")

st.divider()
st.caption(
    "YOLOv8n · 659 thermal images · 3 classes (Surface / Shallow / Deep) · "
    "Test mAP@0.5 = 0.80 (random image-level split)"
)
