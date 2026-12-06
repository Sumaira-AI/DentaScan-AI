"""DentaScan AI - Streamlit edition. Run with:  streamlit run app.py"""
import io
import uuid
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

import core

MODEL_PATH = Path(__file__).resolve().parent / "models" / "best.pt"
MAX_MB = 25
DISPLAY_MAX_W = 2000

st.set_page_config(page_title="DentaScan AI", page_icon="🦷", layout="wide")


@st.cache_resource(show_spinner="Loading AI model...")
def load_model():
    from ultralytics import YOLO  # imported here so the page can show a clear error first
    return YOLO(str(MODEL_PATH))


if not MODEL_PATH.exists():
    st.error("Model file not found. Put your trained weights at `models/best.pt` and restart the app.")
    st.stop()
model = load_model()

# ----------------------------- sidebar -----------------------------
with st.sidebar:
    st.title("🦷 DentaScan AI")
    st.caption("Panoramic X-ray decision support")

    st.subheader("Patient details")
    p_name = st.text_input("Patient name")
    p_id = st.text_input("Patient ID")
    c1, c2 = st.columns(2)
    p_age = c1.text_input("Age")
    p_gender = c2.selectbox("Gender", ["", "Female", "Male", "Other"], format_func=lambda x: x or "Not specified")

    st.subheader("Detection sensitivity")
    mode_label = st.radio("Mode", ["Smart clinical", "Manual"], horizontal=True, label_visibility="collapsed")
    mode = "smart" if mode_label == "Smart clinical" else "manual"
    if mode == "smart":
        st.caption("Each condition uses its own tuned minimum confidence:")
        for n in core.CLASS_ORDER:
            st.write(f"{core.meta(n)['icon']} {n}: ≥ {round(core.meta(n)['threshold'] * 100)}%")
        thr = 0.40
    else:
        thr = st.slider("Minimum confidence", 0.15, 0.85, 0.40, 0.01, format="%.2f")
        st.caption("Replaces all class thresholds. Uses stored detections, so the model does not run again.")

    st.subheader("Show on image")
    hidden = []
    for n in core.CLASS_ORDER:
        if not st.checkbox(f"{core.meta(n)['icon']} {n}", value=True, key=f"show_{n}"):
            hidden.append(n)
    show_labels = st.checkbox("Condition names", value=True)
    show_conf = st.checkbox("Confidence scores", value=True)

# ----------------------------- main -----------------------------
st.header("OPG X-ray analysis")
up = st.file_uploader("Upload an OPG X-ray (JPG, JPEG, PNG or WEBP)", type=["jpg", "jpeg", "png", "webp"])

if up is not None and st.session_state.get("file_id") != up.file_id:
    for k in ("dets", "image", "scan_id", "created", "pdf"):
        st.session_state.pop(k, None)
    st.session_state["file_id"] = up.file_id

if up is None:
    st.info("Upload an OPG image to begin.")
    st.stop()

if up.size > MAX_MB * 1024 * 1024:
    st.error(f"File is larger than {MAX_MB} MB.")
    st.stop()

if "dets" not in st.session_state:
    st.image(up, caption="Uploaded scan", use_container_width=True)
    if st.button("Analyze OPG", type="primary"):
        try:
            img = core.to_rgb(ImageOps.exif_transpose(Image.open(io.BytesIO(up.getvalue()))))
        except Exception:
            st.error("The file could not be read as an image.")
            st.stop()
        if max(img.size) > 4096:
            img.thumbnail((4096, 4096), Image.LANCZOS)
        with st.spinner("Reading the scan at 1024 px..."):
            st.session_state["dets"] = core.detect(model, img)
        st.session_state.update(image=img, scan_id=uuid.uuid4().hex, created=datetime.now().astimezone())
        st.rerun()
    st.stop()

# ----------------------------- results -----------------------------
img, all_dets = st.session_state["image"], st.session_state["dets"]
passing = core.select(all_dets, mode, thr)
shown = core.select(all_dets, mode, thr, hidden)

view = st.radio("View", ["AI annotated", "Original", "Side by side"], horizontal=True)


def for_display(im):
    if im.width > DISPLAY_MAX_W:
        im = im.resize((DISPLAY_MAX_W, round(im.height * DISPLAY_MAX_W / im.width)), Image.LANCZOS)
    return im


annotated = core.annotate(img, shown, show_labels, show_conf)
if view == "AI annotated":
    st.image(for_display(annotated), use_container_width=True)
elif view == "Original":
    st.image(for_display(img), use_container_width=True)
else:
    a, b = st.columns(2)
    a.image(for_display(img), caption="Original", use_container_width=True)
    b.image(for_display(annotated), caption="AI annotated", use_container_width=True)

mode_text = "Smart clinical thresholds" if mode == "smart" else f"Manual threshold {round(thr * 100)}%"
if not passing:
    st.success("✅ No Dental Pathologies Detected (Healthy Scan)")
else:
    st.subheader(f"{len(passing)} finding{'s' if len(passing) != 1 else ''} detected")
st.caption(mode_text)

cols = st.columns(len(core.CLASS_ORDER))
for col, n in zip(cols, core.CLASS_ORDER):
    col.metric(f"{core.meta(n)['icon']} {n}", sum(d["class_name"] == n for d in passing))

st.subheader("Findings")
if shown:
    st.dataframe(
        pd.DataFrame([{"#": i, "Condition": d["class_name"], "Anatomical quadrant": d["quadrant_label"],
                       "Confidence %": round(d["confidence"] * 100, 1)} for i, d in enumerate(shown, 1)]),
        hide_index=True, use_container_width=True,
    )
else:
    st.write("No findings passed the current threshold." if not passing else "All findings are hidden by the class filter.")

st.subheader("Preliminary dental finding summary")
if passing and not shown:
    st.write("All findings are currently hidden by the class filter. Re-enable a condition to see its summary.")
else:
    summary = core.summarize(shown)
    st.write(summary["paragraph"])
    for g in summary["groups"]:
        st.markdown(f"**{g['label']}**: {g['count']} finding{'s' if g['count'] != 1 else ''} in {', '.join(g['quadrants'])}")
        st.caption(g["note"])

st.warning("**Medical disclaimer.** " + core.DISCLAIMER)

# ----------------------------- exports -----------------------------
st.subheader("Export")
d1, d2, d3 = st.columns(3)
png = io.BytesIO()
annotated.save(png, "PNG")
d1.download_button("Download annotated X-ray (PNG)", png.getvalue(),
                   file_name=f"DentaScan_annotated_{st.session_state['scan_id'][:8]}.png", mime="image/png")

if d2.button("Prepare PDF report"):
    with st.spinner("Generating report..."):
        st.session_state["pdf"] = core.build_pdf(
            {"name": p_name, "pid": p_id, "age": p_age, "gender": p_gender},
            st.session_state["scan_id"], st.session_state["created"], img, shown, mode, thr,
            hidden_count=len(passing) - len(shown),
        )
if "pdf" in st.session_state:
    d3.download_button("Download diagnostic PDF report", st.session_state["pdf"],
                       file_name=f"DentaScan_Report_{st.session_state['scan_id'][:8]}.pdf", mime="application/pdf", type="primary")
    d3.caption("Click 'Prepare PDF report' again after changing patient details or filters.")

if st.button("Analyze a different scan"):
    for k in ("dets", "image", "scan_id", "created", "pdf", "file_id"):
        st.session_state.pop(k, None)
    st.rerun()
