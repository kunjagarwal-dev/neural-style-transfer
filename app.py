import io
from pathlib import Path

import streamlit as st
import torch
from PIL import Image

from src.image_utils import pil_to_tensor, tensor_to_pil
from src.style_transfer import run_style_transfer
from src.vgg import VGGFeatures

STYLE_DIR = Path("data/style")
device = "cuda" if torch.cuda.is_available() else "cpu"

st.set_page_config(page_title="Neural Style Transfer", layout="wide")


@st.cache_resource
def get_extractor():
    return VGGFeatures().to(device)


st.title("Neural Style Transfer")
st.write("Repaint a photo in the style of a painting. Each image is optimised from "
         "scratch with a pretrained VGG19, so it takes a while.")

# ---- Sidebar controls ----
style_files = {p.stem: p for p in sorted(STYLE_DIR.glob("*.jpg"))}
with st.sidebar:
    st.header("Settings")
    style_name = st.selectbox("Style", list(style_files) if style_files else ["(none found)"])
    style_upload = st.file_uploader("...or upload your own style", type=["jpg", "jpeg", "png"])

    style_weight = st.select_slider("Style strength", options=[1e3, 3e3, 1e4, 3e4, 1e5],
                                    value=1e4, format_func=lambda v: f"{v:.0e}")
    tv_weight = st.slider("Smoothing (total variation)", 0, 300, 100, step=10)
    size = st.select_slider("Image size (longer side)", options=[256, 384, 512],
                            value=384 if device == "cuda" else 256)
    steps = st.slider("Steps", 50, 500, 500 if device == "cuda" else 100, step=50)

    if device == "cpu":
        st.warning("No GPU found, so this will be slow. Use a small size and fewer steps.")
    st.caption("Tip: busy photos need a stronger style weight than plain ones. "
               "Very high values over-smooth.")

# ---- Inputs ----
content_file = st.file_uploader("Choose a photo", type=["jpg", "jpeg", "png"])
if content_file is None:
    st.info("Upload a photo to begin.")
    st.stop()

if style_upload is not None:
    style_img = Image.open(style_upload)
    style_label = style_upload.name
elif style_files:
    style_img = Image.open(style_files[style_name])
    style_label = style_name
else:
    st.error("No style images found in data/style/. Upload one in the sidebar.")
    st.stop()

content_img = Image.open(content_file)

key = (content_file.name, style_label, style_weight, tv_weight, size, steps)

col1, col2 = st.columns(2)
col1.image(content_img.convert("RGB"), caption="Photo", use_container_width=True)
col2.image(style_img.convert("RGB"), caption=f"Style: {style_label}", use_container_width=True)

if st.button("Stylise", type="primary"):
    progress = st.progress(0.0, text="Starting...")

    def on_step(i, n):
        progress.progress(i / n, text=f"Step {i} / {n}")

    content = pil_to_tensor(content_img, size, device)
    style = pil_to_tensor(style_img, size, device)
    out, _ = run_style_transfer(get_extractor(), content, style, steps=steps,
                                style_weight=style_weight, tv_weight=tv_weight,
                                log_every=0, callback=on_step)
    progress.empty()

    buf = io.BytesIO()
    tensor_to_pil(out).save(buf, format="PNG")
    st.session_state["result"] = buf.getvalue()
    st.session_state["result_key"] = key

if st.session_state.get("result_key") == key:
    st.subheader("Result")
    st.image(st.session_state["result"], use_container_width=True)
    st.download_button("Download PNG", st.session_state["result"],
                       file_name="stylised.png", mime="image/png")