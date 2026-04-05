# app/streamlit_app.py
# ─────────────────────────────────────────────────────────────────────────────
# RetinaScan AI — Streamlit Web Application
# Deployable on Hugging Face Spaces (free)
# Features: Upload image → Severity prediction + Grad-CAM + Segmentation mask
# ─────────────────────────────────────────────────────────────────────────────

import os
import sys
import cv2
import numpy as np
import torch
import streamlit as st
from PIL import Image

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from models.architectures import get_model, ResNetWithAttention, NUM_CLASSES
from models.unet import UNet, segment_image
from models.autoencoder import DenoisingAutoencoder, denoise_image
from explainability.gradcam import predict_with_gradcam
from data.preprocessing import GRADE_LABELS

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def process_image_pipeline(raw_image, classifier, unet_model, ae_model,
                           show_denoising, show_segmentation,
                           show_gradcam, threshold, device=DEVICE):
    """Process one retina image and return results dict for display."""
    result = {}
    result["raw_image"] = raw_image
    process_img = raw_image.copy()
    if show_denoising:
        denoised = denoise_image(ae_model, raw_image, device=device)
        process_img = denoised
        result["denoised"] = denoised
    else:
        result["denoised"] = None

    pred_class, probs, overlay, heatmap = predict_with_gradcam(
        classifier, process_img
    )
    result.update({
        "pred_class": int(pred_class),
        "probs": probs,
        "overlay": overlay,
        "heatmap": heatmap,
        "process_image": process_img,
    })

    if show_segmentation:
        seg_mask = segment_image(unet_model, process_img,
                                 device=device, threshold=threshold)
        seg_overlay = process_img.copy()
        seg_overlay[seg_mask > 127] = [255, 80, 80]
        seg_blended = cv2.addWeighted(process_img, 0.65, seg_overlay, 0.35, 0)
        result["seg_blended"] = seg_blended
    else:
        result["seg_blended"] = None

    return result


# ══════════════════════════════════════════════════════════════════════════════
# Page Configuration
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title  = "RetinaScan AI",
    page_icon   = "👁️",
    layout      = "wide",
    initial_sidebar_state = "expanded"
)

# ══════════════════════════════════════════════════════════════════════════════
# Custom CSS
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1E3A5F;
        text-align: center;
        padding: 1rem 0;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #555;
        text-align: center;
        margin-bottom: 2rem;
    }
    .grade-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
        margin: 1rem 0;
    }
    .grade-title {
        font-size: 2rem;
        font-weight: 800;
    }
    .confidence-bar {
        background-color: #f0f2f6;
        border-radius: 8px;
        padding: 0.5rem;
        margin: 0.3rem 0;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffc107;
        border-radius: 8px;
        padding: 1rem;
        margin: 1rem 0;
    }
    .metric-card {
        background: white;
        border: 1px solid #e0e0e0;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# Model Loading (cached — loads only once)
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_resource
def load_classifier(ckpt_path: str = "checkpoints/resnet_attention_adam.pth"):
    model = get_model("resnet_attention", pretrained=False).to(DEVICE)
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=DEVICE)
        model.load_state_dict(ckpt["model_state"])
        st.success(f"✓ Classifier loaded from {ckpt_path}")
    else:
        st.warning("⚠️ No checkpoint found. Using untrained model (for demo).")
    model.eval()
    return model


@st.cache_resource
def load_unet(ckpt_path: str = "checkpoints/unet.pth"):
    model = UNet(in_channels=3, num_classes=1).to(DEVICE)
    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
    model.eval()
    return model


@st.cache_resource
def load_autoencoder(ckpt_path: str = "checkpoints/autoencoder.pth"):
    model = DenoisingAutoencoder().to(DEVICE)
    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
    model.eval()
    return model


# ══════════════════════════════════════════════════════════════════════════════
# Sidebar
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.image("https://img.icons8.com/color/96/000000/retina-scan.png", width=80)
    st.title("RetinaScan AI")
    st.markdown("---")

    st.header("⚙️ Settings")
    show_denoising = st.checkbox("Apply Denoising Autoencoder", value=True,
                                  help="Pre-process image with denoising AE before classification")
    show_segmentation = st.checkbox("Show Lesion Segmentation (U-Net)", value=True,
                                     help="Overlay predicted lesion regions")
    show_gradcam = st.checkbox("Show Grad-CAM Heatmap", value=True,
                                help="Highlight regions the CNN focuses on")
    threshold = st.slider("Segmentation Threshold", 0.1, 0.9, 0.5, 0.05)

    st.markdown("---")
    st.header("📊 About")
    st.markdown("""
    **RetinaScan AI** detects Diabetic Retinopathy severity from retinal fundus images.

    **DR Grades:**
    - 🟢 **0** — No DR
    - 🟡 **1** — Mild
    - 🟠 **2** — Moderate
    - 🔴 **3** — Severe
    - 🔴 **4** — Proliferative

    **Disclaimer:** This tool is for educational/screening purposes only. Not a substitute for medical diagnosis.
    """)

    st.markdown("---")
    st.caption("Built with PyTorch, Streamlit | Manipal University Jaipur")


# ══════════════════════════════════════════════════════════════════════════════
# Main App
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="main-header">👁️ RetinaScan AI</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Early Detection of Diabetic Retinopathy using CNN + Attention + U-Net</div>',
            unsafe_allow_html=True)

# ── Upload Section ────────────────────────────────────────────────────────────
st.markdown("### 📤 Upload Retinal Fundus Image")
uploaded_files = st.file_uploader(
    "Choose one or more retinal fundus images (JPG/PNG)",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True,
    help="Upload retinal fundus images for DR screening"
)

dataset_dir = st.text_input(
    "Or enter local dataset folder path (optional)",
    value=""
)

image_paths = []
raw_file_objects = []

if dataset_dir:
    if os.path.isdir(dataset_dir):
        image_files = [os.path.join(dataset_dir, f)
                       for f in os.listdir(dataset_dir)
                       if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        image_paths.extend(sorted(image_files))
    else:
        st.warning("Provided dataset folder path is invalid. Please check the path.")

if uploaded_files:
    raw_file_objects.extend(uploaded_files)

if not raw_file_objects and not image_paths:
    st.info("👆 Upload one or more images, provide a dataset directory, or use samples below.")
    sample_dir = "app/sample_images"
    if os.path.exists(sample_dir):
        samples = [f for f in os.listdir(sample_dir)
                   if f.lower().endswith((".jpg", ".png"))][:4]
        if samples:
            cols = st.columns(len(samples))
            for col, name in zip(cols, samples):
                with col:
                    img = Image.open(os.path.join(sample_dir, name))
                    st.image(img, caption=name, use_column_width=True)
                    if st.button(f"Use {name}", key=name):
                        image_paths.append(os.path.join(sample_dir, name))
    st.stop()

# ══════════════════════════════════════════════════════════════════════════════
# Process Uploaded Image(s)
# ══════════════════════════════════════════════════════════════════════════════
with st.spinner("Loading models..."):
    classifier   = load_classifier()
    unet_model   = load_unet()
    ae_model     = load_autoencoder()

# Convert uploaded file(s) and/or dataset folder to numpy arrays
items = []

for img_path in image_paths:
    img = cv2.imread(img_path)
    if img is None:
        continue
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    items.append({"name": os.path.basename(img_path), "image": img})

for uploaded_file in raw_file_objects:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if img is None:
        continue
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    items.append({"name": uploaded_file.name, "image": img})

if len(items) == 0:
    st.warning("No valid images found for processing.")
    st.stop()

if len(items) > 1:
    st.markdown("---")
    st.markdown("### 📦 Batch Analysis Results")
    batch_records = []

    for entry in items:
        res = process_image_pipeline(entry["image"], classifier, unet_model,
                                    ae_model, show_denoising,
                                    show_segmentation, show_gradcam,
                                    threshold)

        batch_records.append({
            "file": entry["name"],
            "grade": res["pred_class"],
            "label": GRADE_LABELS[res["pred_class"]],
            "confidence": float(res["probs"][res["pred_class"]])
        })

    import pandas as pd
    df_batch = pd.DataFrame(batch_records)
    df_batch["confidence"] = df_batch["confidence"].map("{:.2%}".format)
    st.dataframe(df_batch)

    st.markdown("#### Sample image previews (first 4)")
    for entry, res in zip(items[:4], batch_records[:4]):
        with st.expander(f"{entry['name']} — Grade {res['grade']} ({res['label']})"):
            st.image(entry["image"], caption=entry["name"], use_column_width=True)
            st.write(f"Confidence: {res['confidence']}")

    st.info("Batch processing complete. Showing detailed results for the first image below.")

# Single image mode (or first image in batch)
raw_image = items[0]["image"]

result = process_image_pipeline(raw_image, classifier, unet_model, ae_model,
                                 show_denoising, show_segmentation,
                                 show_gradcam, threshold)

st.markdown("---")
st.markdown("### 🔬 Analysis Results")

# ── Step 1: Display Original ──────────────────────────────────────────────────
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown("**Original Image**")
    st.image(result["raw_image"], use_column_width=True)

# ── Step 2: Denoising ─────────────────────────────────────────────────────────
if show_denoising:
    with col2:
        st.markdown("**Denoised (Autoencoder)**")
        st.image(result["denoised"], use_column_width=True)
else:
    with col2:
        st.markdown("**Denoised (Autoencoder)**")
        st.info("Denoising disabled")

# ── Step 3: Grad-CAM + Classification ────────────────────────────────────────
if show_gradcam:
    with col3:
        st.markdown("**Grad-CAM Heatmap**")
        st.image(result["overlay"], use_column_width=True)
        st.caption("Red = high attention region")
else:
    with col3:
        st.markdown("**Grad-CAM Heatmap**")
        st.info("Grad-CAM disabled")

# ── Step 4: U-Net Segmentation ────────────────────────────────────────────────
if show_segmentation and result["seg_blended"] is not None:
    with col4:
        st.markdown("**Lesion Segmentation (U-Net)**")
        st.image(result["seg_blended"], use_column_width=True)
        st.caption("Red = predicted lesion regions")
else:
    with col4:
        st.markdown("**Lesion Segmentation (U-Net)**")
        st.info("Segmentation disabled")

# ══════════════════════════════════════════════════════════════════════════════
# Prediction Card
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("---")

# Grade severity colour mapping
grade_colors = {0: "#2ECC71", 1: "#F1C40F", 2: "#E67E22", 3: "#E74C3C", 4: "#8E44AD"}
pred_class = result["pred_class"]
probs = result["probs"]
grade_color  = grade_colors[pred_class]
grade_label  = GRADE_LABELS[pred_class]
confidence   = float(probs[pred_class])

c1, c2 = st.columns([1, 2])
with c1:
    st.markdown(f"""
    <div style="background: linear-gradient(135deg, {grade_color}aa, {grade_color});
                color: white; border-radius: 16px; padding: 2rem; text-align: center;">
        <div style="font-size: 3rem;">{'🟢' if pred_class == 0 else '🔴'}</div>
        <div style="font-size: 1.8rem; font-weight: 800; margin: 0.5rem 0;">
            Grade {pred_class}
        </div>
        <div style="font-size: 1.3rem;">{grade_label}</div>
        <div style="font-size: 1.1rem; opacity: 0.9; margin-top: 0.5rem;">
            Confidence: {confidence:.1%}
        </div>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown("**Confidence Scores per Grade:**")
    for grade_idx, (label, prob) in enumerate(
            zip(GRADE_LABELS.values(), probs)):
        bar_color = grade_colors[grade_idx]
        is_pred   = grade_idx == pred_class
        st.markdown(f"""
        <div style="display: flex; align-items: center; margin: 4px 0;">
            <span style="width: 160px; font-weight: {'700' if is_pred else '400'};">
                Grade {grade_idx}: {label}
            </span>
            <div style="flex: 1; background: #f0f0f0; border-radius: 6px;
                        height: 22px; margin: 0 8px; overflow: hidden;">
                <div style="width: {prob*100:.1f}%; background: {bar_color};
                            height: 100%; border-radius: 6px;
                            transition: width 0.3s;"></div>
            </div>
            <span style="width: 55px; text-align: right;
                         font-weight: {'700' if is_pred else '400'};">
                {prob:.1%}
            </span>
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# Clinical Recommendation
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("---")
recommendations = {
    0: ("✅ No signs of Diabetic Retinopathy detected.",
        "Continue regular annual screenings. Maintain blood sugar control.",
        "#d4edda", "#155724"),
    1: ("⚠️ Mild Diabetic Retinopathy detected.",
        "Consult an ophthalmologist within 12 months. Review glycemic control.",
        "#fff3cd", "#856404"),
    2: ("⚠️ Moderate Diabetic Retinopathy detected.",
        "Ophthalmologist referral within 3–6 months. Strict diabetes management required.",
        "#fff3cd", "#856404"),
    3: ("🚨 Severe Diabetic Retinopathy detected.",
        "Urgent ophthalmologist referral within 1 month. Immediate treatment may be needed.",
        "#f8d7da", "#721c24"),
    4: ("🚨 Proliferative Diabetic Retinopathy detected.",
        "Immediate ophthalmologist consultation required. Risk of vision loss is high.",
        "#f8d7da", "#721c24"),
}

title, advice, bg, fg = recommendations[pred_class]
st.markdown(f"""
<div style="background: {bg}; color: {fg}; border-radius: 10px;
            padding: 1.2rem 1.5rem; margin: 0.5rem 0;">
    <strong style="font-size: 1.1rem;">{title}</strong><br>
    <span style="font-size: 0.95rem;">{advice}</span>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div style="background: #e8f4f8; border-radius: 8px; padding: 0.8rem 1rem;
            font-size: 0.85rem; color: #555; margin-top: 1rem;">
    ⚕️ <strong>Medical Disclaimer:</strong> RetinaScan AI is a decision-support tool
    intended for screening purposes only. All results must be reviewed and confirmed
    by a qualified ophthalmologist. Do not use this tool as a substitute for
    professional medical diagnosis or treatment.
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# Download Results
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown("### 💾 Export Results")

report_text = f"""
RetinaScan AI — Analysis Report
================================
Predicted Grade : {pred_class} — {grade_label}
Confidence      : {confidence:.2%}

Confidence Breakdown:
{chr(10).join([f"  Grade {i} ({GRADE_LABELS[i]}): {p:.2%}" for i, p in enumerate(probs)])}

Clinical Recommendation:
{recommendations[pred_class][1]}

DISCLAIMER: For educational/screening purposes only.
Final diagnosis must be made by a qualified ophthalmologist.
"""

st.download_button(
    label     = "📄 Download Report (TXT)",
    data      = report_text,
    file_name = "retinascan_report.txt",
    mime      = "text/plain"
)
