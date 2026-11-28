import streamlit as st
import pandas as pd
import plotly.express as px

from pathlib import Path
from PIL import Image, ImageOps
from io import BytesIO
from datetime import datetime, timezone
import hashlib
import base64
import time
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as PDFImage
from utils.prediction import load_class_names

from utils.prediction import (
    predict_disease,
    load_metadata,
    format_class_name
)

from utils.gradcam import (
    generate_gradcam,
    create_overlay,
    colorize_heatmap
)


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AgroVision AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
SAMPLE_DIR = BASE_DIR / "sample_images"

metadata = load_metadata()
metrics = metadata["selected_model_metrics"]


# ==========================================
# DISEASE KNOWLEDGE BASE & REPORTS
# ==========================================
EXT = "https://extension.umn.edu/agriculture/specialty-crops/vegetable-farming/disease-management/"
EARLY = {
    "type": "Fungal disease",
    "symptoms": "Dark brown spots, often with concentric rings, and yellowing around affected tissue; older leaves are commonly affected first.",
    "actions": ["Water near the soil rather than wetting foliage.", "Improve spacing and airflow; remove affected debris and clean tools.", "Rotate crops away from susceptible hosts."],
    "source": EXT + "early-blight-in-tomato-and-potato"
}
LATE = {
    "type": "Oomycete disease",
    "symptoms": "Irregular water-soaked patches may turn brown; pale growth can appear in humid conditions. Disease can spread rapidly.",
    "actions": ["Seek prompt confirmation from a local agricultural officer.", "Avoid moving suspect plant material and avoid wetting foliage.", "Use healthy planting material and follow locally approved disease management guidance."],
    "source": EXT + "late-blight"
}
HEALTHY = {
    "type": "Healthy class",
    "symptoms": "No disease from the supported classes is indicated by this prediction. Other problems may still be present.",
    "actions": ["Inspect plants regularly for changes.", "Maintain suitable watering, nutrition and airflow.", "Seek expert advice if symptoms appear."],
    "source": ""
}
DISEASE_LIBRARY = {
    "Pepper,_bell___Bacterial_spot": {
        "type": "Bacterial disease",
        "symptoms": "Small brown leaf spots; spotting may also occur on stems or fruit.",
        "actions": ["Use healthy seed or transplants.", "Limit splashing water and handling wet foliage.", "Clean tools and consider resistant varieties and crop rotation."],
        "source": EXT + "bacterial-spot-of-tomato-and-pepper"
    },
    "Pepper,_bell___healthy": HEALTHY,
    "Potato___Early_blight": EARLY,
    "Potato___Late_blight": LATE,
    "Potato___healthy": HEALTHY,
    "Tomato___Early_blight": EARLY,
    "Tomato___Late_blight": LATE,
    "Tomato___Leaf_Mold": {
        "type": "Fungal disease",
        "symptoms": "Pale yellow patches on upper leaf surfaces with olive-brown velvety growth underneath, especially in humid conditions.",
        "actions": ["Improve ventilation and reduce humidity.", "Keep leaves dry and maintain adequate plant spacing.", "Remove affected crop debris and clean greenhouse equipment."],
        "source": EXT + "tomato-leaf-mold"
    },
    "Tomato___Septoria_leaf_spot": {
        "type": "Fungal disease",
        "symptoms": "Numerous small spots with dark margins and lighter centers, often beginning on lower leaves.",
        "actions": ["Reduce soil splash with mulch and water at the base.", "Improve airflow and remove affected lower foliage where appropriate.", "Clean tools and remove diseased debris."],
        "source": "https://extension.umn.edu/garden-and-home/yard-and-garden/gardening-in-minnesota/yard-and-garden-problems/tomato-leaf-spot-diseases"
    },
    "Tomato___healthy": HEALTHY
}
LIMITATION = ("Educational decision-support prototype. Predictions are limited to 10 trained classes; "
              "confidence is an uncalibrated model score, not diagnostic certainty. "
              "Confirm suspected disease with a local agricultural specialist before treatment. "
              "Grad-CAM does not measure severity or identify exact lesions.")


def show_guidance(class_name):
    info = DISEASE_LIBRARY[class_name]
    st.caption(info["type"])
    st.markdown("**Typical signs**")
    st.write(info["symptoms"])
    st.markdown("**Treatment & prevention recommendations**")
    for action in info["actions"]:
        st.markdown(f"- {action}")
    if info["source"]:
        st.markdown(f"[Reference: University of Minnesota Extension]({info['source']})")
    st.caption("Local conditions and crop regulations differ. Confirm the diagnosis before applying any treatment.")


def make_pdf(analysis):
    result = analysis["result"]
    info = DISEASE_LIBRARY[result["class_name"]]
    buffer = BytesIO()
    styles = getSampleStyleSheet()
    styles["Title"].textColor = colors.HexColor("#14532d")
    styles["Heading2"].textColor = colors.HexColor("#14532d")
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=40, leftMargin=40,
                            topMargin=35, bottomMargin=35, title="AgroVision AI - Leaf Analysis")
    story = []
    def para(text, style="BodyText"):
        story.append(Paragraph(escape(str(text)), styles[style]))
    def image_cell(array):
        b = BytesIO()
        Image.fromarray(array).save(b, format="PNG")
        b.seek(0)
        return PDFImage(b, width=135, height=135)
    para("AgroVision AI", "Title")
    para("Plant leaf analysis | " + analysis["timestamp"])
    para("Prediction summary", "Heading2")
    para("Predicted class: " + result["disease"])
    para(f"Model confidence: {result['confidence']:.2f}% | Model: {metadata['selected_model']}")
    para(f"Held-out PlantVillage test accuracy: {metrics['Accuracy (%)']:.2f}%")
    if analysis.get("actual_class"):
        para("Sample label: " + format_class_name(analysis["actual_class"]))
    visual = [image_cell(result["image"])]
    labels = ["Model input"]
    if analysis.get("heatmap") is not None:
        visual.extend([image_cell(colorize_heatmap(analysis["heatmap"])), image_cell(create_overlay(result["image"], analysis["heatmap"]))])
        labels.extend(["Grad-CAM", "Overlay"])
    table = Table([visual, labels], colWidths=[145] * len(visual), hAlign="LEFT")
    table.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("FONTSIZE", (0, 1), (-1, 1), 9)]))
    story.append(table)
    para("Top predictions", "Heading2")
    for item in result["top_predictions"]:
        para(f"{item['Disease']}: {item['Confidence']:.2f}%")
    para("Typical signs & general management", "Heading2")
    para(info["symptoms"])
    for action in info["actions"]:
        para("- " + action)
    if info["source"]:
        story.append(Paragraph('Reference: <link href="' + escape(info["source"]) + '" color="#14532d">University of Minnesota Extension</link>', styles["BodyText"]))
    story.append(Spacer(1, 8))
    para(LIMITATION)
    doc.build(story)
    return buffer.getvalue()


def show_report_download(analysis, key):
    st.download_button("Download analysis PDF", data=make_pdf(analysis),
                       file_name="AgroVision_AI_Analysis.pdf", mime="application/pdf", key=key)


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>
:root { --av-border: #263e32; --av-muted: #a7bfb0; --av-green: #64e99a; }
.stApp { background: radial-gradient(ellipse at 85% 0%, #14281d 0%, transparent 42%), #09140f; }
[data-testid="stHeader"] { background: rgba(9,20,15,.85); }
.block-container { max-width: 1330px; padding-top: 3.4rem; padding-bottom: 2rem; }
[data-testid="stSidebar"] { background: #0d1d15; border-right: 1px solid var(--av-border); }
[data-testid="stSidebar"] [data-testid="stSidebarContent"] { padding-top: 1rem; }
.av-brand { display:flex; align-items:center; gap:12px; margin: 6px 0 22px; }
.av-logo { display:grid; place-items:center; width:44px; height:44px; border-radius:13px; background:#173c26; border:1px solid #336c47; font-size:24px; }
.av-brand strong { font-size:20px; color:#e9f8ed; display:block; letter-spacing:-.5px; }
.av-brand small { font-size:11px; color:#a7bfb0; display:block; margin-top:2px; }
[data-testid="stSidebar"] [role="radiogroup"] { gap:6px; }
[data-testid="stSidebar"] [role="radiogroup"] label { padding:9px 10px; border:1px solid transparent; border-radius:9px; transition:background .18s,border-color .18s; width:100%; }
[data-testid="stSidebar"] [role="radiogroup"] label:hover { background:#183326; }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) { background:#193b28; border-color:#345d43; }
.av-status { border:1px solid #2b4837; border-radius:14px; padding:15px; background:#10251a; }
.av-status .av-dot { display:inline-block; width:8px; height:8px; background:#67e99a; border-radius:50%; margin-right:7px; box-shadow:0 0 10px #4ade8066; }
.av-status strong { display:block; font-size:17px; color:#e8f7ec; margin:9px 0 4px; }
.av-status small { color:var(--av-muted); }
.av-kicker { color:#8af1ae; font-size:11px; font-weight:700; letter-spacing:2px; text-transform:uppercase; }
.av-hero { display:grid; grid-template-columns: minmax(0,1.65fr) minmax(200px,1fr); align-items:center; gap:35px; padding:36px; border:1px solid #305640; border-radius:24px; background:radial-gradient(ellipse at 95% 10%,#244b30 0%,transparent 55%), linear-gradient(120deg,#142d20,#0c1a13 74%); box-shadow:0 18px 50px #0003; overflow:hidden; }
.av-hero h1 { font-size:clamp(38px,5vw,68px); line-height:1.02; letter-spacing:-2.3px; margin:15px 0 10px; padding:0; color:#eaf9ee; font-weight:800; }
.av-hero h1 span { color:#6ee7a0; }
.av-hero h3 { font-size:clamp(19px,2.1vw,27px); color:#e3f2e7; font-weight:600; margin:0 0 10px; padding:0; letter-spacing:-.4px; }
.av-hero p { color:#b5cabe; font-size:16px; line-height:1.65; margin:12px 0 20px; max-width:560px; }
.av-chip { display:inline-block; padding:5px 11px; border:1px solid #355d43; border-radius:100px; color:#b5f3c7; font-size:11px; font-weight:600; margin:3px 5px 0 0; background:#152f21; }
.av-visual { position:relative; min-height:250px; display:grid; place-items:center; border-radius:17px; border:1px solid #4e7653; background:linear-gradient(145deg,#193e27,#10271b); overflow:hidden; isolation:isolate; }
.av-visual:before { content:""; position:absolute; inset:0; background-image:linear-gradient(#a5e6a516 1px,transparent 1px),linear-gradient(90deg,#a5e6a516 1px,transparent 1px); background-size:24px 24px; z-index:-1; }
.av-visual img { width:100%; height:100%; position:absolute; inset:0; object-fit:cover; opacity:.89; z-index:-2; }
.av-visual:has(img) { background:#153923; }
.av-visual:has(img):before { background:linear-gradient(0deg,#07160dd9,transparent 45%,#0d241c55); }
.av-frame { position:absolute; inset:34px; border:1px solid #c0ffd699; border-radius:10px; box-shadow:0 0 22px #3ee08c22 inset; }
.av-frame:before,.av-frame:after { content:""; position:absolute; width:24px; height:24px; border:3px solid #b2ffd2; }
.av-frame:before { top:-1px; left:-1px; border-right:0; border-bottom:0; border-radius:8px 0 0 0; }
.av-frame:after { bottom:-1px; right:-1px; border-left:0; border-top:0; border-radius:0 0 8px 0; }
.av-scan { position:absolute; left:34px; right:34px; top:50%; height:1px; background:#b2ffd2; box-shadow:0 0 14px #b2ffd2; opacity:.75; }
.av-visual .av-visual-label { position:absolute; bottom:12px; left:14px; right:14px; color:#f1fff5; font-size:11px; letter-spacing:1.4px; font-weight:700; display:flex; justify-content:space-between; }
.av-visual .av-leaf { font-size:85px; }
.av-page { border-bottom:1px solid #294234; padding:0 0 19px; margin:0 0 10px; }
.av-page h1 { color:#eff9f1; font-size:clamp(29px,4vw,44px); letter-spacing:-1.4px; margin:5px 0 8px; padding:0; }
.av-page p { color:var(--av-muted); font-size:15px; margin:0; }
.av-section { margin-top:16px; padding-top:4px; }
.av-section h2 { margin:3px 0 4px; font-size:25px; padding:0; letter-spacing:-.6px; color:#e8f5eb; }
.av-section p { font-size:13px; color:var(--av-muted); margin:0 0 6px; }
[data-testid="stMetric"] { min-height:118px; background:linear-gradient(145deg,#162d21,#0f2018); border:1px solid #2a4735; border-radius:15px; padding:17px 19px; transition:border-color .18s,transform .18s; }
[data-testid="stMetric"]:hover { border-color:#63d58b; transform:translateY(-3px); }
[data-testid="stMetricValue"] { color:#e8fff0; letter-spacing:-1px; font-weight:650; }
[data-testid="stMetricLabel"] { color:#c2d8c9; }
.av-crop { border:1px solid #2d4937; background:#102219; border-radius:16px; padding:15px; min-height:146px; display:flex; align-items:center; gap:15px; transition:border-color .18s,transform .18s; }
.av-crop:hover { border-color:#66d995; transform:translateY(-3px); }
.av-crop img,.av-crop .av-crop-icon { width:89px; height:104px; object-fit:cover; border-radius:10px; flex-shrink:0; background:#21432c; }
.av-crop .av-crop-icon { display:grid; place-items:center; font-size:42px; }
.av-crop strong { display:block; font-size:20px; letter-spacing:-.5px; color:#eff9f1; }
.av-crop small { display:block; color:var(--av-muted); line-height:1.5; margin:5px 0; }
.av-crop .av-count { color:#86efac; font-size:12px; font-weight:650; }
.av-feature { min-height:153px; border-radius:15px; background:#102219; border:1px solid #284333; padding:18px; }
.av-feature .av-feature-icon { display:grid; place-items:center; width:34px; height:34px; border-radius:9px; background:#1d412c; color:#89f2b0; font-size:18px; margin-bottom:12px; }
.av-feature strong { color:#eaf8ee; display:block; font-size:16px; }
.av-feature p { color:var(--av-muted); font-size:13px; margin:6px 0 0; line-height:1.5; }
.av-result { border:1px solid #38563f; border-left:4px solid #6ee7a0; background:linear-gradient(110deg,#173624,#112219); border-radius:12px; padding:16px 20px; margin-bottom:4px; }
.av-result strong { display:block; font-size:clamp(21px,3vw,30px); color:#edfff3; margin:5px 0 0; line-height:1.2; }
.av-guide { padding:13px 16px; background:#162c20; border-radius:10px; border:1px solid #30543e; margin:4px 0 10px; }
.av-guide strong { color:#a5f2be; }
.stButton > button,.stDownloadButton > button { min-height:44px; border-radius:10px; font-weight:650; transition:filter .18s,transform .18s; }
.stButton > button[kind="primary"],.stDownloadButton > button { background:linear-gradient(105deg,#147c42,#16954d); color:white; border:1px solid #279a56; }
.stButton > button:hover,.stDownloadButton > button:hover { filter:brightness(1.12); transform:translateY(-1px); }
[data-testid="stImage"] img { border-radius:12px; }
[data-testid="stExpander"] { border-radius:12px; border-color:#2a4334; overflow:hidden; }
[data-testid="stFileUploaderDropzone"] { border:1px dashed #426c4e; border-radius:14px; background:#11251b; }
.av-footer { display:flex; justify-content:space-between; gap:12px; flex-wrap:wrap; padding:4px 0 10px; color:#9bb6a4; font-size:12px; }
.av-footer strong { color:#8ae9aa; }
@media (max-width:850px) { .av-hero { grid-template-columns:1fr; gap:20px; padding:24px; } .av-visual { min-height:190px; } .av-crop { flex-wrap:wrap; } }
@media (prefers-reduced-motion:reduce) { *,*:before,*:after { transition:none !important; animation:none !important; } }
</style>
""", unsafe_allow_html=True)


def sample_data_uri(filename):
    """Use bundled validation images; no external URLs or extra assets."""
    path = SAMPLE_DIR / filename
    if not path.is_file():
        return ""
    try:
        with Image.open(path) as im:
            im = im.convert("RGB")
            im.thumbnail((600, 600))
            buf = BytesIO()
            im.save(buf, format="JPEG", quality=87)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    except (OSError, ValueError):
        return ""


def page_heading(kicker, title, subtitle):
    st.markdown(f'<div class="av-page"><div class="av-kicker">{escape(kicker)}</div><h1>{escape(title)}</h1><p>{escape(subtitle)}</p></div>', unsafe_allow_html=True)


def section_heading(kicker, title, subtitle):
    st.markdown(f'<div class="av-section"><div class="av-kicker">{escape(kicker)}</div><h2>{escape(title)}</h2><p>{escape(subtitle)}</p></div>', unsafe_allow_html=True)


def navigate(destination):
    st.session_state["navigation"] = destination


def style_chart(fig, height=None):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#c8dfce", size=12), margin=dict(l=8,r=20,t=20,b=20), legend=dict(title_text="", orientation="h", y=1.08), hoverlabel=dict(bgcolor="#163323", font_color="#f0fff3"))
    fig.update_xaxes(gridcolor="#243e30", zerolinecolor="#355441")
    fig.update_yaxes(gridcolor="#243e30", zerolinecolor="#355441")
    if height is not None:
        fig.update_layout(height=height)
    return fig


# ==========================================
# SIDEBAR
# ==========================================
NAV_ICONS = {"Overview":"⌂", "Disease Detection":"◉", "Explainable AI":"◎", "Model Analytics":"▥", "Disease Library":"✳"}
with st.sidebar:
    st.markdown('<div class="av-brand"><div class="av-logo">🌿</div><div><strong>AgroVision AI</strong><small>INTELLIGENT CROP HEALTH</small></div></div>', unsafe_allow_html=True)
    st.caption("WORKSPACE")
    page = st.radio("Navigation", list(NAV_ICONS), format_func=lambda name: f"{NAV_ICONS[name]}   {name}", key="navigation", label_visibility="collapsed")
    st.divider()
    st.markdown(f'<div class="av-status"><small><span class="av-dot"></span>MODEL CONFIGURED</small><strong>{escape(metadata["selected_model"])}</strong><small>Held-out test accuracy · {metrics["Accuracy (%)"]:.2f}%</small></div>', unsafe_allow_html=True)
    st.caption("Deep Learning · Computer Vision · XAI")
    st.caption("Academic decision-support prototype")


# ==========================================
# OVERVIEW
# ==========================================
if page == "Overview":
    hero_uri = sample_data_uri("Tomato___healthy.jpg")
    visual = f'<img src="{hero_uri}" alt="Healthy tomato leaf validation sample">' if hero_uri else '<span class="av-leaf">🌿</span>'
    st.markdown('<div class="av-hero"><div><div class="av-kicker">AI-POWERED AGRICULTURAL INTELLIGENCE</div><h1>AgroVision <span>AI.</span></h1><h3>Intelligent plant disease detection</h3><p>Explore plant health with deep learning. Identify supported leaf conditions, understand model predictions and review practical crop management guidance.</p><span class="av-chip">Computer vision</span><span class="av-chip">Explainable AI</span><span class="av-chip">3 supported crops</span></div><div class="av-visual">'+visual+'<div class="av-frame"></div><div class="av-scan"></div><div class="av-visual-label"><span>LEAF ANALYSIS</span><span>REFERENCE IMAGE</span></div></div></div>', unsafe_allow_html=True)
    a, b, _ = st.columns([1,1,1.4])
    a.button("Start leaf analysis →", type="primary", use_container_width=True, on_click=navigate, args=("Disease Detection",))
    b.button("Explore disease library", use_container_width=True, on_click=navigate, args=("Disease Library",))
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Dataset images", f"{metadata['total_images']:,}")
    c2.metric("Test accuracy", f"{metrics['Accuracy (%)']:.2f}%")
    c3.metric("Supported classes", metadata["num_classes"])
    c4.metric("Macro F1-score", f"{metrics['F1-Score (%)']:.2f}%")
    st.caption("Metrics measured on the held-out PlantVillage test set; field-image performance may differ.")
    section_heading("01 / Coverage", "Supported crops", "Three crops and ten healthy or diseased leaf classes.")
    crops = [("Tomato", "🍅", "Tomato___healthy.jpg", "5 classes", "Early blight · Late blight · Leaf mold · Septoria · Healthy"), ("Potato", "🥔", "Potato___healthy.jpg", "3 classes", "Early blight · Late blight · Healthy"), ("Bell pepper", "🫑", "Pepper,_bell___healthy.jpg", "2 classes", "Bacterial spot · Healthy")]
    for column, (name, icon, filename, count, detail) in zip(st.columns(3), crops):
        uri = sample_data_uri(filename)
        img = f'<img src="{uri}" alt="{escape(name)} leaf sample">' if uri else f'<div class="av-crop-icon">{icon}</div>'
        column.markdown(f'<div class="av-crop">{img}<div><strong>{escape(name)}</strong><span class="av-count">{count}</span><small>{escape(detail)}</small></div></div>', unsafe_allow_html=True)
    section_heading("02 / Workflow", "From image to insight", "An end-to-end computer vision and explainability workflow.")
    features = [("01", "Analyze a leaf", "Upload a photo or select a labeled validation sample."), ("02", "Understand the result", "Explore confidence scores and Grad-CAM visual explanations."), ("03", "Review & export", "Read management guidance and download an analysis PDF.")]
    for col, (num, title, desc) in zip(st.columns(3), features):
        col.markdown(f'<div class="av-feature"><div class="av-feature-icon">{num}</div><strong>{title}</strong><p>{desc}</p></div>', unsafe_allow_html=True)
    st.info("Research prototype: trained on PlantVillage images. Confirm suspected disease with an agricultural specialist before treatment.")


# ==========================================
# DISEASE DETECTION
# ==========================================

elif page == "Disease Detection":

    page_heading("01 / Analysis workspace", "Plant disease detection", "Upload a leaf photo or choose a labeled validation sample to explore model predictions.")
    previous = st.session_state.get("analysis")
    source = st.radio("Image source", ["Upload Image", "Sample Image"], horizontal=True, index=1 if previous and previous.get("actual_class") else 0)
    image = None
    actual_class = None
    if source == "Upload Image":
        uploaded = st.file_uploader("Upload a plant leaf image", type=["jpg", "jpeg", "png"])
        if uploaded is not None:
            try:
                with Image.open(uploaded) as opened:
                    if opened.width * opened.height > 30_000_000:
                        raise ValueError("Image is too large. Please resize it first.")
                    image = ImageOps.exif_transpose(opened).convert("RGB")
            except Exception as error:
                st.error(f"Unable to read image: {error}")
    else:
        samples = sorted(SAMPLE_DIR.glob("*.jpg"))
        if samples:
            default_idx = next((i for i, p in enumerate(samples) if previous and p.stem == previous.get("actual_class")), 0)
            selected = st.selectbox("Select a sample leaf", samples, index=default_idx, format_func=lambda p: format_class_name(p.stem))
            with Image.open(selected) as opened:
                image = ImageOps.exif_transpose(opened).convert("RGB")
            actual_class = selected.stem
        else:
            st.warning("No sample images found.")

    analysis = st.session_state.get("analysis")
    if image is not None:
        # Bind saved results to exactly the input that was analyzed.
        digest = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
        image_key = (digest, actual_class)
        c1, c2 = st.columns([1, 1])
        with c1:
            st.subheader("Input image")
            preview = image.copy()
            preview.thumbnail((500, 500))
            st.image(preview, width=340)
            if st.button("Analyze Leaf", type="primary", use_container_width=True):
                st.session_state.pop("analysis", None)
                analysis = None
                try:
                    with st.spinner("Analyzing leaf image..."):
                        start = time.perf_counter()
                        result = predict_disease(image)
                        analysis = {"result": result, "image": image.copy(), "key": image_key,
                                    "actual_class": actual_class, "heatmap": None,
                                    "elapsed": time.perf_counter() - start,
                                    "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")}
                        st.session_state["analysis"] = analysis
                except Exception as error:
                    st.error(f"Prediction failed: {error}")
        with c2:
            if analysis and analysis["key"] == image_key:
                result = analysis["result"]
                st.subheader("Prediction result")
                st.markdown(f'<div class="av-result"><div class="av-kicker">Predicted class</div><strong>{escape(result["disease"])}</strong></div>', unsafe_allow_html=True)
                st.metric("Model confidence", f"{result['confidence']:.2f}%")
                st.progress(float(result["confidence"]) / 100)
                st.caption(f"Analysis time (including model load if needed): {analysis['elapsed']:.2f} s")
                if result["confidence"] < 70:
                    st.warning("Low model confidence. Please seek confirmation or use a clearer image.")
                if actual_class:
                    if actual_class == result["class_name"]:
                        st.success("Correct sample prediction")
                    else:
                        st.warning("Incorrect sample prediction")
                df = pd.DataFrame({"Class": [format_class_name(n) for n in load_class_names()],
                                   "Score (%)": result["probabilities"] * 100}).sort_values("Score (%)")
                fig = px.bar(df, x="Score (%)", y="Class", orientation="h", text_auto=".2f", color_discrete_sequence=["#22C55E"])
                fig.update_traces(marker_color=["#63e79a" if i == len(df)-1 else "#32644b" for i in range(len(df))], textposition="auto", hovertemplate="%{y}: %{x:.2f}%<extra></extra>")
                style_chart(fig, 420)
                fig.update_layout(xaxis_range=[0, 105], yaxis_title=None, showlegend=False)
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
                st.caption("All 10 class scores; these are not calibrated diagnostic probabilities.")
            else:
                st.info("Click Analyze Leaf to see results for this image.")
        if analysis and analysis["key"] == image_key:
            st.divider()
            section_heading("02 / Next steps", "Disease information & management guidance", "Review the predicted condition and practical prevention recommendations.")
            with st.container(border=True):
                show_guidance(analysis["result"]["class_name"])
            a, b = st.columns(2)
            with a:
                show_report_download(analysis, "detection_pdf")
            with b:
                st.button("Explore Grad-CAM →", on_click=navigate, args=("Explainable AI",), use_container_width=True)
            st.caption("Generate Grad-CAM to include the heatmap in a later PDF download.")
    elif analysis:
        st.info("Your last analysis is saved in this session. Open Explainable AI to view it, or upload another image.")
        st.metric("Last prediction", analysis["result"]["disease"])
        st.caption(f"Model confidence: {analysis['result']['confidence']:.2f}%")
        show_report_download(analysis, "saved_pdf")
    st.caption(LIMITATION)


# ==========================================
# EXPLAINABLE AI
# ==========================================

elif page == "Explainable AI":
    page_heading("02 / Model interpretability", "Explainable AI", "Grad-CAM highlights spatial regions that positively influence a prediction.")
    analysis = st.session_state.get("analysis")
    if not analysis:
        st.info("Analyze a leaf in Disease Detection first.")
        st.button("Start leaf analysis →", type="primary", on_click=navigate, args=("Disease Detection",))
    else:
        result = analysis["result"]
        left, right = st.columns([2,1])
        left.markdown(f'<div class="av-result"><div class="av-kicker">Explaining prediction</div><strong>{escape(result["disease"])}</strong></div>', unsafe_allow_html=True)
        right.metric("Model confidence", f"{result['confidence']:.2f}%")
        if st.button("Generate Grad-CAM", type="primary"):
            try:
                with st.spinner("Generating visual explanation..."):
                    analysis["heatmap"] = generate_gradcam(analysis["image"], result["class_index"])
                    st.session_state["analysis"] = analysis
            except Exception as error:
                st.error(f"Grad-CAM failed: {error}")
        heatmap = analysis.get("heatmap")
        if heatmap is not None:
            c1, c2, c3 = st.columns(3)
            c1.image(result["image"], caption="Model input", use_container_width=True)
            c2.image(colorize_heatmap(heatmap), caption="Grad-CAM heatmap", use_container_width=True)
            c3.image(create_overlay(result["image"], heatmap), caption="Visual explanation", use_container_width=True)
            st.markdown('<div style="max-width:420px;margin:8px 0 4px;height:9px;border-radius:9px;background:linear-gradient(90deg,#000080,#008cff,#65ff88,#fff100,#b00000)"></div><div style="color:#b3cbb9;font-size:12px">Lower contribution &nbsp; → &nbsp; Higher contribution</div>', unsafe_allow_html=True)
            st.success("Visual explanation generated.")
        show_report_download(analysis, "xai_pdf")
        st.info("Warm colors indicate stronger positive contribution to the predicted class, not confirmed disease location or severity. A heatmap can also explain an incorrect prediction.")


# ==========================================
# MODEL ANALYTICS
# ==========================================

elif page == "Model Analytics":

    page_heading("03 / Research & evaluation", "Model performance analytics", "Compare MobileNetV2 and EfficientNetB0 on the held-out PlantVillage test dataset.")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Accuracy",
        f"{metrics['Accuracy (%)']:.2f}%"
    )

    c2.metric(
        "Macro Precision",
        f"{metrics['Precision (%)']:.2f}%"
    )

    c3.metric(
        "Macro Recall",
        f"{metrics['Recall (%)']:.2f}%"
    )

    c4.metric(
        "Macro F1-Score",
        f"{metrics['F1-Score (%)']:.2f}%"
    )

    comparison = pd.DataFrame(
        metadata["model_comparison"]
    )

    section_heading("01 / Benchmark", "Model comparison", "Macro-averaged precision, recall and F1-score alongside overall accuracy.")

    st.dataframe(
        comparison.round(4),
        use_container_width=True,
        hide_index=True
    )

    chart_data = comparison.melt(
        id_vars="Model",
        value_vars=[
            "Accuracy (%)",
            "Precision (%)",
            "Recall (%)",
            "F1-Score (%)"
        ],
        var_name="Metric",
        value_name="Score"
    )

    fig = px.bar(
        chart_data,
        x="Metric",
        y="Score",
        color="Model",
        barmode="group",
        text_auto=".2f",
        color_discrete_sequence=[
            "#3B82F6",
            "#22C55E"
        ]
    )

    style_chart(fig, 400)
    fig.update_layout(yaxis_range=[0, 110], xaxis_title=None, yaxis_title="Score (%)")
    fig.update_traces(marker_line_width=0, textposition="outside", cliponaxis=False)

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    section_heading("02 / Training evidence", "Training & evaluation graphs", "Inspect learning curves and per-class classification errors.")

    graphs = {
        "MobileNetV2 Training":
            "mobilenetv2_complete_performance.png",

        "EfficientNetB0 Training":
            "efficientnetb0_complete_performance.png",

        "Confusion Matrix":
            "confusion_matrix_comparison.png"
    }

    for title, filename in graphs.items():

        with st.expander(title):

            path = ASSETS_DIR / filename

            if path.exists():

                st.image(
                    str(path),
                    use_container_width=True
                )

    st.warning(
        "Known limitation: Tomato Early Blight "
        "achieved 66.67% recall on the test dataset. "
        "Performance on real-world field images "
        "requires further validation."
    )


# ==========================================
# DISEASE LIBRARY
# ==========================================
elif page == "Disease Library":
    page_heading("04 / Crop knowledge base", "Disease library", "Explore the ten supported crop-health classes, typical signs and general management guidance.")
    a, b = st.columns([1, 2])
    crop = a.selectbox("Filter by crop", ["All crops", "Tomato", "Potato", "Bell Pepper"])
    query = b.text_input("Search conditions", placeholder="e.g. early blight, healthy, tomato").strip().casefold()
    prefix = {"Tomato": "Tomato___", "Potato": "Potato___", "Bell Pepper": "Pepper,_bell___"}
    classes = [n for n in load_class_names() if crop == "All crops" or n.startswith(prefix[crop])]
    classes = [n for n in classes if query in format_class_name(n).casefold()]
    st.caption(f"Showing {len(classes)} supported conditions")
    if not classes:
        st.info("No matching conditions. Try another search or crop.")
    for name in classes:
        label = format_class_name(name)
        with st.expander(("🌿  " if name.endswith("___healthy") else "◉  ") + label):
            left, right = st.columns([1, 2])
            with left:
                sample_path = SAMPLE_DIR / f"{name}.jpg"
                if sample_path.exists():
                    st.image(str(sample_path), caption="Labeled validation sample", width=200)
            with right:
                show_guidance(name)
    st.info(LIMITATION)


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown('<div class="av-footer"><span><strong>AgroVision AI</strong> · Intelligent crop health analysis</span><span>Deep Learning · Computer Vision · XAI · Academic prototype</span></div>', unsafe_allow_html=True)