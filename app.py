import html
import json
import joblib
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from pathlib import Path
from PIL import Image


# ============================================================
# FruitVision AI — image analysis dashboard
# ============================================================
st.set_page_config(
    page_title="FruitVision AI | Image Analysis",
    page_icon="🍊",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "fruit_classification_model.pkl"
CLASS_NAMES_PATH = BASE_DIR / "models" / "fruit_class_names.json"
SAMPLE_DIR = BASE_DIR / "sample_images"
IMAGE_SIZE = (128, 128)

# Used only as a fallback before the 50-class model and metadata are installed.
LEGACY_CLASS_NAMES = [
    "Apple 10", "Banana 2", "Orange 2", "Peach 3",
    "Pear 1", "Strawberry 3", "Cherry 3", "Avocado Black 1",
]


def load_class_names():
    """Load the exact class order used when training the classifier."""
    if CLASS_NAMES_PATH.exists():
        try:
            with CLASS_NAMES_PATH.open("r", encoding="utf-8") as file:
                names = json.load(file)
            if isinstance(names, list) and len(names) in (8, 50) and all(
                isinstance(name, str) and name.strip() for name in names
            ):
                return names
        except (OSError, json.JSONDecodeError):
            pass
    return LEGACY_CLASS_NAMES


CLASS_NAMES = load_class_names()
SAMPLE_FILES = {
    name: f"{name.replace(' ', '_')}.png"
    for name in CLASS_NAMES
}


# ============================================================
# Visual system
# ============================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

    :root {
      --ink: #20342b;
      --muted: #718078;
      --green: #2f7657;
      --green-dark: #1d4b37;
      --mint: #e8f2e9;
      --lime: #d7ed9f;
      --paper: #f5f6ef;
      --line: #e3e8df;
      --white: #ffffff;
    }
    html, body, [class*="css"], .stApp { font-family: 'DM Sans', sans-serif; }
    .stApp { background: var(--paper); color: var(--ink); }
    [data-testid="stHeader"] { background: rgba(245,246,239,.92); }
    [data-testid="stSidebar"] { background: #19372b; border-right: 1px solid #284a39; }
    [data-testid="stSidebar"] > div:first-child { background: #19372b; }
    [data-testid="stSidebar"] p, [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] span, [data-testid="stSidebar"] li { color: #e4eee6 !important; }
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 { color: #f2f7ef !important; font-family: 'Manrope', sans-serif; }
    .block-container { max-width: 1440px; padding-top: 2rem; padding-bottom: 3rem; }
    h1, h2, h3, h4 { color: var(--ink) !important; font-family: 'Manrope', sans-serif !important; letter-spacing: -.035em; }
    h2 { margin-top: .25rem !important; }
    p, label, li { color: var(--ink); }
    hr { border-color: var(--line) !important; }

    .brand-mark { display:flex; align-items:center; gap:11px; margin:4px 0 6px; }
    .brand-icon { display:grid; place-items:center; width:42px; height:42px; border-radius:14px; background:#d7ed9f; font-size:22px; }
    .brand-name { color:#f6faf3; font:800 19px 'Manrope',sans-serif; letter-spacing:-.04em; }
    .brand-caption { color:#b4c8ba; font-size:12px; margin:0 0 21px 53px; }
    .side-label { color:#a9c2b0; text-transform:uppercase; font-size:10px; font-weight:700; letter-spacing:.14em; margin:22px 0 9px; }
    .side-module { display:flex; gap:9px; align-items:center; color:#e4eee6; font-size:12px; padding:6px 0; }
    .side-dot { width:7px; height:7px; border-radius:50%; background:#93bd72; }
    .side-note { background:rgba(255,255,255,.07); border:1px solid rgba(255,255,255,.11); border-radius:13px; padding:12px 13px; color:#e4eee6; font-size:12px; line-height:1.55; }
    .side-status { display:inline-flex; align-items:center; gap:7px; font-size:12px; color:#dcebdd; }
    .status-dot { width:8px; height:8px; border-radius:50%; background:#9cda83; box-shadow:0 0 0 4px rgba(156,218,131,.13); }

    .page-kicker { display:inline-flex; align-items:center; gap:8px; padding:6px 11px; border-radius:99px; background:#e9f1e4; color:#456a50; font-size:11px; text-transform:uppercase; letter-spacing:.12em; font-weight:700; }
    .page-title { font:800 clamp(34px,4vw,48px)/1.08 'Manrope',sans-serif; letter-spacing:-.06em; color:#20342b; margin:15px 0 9px; }
    .page-title span { color:#4d8c62; }
    .page-subtitle { max-width:760px; color:#718078; font-size:15px; line-height:1.7; margin:0; }
    .top-row { display:flex; justify-content:space-between; align-items:center; gap:20px; margin-bottom:22px; }
    .top-chip { flex:none; padding:10px 14px; border:1px solid var(--line); background:rgba(255,255,255,.75); border-radius:12px; color:#65756b; font-size:12px; }

    .metric-card { background:#fff; border:1px solid var(--line); border-radius:17px; padding:17px 19px; min-height:104px; box-shadow:0 5px 16px rgba(32,52,43,.035); }
    .metric-label { font-size:11px; text-transform:uppercase; letter-spacing:.1em; color:#859187; font-weight:700; }
    .metric-value { font:800 25px 'Manrope',sans-serif; letter-spacing:-.045em; color:#264a37; margin-top:8px; }
    .metric-foot { font-size:11px; color:#849086; margin-top:2px; }
    .section-heading { display:flex; align-items:center; gap:10px; margin:27px 0 8px; }
    .section-heading h3 { font:700 19px 'Manrope',sans-serif; margin:0; }
    .section-heading .section-note { color:#829087; font-size:12px; }
    .section-mark { display:grid; place-items:center; width:31px; height:31px; border-radius:10px; background:#e5efdf; }
    .source-card { background:#fff; border:1px solid var(--line); border-radius:18px; padding:19px 21px; box-shadow:0 6px 22px rgba(32,52,43,.035); }
    .source-title { color:#263a30; font:700 15px 'Manrope',sans-serif; margin:0 0 4px; }
    .source-help { color:#849087; font-size:12px; margin:0 0 12px; }
    .result-card { background:#fff; border:1px solid var(--line); border-radius:17px; padding:16px; }
    .result-label { color:#839087; font-size:11px; font-weight:700; letter-spacing:.08em; text-transform:uppercase; margin:0 0 10px; }
    .image-meta { color:#738077; font-size:12px; padding-top:8px; }
    .prediction-card { background:linear-gradient(135deg,#eaf3e5,#f8f6e8); border:1px solid #dce8d5; border-radius:18px; padding:22px; }
    .prediction-label { font-size:11px; text-transform:uppercase; letter-spacing:.12em; font-weight:700; color:#688065; }
    .prediction-value { font:800 27px 'Manrope',sans-serif; letter-spacing:-.045em; color:#284d36; margin-top:8px; }
    .empty-state { background:#fff; border:1px dashed #cbd6c9; border-radius:18px; padding:34px; text-align:center; color:#78857b; }
    .empty-icon { font-size:34px; margin-bottom:7px; }

    [data-testid="stFileUploader"] { background:#f9faf6; border:1px dashed #a7bba7; border-radius:13px; padding:10px; }
    [data-testid="stFileUploader"] section { background:#fff; border-radius:10px; }
    [data-testid="stFileUploader"] p, [data-testid="stFileUploader"] span,
    [data-testid="stFileUploader"] small, [data-testid="stFileUploader"] label { color:#56665b !important; }
    [data-baseweb="select"] > div { background:#fff; border-color:#dce4da; border-radius:10px; }
    [data-testid="stRadio"] label { color:#33473b !important; }
    .stButton > button, .stDownloadButton > button { border-radius:10px; font-weight:700; transition:.18s ease; }
    .stButton > button { background:#2f7657; color:#fff; border:1px solid #2f7657; }
    .stButton > button:hover { background:#245d43; color:#fff; border-color:#245d43; transform:translateY(-1px); }
    .stDownloadButton > button { background:#fff; color:#2f7657; border:1px solid #cbdacb; }
    .stDownloadButton > button:hover { background:#edf4e9; color:#245d43; border-color:#9bb99e; }
    [data-testid="stMetric"] { background:#fff; border:1px solid var(--line); border-radius:14px; padding:14px; }
    [data-testid="stMetricLabel"] { color:#758278 !important; }
    [data-testid="stMetricValue"] { color:#2e694b !important; }
    [data-testid="stTabs"] [data-baseweb="tab-list"] { gap:8px; border-bottom:1px solid #dfe6dc; }
    [data-testid="stTabs"] button[role="tab"] { background:transparent; color:#748177; border-radius:9px 9px 0 0; padding:10px 14px; }
    [data-testid="stTabs"] button[aria-selected="true"] { color:#2f7657; border-bottom:2px solid #2f7657; font-weight:700; }
    [data-testid="stAlert"] { border-radius:13px; }
    [data-testid="stImage"] img { border-radius:12px; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# Model and image-analysis helpers
# ============================================================
@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None, "Model file was not found."
    try:
        return joblib.load(MODEL_PATH), None
    except Exception as error:
        return None, str(error)


def get_class_label(value):
    if isinstance(value, (str, np.str_)):
        return str(value)
    try:
        index = int(value)
        if 0 <= index < len(CLASS_NAMES):
            return CLASS_NAMES[index]
    except (ValueError, TypeError):
        pass
    return str(value)


def extract_features(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    red_mean, green_mean, blue_mean = [float(np.mean(image[:, :, i])) for i in range(3)]
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
    else:
        area = perimeter = 0
    return np.array([[
        red_mean, green_mean, blue_mean, area, perimeter,
        float(np.mean(gray)), float(np.std(gray)),
    ]], dtype=np.float64)


def normalize_to_uint8(array):
    return cv2.normalize(array, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def metric_card(label, value, foot=""):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="metric-foot">{foot}</div></div>',
        unsafe_allow_html=True,
    )


def section_heading(icon, title, note=""):
    st.markdown(
        f'<div class="section-heading"><div class="section-mark">{icon}</div>'
        f'<h3>{title}</h3><span class="section-note">{note}</span></div>',
        unsafe_allow_html=True,
    )


model, model_error = load_model()

# Avoid incorrect labels if the model and metadata are from different runs.
if model is not None:
    model_classes = getattr(model, "classes_", None)
    if model_classes is not None and len(model_classes) != len(CLASS_NAMES):
        model_error = (
            f"Model has {len(model_classes)} classes, but "
            f"fruit_class_names.json contains {len(CLASS_NAMES)} names. "
            "Retrain the model and replace both files together."
        )
        model = None


# ============================================================
# Sidebar
# ============================================================
with st.sidebar:
    st.markdown(
        '<div class="brand-mark"><div class="brand-icon">🍊</div>'
        '<div class="brand-name">FruitVision AI</div></div>'
        '<div class="brand-caption">IMAGE INTELLIGENCE LAB</div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="side-label">Workspace</div>', unsafe_allow_html=True)
    st.markdown('<div class="side-module"><span class="side-dot"></span>Image analysis</div>', unsafe_allow_html=True)
    st.markdown('<div class="side-module"><span class="side-dot"></span>Feature extraction</div>', unsafe_allow_html=True)
    st.markdown('<div class="side-module"><span class="side-dot"></span>Fruit classification</div>', unsafe_allow_html=True)
    st.markdown('<div class="side-label">Analysis modules</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="side-note">Colour &amp; histograms · Enhancement &amp; filters · '
        'Edges &amp; contours · Segmentation · Morphology · Frequency domain · '
        'Compression · Machine learning</div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="side-label">Project setup</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="side-note">Dataset&nbsp;&nbsp; Fruits-360<br>'
        f'Categories&nbsp;&nbsp; {len(CLASS_NAMES)}<br>'
        'Classifier&nbsp;&nbsp; Random Forest<br>Input size&nbsp;&nbsp; 128 × 128 px</div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="side-label">Classifier</div>', unsafe_allow_html=True)
    if model is not None:
        st.markdown('<div class="side-status"><span class="status-dot"></span>Model ready</div>', unsafe_allow_html=True)
    else:
        st.warning("Model file unavailable. Image analysis remains available.")
    st.markdown('<div class="side-label">Fruit classes</div>', unsafe_allow_html=True)
    st.caption(f"{len(CLASS_NAMES)} trained fruit classes loaded")


# ============================================================
# Main dashboard header
# ============================================================
st.markdown(
    '<div class="top-row"><div><div class="page-kicker">✦ DIGITAL IMAGE PROCESSING</div>'
    '<div class="page-title">Fruit<span>Vision</span> dashboard</div>'
    '<p class="page-subtitle">Explore colour, shape, texture and frequency insights, then classify a fruit image with your trained model.</p>'
    '</div><div class="top-chip">●&nbsp; Local analysis workspace</div></div>',
    unsafe_allow_html=True,
)

m1, m2, m3, m4 = st.columns(4)
with m1:
    metric_card("Processing modules", "12", "One image, a complete lab")
with m2:
    metric_card("Fruit categories", f"{len(CLASS_NAMES):02d}", "Fruits-360 classes")
with m3:
    metric_card("Image features", "07", "Colour, shape & texture")
with m4:
    metric_card("Model input", "128²", "Standardized pixels")

section_heading("📥", "Start an analysis", "Upload a photo or choose a built-in sample")
source_col, preview_col = st.columns([1.35, 0.85], gap="large")
selected_image = None
image_name = "Fruit image"

with source_col:
    st.markdown('<div class="source-title">Choose your image</div><div class="source-help">JPG, JPEG or PNG · Your image is processed locally by this app.</div>', unsafe_allow_html=True)
    image_source = st.radio(
        "Image source",
        ["Upload image", "Use a sample"],
        horizontal=True,
        label_visibility="collapsed",
    )
    if image_source == "Upload image":
        uploaded_file = st.file_uploader("Drop an image here or browse files", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
        if uploaded_file is not None:
            try:
                selected_image = Image.open(uploaded_file).convert("RGB")
                image_name = uploaded_file.name
            except Exception as error:
                st.error(f"This image could not be opened: {error}")
    else:
        selected_sample = st.selectbox("Choose a fruit sample", CLASS_NAMES, label_visibility="collapsed")
        sample_path = SAMPLE_DIR / SAMPLE_FILES[selected_sample]
        if sample_path.exists():
            try:
                selected_image = Image.open(sample_path).convert("RGB")
                image_name = selected_sample
            except Exception as error:
                st.error(f"This sample could not be opened: {error}")
        else:
            st.info(f"Sample image not found: {sample_path}")

with preview_col:
    if selected_image is not None:
        st.markdown('<div class="result-label">Selected image</div>', unsafe_allow_html=True)
        st.image(selected_image, use_container_width=True)
        st.markdown(f'<div class="image-meta">{html.escape(image_name)} &nbsp;·&nbsp; {selected_image.size[0]} × {selected_image.size[1]} px</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="empty-state"><div class="empty-icon">🍃</div><strong>Your analysis starts here</strong><br>Choose an image to reveal its visual profile and processing results.</div>', unsafe_allow_html=True)


# ============================================================
# Image processing and analysis workspace
# ============================================================
if selected_image is not None:
    try:
        original_width, original_height = selected_image.size
        image = selected_image.resize(IMAGE_SIZE, Image.Resampling.LANCZOS)
        image_array = np.array(image)
        gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
        enhanced = cv2.equalizeHist(gray)
        gaussian_image = cv2.GaussianBlur(gray, (3, 3), 0)
        median_image = cv2.medianBlur(gray, 3)
        sharpening_kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        sharpened_image = cv2.filter2D(gray, -1, sharpening_kernel)

        _, segmented = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        _, binary_image = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        _, inverse_image = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)
        adaptive_image = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )

        contours, _ = cv2.findContours(segmented.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contour_image = image_array.copy()
        cv2.drawContours(contour_image, contours, -1, (232, 108, 72), 1)
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            cell_area = float(cv2.contourArea(largest_contour))
            cell_perimeter = float(cv2.arcLength(largest_contour, True))
        else:
            cell_area = cell_perimeter = 0.0
        circularity = (4 * np.pi * cell_area / (cell_perimeter ** 2)) if cell_perimeter > 0 else 0.0
        texture_mean = float(np.mean(gray))
        texture_std = float(np.std(gray))
        texture_variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        kernel = np.ones((3, 3), np.uint8)
        opening = cv2.morphologyEx(segmented, cv2.MORPH_OPEN, kernel)
        closing = cv2.morphologyEx(segmented, cv2.MORPH_CLOSE, kernel)
        erosion = cv2.erode(segmented, kernel, iterations=1)
        dilation = cv2.dilate(segmented, kernel, iterations=1)
        edges = cv2.Canny(enhanced, 50, 150)

        dft = cv2.dft(np.float32(gray), flags=cv2.DFT_COMPLEX_OUTPUT)
        dft_shift = np.fft.fftshift(dft, axes=(0, 1))
        magnitude_spectrum = 20 * np.log(cv2.magnitude(dft_shift[:, :, 0], dft_shift[:, :, 1]) + 1)
        magnitude_spectrum = normalize_to_uint8(magnitude_spectrum)
        rows, cols = gray.shape
        crow, ccol = rows // 2, cols // 2
        mask = np.zeros((rows, cols, 2), np.uint8)
        mask[crow - 5:crow + 5, ccol - 5:ccol + 5] = 1
        low_pass_result = cv2.idft(np.fft.ifftshift(dft_shift * mask, axes=(0, 1)))
        low_pass_image = normalize_to_uint8(cv2.magnitude(low_pass_result[:, :, 0], low_pass_result[:, :, 1]))
        high_pass_result = cv2.idft(np.fft.ifftshift(dft_shift * (1 - mask), axes=(0, 1)))
        high_pass_image = normalize_to_uint8(cv2.magnitude(high_pass_result[:, :, 0], high_pass_result[:, :, 1]))

        resized_image = cv2.resize(image_array, (224, 224), interpolation=cv2.INTER_CUBIC)
        success_jpeg, jpeg_encoded = cv2.imencode(".jpg", resized_image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        success_png, png_encoded = cv2.imencode(".png", resized_image)
        if not success_jpeg or not success_png:
            raise ValueError("Image compression failed.")
        jpeg_size, png_size = len(jpeg_encoded), len(png_encoded)

        hsv_image = cv2.cvtColor(image_array, cv2.COLOR_RGB2HSV)
        hsv_display = cv2.cvtColor(hsv_image, cv2.COLOR_HSV2RGB)
        features = extract_features(image_array)
        feature_names = [
            "Red mean", "Green mean", "Blue mean", "Area", "Perimeter",
            "Texture mean", "Texture standard deviation",
        ]
        feature_values = features.flatten()
        feature_df = pd.DataFrame({"Feature": feature_names, "Extracted value": np.round(feature_values, 4)})

        section_heading("✦", "Analysis results", f"{image_name} · normalized to 128 × 128 px")
        tab_overview, tab_colour, tab_processing, tab_shape, tab_frequency, tab_prediction = st.tabs(
            ["Overview", "Colour & tone", "Image processing", "Shape & texture", "Frequency & export", "Classification"]
        )

        with tab_overview:
            overview_cols = st.columns(4)
            with overview_cols[0]:
                metric_card("Detected contours", f"{len(contours)}", "Otsu segmentation")
            with overview_cols[1]:
                metric_card("Largest area", f"{cell_area:.0f}", "Pixels at model resolution")
            with overview_cols[2]:
                metric_card("Circularity", f"{circularity:.3f}", "Shape descriptor")
            with overview_cols[3]:
                metric_card("Image dimensions", f"{original_width} × {original_height}", "Original photo")
            section_heading("🖼️", "Before and after", "Core preprocessing stages")
            image_cols = st.columns(4, gap="medium")
            for col, label, result in zip(
                image_cols,
                ["Original", "Grayscale", "Equalized", "Segmented"],
                [image_array, gray, enhanced, segmented],
            ):
                with col:
                    st.markdown(f'<div class="result-label">{label}</div>', unsafe_allow_html=True)
                    st.image(result, use_container_width=True)
            st.caption("The uploaded image is resized to 128 × 128 pixels for analysis. The original dimensions are retained above.")

        with tab_colour:
            section_heading("🎨", "Colour profile", "RGB channels, grayscale distribution and HSV representation")
            rgb_hist = {"Pixel intensity": range(256)}
            channel_colours = [("Red", 0), ("Green", 1), ("Blue", 2)]
            for channel_name, channel_index in channel_colours:
                rgb_hist[channel_name] = cv2.calcHist([image_array], [channel_index], None, [256], [0, 256]).flatten()
            rgb_hist_df = pd.DataFrame(rgb_hist)
            gray_hist_df = pd.DataFrame({
                "Pixel intensity": range(256),
                "Pixel count": cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten(),
            })
            colour_left, colour_right = st.columns(2, gap="large")
            with colour_left:
                st.markdown("**RGB channel distribution**")
                st.line_chart(rgb_hist_df, x="Pixel intensity", y=["Red", "Green", "Blue"], color=["#de705b", "#6eaa6a", "#6a8bc1"], height=290)
            with colour_right:
                st.markdown("**Grayscale intensity**")
                st.line_chart(gray_hist_df, x="Pixel intensity", y="Pixel count", color="#4f8d63", height=290)
            st.markdown("**HSV colour-space view**")
            st.image(hsv_display, caption="HSV image converted back to RGB for display", width=260)

        with tab_processing:
            section_heading("🧪", "Processing stages", "Filtering, edges, segmentation and morphology")
            st.markdown("**Filters and edge detection**")
            process_cols = st.columns(4)
            for col, label, result in zip(
                process_cols,
                ["Gaussian blur", "Median filter", "Sharpened", "Canny edges"],
                [gaussian_image, median_image, sharpened_image, edges],
            ):
                with col:
                    st.markdown(f'<div class="result-label">{label}</div>', unsafe_allow_html=True)
                    st.image(result, use_container_width=True)
            st.markdown("**Thresholding**")
            threshold_cols = st.columns(3)
            for col, label, result in zip(
                threshold_cols,
                ["Binary", "Inverse binary", "Adaptive Gaussian"],
                [binary_image, inverse_image, adaptive_image],
            ):
                with col:
                    st.markdown(f'<div class="result-label">{label}</div>', unsafe_allow_html=True)
                    st.image(result, use_container_width=True)
            st.markdown("**Contour detection and morphology**")
            morph_cols = st.columns(5)
            for col, label, result in zip(
                morph_cols,
                ["Contours", "Opening", "Closing", "Erosion", "Dilation"],
                [contour_image, opening, closing, erosion, dilation],
            ):
                with col:
                    st.markdown(f'<div class="result-label">{label}</div>', unsafe_allow_html=True)
                    st.image(result, use_container_width=True)
            st.caption(f"Detected {len(contours)} external contour(s) after Otsu thresholding.")

        with tab_shape:
            section_heading("📐", "Shape & texture", "Seven extracted inputs used by the classifier")
            shape_cols = st.columns(3)
            with shape_cols[0]:
                st.metric("Largest contour area", f"{cell_area:.2f} px²")
            with shape_cols[1]:
                st.metric("Contour perimeter", f"{cell_perimeter:.2f} px")
            with shape_cols[2]:
                st.metric("Shape circularity", f"{circularity:.4f}")
            texture_cols = st.columns(3)
            with texture_cols[0]:
                st.metric("Mean intensity", f"{texture_mean:.2f}")
            with texture_cols[1]:
                st.metric("Intensity deviation", f"{texture_std:.2f}")
            with texture_cols[2]:
                st.metric("Laplacian variance", f"{texture_variance:.2f}")
            st.markdown("**Extracted feature values**")
            st.dataframe(feature_df, use_container_width=True, hide_index=True)
            feature_chart_df = pd.DataFrame({"Feature": feature_names, "Value": feature_values})
            st.bar_chart(feature_chart_df, x="Feature", y="Value", color="#4f8d63", height=300)
            st.download_button(
                "Download feature data (CSV)",
                data=feature_df.to_csv(index=False).encode("utf-8"),
                file_name="fruit_features.csv",
                mime="text/csv",
            )

        with tab_frequency:
            section_heading("〰️", "Frequency domain", "Fourier transform and filtered image views")
            frequency_cols = st.columns(3)
            for col, label, result in zip(
                frequency_cols,
                ["Magnitude spectrum", "Low-pass filter", "High-pass filter"],
                [magnitude_spectrum, low_pass_image, high_pass_image],
            ):
                with col:
                    st.markdown(f'<div class="result-label">{label}</div>', unsafe_allow_html=True)
                    st.image(result, use_container_width=True)
            st.divider()
            st.markdown("**Compressed image exports**")
            export_cols = st.columns(2)
            with export_cols[0]:
                st.metric("JPEG · quality 90", f"{jpeg_size:,} bytes")
                st.download_button("Download JPEG", data=jpeg_encoded.tobytes(), file_name="compressed_fruit.jpg", mime="image/jpeg", use_container_width=True)
            with export_cols[1]:
                st.metric("PNG · lossless", f"{png_size:,} bytes")
                st.download_button("Download PNG", data=png_encoded.tobytes(), file_name="compressed_fruit.png", mime="image/png", use_container_width=True)
            st.caption("Exported images are resized to 224 × 224 pixels; upscaling does not add image detail.")

        with tab_prediction:
            section_heading("🤖", "Fruit classification", "Run the trained Random Forest model")
            if model is None:
                st.warning("Classification is unavailable because the trained model could not be loaded.")
                if model_error:
                    st.caption(f"Model status: {model_error}")
            else:
                st.markdown('<div class="prediction-card"><div class="prediction-label">Ready to classify</div><div class="prediction-value">Run an analysis on this image</div></div>', unsafe_allow_html=True)
                if st.button("Classify this fruit", type="primary", use_container_width=True):
                    try:
                        prediction = model.predict(features)[0]
                        predicted_class = get_class_label(prediction)
                        st.success(f"Predicted fruit: {predicted_class}")
                        if hasattr(model, "predict_proba"):
                            probabilities = model.predict_proba(features)[0]
                            model_classes = getattr(model, "classes_", None)
                            score_names = [get_class_label(value) for value in model_classes] if model_classes is not None else CLASS_NAMES[:len(probabilities)]
                            if len(score_names) != len(probabilities):
                                score_names = [f"Class {index}" for index in range(len(probabilities))]
                            score_df = pd.DataFrame({"Fruit type": score_names, "Model score (%)": probabilities * 100})
                            st.markdown("**Model scores**")
                            st.bar_chart(score_df, x="Fruit type", y="Model score (%)", color="#4f8d63", height=330)
                            report_df = pd.DataFrame({
                                "Predicted fruit": [predicted_class] * len(score_names),
                                "Fruit type": score_names,
                                "Model score (%)": np.round(probabilities * 100, 2),
                            })
                            st.download_button(
                                "Download prediction report (CSV)",
                                data=report_df.to_csv(index=False).encode("utf-8"),
                                file_name="fruit_prediction_report.csv",
                                mime="text/csv",
                            )
                        else:
                            st.info("This model does not provide probability scores; only the predicted category is available.")
                        st.caption(f"The model was trained on {len(CLASS_NAMES)} selected fruit classes. Predictions outside these classes may be unreliable.")
                    except Exception as error:
                        st.error(f"Classification could not be completed: {error}")

    except Exception as error:
        st.error(f"Image analysis could not be completed: {error}")

st.markdown("---")
st.markdown(
    '<div style="text-align:center;color:#839087;font-size:12px;padding:4px 0 14px">'
    '<strong style="color:#426a4e">FruitVision AI</strong> · Image processing and fruit classification lab'
    '</div>',
    unsafe_allow_html=True,
)
