import streamlit as st
import numpy as np
import cv2
import joblib
import pandas as pd

from PIL import Image
from pathlib import Path


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="FruitVision AI Analysis",
    page_icon="🍎",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "fruit_classification_model.pkl"
SAMPLE_DIR = BASE_DIR / "sample_images"

IMAGE_SIZE = (128, 128)

CLASS_NAMES = [
    "Apple 10",
    "Banana 2",
    "Orange 2",
    "Peach 3",
    "Pear 1",
    "Strawberry 3",
    "Cherry 3",
    "Avocado Black 1"
]

SAMPLE_FILES = {
    "Apple 10": "Apple_10.png",
    "Banana 2": "Banana_2.png",
    "Orange 2": "Orange_2.png",
    "Peach 3": "Peach_3.png",
    "Pear 1": "Pear_1.png",
    "Strawberry 3": "Strawberry_3.png",
    "Cherry 3": "Cherry_3.png",
    "Avocado Black 1": "Avocado_Black_1.png"
}


# ============================================================
# 2. CUSTOM CSS  (LIGHT THEME - SAME TEAL / SLATE PALETTE)
# ============================================================
# Palette
#   Teal 500  #14B8A6   Teal 600  #0F9488   Teal 300  #38D9C5
#   Teal tint #E6FAF7   Teal tint #CCF5EE
#   Slate 50  #F8FAFC   Slate 100 #F1F5F9   Slate 200 #E2E8F0
#   Slate 300 #CBD5E1   Slate 400 #94A3B8   Slate 600 #475569
#   Slate 800 #1E293B   Slate 900 #101827

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], .stApp {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background-color: #F1F5F9;
    color: #1E293B;
}

[data-testid="stHeader"] {
    background-color: #F1F5F9;
}

[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #E2E8F0;
}

[data-testid="stSidebar"] > div:first-child {
    background-color: #FFFFFF;
}

h1, h2, h3, h4 {
    color: #0F9488 !important;
    font-weight: 700 !important;
}

p, label, span, li {
    color: #1E293B;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

/* Sidebar */

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #0F9488 !important;
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label {
    color: #334155 !important;
}

hr {
    border-color: #E2E8F0 !important;
}

/* ---------- HERO ---------- */

.hero {
    background: linear-gradient(135deg, #E6FAF7 0%, #CCF5EE 55%, #FFFFFF 100%);
    border: 1px solid #CCF5EE;
    border-radius: 20px;
    padding: 56px 48px;
    margin-bottom: 28px;
    box-shadow: 0 10px 30px rgba(20, 184, 166, 0.10);
}

.hero-badge {
    display: inline-block;
    background: #FFFFFF;
    color: #0F9488;
    border: 1px solid #99E6DC;
    border-radius: 999px;
    padding: 6px 16px;
    font-size: 13px;
    font-weight: 600;
    letter-spacing: 0.4px;
    margin-bottom: 18px;
}

.hero-title {
    font-size: 52px;
    font-weight: 800;
    color: #101827;
    line-height: 1.1;
    margin: 0 0 14px 0;
}

.hero-title span {
    color: #14B8A6;
}

.hero-subtitle {
    font-size: 19px;
    color: #475569;
    max-width: 720px;
    line-height: 1.6;
    margin: 0;
}

/* ---------- STATS ---------- */

.stat-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 16px;
    padding: 22px 18px;
    text-align: center;
    box-shadow: 0 2px 10px rgba(16, 24, 39, 0.04);
}

.stat-number {
    font-size: 32px;
    font-weight: 800;
    color: #14B8A6;
    line-height: 1.1;
}

.stat-label {
    font-size: 13px;
    color: #64748B;
    font-weight: 500;
    margin-top: 6px;
}

/* ---------- SECTION TITLES ---------- */

.section-title {
    font-size: 28px;
    font-weight: 700;
    color: #101827;
    margin: 36px 0 6px 0;
}

.section-sub {
    font-size: 15px;
    color: #64748B;
    margin-bottom: 20px;
}

/* ---------- FEATURE CARDS ---------- */

.feature-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 16px;
    padding: 24px;
    height: 100%;
    min-height: 170px;
    transition: all 0.25s ease;
    box-shadow: 0 2px 10px rgba(16, 24, 39, 0.04);
}

.feature-card:hover {
    transform: translateY(-4px);
    border-color: #14B8A6;
    box-shadow: 0 12px 28px rgba(20, 184, 166, 0.15);
}

.feature-icon {
    width: 46px;
    height: 46px;
    border-radius: 12px;
    background: #E6FAF7;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 22px;
    margin-bottom: 14px;
}

.feature-title {
    font-size: 17px;
    font-weight: 700;
    color: #101827;
    margin-bottom: 6px;
}

.feature-text {
    font-size: 14px;
    color: #64748B;
    line-height: 1.55;
}

/* ---------- PIPELINE STEPS ---------- */

.step-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 18px 20px;
    display: flex;
    align-items: center;
    gap: 14px;
    margin-bottom: 12px;
}

.step-number {
    min-width: 36px;
    height: 36px;
    border-radius: 50%;
    background: #14B8A6;
    color: #FFFFFF;
    font-weight: 700;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 15px;
}

.step-text {
    font-size: 15px;
    font-weight: 600;
    color: #1E293B;
}

.step-desc {
    font-size: 13px;
    color: #64748B;
    font-weight: 400;
}

/* ---------- CTA ---------- */

.cta-box {
    background: linear-gradient(135deg, #14B8A6 0%, #0F9488 100%);
    border-radius: 18px;
    padding: 32px 36px;
    margin: 36px 0 12px 0;
    box-shadow: 0 10px 28px rgba(20, 184, 166, 0.25);
}

.cta-title {
    color: #FFFFFF !important;
    font-size: 24px;
    font-weight: 700;
    margin: 0 0 6px 0;
}

.cta-text {
    color: #E6FAF7 !important;
    font-size: 15px;
    margin: 0;
}

/* ---------- File uploader ---------- */

[data-testid="stFileUploader"] {
    background-color: #FFFFFF !important;
    border-radius: 14px;
    padding: 16px;
    border: 1.5px dashed #14B8A6;
}

[data-testid="stFileUploader"] section {
    background-color: #F8FAFC !important;
    border-radius: 10px;
}

[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] span,
[data-testid="stFileUploader"] small,
[data-testid="stFileUploader"] p {
    color: #334155 !important;
}

[data-testid="stFileUploader"] button {
    background-color: #14B8A6 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 8px;
    font-weight: 600;
}

[data-testid="stFileUploader"] button p {
    color: #FFFFFF !important;
}

/* ---------- Buttons ---------- */

div.stButton > button {
    background-color: #14B8A6;
    color: #FFFFFF !important;
    border-radius: 10px;
    border: none;
    padding: 10px 24px;
    font-weight: 600;
    transition: 0.25s;
    box-shadow: 0 4px 12px rgba(20, 184, 166, 0.25);
}

div.stButton > button:hover {
    background-color: #0F9488;
    color: #FFFFFF !important;
    border: none;
    transform: translateY(-1px);
}

div.stButton > button p {
    color: #FFFFFF !important;
}

div.stDownloadButton > button {
    background-color: #FFFFFF;
    color: #0F9488 !important;
    border-radius: 9px;
    border: 1.5px solid #14B8A6;
    font-weight: 600;
}

div.stDownloadButton > button:hover {
    background-color: #14B8A6;
    color: #FFFFFF !important;
}

div.stDownloadButton > button p {
    color: inherit !important;
}

/* ---------- Metrics ---------- */

[data-testid="stMetric"] {
    background-color: #FFFFFF;
    padding: 16px;
    border-radius: 14px;
    border: 1px solid #E2E8F0;
    box-shadow: 0 2px 8px rgba(16, 24, 39, 0.04);
}

[data-testid="stMetricLabel"] {
    color: #64748B !important;
}

[data-testid="stMetricValue"] {
    color: #0F9488 !important;
}

/* ---------- Inputs ---------- */

[data-baseweb="select"] > div {
    background-color: #FFFFFF;
    border-color: #CBD5E1;
    color: #1E293B;
}

[data-testid="stRadio"] label {
    color: #1E293B !important;
}

[data-testid="stDataFrame"] {
    border: 1px solid #E2E8F0;
    border-radius: 12px;
}

[data-testid="stImage"] img {
    border-radius: 12px;
    border: 1px solid #E2E8F0;
}

[data-testid="stAlert"] {
    border-radius: 12px;
}

/* ---------- Footer ---------- */

.footer {
    text-align: center;
    color: #64748B;
    padding: 24px;
    font-size: 14px;
    border-top: 1px solid #E2E8F0;
    margin-top: 20px;
}

.footer strong {
    color: #0F9488;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. MODEL LOADING
# ============================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        return None, "Model file was not found."

    try:
        loaded_model = joblib.load(MODEL_PATH)
        return loaded_model, None

    except Exception as error:
        return None, str(error)


model, model_error = load_model()


# ============================================================
# 4. IMAGE PROCESSING FUNCTIONS
# ============================================================

def extract_features(image):

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    red_mean = np.mean(image[:, :, 0])
    green_mean = np.mean(image[:, :, 1])
    blue_mean = np.mean(image[:, :, 2])

    _, binary = cv2.threshold(
        gray, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    contours, _ = cv2.findContours(
        binary.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest_contour)
        perimeter = cv2.arcLength(largest_contour, True)
    else:
        area = 0
        perimeter = 0

    texture_mean = np.mean(gray)
    texture_std = np.std(gray)

    features = np.array([[
        red_mean,
        green_mean,
        blue_mean,
        area,
        perimeter,
        texture_mean,
        texture_std
    ]], dtype=np.float64)

    return features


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


def create_histogram_dataframe(image):

    histogram = cv2.calcHist([image], [0], None, [256], [0, 256])

    return pd.DataFrame({
        "Pixel Intensity": range(256),
        "Pixel Count": histogram.flatten()
    })


def create_rgb_histogram_dataframe(image):

    red = cv2.calcHist([image], [0], None, [256], [0, 256])
    green = cv2.calcHist([image], [1], None, [256], [0, 256])
    blue = cv2.calcHist([image], [2], None, [256], [0, 256])

    return pd.DataFrame({
        "Pixel Intensity": range(256),
        "Red": red.flatten(),
        "Green": green.flatten(),
        "Blue": blue.flatten()
    })


def normalize_to_uint8(array):

    return cv2.normalize(
        array, None, 0, 255, cv2.NORM_MINMAX
    ).astype(np.uint8)


# ============================================================
# 5. SIDEBAR
# ============================================================

with st.sidebar:

    st.title("🍎 FruitVision AI")

    st.write("Image Processing & Classification")

    st.divider()

    st.subheader("Project Information")

    st.write("**Domain:** Digital Image Processing")
    st.write("**Dataset:** Fruits-360")
    st.write("**Classes:** 8 Fruit Categories")
    st.write("**Algorithm:** Random Forest")
    st.write("**Image Size:** 128 × 128")

    st.divider()

    st.subheader("Project Modules")

    st.write("1. Image Acquisition")
    st.write("2. Image Preprocessing")
    st.write("3. Colour Space Analysis")
    st.write("4. Histogram and Enhancement")
    st.write("5. Filtering and Sharpening")
    st.write("6. Edge Detection")
    st.write("7. Image Segmentation")
    st.write("8. Morphological Operations")
    st.write("9. Frequency Domain Analysis")
    st.write("10. Image Compression")
    st.write("11. Feature Extraction")
    st.write("12. Fruit Classification")

    st.divider()

    st.subheader("Model Status")

    if model is not None:
        st.success("Classification model loaded.")
    else:
        st.error("Classification model unavailable.")

    st.divider()

    st.caption(
        "FruitVision AI | Educational Digital Image Processing Project"
    )


# ============================================================
# 6. HOME PAGE
# ============================================================

# ---------- Hero ----------

st.markdown("""
<div class="hero">
<div class="hero-badge">🍎 DIGITAL IMAGE PROCESSING PROJECT</div>
<h1 class="hero-title">Fruit<span>Vision</span> AI</h1>
<p class="hero-subtitle">
An intelligent image analysis platform that applies twelve digital image
processing techniques and a Random Forest classifier to identify fruit
from a single photograph.
</p>
</div>
""", unsafe_allow_html=True)

# ---------- Stats ----------

stat1, stat2, stat3, stat4 = st.columns(4)

stats = [
    (stat1, "12", "Processing Modules"),
    (stat2, "8", "Fruit Categories"),
    (stat3, "7", "Extracted Features"),
    (stat4, "128×128", "Processing Resolution"),
]

for column, number, label in stats:
    with column:
        st.markdown(
            f"""
<div class="stat-card">
<div class="stat-number">{number}</div>
<div class="stat-label">{label}</div>
</div>
""",
            unsafe_allow_html=True
        )

# ---------- Capabilities ----------

st.markdown("""
<div class="section-title">What FruitVision Can Do</div>
<div class="section-sub">
A complete image analysis workflow, from raw pixels to a final prediction.
</div>
""", unsafe_allow_html=True)

features_list = [
    ("🎨", "Colour Analysis",
     "Inspect RGB channels, HSV colour space and grayscale histograms."),
    ("✨", "Enhancement & Filtering",
     "Histogram equalisation, Gaussian and median filters, and sharpening."),
    ("🔍", "Edge & Contour Detection",
     "Canny edges, contour extraction and shape circularity measurement."),
    ("🧩", "Segmentation & Morphology",
     "Otsu, binary and adaptive thresholding with opening, closing, erosion and dilation."),
    ("📊", "Frequency Domain",
     "DFT magnitude spectrum with low-pass and high-pass filtering."),
    ("🤖", "ML Classification",
     "Random Forest prediction with per-class confidence scores and downloadable report."),
]

row1 = st.columns(3)
row2 = st.columns(3)

for column, (icon, title, text) in zip(row1 + row2, features_list):
    with column:
        st.markdown(
            f"""
<div class="feature-card">
<div class="feature-icon">{icon}</div>
<div class="feature-title">{title}</div>
<div class="feature-text">{text}</div>
</div>
""",
            unsafe_allow_html=True
        )
    
# ---------- How it works ----------

st.markdown("""
<div class="section-title">How It Works</div>
<div class="section-sub">Three simple steps to analyse any fruit image.</div>
""", unsafe_allow_html=True)

how1, how2, how3 = st.columns(3)

how_steps = [
    (how1, "1", "Provide an Image",
     "Upload your own photo or pick one of the built-in samples."),
    (how2, "2", "Explore the Analysis",
     "Review every processing stage, metric and chart generated."),
    (how3, "3", "Predict the Fruit",
     "Run the trained model and download the prediction report."),
]

for column, number, title, text in how_steps:
    with column:
        st.markdown(
            f"""
<div class="step-card">
<div class="step-number">{number}</div>
<div>
<div class="step-text">{title}</div>
<div class="step-desc">{text}</div>
</div>
</div>
""",
            unsafe_allow_html=True
        )

# ---------- Supported classes ----------

st.markdown("""
<div class="section-title">Supported Fruit Categories</div>
<div class="section-sub">The model is trained on the following eight classes.</div>
""", unsafe_allow_html=True)

class_columns = st.columns(4)

class_icons = ["🍎", "🍌", "🍊", "🍑", "🍐", "🍓", "🍒", "🥑"]

for index, name in enumerate(CLASS_NAMES):
    with class_columns[index % 4]:
        st.markdown(
            f"""
<div class="stat-card" style="margin-bottom:14px;">
<div style="font-size:30px;">{class_icons[index]}</div>
<div class="stat-label" style="color:#1E293B; font-weight:600;">{name}</div>
</div>
""",
            unsafe_allow_html=True
        )

# ---------- Call to action ----------

st.markdown("""
<div class="cta-box">
<p class="cta-title">Ready to analyse a fruit?</p>
<p class="cta-text">
Scroll down to the Image Acquisition section, upload an image or choose a
sample, and the full analysis will begin automatically.
</p>
</div>
""", unsafe_allow_html=True)

st.divider()


# ============================================================
# 7. IMAGE ACQUISITION
# ============================================================

st.header("📤 Image Acquisition")

image_source = st.radio(
    "Choose Image Source",
    [
        "Upload Your Own Image",
        "Choose Sample Image"
    ],
    horizontal=True
)

selected_image = None
image_name = "Fruit Image"

if image_source == "Upload Your Own Image":

    uploaded_file = st.file_uploader(
        "Upload a fruit image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        try:
            selected_image = Image.open(uploaded_file).convert("RGB")
            image_name = uploaded_file.name

        except Exception as error:
            st.error(f"Unable to open image: {error}")

else:

    selected_sample = st.selectbox(
        "Select a Fruit Sample",
        CLASS_NAMES
    )

    sample_path = SAMPLE_DIR / SAMPLE_FILES[selected_sample]

    if sample_path.exists():

        try:
            selected_image = Image.open(sample_path).convert("RGB")
            image_name = selected_sample

            st.image(
                selected_image,
                caption=selected_sample,
                width=220
            )

        except Exception as error:
            st.error(f"Unable to open sample image: {error}")

    else:
        st.error(f"Sample image not found: {sample_path}")


# ============================================================
# 8. IMAGE PROCESSING
# ============================================================

if selected_image is not None:

    try:

        original_width, original_height = selected_image.size

        image = selected_image.resize(
            IMAGE_SIZE,
            Image.Resampling.LANCZOS
        )

        image_array = np.array(image)

        gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)

        # Enhancement
        enhanced = cv2.equalizeHist(gray)

        # Filtering
        gaussian_image = cv2.GaussianBlur(gray, (3, 3), 0)
        median_image = cv2.medianBlur(gray, 3)

        sharpening_kernel = np.array([
            [0, -1, 0],
            [-1, 5, -1],
            [0, -1, 0]
        ])

        sharpened_image = cv2.filter2D(gray, -1, sharpening_kernel)

        # Thresholding and segmentation
        _, segmented = cv2.threshold(
            gray, 0, 255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        _, binary_image = cv2.threshold(
            gray, 127, 255, cv2.THRESH_BINARY
        )

        _, inverse_image = cv2.threshold(
            gray, 127, 255, cv2.THRESH_BINARY_INV
        )

        adaptive_image = cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            11, 2
        )

        # Contour detection
        contours, _ = cv2.findContours(
            segmented.copy(),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        contour_image = image_array.copy()

        cv2.drawContours(contour_image, contours, -1, (255, 0, 0), 1)

        # Shape analysis
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            cell_area = cv2.contourArea(largest_contour)
            cell_perimeter = cv2.arcLength(largest_contour, True)
        else:
            cell_area = 0
            cell_perimeter = 0

        if cell_perimeter > 0:
            circularity = (4 * np.pi * cell_area) / (cell_perimeter ** 2)
        else:
            circularity = 0

        # Texture analysis
        texture_mean = np.mean(gray)
        texture_std = np.std(gray)
        texture_variance = cv2.Laplacian(gray, cv2.CV_64F).var()

        # Morphological operations
        kernel = np.ones((3, 3), np.uint8)

        opening = cv2.morphologyEx(segmented, cv2.MORPH_OPEN, kernel)
        closing = cv2.morphologyEx(segmented, cv2.MORPH_CLOSE, kernel)
        erosion = cv2.erode(segmented, kernel, iterations=1)
        dilation = cv2.dilate(segmented, kernel, iterations=1)

        # Edge detection
        edges = cv2.Canny(enhanced, 50, 150)

        # Frequency domain analysis
        dft = cv2.dft(np.float32(gray), flags=cv2.DFT_COMPLEX_OUTPUT)

        dft_shift = np.fft.fftshift(dft, axes=(0, 1))

        magnitude_spectrum = 20 * np.log(
            cv2.magnitude(dft_shift[:, :, 0], dft_shift[:, :, 1]) + 1
        )

        magnitude_spectrum = normalize_to_uint8(magnitude_spectrum)

        # Low-pass and high-pass filtering
        rows, cols = gray.shape
        crow = rows // 2
        ccol = cols // 2

        mask = np.zeros((rows, cols, 2), np.uint8)
        mask[crow - 5:crow + 5, ccol - 5:ccol + 5] = 1

        low_pass = dft_shift * mask

        low_pass_result = cv2.idft(
            np.fft.ifftshift(low_pass, axes=(0, 1))
        )

        low_pass_image = normalize_to_uint8(
            cv2.magnitude(
                low_pass_result[:, :, 0],
                low_pass_result[:, :, 1]
            )
        )

        high_pass = dft_shift * (1 - mask)

        high_pass_result = cv2.idft(
            np.fft.ifftshift(high_pass, axes=(0, 1))
        )

        high_pass_image = normalize_to_uint8(
            cv2.magnitude(
                high_pass_result[:, :, 0],
                high_pass_result[:, :, 1]
            )
        )

        # Image compression
        resized_image = cv2.resize(
            image_array, (224, 224),
            interpolation=cv2.INTER_CUBIC
        )

        success_jpeg, jpeg_encoded = cv2.imencode(
            ".jpg", resized_image,
            [cv2.IMWRITE_JPEG_QUALITY, 90]
        )

        success_png, png_encoded = cv2.imencode(".png", resized_image)

        if not success_jpeg or not success_png:
            raise ValueError("Image compression failed.")

        jpeg_size = len(jpeg_encoded)
        png_size = len(png_encoded)

        # Histograms
        histogram_df = create_histogram_dataframe(gray)
        rgb_hist_df = create_rgb_histogram_dataframe(image_array)

        # HSV colour space
        hsv_image = cv2.cvtColor(image_array, cv2.COLOR_RGB2HSV)
        hsv_display = cv2.cvtColor(hsv_image, cv2.COLOR_HSV2RGB)

        # Feature extraction
        features = extract_features(image_array)

        feature_names = [
            "Red Mean",
            "Green Mean",
            "Blue Mean",
            "Area",
            "Perimeter",
            "Texture Mean",
            "Texture Standard Deviation"
        ]

        feature_values = features.flatten()

        # ====================================================
        # IMAGE PROCESSING RESULTS
        # ====================================================

        st.divider()

        st.header("🖼️ Image Processing Results")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.markdown("**Original Image**")
            st.image(image_array, width="stretch")

        with col2:
            st.markdown("**Grayscale Image**")
            st.image(gray, width="stretch")

        with col3:
            st.markdown("**Enhanced Image**")
            st.image(enhanced, width="stretch")

        with col4:
            st.markdown("**Segmented Image**")
            st.image(segmented, width="stretch")

        # Edge detection
        st.markdown("### 🔍 Edge Detection Result")

        edge_col1, edge_col2, edge_col3 = st.columns([1, 2, 1])

        with edge_col2:
            st.image(edges, caption="Canny Edge Detection", width=300)

        # Frequency domain
        st.markdown("### 📊 Frequency Domain Analysis")

        freq_col1, freq_col2, freq_col3 = st.columns([1, 2, 1])

        with freq_col2:
            st.image(
                magnitude_spectrum,
                caption="DFT Magnitude Spectrum",
                width=300
            )

        # Frequency filtering
        st.markdown("### 🎚️ Frequency Filtering")

        filter_col1, filter_col2 = st.columns(2)

        with filter_col1:
            st.image(low_pass_image, caption="Low-Pass Filter", width=300)

        with filter_col2:
            st.image(high_pass_image, caption="High-Pass Filter", width=300)

        # Image compression
        st.markdown("### 📦 Image Compression")

        comp_col1, comp_col2 = st.columns(2)

        with comp_col1:
            st.metric("JPEG File Size", f"{jpeg_size} bytes")
            st.caption("JPEG uses lossy compression.")

        with comp_col2:
            st.metric("PNG File Size", f"{png_size} bytes")
            st.caption("PNG uses lossless compression.")

        st.markdown("#### 📥 Download Compressed Images")

        download_col1, download_col2 = st.columns(2)

        with download_col1:
            st.download_button(
                label="Download JPEG",
                data=jpeg_encoded.tobytes(),
                file_name="compressed_fruit.jpg",
                mime="image/jpeg"
            )

        with download_col2:
            st.download_button(
                label="Download PNG",
                data=png_encoded.tobytes(),
                file_name="compressed_fruit.png",
                mime="image/png"
            )

        st.caption(
            "The downloaded images are resized to 224 × 224 pixels. "
            "Resizing does not create additional image detail."
        )

        # Grayscale histogram
        st.markdown("### 📊 Grayscale Histogram")

        st.line_chart(
            histogram_df,
            x="Pixel Intensity",
            y="Pixel Count",
            height=300,
            color="#14B8A6"
        )

        # RGB histogram
        st.markdown("### 🌈 RGB Colour Channel Analysis")

        st.line_chart(
            rgb_hist_df,
            x="Pixel Intensity",
            y=["Red", "Green", "Blue"],
            height=300,
            color=["#EF4444", "#22C55E", "#3B82F6"]
        )

        # HSV
        st.markdown("### 🎨 HSV Colour Space Analysis")

        hsv_col1, hsv_col2, hsv_col3 = st.columns([1, 2, 1])

        with hsv_col2:
            st.image(
                hsv_display,
                caption="HSV Colour Space Representation",
                width=300
            )

        # Morphological operations
        st.markdown("### 🧩 Morphological Operations")

        morph_col1, morph_col2 = st.columns(2)

        with morph_col1:
            st.image(opening, caption="Morphological Opening", width=250)

        with morph_col2:
            st.image(closing, caption="Morphological Closing", width=250)

        morph_col3, morph_col4 = st.columns(2)

        with morph_col3:
            st.image(erosion, caption="Erosion", width=250)

        with morph_col4:
            st.image(dilation, caption="Dilation", width=250)

        # Image filtering
        st.markdown("### 🖼️ Image Filtering")

        filter1_col1, filter1_col2 = st.columns(2)

        with filter1_col1:
            st.image(gaussian_image, caption="Gaussian Blur", width=250)

        with filter1_col2:
            st.image(median_image, caption="Median Filtering", width=250)

        # Image sharpening
        st.markdown("### ✨ Image Sharpening")

        sharp_col1, sharp_col2, sharp_col3 = st.columns([1, 2, 1])

        with sharp_col2:
            st.image(
                sharpened_image,
                caption="Sharpened Fruit Image",
                width=300
            )

        # Thresholding
        st.markdown("### ⚫ Thresholding Techniques")

        threshold_col1, threshold_col2, threshold_col3 = st.columns(3)

        with threshold_col1:
            st.image(binary_image, caption="Binary Thresholding", width=200)

        with threshold_col2:
            st.image(inverse_image, caption="Inverse Thresholding", width=200)

        with threshold_col3:
            st.image(adaptive_image, caption="Adaptive Thresholding", width=200)

        # Contour detection
        st.markdown("### 🔴 Contour Detection")

        contour_col1, contour_col2, contour_col3 = st.columns([1, 2, 1])

        with contour_col2:
            st.image(
                contour_image,
                caption="Detected Fruit Contours",
                width=300
            )

        st.metric("Number of Contours Detected", len(contours))

        # Shape analysis
        st.markdown("### 📐 Shape Analysis")

        shape_col1, shape_col2 = st.columns(2)

        with shape_col1:
            st.metric("Largest Contour Area", f"{cell_area:.2f} pixels")

        with shape_col2:
            st.metric("Contour Perimeter", f"{cell_perimeter:.2f} pixels")

        st.metric("Shape Circularity", f"{circularity:.4f}")

        # Texture analysis
        st.markdown("### 🔬 Texture Analysis")

        texture_col1, texture_col2, texture_col3 = st.columns(3)

        with texture_col1:
            st.metric("Mean Intensity", f"{texture_mean:.2f}")

        with texture_col2:
            st.metric("Intensity Standard Deviation", f"{texture_std:.2f}")

        with texture_col3:
            st.metric("Laplacian Variance", f"{texture_variance:.2f}")

        # ====================================================
        # IMAGE INFORMATION
        # ====================================================

        st.divider()

        st.header("📊 Image Information")

        info_col1, info_col2, info_col3 = st.columns(3)

        info_col1.metric("Original Width", f"{original_width} px")
        info_col2.metric("Original Height", f"{original_height} px")
        info_col3.metric("Processing Size", "128 × 128 px")

        st.write(f"**Selected Image:** {image_name}")
        st.write("**Colour Channels:** 3 (RGB)")

        # ====================================================
        # FEATURE EXTRACTION
        # ====================================================

        st.divider()

        st.header("🔍 Feature Extraction")

        feature_df = pd.DataFrame({
            "Feature": feature_names,
            "Extracted Value": np.round(feature_values, 4)
        })

        st.dataframe(
            feature_df,
            use_container_width=True,
            hide_index=True
        )

        feature_chart_df = pd.DataFrame({
            "Feature": feature_names,
            "Value": feature_values
        })

        st.bar_chart(
            feature_chart_df,
            x="Feature",
            y="Value",
            height=350,
            color="#14B8A6"
        )

        feature_csv = feature_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Extracted Features",
            data=feature_csv,
            file_name="fruit_features.csv",
            mime="text/csv"
        )

        # ====================================================
        # FRUIT CLASSIFICATION
        # ====================================================

        st.divider()

        st.header("🤖 Fruit Classification")

        st.write(
            "Use the trained Random Forest model to identify "
            "the fruit category from the extracted image features."
        )

        if model is None:

            st.error(
                "Classification is currently unavailable because "
                "the trained model could not be loaded."
            )

            if model_error:
                st.caption(f"Model loading information: {model_error}")

        else:

            if st.button("Predict Fruit Type", type="primary"):

                try:

                    prediction = model.predict(features)[0]

                    predicted_class = get_class_label(prediction)

                    st.success(f"Predicted Fruit Type: {predicted_class}")

                    if hasattr(model, "predict_proba"):

                        probabilities = model.predict_proba(features)[0]

                        model_classes = getattr(model, "classes_", None)

                        if model_classes is None:
                            score_names = CLASS_NAMES[:len(probabilities)]
                        else:
                            score_names = [
                                get_class_label(value)
                                for value in model_classes
                            ]

                        if len(score_names) != len(probabilities):
                            score_names = [
                                f"Class {index}"
                                for index in range(len(probabilities))
                            ]

                        score_data = pd.DataFrame({
                            "Fruit Type": score_names,
                            "Model Score (%)": probabilities * 100
                        })

                        st.subheader("📈 Classification Scores")

                        st.bar_chart(
                            score_data,
                            x="Fruit Type",
                            y="Model Score (%)",
                            height=400,
                            color="#14B8A6"
                        )

                        st.subheader("Score Details")

                        for name, score in zip(score_names, probabilities):
                            st.write(f"**{name}:** {score * 100:.2f}%")

                        st.subheader("📥 Download Prediction Report")

                        report_data = pd.DataFrame({
                            "Fruit Type": score_names,
                            "Model Score (%)": np.round(
                                probabilities * 100, 2
                            )
                        })

                        report_data.insert(
                            0, "Predicted Fruit", predicted_class
                        )

                        csv_data = report_data.to_csv(
                            index=False
                        ).encode("utf-8")

                        st.download_button(
                            label="Download Prediction Report",
                            data=csv_data,
                            file_name="fruit_prediction_report.csv",
                            mime="text/csv"
                        )

                    else:

                        st.info(
                            "The model does not provide predict_proba(). "
                            "Only the predicted fruit category is available."
                        )

                    st.info(
                        "Prediction generated using the trained "
                        "Random Forest classification model."
                    )

                    st.caption(
                        "The model classifies images into the eight "
                        "categories used during training. Predictions "
                        "for other fruit categories may be unreliable."
                    )

                except Exception as error:

                    st.error(f"Classification error: {error}")

    except Exception as error:

        st.error(f"Image processing error: {error}")

else:

    st.info(
        "Upload a fruit image or choose a sample image to begin analysis."
    )


# ============================================================
# 9. FOOTER
# ============================================================

st.markdown("""
<div class="footer">
<strong>🍎 FruitVision AI</strong><br>
AI-Based Intelligent Image Processing and Fruit Classification<br>
Digital Image Processing Mini Project
</div>
""", unsafe_allow_html=True)
