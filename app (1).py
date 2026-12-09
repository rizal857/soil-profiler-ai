import html
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

# ==============================================================================
# KONFIGURASI HALAMAN
# ==============================================================================
st.set_page_config(
    page_title="Soil Profiler AI — Pertanian Presisi Kelompok 5",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = "model_profil_tanah.keras"
META_PATH = "soil_classes.json"
IMG_SIZE = (224, 224)
BATCH_INFERENCE_SIZE = 32

DEFAULT_CLASSES = [
    "Alluvial Soil",
    "Black Soil",
    "Clay Soil",
    "Laterite Soil",
    "Loamy Soil",
    "Peat Soil",
    "Red Soil",
    "Sandy Soil",
]

PROFIL_TANAH = {
    "Alluvial Soil": {
        "nama_id": "Tanah Aluvial (Endapan Sungai)",
        "swatch": "#8D7B68",
        "ciri_visual": "Warna cokelat kelabu hingga cokelat muda, butiran endapan halus–berdebu, struktur gembur berlapis.",
        "tekstur": "Lempung berdebu hingga lempung liat berpasir",
        "ph": "5,5 – 7,5 (Agak masam – netral)",
        "drainase": "Sedang hingga baik (rawan genangan di cekungan)",
        "kesuburan": "Tinggi — kaya mineral endapan sungai, kadar N & organik bervariasi.",
        "rekomendasi": "Cocok untuk padi sawah, palawija (jagung, kedelai), tebu, dan hortikultura dataran rendah. Terapkan pemupukan N-P-K berimbang serta penambahan bahan organik.",
    },
    "Black Soil": {
        "nama_id": "Tanah Hitam / Grumusol (Vertisol)",
        "swatch": "#2B2D2F",
        "ciri_visual": "Warna hitam pekat hingga kelabu gelap, tekstur liat berat, membentuk rekahan lebar saat kering dan sangat lekat saat basah.",
        "tekstur": "Liat berat (montmorillonit > 40%)",
        "ph": "6,5 – 8,2 (Netral – agak alkalis)",
        "drainase": "Lambat (daya ikat air sangat tinggi)",
        "kesuburan": "Sedang–tinggi — kaya Ca, Mg, K, namun sering kahat N, P, dan Zn.",
        "rekomendasi": "Olah tanah pada kelembapan optimal, buat saluran drainase/guludan, dan aplikasikan kompos/bokashi untuk memperbaiki aerasi. Ideal untuk padi, jagung, kapas, sorgum, dan bawang merah.",
    },
    "Clay Soil": {
        "nama_id": "Tanah Liat (Lempung Berat)",
        "swatch": "#A47551",
        "ciri_visual": "Permukaan sangat halus dan padat, warna cokelat kekuningan hingga kelabu, menggumpal keras saat kering dan plastis saat basah.",
        "tekstur": "Dominan fraksi liat (> 35–40%)",
        "ph": "5,0 – 6,8 (Masam – netral)",
        "drainase": "Buruk / lambat (aerasi perakaran terbatas)",
        "kesuburan": "KTK tinggi (mampu menahan hara), namun pelepasan hara ke akar lambat.",
        "rekomendasi": "Tambahkan bahan organik matang (kompos/sekam bakar) dan kapur pertanian bila pH < 5,5 untuk membentuk struktur remah. Sesuai untuk padi sawah, talas, dan tanaman berakar dangkal.",
    },
    "Laterite Soil": {
        "nama_id": "Tanah Laterit (Oksida Besi & Aluminium)",
        "swatch": "#9E472A",
        "ciri_visual": "Warna merah karat kecokelatan, sering disertai kerikil kecil atau konkresi besi/aluminium yang mengeras bila terpapar udara.",
        "tekstur": "Lempung berkerikil hingga liat berpasir",
        "ph": "4,5 – 5,8 (Masam)",
        "drainase": "Cepat hingga berlebihan (rawan pencucian hara)",
        "kesuburan": "Rendah — miskin N, P tersedia, K, Ca, dan bahan organik akibat pelindihan.",
        "rekomendasi": "Berikan dolomit/kapur pertanian, pupuk fosfat alam, dan pupuk organik dosis tinggi. Cocok untuk tanaman tahunan/perkebunan seperti karet, kelapa sawit, kopi, jambu mete, dan singkong.",
    },
    "Loamy Soil": {
        "nama_id": "Tanah Lempung Subur (Loam)",
        "swatch": "#5C4033",
        "ciri_visual": "Warna cokelat gelap, struktur remah (crumb) yang gembur, tidak terlalu lekat dan tidak terlalu lepas saat digenggam.",
        "tekstur": "Seimbang: pasir (±40%), debu (±40%), liat (±20%)",
        "ph": "6,0 – 7,0 (Ideal untuk mayoritas tanaman)",
        "drainase": "Baik (menahan air optimal sekaligus menjaga aerasi)",
        "kesuburan": "Sangat tinggi — kaya bahan organik dan aktivitas mikroba tanah.",
        "rekomendasi": "Pertahankan kesuburan melalui rotasi tanaman, mulsa organik, dan pemupukan presisi. Ideal untuk hortikultura (cabai, tomat, kentang, kubis), palawija, dan buah-buahan.",
    },
    "Peat Soil": {
        "nama_id": "Tanah Gambut (Organosol / Histosol)",
        "swatch": "#3B2F2F",
        "ciri_visual": "Warna cokelat tua kehitaman, tekstur berserat dan ringan dengan akumulasi sisa jaringan tumbuhan yang belum terdekomposisi sempurna.",
        "tekstur": "Serat organik (fibrik, hemik, saprik)",
        "ph": "3,2 – 4,8 (Sangat masam)",
        "drainase": "Sangat terhambat; rawan kering tak balik bila over-drainase",
        "kesuburan": "C-organik sangat tinggi, namun kahat hara makro (K, P, Ca, Mg) & mikro (Cu, Zn, B).",
        "rekomendasi": "Jaga tinggi muka air tanah (tata air mikro), berikan amelioran (abu sekam, dolomit, tanah mineral), serta pupuk mikro Cu dan Zn. Cocok untuk nanas, kelapa sawit, sagu, dan sayuran adaptif.",
    },
    "Red Soil": {
        "nama_id": "Tanah Merah (Latosol / Podsolik Merah)",
        "swatch": "#B84A39",
        "ciri_visual": "Warna merah bata hingga jingga kemerahan cerah dengan agregat butiran halus yang seragam.",
        "tekstur": "Lempung liat hingga liat berpasir berstruktur remah",
        "ph": "4,8 – 6,2 (Masam – agak masam)",
        "drainase": "Baik hingga agak cepat",
        "kesuburan": "Sedang–rendah — kaya oksida besi, miskin bahan organik, N, dan P tersedia.",
        "rekomendasi": "Aplikasikan kompos/pupuk kandang, pengapuran terukur, serta pemupukan P dan K berimbang. Cocok untuk kacang tanah, ubi jalar, jagung, teh, dan buah tropis.",
    },
    "Sandy Soil": {
        "nama_id": "Tanah Berpasir (Regosol / Arenosol)",
        "swatch": "#C9B07A",
        "ciri_visual": "Warna cokelat muda terang hingga kekuningan, butiran pasir kasar tampak jelas dan mudah lepas tidak menggumpal.",
        "tekstur": "Dominan fraksi pasir (> 70%)",
        "ph": "5,5 – 7,0 (Agak masam – netral)",
        "drainase": "Sangat cepat (daya simpan air & hara rendah)",
        "kesuburan": "Rendah — mudah kehilangan hara melalui pencucian (leaching).",
        "rekomendasi": "Tingkatkan daya ikat air dengan biochar, kompos, atau pupuk kandang, serta terapkan pemupukan bertahap (split application) atau fertigrasi. Cocok untuk semangka, melon, wortel, kacang tanah, dan kelapa.",
    },
}


# ==============================================================================
# CUSTOM CSS MODERN & KONTRAS TINGGI (ANTI-DARK-MODE WASH-OUT)
# ==============================================================================
def inject_custom_css():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', sans-serif;
        }

        /* Paksa latar belakang area utama terang & bersih */
        .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"] {
            background: linear-gradient(180deg, #F3F7F4 0%, #FAF8F5 100%) !important;
            color: #163024 !important;
        }

        /* Header bar atas agar menyatu dengan tema terang */
        [data-testid="stHeader"] {
            background: rgba(243, 247, 244, 0.88) !important;
            backdrop-filter: blur(8px);
        }
        [data-testid="stHeader"] button,
        [data-testid="stHeader"] svg {
            color: #163024 !important;
            fill: #163024 !important;
        }

        /* Paksa semua judul & teks di area utama memiliki kontras gelap yang tajam */
        [data-testid="stMain"] h1,
        [data-testid="stMain"] h2,
        [data-testid="stMain"] h3,
        [data-testid="stMain"] h4 {
            color: #143626 !important;
            font-weight: 800 !important;
        }

        [data-testid="stMain"] p,
        [data-testid="stMain"] li,
        [data-testid="stMain"] label {
            color: #1F2937 !important;
        }

        /* Caption & teks bantuan agar terbaca jelas */
        [data-testid="stMain"] [data-testid="stCaptionContainer"],
        [data-testid="stMain"] [data-testid="stCaptionContainer"] p,
        [data-testid="stMain"] .stCaption {
            color: #374151 !important;
            font-size: 0.9rem !important;
            font-weight: 500 !important;
            opacity: 1 !important;
        }

        /* Divider garis pemisah */
        [data-testid="stMain"] hr {
            border-color: #D5E0D9 !important;
        }

        /* ==============================================================
           HERO HEADER BANNER (TEKS PUTIH DI ATAS GRADASI HIJAU GELAP)
           ============================================================== */
        .hero-card {
            background: linear-gradient(135deg, #123324 0%, #1E4D37 55%, #4A3525 100%);
            border-radius: 20px;
            padding: 2.1rem 2.3rem;
            color: #FFFFFF !important;
            box-shadow: 0 14px 32px rgba(20, 54, 38, 0.16);
            margin-bottom: 1.5rem;
            border: 1px solid rgba(255, 255, 255, 0.14);
        }

        .hero-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            background: rgba(255, 255, 255, 0.16);
            border: 1px solid rgba(255, 255, 255, 0.28);
            color: #F0FDF4 !important;
            padding: 0.42rem 0.95rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 700;
            letter-spacing: 0.03em;
            text-transform: uppercase;
            margin-bottom: 0.9rem;
        }

        [data-testid="stMain"] .hero-card .hero-title {
            font-size: 2.35rem !important;
            font-weight: 800 !important;
            margin: 0 0 0.45rem 0 !important;
            letter-spacing: -0.02em;
            line-height: 1.15;
            color: #FFFFFF !important;
        }

        [data-testid="stMain"] .hero-card .hero-subtitle {
            font-size: 1.02rem !important;
            color: #E2F1E8 !important;
            margin: 0 0 1.15rem 0 !important;
            max-width: 780px;
            line-height: 1.55;
        }

        .hero-pills {
            display: flex;
            flex-wrap: wrap;
            gap: 0.55rem;
        }

        .hero-pill {
            background: rgba(12, 33, 23, 0.55);
            border: 1px solid rgba(255, 255, 255, 0.2);
            color: #F2FBF6 !important;
            font-size: 0.8rem;
            font-weight: 600;
            padding: 0.34rem 0.8rem;
            border-radius: 8px;
        }

        /* ==============================================================
           TABS INPUT SAMPEL (KONTRAS TINGGI AKTIF & NON-AKTIF)
           ============================================================== */
        [data-testid="stMain"] [data-baseweb="tab-list"] {
            background-color: #E3ECE6 !important;
            padding: 6px !important;
            border-radius: 14px !important;
            gap: 6px !important;
            border: 1px solid #C8D6CE !important;
        }

        [data-testid="stMain"] button[data-baseweb="tab"] {
            background-color: transparent !important;
            color: #1B3B2B !important;
            font-weight: 700 !important;
            font-size: 0.92rem !important;
            border-radius: 10px !important;
            padding: 0.55rem 1.1rem !important;
            border: none !important;
            transition: all 0.2s ease;
        }

        [data-testid="stMain"] button[data-baseweb="tab"] p {
            color: #1B3B2B !important;
            font-weight: 700 !important;
        }

        [data-testid="stMain"] button[data-baseweb="tab"]:hover {
            background-color: rgba(27, 67, 50, 0.1) !important;
        }

        [data-testid="stMain"] button[data-baseweb="tab"][aria-selected="true"] {
            background-color: #1B4332 !important;
            color: #FFFFFF !important;
            box-shadow: 0 3px 10px rgba(27, 67, 50, 0.25) !important;
        }

        [data-testid="stMain"] button[data-baseweb="tab"][aria-selected="true"] p {
            color: #FFFFFF !important;
        }

        [data-testid="stMain"] [data-baseweb="tab-highlight"] {
            display: none !important;
        }

        /* ==============================================================
           FILE UPLOADER & CAMERA INPUT (KARTU PUTIH BERSIH)
           ============================================================== */
        [data-testid="stMain"] [data-testid="stFileUploaderDropzone"] {
            background-color: #FFFFFF !important;
            border: 2px dashed #2D6A4F !important;
            border-radius: 16px !important;
            padding: 1.25rem !important;
        }

        [data-testid="stMain"] [data-testid="stFileUploaderDropzone"] span,
        [data-testid="stMain"] [data-testid="stFileUploaderDropzone"] small,
        [data-testid="stMain"] [data-testid="stFileUploaderDropzone"] div {
            color: #1F2937 !important;
        }

        [data-testid="stMain"] [data-testid="stFileUploaderDropzone"] button {
            background-color: #1B4332 !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 10px !important;
            font-weight: 700 !important;
            padding: 0.45rem 1.1rem !important;
        }

        [data-testid="stMain"] [data-testid="stFileUploaderFile"] {
            background-color: #1B4332 !important;
            border-radius: 12px !important;
            padding: 0.6rem 0.9rem !important;
            margin-top: 0.5rem !important;
        }

        [data-testid="stMain"] [data-testid="stFileUploaderFile"] span,
        [data-testid="stMain"] [data-testid="stFileUploaderFile"] small,
        [data-testid="stMain"] [data-testid="stFileUploaderFile"] div {
            color: #FFFFFF !important;
        }

        [data-testid="stMain"] [data-testid="stCameraInput"] {
            background-color: #FFFFFF !important;
            border: 1px solid #D5E0D9 !important;
            border-radius: 16px !important;
            padding: 0.85rem !important;
        }

        [data-testid="stMain"] [data-testid="stCameraInput"] button {
            background-color: #1B4332 !important;
            color: #FFFFFF !important;
            border-radius: 10px !important;
            font-weight: 700 !important;
        }

        /* ==============================================================
           KPI METRIC CARDS
           ============================================================== */
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 1rem;
            margin: 0.75rem 0 1.4rem 0;
        }

        @media (max-width: 900px) {
            .kpi-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
            [data-testid="stMain"] .hero-card .hero-title {
                font-size: 1.8rem !important;
            }
        }

        .kpi-card {
            background: #FFFFFF;
            border-radius: 16px;
            padding: 1.15rem 1.25rem;
            border: 1px solid #D5E0D9;
            box-shadow: 0 4px 14px rgba(17, 24, 39, 0.05);
        }

        .kpi-label {
            font-size: 0.78rem;
            font-weight: 700;
            color: #4B5E54 !important;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.35rem;
        }

        .kpi-value {
            font-size: 1.55rem;
            font-weight: 800;
            color: #143626 !important;
            line-height: 1.2;
        }

        .kpi-sub {
            font-size: 0.78rem;
            color: #5C6B63 !important;
            margin-top: 0.25rem;
        }

        /* ==============================================================
           KARTU HASIL ANALISIS & SPESIFIKASI TANAH
           ============================================================== */
        [data-testid="stMain"] [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF !important;
            border: 1px solid #D5E0D9 !important;
            border-radius: 18px !important;
            box-shadow: 0 6px 20px rgba(20, 54, 38, 0.06) !important;
            padding: 0.4rem !important;
        }

        [data-testid="stMain"] [data-testid="stImageCaption"] {
            color: #374151 !important;
            font-weight: 600 !important;
            font-size: 0.84rem !important;
        }

        .spec-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.7rem;
            margin: 0.85rem 0;
        }

        @media (max-width: 768px) {
            .spec-grid {
                grid-template-columns: 1fr;
            }
        }

        .spec-box {
            background: #F4F8F5;
            border: 1px solid #DCE6E0;
            border-radius: 12px;
            padding: 0.75rem 0.9rem;
        }

        .spec-title {
            font-size: 0.74rem;
            font-weight: 800;
            color: #1B4332 !important;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.22rem;
        }

        .spec-text {
            font-size: 0.88rem;
            font-weight: 600;
            color: #1F2937 !important;
            line-height: 1.4;
        }

        /* Status Pill */
        .badge-valid {
            display: inline-block;
            background: #DCFCE7;
            color: #14532D !important;
            border: 1px solid #86EFAC;
            font-weight: 800;
            font-size: 0.8rem;
            padding: 0.28rem 0.75rem;
            border-radius: 999px;
        }

        .badge-warn {
            display: inline-block;
            background: #FEF3C7;
            color: #78350F !important;
            border: 1px solid #FCD34D;
            font-weight: 800;
            font-size: 0.8rem;
            padding: 0.28rem 0.75rem;
            border-radius: 999px;
        }

        /* Probability Bars */
        .prob-row {
            margin-bottom: 0.45rem;
        }
        .prob-header {
            display: flex;
            justify-content: space-between;
            font-size: 0.83rem;
            font-weight: 700;
            color: #1F2937 !important;
            margin-bottom: 0.18rem;
        }
        .prob-track {
            width: 100%;
            height: 9px;
            background: #E5E7EB;
            border-radius: 999px;
            overflow: hidden;
        }
        .prob-fill {
            height: 100%;
            border-radius: 999px;
        }

        /* Recommendation Box */
        .reco-box {
            background: #ECFDF5;
            border: 1px solid #A7F3D0;
            border-left: 5px solid #1B4332;
            border-radius: 12px;
            padding: 0.9rem 1rem;
            margin-top: 0.8rem;
            color: #143626 !important;
            font-size: 0.9rem;
            line-height: 1.5;
        }

        /* ==============================================================
           SIDEBAR DARK FOREST THEME (KONSISTEN & BEBAS TERPOTONG)
           ============================================================== */
        [data-testid="stSidebar"] {
            background-color: #102119 !important;
            border-right: 1px solid #1F3B2D !important;
        }

        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] span,
        [data-testid="stSidebar"] label {
            color: #ECFDF5 !important;
        }

        .team-sidebar-card {
            background: linear-gradient(135deg, #1B4332 0%, #2D6A4F 100%);
            color: #FFFFFF !important;
            padding: 1rem 1.05rem;
            border-radius: 14px;
            margin-bottom: 1rem;
            border: 1px solid rgba(255, 255, 255, 0.15);
        }
        .team-sidebar-card h4 {
            margin: 0 0 0.3rem 0 !important;
            font-size: 0.96rem !important;
            font-weight: 800 !important;
            color: #FFFFFF !important;
        }
        .team-sidebar-card p {
            margin: 0 !important;
            font-size: 0.8rem !important;
            color: #D8F3DC !important;
            line-height: 1.45;
        }

        .sidebar-stat-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 0.55rem;
            margin: 0.6rem 0 0.4rem 0;
        }
        .sidebar-stat-box {
            background: rgba(255, 255, 255, 0.08);
            border: 1px solid rgba(255, 255, 255, 0.14);
            border-radius: 10px;
            padding: 0.6rem 0.7rem;
        }
        .sidebar-stat-label {
            font-size: 0.72rem;
            color: #A7F3D0 !important;
            font-weight: 600;
            margin-bottom: 0.15rem;
        }
        .sidebar-stat-val {
            font-size: 1.05rem;
            color: #FFFFFF !important;
            font-weight: 800;
        }

        /* Footer */
        .app-footer {
            margin-top: 2.5rem;
            padding: 1.2rem;
            text-align: center;
            color: #374151 !important;
            font-size: 0.85rem;
            border-top: 1px solid #D5E0D9;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ==============================================================================
# PEMUATAN MODEL & INFERENSI
# ==============================================================================
@st.cache_resource
def load_soil_model():
    """Memuat model klasifikasi tanah dan metadata kelas."""
    if not os.path.exists(MODEL_PATH):
        return None, DEFAULT_CLASSES, None
    model = tf.keras.models.load_model(MODEL_PATH)
    meta = None
    if os.path.exists(META_PATH):
        with open(META_PATH, "r", encoding="utf-8") as f:
            meta = json.load(f)
        class_names = meta.get("classes", DEFAULT_CLASSES)
    else:
        class_names = DEFAULT_CLASSES
    return model, class_names, meta


def preprocess_image(image: Image.Image) -> np.ndarray:
    """Mengonversi gambar PIL ke array RGB (224, 224, 3) float32."""
    img_rgb = image.convert("RGB").resize(IMG_SIZE)
    return np.array(img_rgb, dtype=np.float32)


def predict_batch(
    model,
    class_names: list[str],
    image_items: list[tuple[str, Image.Image]],
    conf_threshold: int,
) -> pd.DataFrame:
    """Menjalankan inferensi batch untuk seluruh foto sampel tanah."""
    batch_tensor = np.stack([preprocess_image(img) for _, img in image_items], axis=0)
    preds = model.predict(batch_tensor, batch_size=BATCH_INFERENCE_SIZE, verbose=0)

    ts_now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    records = []

    for idx, ((fname, _), probs) in enumerate(zip(image_items, preds), start=1):
        top_idx = int(np.argmax(probs))
        top_cls = class_names[top_idx]
        top_conf = round(float(probs[top_idx] * 100), 2)
        prof = PROFIL_TANAH[top_cls]

        records.append({
            "No": idx,
            "Nama File": fname,
            "Waktu Analisis": ts_now,
            "Jenis Tanah": top_cls,
            "Nama Lokal": prof["nama_id"],
            "Keyakinan (%)": top_conf,
            "Status Validasi": "Valid" if top_conf >= conf_threshold else "Perlu Cek Ulang",
            "Tekstur": prof["tekstur"],
            "Kisaran pH": prof["ph"],
            "Drainase": prof["drainase"],
            "Kesuburan": prof["kesuburan"],
            "Rekomendasi Pengelolaan": prof["rekomendasi"],
            "_probs": probs.tolist(),
        })

    return pd.DataFrame(records)


def convert_df_to_csv(df: pd.DataFrame) -> bytes:
    """Ekspor laporan ke CSV UTF-8 BOM agar rapi dibuka di Microsoft Excel."""
    clean_df = df.drop(columns=["_probs"], errors="ignore")
    return clean_df.to_csv(index=False).encode("utf-8-sig")


# ==============================================================================
# ANTARMUKA UTAMA
# ==============================================================================
def main():
    inject_custom_css()
    model, class_names, meta = load_soil_model()

    # --- SIDEBAR ---
    with st.sidebar:
        st.markdown(
            """
            <div class="team-sidebar-card">
                <h4>🎓 Pertanian Presisi — Kelompok 5</h4>
                <p>Proyek Tugas Akhir Mata Kuliah Pertanian Presisi • Sistem Klasifikasi & Profil Tanah Digital</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.subheader("Status Sistem AI")
        if meta is not None:
            st.success(f"Model Aktif ({len(class_names)} Kelas Tanah)")
            total_imgs = html.escape(str(meta.get("total_images", "-")))
            val_acc = html.escape(str(meta.get("val_accuracy", "-")))
            st.markdown(
                f"""
                <div class="sidebar-stat-grid">
                    <div class="sidebar-stat-box">
                        <div class="sidebar-stat-label">Dataset Latih</div>
                        <div class="sidebar-stat-val">{total_imgs} Foto</div>
                    </div>
                    <div class="sidebar-stat-box">
                        <div class="sidebar-stat-label">Akurasi Val.</div>
                        <div class="sidebar-stat-val">{val_acc}%</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.warning("Model Standar Dimuat")

        st.divider()
        st.subheader("Pengaturan Analisis")
        conf_threshold = st.slider(
            "Ambang Batas Keyakinan (%)",
            min_value=45,
            max_value=95,
            value=65,
            step=5,
            help="Prediksi dengan skor di bawah batas ini akan diberi penanda untuk verifikasi lapangan ulang.",
        )

        st.divider()
        st.subheader("Referensi 8 Jenis Tanah")
        for c in class_names:
            info = PROFIL_TANAH[c]
            st.markdown(
                f"<div style='display:flex; align-items:center; gap:8px; margin-bottom:7px; font-size:0.85rem; color:#ECFDF5;'>"
                f"<span style='width:12px; height:12px; border-radius:3px; background:{info['swatch']}; border:1px solid rgba(255,255,255,0.35); display:inline-block; flex-shrink:0;'></span>"
                f"<span><b>{c}</b> — {info['nama_id'].split('(')[0].strip()}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )

    # --- HERO BANNER ---
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-badge">🎓 Proyek Tugas Akhir Mata Kuliah Pertanian Presisi — Kelompok 5</div>
            <h1 class="hero-title">🌱 Soil Profiler AI</h1>
            <p class="hero-subtitle">
                Platform identifikasi jenis tanah dan pemetaan karakteristik fisik-agronomis berbasis citra digital 
                untuk mendukung rekomendasi pengelolaan lahan dan pemupukan yang presisi.
            </p>
            <div class="hero-pills">
                <span class="hero-pill">🧠 Arsitektur MobileNetV2</span>
                <span class="hero-pill">🌍 8 Klasifikasi Jenis Tanah</span>
                <span class="hero-pill">📷 Kamera Lahan & Upload Batch</span>
                <span class="hero-pill">📊 Laporan Agronomis CSV</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if model is None:
        st.error(
            f"File model `{MODEL_PATH}` belum ditemukan di repository. Pastikan file model sudah terunggah bersama `app.py`."
        )
        st.stop()

    # --- INPUT SAMPEL TANAH ---
    st.markdown("### 📥 Input Sampel Citra Permukaan Tanah")
    tab_upload, tab_cam = st.tabs([
        "📁 Unggah Foto dari Galeri / Komputer (Batch)",
        "📷 Ambil Foto Langsung di Lahan (Kamera)",
    ])
    loaded_images: list[tuple[str, Image.Image]] = []

    with tab_upload:
        st.caption("Tip pengambilan sampel: Pastikan permukaan tanah terlihat jelas, bebas dari tutupan rumput/daun, dengan pencahayaan merata.")
        uploaded_files = st.file_uploader(
            "Pilih satu atau beberapa foto sampel tanah (JPG, JPEG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )
        if uploaded_files:
            for f in uploaded_files:
                try:
                    img = Image.open(f)
                    img.load()
                    loaded_images.append((f.name, img))
                except Exception:
                    st.warning(f"File `{f.name}` tidak dapat dibaca sebagai gambar.")

    with tab_cam:
        st.caption("Arahkan kamera berjarak ±15–20 cm tegak lurus ke permukaan tanah.")
        cam_buf = st.camera_input("Ambil foto permukaan tanah", label_visibility="collapsed")
        if cam_buf is not None:
            img = Image.open(cam_buf)
            loaded_images.append((f"sampel_kamera_{datetime.now().strftime('%H%M%S')}.jpg", img))

    # --- HASIL ANALISIS ---
    if loaded_images:
        st.divider()
        with st.spinner(f"Menganalisis tekstur agregat dan warna pada {len(loaded_images)} sampel tanah..."):
            df_res = predict_batch(model, class_names, loaded_images, conf_threshold)

        total_sampel = len(df_res)
        valid_count = int((df_res["Status Validasi"] == "Valid").sum())
        avg_conf = round(float(df_res["Keyakinan (%)"].mean()), 1)
        dominant_soil = html.escape(str(df_res["Jenis Tanah"].mode()[0]))

        st.markdown("### 📊 Ringkasan Hasil Analisis Lahan")
        st.markdown(
            f"""
            <div class="kpi-grid">
                <div class="kpi-card">
                    <div class="kpi-label">Total Sampel Diuji</div>
                    <div class="kpi-value">{total_sampel} Foto</div>
                    <div class="kpi-sub">Batch analisis citra tanah</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Status Valid (≥ {conf_threshold}%)</div>
                    <div class="kpi-value">{valid_count} / {total_sampel}</div>
                    <div class="kpi-sub">Lolos ambang keyakinan AI</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Rata-Rata Keyakinan</div>
                    <div class="kpi-value">{avg_conf}%</div>
                    <div class="kpi-sub">Skor probabilitas tertinggi</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Jenis Tanah Dominan</div>
                    <div class="kpi-value" style="font-size:1.25rem;">{dominant_soil}</div>
                    <div class="kpi-sub">Kelas terbanyak pada batch ini</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        img_lookup = {name: img for name, img in loaded_images}

        for _, row in df_res.iterrows():
            soil_cls = row["Jenis Tanah"]
            prof = PROFIL_TANAH[soil_cls]
            is_valid = row["Status Validasi"] == "Valid"
            badge_html = (
                f'<span class="badge-valid">✓ Valid ({row["Keyakinan (%)"]:.2f}%)</span>'
                if is_valid
                else f'<span class="badge-warn">⚠ Perlu Cek Ulang ({row["Keyakinan (%)"]:.2f}%)</span>'
            )

            with st.container(border=True):
                col_img, col_info = st.columns([1, 1.75], gap="large")

                with col_img:
                    st.image(
                        img_lookup[row["Nama File"]],
                        caption=f"Sampel #{row['No']} — {row['Nama File']}",
                        use_container_width=True,
                    )

                with col_info:
                    st.markdown(
                        f"<div style='display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;'>"
                        f"<h3 style='margin:0; color:#143626;'>#{row['No']} — {html.escape(soil_cls)}</h3>"
                        f"{badge_html}"
                        f"</div>"
                        f"<p style='margin:2px 0 8px 0; color:#374151; font-weight:600; font-size:0.95rem;'>{html.escape(prof['nama_id'])}</p>",
                        unsafe_allow_html=True,
                    )

                    # Grid 4 Parameter Profil Tanah
                    st.markdown(
                        f"""
                        <div class="spec-grid">
                            <div class="spec-box">
                                <div class="spec-title">🧱 Tekstur & Struktur</div>
                                <div class="spec-text">{html.escape(prof['tekstur'])}</div>
                            </div>
                            <div class="spec-box">
                                <div class="spec-title">🧪 Kisaran pH Alami</div>
                                <div class="spec-text">{html.escape(prof['ph'])}</div>
                            </div>
                            <div class="spec-box">
                                <div class="spec-title">💧 Karakteristik Drainase</div>
                                <div class="spec-text">{html.escape(prof['drainase'])}</div>
                            </div>
                            <div class="spec-box">
                                <div class="spec-title">🌿 Status Kesuburan</div>
                                <div class="spec-text">{html.escape(prof['kesuburan'])}</div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    # Distribusi Probabilitas Top-4 Kelas
                    paired_probs = sorted(
                        zip(class_names, row["_probs"]),
                        key=lambda x: x[1],
                        reverse=True,
                    )[:4]

                    bars_html = ["<div style='margin-top:0.5rem;'><div style='font-size:0.78rem; font-weight:800; color:#374151; text-transform:uppercase; letter-spacing:0.04em; margin-bottom:0.35rem;'>Distribusi Keyakinan Model (Top 4)</div>"]
                    for idx_b, (c_name, p_val) in enumerate(paired_probs):
                        pct = round(float(p_val) * 100, 2)
                        bar_color = "#1B4332" if idx_b == 0 else "#9CA3AF"
                        bars_html.append(
                            f"<div class='prob-row'>"
                            f"<div class='prob-header'><span>{html.escape(c_name)}</span><span>{pct:.2f}%</span></div>"
                            f"<div class='prob-track'><div class='prob-fill' style='width:{min(100.0, pct)}%; background:{bar_color};'></div></div>"
                            f"</div>"
                        )
                    bars_html.append("</div>")
                    st.markdown("".join(bars_html), unsafe_allow_html=True)

                    # Rekomendasi Agronomis
                    st.markdown(
                        f"<div class='reco-box'><b>📋 Rekomendasi Pengelolaan Pertanian Presisi:</b><br>{html.escape(prof['rekomendasi'])}</div>",
                        unsafe_allow_html=True,
                    )

        # --- TABEL & EKSPOR CSV ---
        st.divider()
        col_t, col_dl = st.columns([2.2, 1], vertical_alignment="center")
        with col_t:
            st.markdown("### 📑 Tabel Rekapitulasi Soil Profiler")
        with col_dl:
            csv_bytes = convert_df_to_csv(df_res)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            st.download_button(
                label="📥 Unduh Laporan Excel / CSV",
                data=csv_bytes,
                file_name=f"laporan_soil_profiler_kelompok5_{ts}.csv",
                mime="text/csv",
                type="primary",
                use_container_width=True,
            )

        display_df = df_res.drop(columns=["_probs"], errors="ignore")
        st.dataframe(display_df, hide_index=True, use_container_width=True)

    # --- FOOTER ---
    st.markdown(
        """
        <div class="app-footer">
            <b>Soil Profiler AI</b> • Proyek Tugas Akhir Mata Kuliah <b>Pertanian Presisi — Kelompok 5</b><br>
            Dikembangkan menggunakan Deep Learning (MobileNetV2) untuk Klasifikasi Jenis Tanah & Rekomendasi Pengelolaan Lahan
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
