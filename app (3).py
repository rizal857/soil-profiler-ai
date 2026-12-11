import html
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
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
# CUSTOM CSS MODERN, WELCOME CURTAIN, ANIMASI HALUS & KONTRAS TINGGI
# ==============================================================================
def inject_custom_css():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        html {
            scroll-behavior: smooth;
        }

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', sans-serif;
        }

        /* Latar belakang utama terang & bersih */
        .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"] {
            background: linear-gradient(180deg, #F3F7F4 0%, #FAF8F5 100%) !important;
            color: #163024 !important;
        }

        /* Header bar atas */
        [data-testid="stHeader"] {
            background: rgba(243, 247, 244, 0.88) !important;
            backdrop-filter: blur(8px);
        }
        [data-testid="stHeader"] button,
        [data-testid="stHeader"] svg {
            color: #163024 !important;
            fill: #163024 !important;
        }

        /* Judul & teks kontras tinggi (anti-dark-mode wash-out) */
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

        [data-testid="stMain"] [data-testid="stCaptionContainer"],
        [data-testid="stMain"] [data-testid="stCaptionContainer"] p,
        [data-testid="stMain"] .stCaption {
            color: #374151 !important;
            font-size: 0.9rem !important;
            font-weight: 500 !important;
            opacity: 1 !important;
        }

        [data-testid="stMain"] hr {
            border-color: #D5E0D9 !important;
        }

        /* ==============================================================
           KEYFRAMES ANIMASI & WELCOME CURTAIN
           ============================================================== */
        @keyframes curtainLiftUp {
            0% {
                opacity: 1;
                transform: translateY(0%);
                visibility: visible;
            }
            74% {
                opacity: 1;
                transform: translateY(0%);
                visibility: visible;
            }
            99% {
                opacity: 0.98;
                transform: translateY(-102%);
                visibility: visible;
            }
            100% {
                opacity: 0;
                transform: translateY(-105%);
                visibility: hidden;
                pointer-events: none;
            }
        }

        @keyframes curtainCardPop {
            0% {
                opacity: 0;
                transform: translateY(24px) scale(0.95);
            }
            100% {
                opacity: 1;
                transform: translateY(0) scale(1);
            }
        }

        @keyframes curtainBarFill {
            0% {
                width: 0%;
            }
            100% {
                width: 100%;
            }
        }

        @keyframes fadeUpSlide {
            0% {
                opacity: 0;
                transform: translateY(18px);
            }
            100% {
                opacity: 1;
                transform: translateY(0);
            }
        }

        @keyframes floatParticle {
            0%, 100% {
                transform: translateY(0px) translateX(0px) scale(1);
                opacity: 0.35;
            }
            50% {
                transform: translateY(-16px) translateX(8px) scale(1.15);
                opacity: 0.78;
            }
        }

        @keyframes pulseGlow {
            0%, 100% {
                box-shadow: 0 0 0 0 rgba(167, 243, 208, 0.38);
            }
            50% {
                box-shadow: 0 0 0 10px rgba(167, 243, 208, 0);
            }
        }

        @keyframes bounceArrow {
            0%, 100% {
                transform: translateY(0);
            }
            50% {
                transform: translateY(5px);
            }
        }

        /* ==============================================================
           WELCOME CURTAIN OVERLAY (TIRAI PEMBUKA SAAT WEB DIBUKA)
           ============================================================== */
        .welcome-curtain {
            position: fixed;
            inset: 0;
            width: 100vw;
            height: 100vh;
            z-index: 999999;
            background: radial-gradient(circle at 20% 20%, #1E4D37 0%, #102A1E 52%, #0A1B13 100%);
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            padding: 1.5rem;
            overflow: hidden;
            box-shadow: 0 24px 60px rgba(0, 0, 0, 0.45);
            animation: curtainLiftUp 2.85s cubic-bezier(0.77, 0, 0.175, 1) forwards;
        }

        /* Lapisan penampang tanah dekoratif di bagian bawah tirai */
        .curtain-soil-strata {
            position: absolute;
            bottom: 0;
            left: 0;
            width: 100%;
            height: 74px;
            display: flex;
            flex-direction: column;
            pointer-events: none;
        }
        .strata-o { height: 14px; background: #2B2118; width: 100%; }
        .strata-a { height: 22px; background: #4A3525; width: 100%; }
        .strata-b { height: 22px; background: #7C472B; width: 100%; }
        .strata-c { height: 16px; background: #5C534C; width: 100%; }

        .curtain-content {
            position: relative;
            z-index: 2;
            text-align: center;
            max-width: 620px;
            animation: curtainCardPop 0.65s ease-out both;
        }

        .curtain-emblem {
            width: 82px;
            height: 82px;
            margin: 0 auto 1.1rem auto;
            border-radius: 24px;
            background: linear-gradient(135deg, rgba(167, 243, 208, 0.22) 0%, rgba(45, 106, 79, 0.45) 100%);
            border: 1.5px solid rgba(167, 243, 208, 0.5);
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 2.5rem;
            animation: pulseGlow 2s infinite;
        }

        .curtain-kicker {
            display: inline-block;
            background: rgba(255, 255, 255, 0.12);
            border: 1px solid rgba(167, 243, 208, 0.35);
            color: #A7F3D0 !important;
            font-size: 0.78rem;
            font-weight: 800;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            padding: 0.35rem 0.95rem;
            border-radius: 999px;
            margin-bottom: 0.85rem;
        }

        .curtain-title {
            font-size: 2.75rem;
            font-weight: 800;
            color: #FFFFFF !important;
            letter-spacing: -0.02em;
            line-height: 1.12;
            margin: 0 0 0.55rem 0;
        }

        .curtain-desc {
            font-size: 1.02rem;
            color: #D8F3DC !important;
            line-height: 1.55;
            margin: 0 0 1.45rem 0;
        }

        .curtain-progress-wrap {
            width: 280px;
            max-width: 85vw;
            margin: 0 auto;
        }

        .curtain-progress-track {
            width: 100%;
            height: 7px;
            background: rgba(255, 255, 255, 0.16);
            border-radius: 999px;
            overflow: hidden;
            margin-bottom: 0.5rem;
        }

        .curtain-progress-fill {
            height: 100%;
            background: linear-gradient(90deg, #6EE7B7 0%, #FDE68A 100%);
            border-radius: 999px;
            animation: curtainBarFill 2.05s ease-in-out forwards;
        }

        .curtain-status-text {
            font-size: 0.78rem;
            font-weight: 600;
            color: #A7F3D0 !important;
            letter-spacing: 0.03em;
        }

        /* ==============================================================
           HERO BANNER DENGAN PARTIKEL TANAH & DAUN MENGAMBANG
           ============================================================== */
        .hero-card {
            position: relative;
            overflow: hidden;
            background: linear-gradient(135deg, #123324 0%, #1E4D37 52%, #4A3525 100%);
            border-radius: 22px;
            padding: 2.3rem 2.5rem;
            color: #FFFFFF !important;
            box-shadow: 0 16px 36px rgba(20, 54, 38, 0.18);
            margin-bottom: 1.6rem;
            border: 1px solid rgba(255, 255, 255, 0.15);
            animation: fadeUpSlide 0.75s ease-out both;
        }

        .hero-particle {
            position: absolute;
            border-radius: 50%;
            pointer-events: none;
            animation: floatParticle 6s ease-in-out infinite;
        }
        .hp-1 { width: 14px; height: 14px; background: #A7F3D0; top: 18%; right: 12%; animation-delay: 0s; }
        .hp-2 { width: 22px; height: 22px; background: #D4A373; bottom: 20%; right: 22%; animation-delay: 1.4s; }
        .hp-3 { width: 10px; height: 10px; background: #FDE68A; top: 32%; right: 30%; animation-delay: 2.5s; }
        .hp-4 { width: 18px; height: 18px; background: #6EE7B7; bottom: 15%; right: 8%; animation-delay: 0.8s; }
        .hp-5 { width: 9px; height: 9px; background: #E9D8A6; top: 15%; right: 42%; animation-delay: 3.1s; }

        .hero-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            background: rgba(255, 255, 255, 0.16);
            border: 1px solid rgba(255, 255, 255, 0.3);
            color: #F0FDF4 !important;
            padding: 0.45rem 1rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 700;
            letter-spacing: 0.03em;
            text-transform: uppercase;
            margin-bottom: 0.95rem;
            animation: pulseGlow 3s infinite;
        }

        [data-testid="stMain"] .hero-card .hero-title {
            font-size: 2.5rem !important;
            font-weight: 800 !important;
            margin: 0 0 0.5rem 0 !important;
            letter-spacing: -0.02em;
            line-height: 1.15;
            color: #FFFFFF !important;
        }

        [data-testid="stMain"] .hero-card .hero-subtitle {
            font-size: 1.04rem !important;
            color: #E2F1E8 !important;
            margin: 0 0 1.25rem 0 !important;
            max-width: 780px;
            line-height: 1.6;
        }

        .hero-pills {
            display: flex;
            flex-wrap: wrap;
            gap: 0.55rem;
            margin-bottom: 1.35rem;
        }

        .hero-pill {
            background: rgba(12, 33, 23, 0.55);
            border: 1px solid rgba(255, 255, 255, 0.22);
            color: #F2FBF6 !important;
            font-size: 0.8rem;
            font-weight: 600;
            padding: 0.36rem 0.82rem;
            border-radius: 8px;
        }

        .hero-cta-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.8rem;
            align-items: center;
        }

        .hero-btn-primary {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            background: #ECFDF5;
            color: #123324 !important;
            text-decoration: none !important;
            font-weight: 800;
            font-size: 0.9rem;
            padding: 0.65rem 1.25rem;
            border-radius: 12px;
            box-shadow: 0 6px 18px rgba(0, 0, 0, 0.18);
            transition: transform 0.2s ease, background 0.2s ease;
        }
        .hero-btn-primary:hover {
            transform: translateY(-2px);
            background: #FFFFFF;
        }

        .hero-scroll-hint {
            color: #D1FAE5 !important;
            font-size: 0.84rem;
            font-weight: 600;
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
        }
        .scroll-arrow {
            display: inline-block;
            animation: bounceArrow 1.5s infinite;
        }

        /* ==============================================================
           SECTION PENGANTAR & KARTU EDUKASI (SEBELUM FUNGSI UTAMA)
           ============================================================== */
        .section-eyebrow {
            display: inline-block;
            font-size: 0.76rem;
            font-weight: 800;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #1B4332 !important;
            background: #DCFCE7;
            border: 1px solid #86EFAC;
            padding: 0.25rem 0.75rem;
            border-radius: 999px;
            margin-bottom: 0.4rem;
        }

        .intro-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 1.1rem;
            margin: 0.8rem 0 1.6rem 0;
        }

        @media (max-width: 900px) {
            .intro-grid {
                grid-template-columns: 1fr;
            }
            [data-testid="stMain"] .hero-card .hero-title {
                font-size: 1.85rem !important;
            }
            .curtain-title {
                font-size: 2rem !important;
            }
        }

        .intro-card {
            background: #FFFFFF;
            border: 1px solid #D5E0D9;
            border-radius: 18px;
            padding: 1.35rem 1.4rem;
            box-shadow: 0 6px 20px rgba(20, 54, 38, 0.05);
            transition: transform 0.25s ease, box-shadow 0.25s ease, border-color 0.25s ease;
            animation: fadeUpSlide 0.8s ease-out both;
        }
        .intro-card:nth-child(1) { animation-delay: 0.1s; }
        .intro-card:nth-child(2) { animation-delay: 0.22s; }
        .intro-card:nth-child(3) { animation-delay: 0.34s; }

        .intro-card:hover {
            transform: translateY(-4px);
            box-shadow: 0 12px 26px rgba(20, 54, 38, 0.11);
            border-color: #2D6A4F;
        }

        .intro-icon-box {
            width: 44px;
            height: 44px;
            border-radius: 12px;
            background: linear-gradient(135deg, #ECFDF5 0%, #D1FAE5 100%);
            border: 1px solid #A7F3D0;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.35rem;
            margin-bottom: 0.85rem;
        }

        .intro-card-title {
            font-size: 1.05rem;
            font-weight: 800;
            color: #143626 !important;
            margin-bottom: 0.45rem;
        }

        .intro-card-desc {
            font-size: 0.89rem;
            color: #374151 !important;
            line-height: 1.55;
            margin: 0;
        }

        /* Workflow 3 Langkah */
        .step-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 1rem;
            margin: 0.7rem 0 1.4rem 0;
        }
        @media (max-width: 900px) {
            .step-grid {
                grid-template-columns: 1fr;
            }
        }

        .step-card {
            background: linear-gradient(180deg, #FFFFFF 0%, #F6FAF7 100%);
            border: 1px solid #D5E0D9;
            border-radius: 16px;
            padding: 1.15rem 1.25rem;
            position: relative;
            transition: transform 0.2s ease, border-color 0.2s ease;
        }
        .step-card:hover {
            transform: translateY(-3px);
            border-color: #1B4332;
        }

        .step-num {
            display: inline-block;
            background: #1B4332;
            color: #FFFFFF !important;
            font-size: 0.75rem;
            font-weight: 800;
            padding: 0.2rem 0.6rem;
            border-radius: 6px;
            margin-bottom: 0.55rem;
        }

        .step-title {
            font-size: 0.98rem;
            font-weight: 800;
            color: #143626 !important;
            margin-bottom: 0.3rem;
        }

        .step-desc {
            font-size: 0.86rem;
            color: #4B5563 !important;
            line-height: 1.48;
            margin: 0;
        }

        /* Pembatas Visual Menuju Area Fungsi Utama */
        .workspace-banner {
            background: linear-gradient(90deg, #ECFDF5 0%, #F4F8F5 100%);
            border: 1px solid #A7F3D0;
            border-left: 6px solid #1B4332;
            border-radius: 16px;
            padding: 1.2rem 1.45rem;
            margin: 1rem 0 1.25rem 0;
            box-shadow: 0 6px 18px rgba(20, 54, 38, 0.05);
        }
        .workspace-banner h3 {
            margin: 0.25rem 0 0.3rem 0 !important;
            font-size: 1.35rem !important;
            color: #143626 !important;
        }
        .workspace-banner p {
            margin: 0 !important;
            font-size: 0.92rem !important;
            color: #374151 !important;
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
           SIDEBAR DARK FOREST THEME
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

        [data-testid="stSidebar"] button {
            background-color: #1B4332 !important;
            color: #ECFDF5 !important;
            border: 1px solid rgba(167, 243, 208, 0.3) !important;
            border-radius: 10px !important;
            font-weight: 700 !important;
        }
        [data-testid="stSidebar"] button:hover {
            background-color: #2D6A4F !important;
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


def render_welcome_curtain():
    """
    Merender tirai pembuka (Welcome Curtain) satu kali saat halaman pertama dibuka
    atau saat pengguna menekan tombol 'Putar Ulang Welcome Curtain' di sidebar.
    """
    if "curtain_play_id" not in st.session_state:
        st.session_state.curtain_play_id = 1
    if "curtain_rendered_for" not in st.session_state:
        st.session_state.curtain_rendered_for = 0

    if st.session_state.curtain_rendered_for != st.session_state.curtain_play_id:
        st.session_state.curtain_rendered_for = st.session_state.curtain_play_id
        play_id = st.session_state.curtain_play_id
        st.markdown(
            f"""
            <div id="welcome-curtain-{play_id}" class="welcome-curtain">
                <span class="hero-particle hp-1"></span>
                <span class="hero-particle hp-2"></span>
                <span class="hero-particle hp-3"></span>
                <span class="hero-particle hp-4"></span>
                <div class="curtain-content">
                    <div class="curtain-emblem">🌱</div>
                    <div class="curtain-kicker">Pertanian Presisi • Kelompok 5</div>
                    <h1 class="curtain-title">Soil Profiler AI</h1>
                    <p class="curtain-desc">
                        Selamat datang di platform pemetaan profil tanah cerdas.<br>
                        Pelajari karakteristik horizon & tekstur tanah sebelum memulai pengujian sampel lahan.
                    </p>
                    <div class="curtain-progress-wrap">
                        <div class="curtain-progress-track">
                            <div class="curtain-progress-fill"></div>
                        </div>
                        <div class="curtain-status-text">Membuka Pengantar & Laboratorium Tanah...</div>
                    </div>
                </div>
                <div class="curtain-soil-strata">
                    <div class="strata-o"></div>
                    <div class="strata-a"></div>
                    <div class="strata-b"></div>
                    <div class="strata-c"></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ==============================================================================
# WIDGET ANIMASI INTERAKTIF TANAH (HORIZON + SIMULATOR 8 JENIS TANAH)
# ==============================================================================
def render_interactive_soil_lab():
    """Merender komponen HTML5 Canvas + JS interaktif untuk eksplorasi profil tanah."""
    interactive_html = """
    <!DOCTYPE html>
    <html lang="id">
    <head>
    <meta charset="UTF-8" />
    <style>
      * { box-sizing: border-box; margin: 0; padding: 0; font-family: 'Segoe UI', system-ui, -apple-system, sans-serif; }
      body { background: transparent; color: #163024; padding: 4px; }

      .lab-wrapper {
        background: #FFFFFF;
        border: 1px solid #D5E0D9;
        border-radius: 20px;
        padding: 18px 20px;
        box-shadow: 0 8px 24px rgba(20, 54, 38, 0.06);
      }

      .lab-topbar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 10px;
        margin-bottom: 14px;
        border-bottom: 1px solid #E5ECE8;
        padding-bottom: 12px;
      }

      .lab-title-group h3 {
        font-size: 1.1rem;
        font-weight: 800;
        color: #143626;
      }
      .lab-title-group p {
        font-size: 0.82rem;
        color: #4B5563;
        margin-top: 2px;
      }

      .mode-switch {
        display: flex;
        gap: 6px;
        background: #E6EFEA;
        padding: 4px;
        border-radius: 12px;
      }

      .mode-btn {
        border: none;
        background: transparent;
        color: #1B4332;
        font-weight: 700;
        font-size: 0.82rem;
        padding: 7px 13px;
        border-radius: 9px;
        cursor: pointer;
        transition: all 0.2s ease;
      }
      .mode-btn.active {
        background: #1B4332;
        color: #FFFFFF;
        box-shadow: 0 2px 8px rgba(27, 67, 50, 0.25);
      }

      .grid-2 {
        display: grid;
        grid-template-columns: 1.05fr 1fr;
        gap: 18px;
        align-items: stretch;
      }
      @media (max-width: 780px) {
        .grid-2 { grid-template-columns: 1fr; }
      }

      /* Canvas Box */
      .canvas-card {
        background: #F4F8F5;
        border: 1px solid #DCE6E0;
        border-radius: 16px;
        padding: 12px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
      }

      canvas {
        width: 100%;
        height: 290px;
        border-radius: 12px;
        display: block;
        cursor: pointer;
        background: #EAF4EE;
      }

      .canvas-controls {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-top: 10px;
        gap: 8px;
        flex-wrap: wrap;
      }

      .action-rain-btn {
        background: linear-gradient(135deg, #1B4332 0%, #2D6A4F 100%);
        color: #FFFFFF;
        border: none;
        border-radius: 9px;
        padding: 7px 14px;
        font-size: 0.8rem;
        font-weight: 700;
        cursor: pointer;
        transition: transform 0.15s ease;
      }
      .action-rain-btn:hover { transform: scale(1.03); }

      .hint-text {
        font-size: 0.77rem;
        color: #4B5563;
        font-weight: 600;
      }

      /* Info Panel */
      .info-panel {
        background: #FAFDFB;
        border: 1px solid #DCE6E0;
        border-radius: 16px;
        padding: 16px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
      }

      .layer-pills {
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
        margin-bottom: 12px;
      }

      .layer-pill {
        border: 1px solid #CBD5E1;
        background: #FFFFFF;
        color: #1F2937;
        font-size: 0.78rem;
        font-weight: 700;
        padding: 5px 10px;
        border-radius: 8px;
        cursor: pointer;
        transition: all 0.18s ease;
      }
      .layer-pill:hover { border-color: #1B4332; }
      .layer-pill.active {
        background: #1B4332;
        color: #FFFFFF;
        border-color: #1B4332;
      }

      .detail-badge {
        display: inline-block;
        background: #DCFCE7;
        color: #14532D;
        font-size: 0.74rem;
        font-weight: 800;
        padding: 3px 9px;
        border-radius: 999px;
        margin-bottom: 6px;
      }

      .detail-title {
        font-size: 1.12rem;
        font-weight: 800;
        color: #143626;
        margin-bottom: 6px;
      }

      .detail-desc {
        font-size: 0.86rem;
        color: #374151;
        line-height: 1.5;
        margin-bottom: 12px;
      }

      .bar-group { margin-bottom: 8px; }
      .bar-label {
        display: flex;
        justify-content: space-between;
        font-size: 0.78rem;
        font-weight: 700;
        color: #1F2937;
        margin-bottom: 3px;
      }
      .bar-track {
        width: 100%;
        height: 8px;
        background: #E5E7EB;
        border-radius: 999px;
        overflow: hidden;
      }
      .bar-fill {
        height: 100%;
        border-radius: 999px;
        transition: width 0.55s cubic-bezier(0.22, 1, 0.36, 1);
      }

      .agronomy-tip {
        background: #ECFDF5;
        border-left: 4px solid #1B4332;
        border-radius: 8px;
        padding: 9px 11px;
        font-size: 0.82rem;
        color: #143626;
        line-height: 1.45;
        margin-top: 8px;
      }

      .hidden { display: none !important; }
    </style>
    </head>
    <body>
    <div class="lab-wrapper">
      <div class="lab-topbar">
        <div class="lab-title-group">
          <h3>🌍 Simulasi Interaktif Profil & Tekstur Tanah</h3>
          <p>Klik lapisan tanah atau jenis tanah untuk melihat animasi infiltrasi air, pori agregat, dan karakteristik agronomisnya</p>
        </div>
        <div class="mode-switch">
          <button id="btnModeHorizon" class="mode-btn active" onclick="setMode('horizon')">🌱 Penampang Horizon Tanah</button>
          <button id="btnModeTexture" class="mode-btn" onclick="setMode('texture')">🔬 Simulator 8 Jenis Tanah</button>
        </div>
      </div>

      <!-- MODE 1: HORIZON TANAH -->
      <div id="viewHorizon" class="grid-2">
        <div class="canvas-card">
          <canvas id="horizonCanvas" width="520" height="290"></canvas>
          <div class="canvas-controls">
            <button class="action-rain-btn" onclick="triggerRainBurst()">💧 Simulasikan Irigasi / Hujan</button>
            <span class="hint-text">Klik langsung lapisan O, A, B, atau C pada animasi</span>
          </div>
        </div>

        <div class="info-panel">
          <div>
            <div class="layer-pills">
              <button class="layer-pill active" id="pill-O" onclick="selectHorizon(0)">Horizon O (Organik)</button>
              <button class="layer-pill" id="pill-A" onclick="selectHorizon(1)">Horizon A (Topsoil)</button>
              <button class="layer-pill" id="pill-B" onclick="selectHorizon(2)">Horizon B (Subsoil)</button>
              <button class="layer-pill" id="pill-C" onclick="selectHorizon(3)">Horizon C (Bahan Induk)</button>
            </div>
            <span class="detail-badge" id="hBadge">KEDALAMAN 0 – 5 CM • ZONA SERASAH</span>
            <div class="detail-title" id="hTitle">Horizon O — Lapisan Humus & Bahan Organik</div>
            <p class="detail-desc" id="hDesc">
              Tersusun atas akumulasi serasah daun, sisa tanaman terdekomposisi, dan humus gelap. Menjadi sumber energi utama mikroorganisme tanah serta pelindung permukaan dari erosi percik hujan.
            </p>
            <div class="bar-group">
              <div class="bar-label"><span>Kandungan Bahan Organik</span><span id="hOrgVal">85%</span></div>
              <div class="bar-track"><div class="bar-fill" id="hOrgBar" style="width:85%; background:#1B4332;"></div></div>
            </div>
            <div class="bar-group">
              <div class="bar-label"><span>Aktivitas Mikroba & Akar Aktif</span><span id="hBioVal">92%</span></div>
              <div class="bar-track"><div class="bar-fill" id="hBioBar" style="width:92%; background:#2D6A4F;"></div></div>
            </div>
          </div>
          <div class="agronomy-tip" id="hTip">
            <b>Relevansi Pengambilan Sampel AI:</b> Foto permukaan tanah yang diambil kamera HP menangkap kombinasi warna dan tekstur Horizon O dan A bagian atas.
          </div>
        </div>
      </div>

      <!-- MODE 2: SIMULATOR 8 JENIS TANAH -->
      <div id="viewTexture" class="grid-2 hidden">
        <div class="canvas-card">
          <canvas id="textureCanvas" width="520" height="290"></canvas>
          <div class="canvas-controls">
            <button class="action-rain-btn" onclick="triggerPercolation()">💦 Uji Kecepatan Peresapan Air</button>
            <span class="hint-text" id="drainSpeedLabel">Kecepatan Infiltrasi: Sedang – Baik</span>
          </div>
        </div>

        <div class="info-panel">
          <div>
            <div class="layer-pills" id="soilButtonsContainer"></div>
            <span class="detail-badge" id="sBadge">PH ALAMI: 5,5 – 7,5</span>
            <div class="detail-title" id="sTitle">Alluvial Soil — Tanah Aluvial</div>
            <p class="detail-desc" id="sDesc">
              Endapan material halus sungai yang subur dengan struktur gembur berlapis dan daya dukung tinggi bagi tanaman pangan.
            </p>
            <div class="bar-group">
              <div class="bar-label"><span>Fraksi Pasir (Sand)</span><span id="sSandVal">35%</span></div>
              <div class="bar-track"><div class="bar-fill" id="sSandBar" style="width:35%; background:#C9B07A;"></div></div>
            </div>
            <div class="bar-group">
              <div class="bar-label"><span>Fraksi Debu (Silt)</span><span id="sSiltVal">40%</span></div>
              <div class="bar-track"><div class="bar-fill" id="sSiltBar" style="width:40%; background:#8D7B68;"></div></div>
            </div>
            <div class="bar-group">
              <div class="bar-label"><span>Fraksi Liat / Organik (Clay/Org)</span><span id="sClayVal">25%</span></div>
              <div class="bar-track"><div class="bar-fill" id="sClayBar" style="width:25%; background:#5C4033;"></div></div>
            </div>
          </div>
          <div class="agronomy-tip" id="sTip">
            <b>Komoditas Unggulan:</b> Padi sawah, jagung, kedelai, tebu, dan hortikultura dataran rendah.
          </div>
        </div>
      </div>
    </div>

    <script>
      let currentMode = 'horizon';
      let selectedHorizonIdx = 0;
      let selectedSoilIdx = 0;
      let tick = 0;

      const horizons = [
        {
          id: 'O',
          badge: 'KEDALAMAN 0 – 5 CM • ZONA SERASAH',
          title: 'Horizon O — Lapisan Humus & Bahan Organik',
          desc: 'Tersusun atas akumulasi serasah daun, sisa tanaman terdekomposisi, dan humus gelap. Menjadi sumber energi utama mikroorganisme tanah serta pelindung permukaan dari erosi percik hujan.',
          org: 85, bio: 92,
          tip: 'Relevansi Pengambilan Sampel AI: Foto permukaan tanah yang diambil kamera HP menangkap kombinasi warna dan tekstur Horizon O dan A bagian atas.'
        },
        {
          id: 'A',
          badge: 'KEDALAMAN 5 – 25 CM • ZONA OLAH TANAH',
          title: 'Horizon A (Topsoil) — Zona Perakaran Utama',
          desc: 'Campuran mineral lapuk dan humus berwarna gelap dengan struktur remah. Mayoritas serapan unsur hara N, P, K dan air oleh akar tanaman semusim terjadi pada lapisan ini.',
          org: 62, bio: 88,
          tip: 'Praktik Pertanian Presisi: Pengambilan sampel uji kesuburan dan pengukuran pH standar dilakukan pada kedalaman zona perakaran 0–20 cm ini.'
        },
        {
          id: 'B',
          badge: 'KEDALAMAN 25 – 75 CM • ZONA AKUMULASI',
          title: 'Horizon B (Subsoil) — Lapisan Iliviasi Mineral & Liat',
          desc: 'Lebih padat dan berwarna lebih cerah atau kemerahan akibat akumulasi partikel liat, oksida besi (Fe), dan aluminium (Al) yang tercuci dari lapisan atas.',
          org: 22, bio: 38,
          tip: 'Implikasi Drainase: Jika Horizon B terlalu padat (hardpan), peresapan air terhambat sehingga diperlukan pengolahan tanah dalam (subsoiling).'
        },
        {
          id: 'C',
          badge: 'KEDALAMAN > 75 CM • REGOLIT',
          title: 'Horizon C — Bahan Induk & Batuan Lapuk',
          desc: 'Terdiri atas pecahan batuan induk yang mulai mengalami pelapukan fisik dan kimia, sangat sedikit mengandung bahan organik maupun aktivitas biologi.',
          org: 5, bio: 10,
          tip: 'Karakteristik Genesis Tanah: Sifat mineral pada Horizon C menentukan warna dasar dan kandungan hara bawaan jenis tanah di atasnya.'
        }
      ];

      const soilsData = [
        {
          name: 'Alluvial Soil', label: 'Alluvial', color: '#8D7B68', grainSize: 4.2, grainCount: 55, speed: 2.1,
          drainText: 'Sedang – Baik (Seimbang)', badge: 'PH ALAMI: 5,5 – 7,5',
          title: 'Alluvial Soil — Tanah Aluvial (Endapan Sungai)',
          desc: 'Endapan material halus sungai yang subur dengan struktur gembur berlapis dan kaya mineral hara bagi tanaman pangan.',
          sand: 35, silt: 40, clay: 25,
          tip: 'Komoditas Unggulan: Padi sawah, jagung, kedelai, tebu, dan hortikultura dataran rendah.'
        },
        {
          name: 'Black Soil', label: 'Black', color: '#2B2D2F', grainSize: 2.5, grainCount: 80, speed: 0.85,
          drainText: 'Lambat (Daya Ikat Air Tinggi)', badge: 'PH ALAMI: 6,5 – 8,2',
          title: 'Black Soil — Tanah Hitam / Grumusol (Vertisol)',
          desc: 'Didominasi mineral liat montmorillonit yang mengembang saat basah dan membentuk rekahan lebar saat kemarau.',
          sand: 15, silt: 25, clay: 60,
          tip: 'Komoditas Unggulan: Padi, jagung, kapas, sorgum, dan bawang merah dengan pengaturan guludan drainase.'
        },
        {
          name: 'Clay Soil', label: 'Clay', color: '#A47551', grainSize: 2.2, grainCount: 90, speed: 0.65,
          drainText: 'Sangat Lambat (Pori Mikro Rapat)', badge: 'PH ALAMI: 5,0 – 6,8',
          title: 'Clay Soil — Tanah Liat (Lempung Berat)',
          desc: 'Partikel sangat halus dan rapat dengan kapasitas tukar kation (KTK) tinggi, mampu menahan air dan hara dalam waktu lama.',
          sand: 12, silt: 28, clay: 60,
          tip: 'Perlakuan Presisi: Tambahkan kompos matang & sekam bakar untuk membentuk agregat remah agar aerasi akar meningkat.'
        },
        {
          name: 'Laterite Soil', label: 'Laterite', color: '#9E472A', grainSize: 5.5, grainCount: 48, speed: 2.9,
          drainText: 'Cepat – Berlebihan (Rawan Pencucian)', badge: 'PH ALAMI: 4,5 – 5,8',
          title: 'Laterite Soil — Tanah Laterit (Kaya Oksida Besi)',
          desc: 'Tanah merah karat dengan konkresi besi/aluminium akibat pelindihan intensif di wilayah tropis basah.',
          sand: 48, silt: 20, clay: 32,
          tip: 'Perlakuan Presisi: Berikan dolomit, fosfat alam, dan pupuk organik tinggi; ideal untuk karet, sawit, kopi, & singkong.'
        },
        {
          name: 'Loamy Soil', label: 'Loamy', color: '#5C4033', grainSize: 3.8, grainCount: 62, speed: 1.9,
          drainText: 'Optimal (Aerasi & Simpan Air Ideal)', badge: 'PH ALAMI: 6,0 – 7,0',
          title: 'Loamy Soil — Tanah Lempung Subur (Loam)',
          desc: 'Kombinasi seimbang fraksi pasir, debu, dan liat berstruktur remah yang menjadi media tumbuh ideal bagi hampir semua tanaman.',
          sand: 40, silt: 40, clay: 20,
          tip: 'Komoditas Unggulan: Hortikultura intensif (cabai, tomat, kentang, kubis), palawija, dan buah-buahan.'
        },
        {
          name: 'Peat Soil', label: 'Peat', color: '#3B2F2F', grainSize: 4.8, grainCount: 52, speed: 1.1,
          drainText: 'Terhambat (Muka Air Tinggi)', badge: 'PH ALAMI: 3,2 – 4,8',
          title: 'Peat Soil — Tanah Gambut (Organosol)',
          desc: 'Tanah organik berserat dari akumulasi sisa tumbuhan dengan kemasaman tinggi dan kapasitas simpan air seperti spons.',
          sand: 10, silt: 15, clay: 75,
          tip: 'Perlakuan Presisi: Pertahankan tata air mikro (blocking kanal), aplikasikan abu sekam, dolomit, serta hara mikro Cu & Zn.'
        },
        {
          name: 'Red Soil', label: 'Red', color: '#B84A39', grainSize: 3.5, grainCount: 65, speed: 2.2,
          drainText: 'Baik – Agak Cepat', badge: 'PH ALAMI: 4,8 – 6,2',
          title: 'Red Soil — Tanah Merah (Latosol)',
          desc: 'Warna merah bata seragam akibat kandungan oksida besi tinggi dengan agregat halus yang mudah diolah.',
          sand: 38, silt: 24, clay: 38,
          tip: 'Komoditas Unggulan: Kacang tanah, ubi jalar, jagung, teh, dan tanaman buah tropis.'
        },
        {
          name: 'Sandy Soil', label: 'Sandy', color: '#C9B07A', grainSize: 6.8, grainCount: 42, speed: 4.2,
          drainText: 'Sangat Cepat (Pori Makro Besar)', badge: 'PH ALAMI: 5,5 – 7,0',
          title: 'Sandy Soil — Tanah Berpasir (Regosol)',
          desc: 'Didominasi butiran pasir kasar berpori besar sehingga air dan pupuk cepat lolos meresap ke lapisan bawah.',
          sand: 78, silt: 14, clay: 8,
          tip: 'Perlakuan Presisi: Tambahkan biochar & kompos serta terapkan pemupukan bertahap (split dose); cocok untuk semangka & melon.'
        }
      ];

      // Inisialisasi tombol 8 jenis tanah
      const soilBtnsDiv = document.getElementById('soilButtonsContainer');
      soilsData.forEach((s, i) => {
        const b = document.createElement('button');
        b.className = 'layer-pill' + (i === 0 ? ' active' : '');
        b.id = 'soil-pill-' + i;
        b.innerHTML = `<span style="display:inline-block;width:9px;height:9px;border-radius:2px;background:${s.color};margin-right:5px;"></span>${s.label}`;
        b.onclick = () => selectSoil(i);
        soilBtnsDiv.appendChild(b);
      });

      function setMode(mode) {
        currentMode = mode;
        document.getElementById('btnModeHorizon').classList.toggle('active', mode === 'horizon');
        document.getElementById('btnModeTexture').classList.toggle('active', mode === 'texture');
        document.getElementById('viewHorizon').classList.toggle('hidden', mode !== 'horizon');
        document.getElementById('viewTexture').classList.toggle('hidden', mode !== 'texture');
      }

      function selectHorizon(idx) {
        selectedHorizonIdx = idx;
        horizons.forEach((h, i) => {
          document.getElementById('pill-' + h.id).classList.toggle('active', i === idx);
        });
        const h = horizons[idx];
        document.getElementById('hBadge').textContent = h.badge;
        document.getElementById('hTitle').textContent = h.title;
        document.getElementById('hDesc').textContent = h.desc;
        document.getElementById('hOrgVal').textContent = h.org + '%';
        document.getElementById('hOrgBar').style.width = h.org + '%';
        document.getElementById('hBioVal').textContent = h.bio + '%';
        document.getElementById('hBioBar').style.width = h.bio + '%';
        document.getElementById('hTip').innerHTML = '<b>' + h.tip.split(':')[0] + ':</b>' + h.tip.slice(h.tip.indexOf(':') + 1);
      }

      function selectSoil(idx) {
        selectedSoilIdx = idx;
        soilsData.forEach((_, i) => {
          document.getElementById('soil-pill-' + i).classList.toggle('active', i === idx);
        });
        const s = soilsData[idx];
        document.getElementById('drainSpeedLabel').textContent = 'Kecepatan Infiltrasi: ' + s.drainText;
        document.getElementById('sBadge').textContent = s.badge;
        document.getElementById('sTitle').textContent = s.title;
        document.getElementById('sDesc').textContent = s.desc;
        document.getElementById('sSandVal').textContent = s.sand + '%';
        document.getElementById('sSandBar').style.width = s.sand + '%';
        document.getElementById('sSiltVal').textContent = s.silt + '%';
        document.getElementById('sSiltBar').style.width = s.silt + '%';
        document.getElementById('sClayVal').textContent = s.clay + '%';
        document.getElementById('sClayBar').style.width = s.clay + '%';
        document.getElementById('sTip').innerHTML = '<b>' + s.tip.split(':')[0] + ':</b>' + s.tip.slice(s.tip.indexOf(':') + 1);
        rebuildSoilGrains();
      }

      // ======================================================================
      // ANIMASI CANVAS 1: HORIZON TANAH + AKAR + INFILTRASI AIR
      // ======================================================================
      const hCanvas = document.getElementById('horizonCanvas');
      const hCtx = hCanvas.getContext('2d');
      let raindrops = [];

      function spawnDrops(count) {
        for (let i = 0; i < count; i++) {
          raindrops.push({
            x: 35 + Math.random() * 450,
            y: 15 + Math.random() * 45,
            vy: 1.4 + Math.random() * 1.1,
            r: 2.8 + Math.random() * 1.5,
            alpha: 0.9
          });
        }
      }
      spawnDrops(14);

      function triggerRainBurst() {
        spawnDrops(24);
      }

      const layerRects = [
        { y: 68, h: 36, color: '#2B2118', label: 'Horizon O (Organik)' },
        { y: 104, h: 66, color: '#4A3525', label: 'Horizon A (Topsoil)' },
        { y: 170, h: 72, color: '#8C5332', label: 'Horizon B (Subsoil)' },
        { y: 242, h: 48, color: '#7D746D', label: 'Horizon C (Bahan Induk)' }
      ];

      hCanvas.addEventListener('click', (e) => {
        const rect = hCanvas.getBoundingClientRect();
        const scaleY = hCanvas.height / rect.height;
        const clickY = (e.clientY - rect.top) * scaleY;
        layerRects.forEach((lr, idx) => {
          if (clickY >= lr.y && clickY <= lr.y + lr.h) {
            selectHorizon(idx);
          }
        });
      });

      function drawHorizonScene() {
        hCtx.clearRect(0, 0, hCanvas.width, hCanvas.height);

        // Langit lembut di atas permukaan tanah
        const skyGrad = hCtx.createLinearGradient(0, 0, 0, 68);
        skyGrad.addColorStop(0, '#D8F3DC');
        skyGrad.addColorStop(1, '#F0FDF4');
        hCtx.fillStyle = skyGrad;
        hCtx.fillRect(0, 0, 520, 68);

        // Gambar 4 Lapisan Horizon
        layerRects.forEach((lr, idx) => {
          hCtx.fillStyle = lr.color;
          hCtx.fillRect(0, lr.y, 520, lr.h);

          // Tekstur butiran statis deterministik per lapisan
          hCtx.fillStyle = idx === 3 ? 'rgba(255,255,255,0.16)' : 'rgba(255,255,255,0.08)';
          for (let g = 0; g < 22; g++) {
            const gx = ((g * 73 + idx * 41) % 490) + 12;
            const gy = lr.y + ((g * 29 + idx * 17) % (lr.h - 10)) + 5;
            hCtx.beginPath();
            hCtx.arc(gx, gy, idx === 3 ? 4.2 : 2.1, 0, Math.PI * 2);
            hCtx.fill();
          }

          // Highlight lapisan aktif
          if (idx === selectedHorizonIdx) {
            hCtx.strokeStyle = '#6EE7B7';
            hCtx.lineWidth = 3;
            hCtx.strokeRect(2, lr.y + 1.5, 516, lr.h - 3);
          }

          // Label lapisan
          hCtx.fillStyle = '#FFFFFF';
          hCtx.font = 'bold 12px sans-serif';
          hCtx.fillText(lr.label, 14, lr.y + 21);
        });

        // Gambar Tanaman & Akar Bergoyang Lembut
        const plantsX = [140, 265, 390];
        plantsX.forEach((px, pIdx) => {
          const sway = Math.sin(tick * 0.04 + pIdx) * 4;
          hCtx.strokeStyle = '#1B4332';
          hCtx.lineWidth = 3;
          hCtx.beginPath();
          hCtx.moveTo(px, 68);
          hCtx.quadraticCurveTo(px + sway * 0.5, 42, px + sway, 24);
          hCtx.stroke();

          hCtx.fillStyle = '#2D6A4F';
          hCtx.beginPath();
          hCtx.ellipse(px - 10 + sway * 0.7, 42, 11, 5, -0.45, 0, Math.PI * 2);
          hCtx.fill();
          hCtx.beginPath();
          hCtx.ellipse(px + 11 + sway * 0.8, 34, 11, 5, 0.45, 0, Math.PI * 2);
          hCtx.fill();

          // Akar menembus Horizon O & A
          hCtx.strokeStyle = 'rgba(245, 222, 179, 0.78)';
          hCtx.lineWidth = 1.6;
          [-14, -5, 4, 15].forEach((offset, rIdx) => {
            hCtx.beginPath();
            hCtx.moveTo(px, 68);
            hCtx.quadraticCurveTo(
              px + offset * 0.7 + Math.sin(tick * 0.03 + rIdx) * 2,
              110,
              px + offset * 1.4,
              152 + (rIdx % 2) * 14
            );
            hCtx.stroke();
          });
        });

        // Denyut mikroba tanah di Horizon A
        for (let m = 0; m < 7; m++) {
          const mx = 75 + m * 62;
          const my = 128 + (m % 2) * 20;
          const pulseR = 3 + Math.sin(tick * 0.08 + m) * 1.8;
          hCtx.fillStyle = 'rgba(167, 243, 208, 0.55)';
          hCtx.beginPath();
          hCtx.arc(mx, my, Math.max(1.5, pulseR), 0, Math.PI * 2);
          hCtx.fill();
        }

        // Animasi tetesan air meresap ke dalam tanah
        for (let i = raindrops.length - 1; i >= 0; i--) {
          const d = raindrops[i];
          const slowFactor = d.y < 68 ? 1.3 : (d.y < 170 ? 0.65 : 0.35);
          d.y += d.vy * slowFactor;
          if (d.y > 68) d.alpha -= 0.0035;

          hCtx.fillStyle = `rgba(56, 189, 248, ${Math.max(0, d.alpha)})`;
          hCtx.beginPath();
          hCtx.arc(d.x, d.y, d.r, 0, Math.PI * 2);
          hCtx.fill();

          if (d.y > 265 || d.alpha <= 0.05) {
            raindrops.splice(i, 1);
            if (raindrops.length < 12) spawnDrops(2);
          }
        }
      }

      // ======================================================================
      // ANIMASI CANVAS 2: SIMULATOR MIKROSTRUKTUR & PERKOLASI 8 JENIS TANAH
      // ======================================================================
      const tCanvas = document.getElementById('textureCanvas');
      const tCtx = tCanvas.getContext('2d');
      let soilGrains = [];
      let percDrops = [];

      function rebuildSoilGrains() {
        const s = soilsData[selectedSoilIdx];
        soilGrains = [];
        for (let i = 0; i < s.grainCount; i++) {
          soilGrains.push({
            x: 24 + Math.random() * 472,
            y: 66 + Math.random() * 204,
            r: s.grainSize * (0.75 + Math.random() * 0.55),
            phase: Math.random() * Math.PI * 2
          });
        }
        percDrops = [];
        for (let i = 0; i < 16; i++) {
          percDrops.push({
            x: 35 + Math.random() * 450,
            y: 12 + Math.random() * 140,
            vx: (Math.random() - 0.5) * 0.8
          });
        }
      }
      rebuildSoilGrains();

      function triggerPercolation() {
        for (let i = 0; i < 20; i++) {
          percDrops.push({
            x: 35 + Math.random() * 450,
            y: 8 + Math.random() * 35,
            vx: (Math.random() - 0.5) * 0.9
          });
        }
      }

      function drawRoundedBox(ctx, x, y, w, h, r) {
        ctx.beginPath();
        ctx.moveTo(x + r, y);
        ctx.lineTo(x + w - r, y);
        ctx.quadraticCurveTo(x + w, y, x + w, y + r);
        ctx.lineTo(x + w, y + h - r);
        ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
        ctx.lineTo(x + r, y + h);
        ctx.quadraticCurveTo(x, y + h, x, y + h - r);
        ctx.lineTo(x, y + r);
        ctx.quadraticCurveTo(x, y, x + r, y);
        ctx.closePath();
      }

      function drawTextureScene() {
        const s = soilsData[selectedSoilIdx];
        tCtx.clearRect(0, 0, tCanvas.width, tCanvas.height);

        // Permukaan atas
        tCtx.fillStyle = '#ECFDF5';
        tCtx.fillRect(0, 0, 520, 54);

        // Matriks tanah berwarna sesuai jenis tanah terpilih
        tCtx.fillStyle = s.color;
        tCtx.globalAlpha = 0.24;
        tCtx.fillRect(0, 54, 520, 236);
        tCtx.globalAlpha = 1.0;

        // Gambar agregat butiran tanah
        soilGrains.forEach((g) => {
          const jitterX = Math.sin(tick * 0.03 + g.phase) * 0.6;
          tCtx.fillStyle = s.color;
          tCtx.beginPath();
          tCtx.arc(g.x + jitterX, g.y, g.r, 0, Math.PI * 2);
          tCtx.fill();

          tCtx.strokeStyle = 'rgba(255,255,255,0.22)';
          tCtx.lineWidth = 1;
          tCtx.stroke();
        });

        // Gambar aliran air melewati pori tanah sesuai kecepatan drainase jenis tanah
        for (let i = percDrops.length - 1; i >= 0; i--) {
          const p = percDrops[i];
          const moveSpeed = p.y < 54 ? 2.2 : s.speed;
          p.y += moveSpeed;
          p.x += Math.sin(tick * 0.08 + i) * 0.65 + p.vx;

          if (p.x < 18) p.x = 18;
          if (p.x > 502) p.x = 502;

          tCtx.fillStyle = '#0284C7';
          tCtx.beginPath();
          tCtx.arc(p.x, p.y, 3.6, 0, Math.PI * 2);
          tCtx.fill();

          if (p.y > 286) {
            percDrops.splice(i, 1);
            if (percDrops.length < 14) {
              percDrops.push({ x: 35 + Math.random() * 450, y: 10, vx: (Math.random() - 0.5) * 0.8 });
            }
          }
        }

        // Badge judul di pojok atas canvas
        tCtx.fillStyle = 'rgba(20, 54, 38, 0.9)';
        drawRoundedBox(tCtx, 12, 12, 260, 28, 8);
        tCtx.fill();
        tCtx.fillStyle = '#FFFFFF';
        tCtx.font = 'bold 12px sans-serif';
        tCtx.fillText(`Struktur Pori: ${s.name}`, 22, 30);
      }

      function animateAll() {
        tick++;
        if (currentMode === 'horizon') {
          drawHorizonScene();
        } else {
          drawTextureScene();
        }
        requestAnimationFrame(animateAll);
      }
      animateAll();
    </script>
    </body>
    </html>
    """
    components.html(interactive_html, height=425, scrolling=False)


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
# ANTARMUKA UTAMA:
# 1. WELCOME CURTAIN (TIRAI PEMBUKA)
# 2. PENJELASAN & SIMULASI INTERAKTIF TANAH
# 3. FUNGSI UTAMA ANALISIS CITRA TANAH
# ==============================================================================
def main():
    inject_custom_css()
    render_welcome_curtain()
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

        if st.button("🎬 Putar Ulang Welcome Curtain", use_container_width=True):
            st.session_state.curtain_play_id = st.session_state.get("curtain_play_id", 1) + 1
            st.rerun()

        st.divider()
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

    # ==========================================================================
    # TAHAP 1: HERO BANNER & PENJELASAN PENGANTAR (SETELAH WELCOME CURTAIN)
    # ==========================================================================
    st.markdown(
        """
        <div class="hero-card">
            <span class="hero-particle hp-1"></span>
            <span class="hero-particle hp-2"></span>
            <span class="hero-particle hp-3"></span>
            <span class="hero-particle hp-4"></span>
            <span class="hero-particle hp-5"></span>
            <div class="hero-badge">🎓 Proyek Tugas Akhir Mata Kuliah Pertanian Presisi — Kelompok 5</div>
            <h1 class="hero-title">🌱 Soil Profiler AI</h1>
            <p class="hero-subtitle">
                Sistem cerdas identifikasi jenis tanah dan pemetaan karakteristik fisik-agronomis berbasis citra digital 
                untuk mendukung rekomendasi pengelolaan lahan, tata air, dan pemupukan yang presisi.
            </p>
            <div class="hero-pills">
                <span class="hero-pill">🧠 Arsitektur MobileNetV2</span>
                <span class="hero-pill">🌍 8 Klasifikasi Jenis Tanah</span>
                <span class="hero-pill">🔬 Simulasi Horizon & Pori Tanah</span>
                <span class="hero-pill">📊 Laporan Agronomis CSV</span>
            </div>
            <div class="hero-cta-row">
                <a href="#uji-sampel-tanah" class="hero-btn-primary">🚀 Langsung ke Fungsi Uji Sampel</a>
                <span class="hero-scroll-hint">Baca penjelasan & coba simulasi interaktif dulu di bawah <span class="scroll-arrow">↓</span></span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- PENJELASAN KONSEP PERTANIAN PRESISI ---
    st.markdown(
        """
        <span class="section-eyebrow">📖 Tahap 1 • Pengantar Sistem</span>
        <h2 style="margin-top:0.15rem; margin-bottom:0.2rem;">Mengapa Pemetaan Profil Tanah Penting dalam Pertanian Presisi?</h2>
        <p style="color:#374151; font-size:0.95rem; margin-bottom:0.6rem;">
            Setiap hamparan lahan memiliki keragaman tekstur, kapasitas simpan air, dan kemasaman (pH) yang berbeda. 
            Memahami jenis tanah sebelum melakukan pengolahan lahan membantu petani menerapkan perlakuan spesifik lokasi (<i>site-specific management</i>).
        </p>
        <div class="intro-grid">
            <div class="intro-card">
                <div class="intro-icon-box">🎯</div>
                <div class="intro-card-title">Pemupukan & Ameliorasi Tepat Sasaran</div>
                <p class="intro-card-desc">
                    Mencegah pemberian pupuk dan kapur pertanian secara seragam (<i>blanket dose</i>). Tanah masam seperti Laterit atau Gambut memerlukan takaran dolomit dan bahan organik yang jauh berbeda dibanding tanah Aluvial.
                </p>
            </div>
            <div class="intro-card">
                <div class="intro-icon-box">💧</div>
                <div class="intro-card-title">Manajemen Irigasi & Drainase Presisi</div>
                <p class="intro-card-desc">
                    Tanah berpasir meloloskan air dengan cepat sehingga membutuhkan irigasi bertahap, sedangkan tanah liat berat (Clay/Black Soil) menahan air lama dan memerlukan saluran drainase agar akar tidak tergenang.
                </p>
            </div>
            <div class="intro-card">
                <div class="intro-icon-box">🤖</div>
                <div class="intro-card-title">Visi Komputer Berbasis MobileNetV2</div>
                <p class="intro-card-desc">
                    Mengekstraksi pola visual kekasaran agregat butiran, porositas permukaan, dan gradasi warna oksida besi maupun humus secara instan langsung dari foto kamera ponsel di lapangan.
                </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- ANIMASI INTERAKTIF TANAH (HORIZON & SIMULATOR 8 JENIS TANAH) ---
    st.markdown(
        """
        <span class="section-eyebrow">🧪 Tahap 2 • Eksplorasi Interaktif</span>
        <h2 style="margin-top:0.15rem; margin-bottom:0.45rem;">Animasi Struktur Horizon & Permeabilitas Jenis Tanah</h2>
        """,
        unsafe_allow_html=True,
    )
    render_interactive_soil_lab()

    # --- ALUR KERJA 3 LANGKAH SEBELUM MASUK KE FUNGSI UTAMA ---
    st.markdown(
        """
        <div style="margin-top:1.3rem;">
            <span class="section-eyebrow">⚙️ Tahap 3 • Alur Kerja Penggunaan</span>
            <h2 style="margin-top:0.15rem; margin-bottom:0.35rem;">Tiga Langkah Mudah Menggunakan Soil Profiler AI</h2>
        </div>
        <div class="step-grid">
            <div class="step-card">
                <span class="step-num">LANGKAH 01</span>
                <div class="step-title">📷 Siapkan Foto Permukaan Tanah</div>
                <p class="step-desc">
                    Ambil foto permukaan tanah secara tegak lurus pada jarak ±15–20 cm dengan pencahayaan merata dan bebas dari tutupan rumput atau dedaunan.
                </p>
            </div>
            <div class="step-card">
                <span class="step-num">LANGKAH 02</span>
                <div class="step-title">🧠 Klasifikasi Otomatis 8 Kelas Tanah</div>
                <p class="step-desc">
                    Model Deep Learning menghitung skor probabilitas tekstur dan warna tanah ke dalam 8 kelas standar agronomi dalam hitungan detik.
                </p>
            </div>
            <div class="step-card">
                <span class="step-num">LANGKAH 03</span>
                <div class="step-title">📋 Dapatkan Rekomendasi & Laporan CSV</div>
                <p class="step-desc">
                    Tinjau profil tekstur, kisaran pH alami, drainase, kesuburan, rekomendasi pengelolaan lahan, lalu unduh rekapitulasinya ke format Excel/CSV.
                </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    # ==========================================================================
    # TAHAP 4: FUNGSI UTAMA ANALISIS SAMPEL TANAH (SETELAH PENJELASAN)
    # ==========================================================================
    st.markdown(
        """
        <div id="uji-sampel-tanah" class="workspace-banner">
            <span class="section-eyebrow" style="margin-bottom:0.3rem;">🚀 Fungsi Utama Aplikasi</span>
            <h3>🔬 Mulai Uji Sampel Citra Permukaan Tanah</h3>
            <p>Unggah satu atau beberapa foto sampel tanah sekaligus (<i>batch</i>), atau gunakan kamera perangkat Anda untuk mengambil sampel langsung di lapangan.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if model is None:
        st.error(
            f"File model `{MODEL_PATH}` belum ditemukan di repository. Pastikan file model sudah terunggah bersama `app.py`."
        )
        st.stop()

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
