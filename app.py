import json
import os
from datetime import datetime
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

# --- KONFIGURASI HALAMAN ---
st.set_page_config(
    page_title="Soil Profiler AI — Klasifikasi & Profil Tanah",
    page_icon="🌱",
    layout="wide",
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
        "ciri_visual": "Warna cokelat kelabu hingga cokelat muda, butiran endapan halus–berdebu, struktur gembur berlapis.",
        "tekstur": "Lempung berdebu hingga lempung liat berpasir",
        "ph": "5,5 – 7,5 (Agak masam hingga netral)",
        "drainase": "Sedang hingga baik (rawan tergenang di cekungan dataran rendah)",
        "kesuburan": "Tinggi — kaya mineral hasil erosi hulu, namun kadar N dan bahan organik bervariasi.",
        "rekomendasi": "Cocok untuk padi sawah, palawija (jagung, kedelai), tebu, dan hortikultura dataran rendah. Tambahkan pupuk organik dan pemupukan N-P-K berimbang.",
    },
    "Black Soil": {
        "nama_id": "Tanah Hitam / Grumusol (Vertisol)",
        "ciri_visual": "Warna hitam pekat hingga kelabu gelap, tekstur liat berat, membentuk rekahan lebar saat kering dan sangat lekat saat basah.",
        "tekstur": "Liat berat (lempung montmorillonit > 40%)",
        "ph": "6,5 – 8,2 (Netral hingga agak alkalis)",
        "drainase": "Lambat (daya ikat air sangat tinggi, permeabilitas rendah)",
        "kesuburan": "Sedang hingga tinggi — kaya Ca, Mg, dan K, tetapi sering kahat N, P, dan Zn.",
        "rekomendasi": "Olah tanah pada kelembapan optimal, buat saluran drainase/guludan, dan tambahkan kompos/bokashi untuk memperbaiki aerasi. Cocok untuk padi, jagung, kapas, sorgum, dan bawang merah.",
    },
    "Clay Soil": {
        "nama_id": "Tanah Liat (Lempung Berat)",
        "ciri_visual": "Permukaan sangat halus dan padat, warna cokelat kekuningan hingga kelabu, menggumpal keras saat kering dan plastis saat basah.",
        "tekstur": "Dominan fraksi liat (> 35–40%)",
        "ph": "5,0 – 6,8 (Masam hingga netral)",
        "drainase": "Buruk / lambat (aerasi akar terbatas)",
        "kesuburan": "Kapasitas Tukar Kation (KTK) tinggi sehingga mampu menahan hara, namun pelepasan hara ke akar lambat.",
        "rekomendasi": "Wajib diberi bahan organik matang (kompos/sekam bakar) dan kapur pertanian bila pH < 5,5 untuk membentuk struktur remah. Cocok untuk padi sawah, talas, dan tanaman berakar dangkal.",
    },
    "Laterite Soil": {
        "nama_id": "Tanah Laterit (Kaya Oksida Besi & Aluminium)",
        "ciri_visual": "Warna merah karat kecokelatan, sering disertai kerikil kecil atau konkresi besi/aluminium yang mengeras bila terpapar udara.",
        "tekstur": "Lempung berkerikil hingga liat berpasir",
        "ph": "4,5 – 5,8 (Masam)",
        "drainase": "Cepat hingga berlebihan (mudah mengalami pencucian hara)",
        "kesuburan": "Rendah — miskin N, P tersedia, K, Ca, dan bahan organik akibat pelindihan intensif.",
        "rekomendasi": "Aplikasikan dolomit/kapur pertanian, pupuk fosfat alam, dan pupuk organik dosis tinggi. Cocok untuk tanaman tahunan/perkebunan seperti karet, kelapa sawit, kopi, jambu mete, dan singkong.",
    },
    "Loamy Soil": {
        "nama_id": "Tanah Lempung Subur (Loam)",
        "ciri_visual": "Warna cokelat gelap, struktur remah (crumb) yang gembur, tidak terlalu lekat dan tidak terlalu lepas saat digenggam.",
        "tekstur": "Proporsi seimbang pasir (±40%), debu (±40%), dan liat (±20%)",
        "ph": "6,0 – 7,0 (Ideal untuk sebagian besar tanaman)",
        "drainase": "Baik (mampu menahan kelembapan sekaligus menjaga aerasi akar)",
        "kesuburan": "Sangat tinggi — kaya bahan organik, aktivitas mikroba tinggi, dan ketersediaan hara optimal.",
        "rekomendasi": "Pertahankan kesuburan dengan rotasi tanaman, mulsa organik, dan pemupukan pemeliharaan. Ideal untuk hampir semua komoditas hortikultura (cabai, tomat, kentang, kubis), palawija, dan buah-buahan.",
    },
    "Peat Soil": {
        "nama_id": "Tanah Gambut (Organosol / Histosol)",
        "ciri_visual": "Warna cokelat tua kehitaman, tekstur berserat dan ringan dengan akumulasi sisa jaringan tumbuhan yang belum terdekomposisi sempurna.",
        "tekstur": "Serat organik (fibrik, hemik, hingga saprik)",
        "ph": "3,2 – 4,8 (Sangat masam)",
        "drainase": "Sangat terhambat pada kondisi alami; mudah kering tak balik (irreversible drying) bila didrainase berlebihan",
        "kesuburan": "C-organik sangat tinggi, namun kahat hara makro (K, P, Ca, Mg) dan unsur mikro (Cu, Zn, B).",
        "rekomendasi": "Jaga tinggi muka air tanah (tata air mikro), berikan amelioran (abu sekam, dolomit, tanah mineral), serta pupuk mikro Cu dan Zn. Cocok untuk nanas, kelapa sawit, sagu, dan sayuran adaptif.",
    },
    "Red Soil": {
        "nama_id": "Tanah Merah (Latosol / Podsolik Merah)",
        "ciri_visual": "Warna merah bata hingga jingga kemerahan cerah dengan agregat butiran halus yang seragam.",
        "tekstur": "Lempung liat hingga liat berpasir berstruktur remah",
        "ph": "4,8 – 6,2 (Masam hingga agak masam)",
        "drainase": "Baik hingga agak cepat",
        "kesuburan": "Sedang hingga rendah — kaya oksida besi, namun miskin bahan organik, N, dan P tersedia (terfiksasi Fe/Al).",
        "rekomendasi": "Tambahkan bahan organik (kompos/pupuk kandang), pengapuran sesuai kebutuhan, serta pemupukan P dan K terukur. Cocok untuk kacang tanah, ubi jalar, jagung, teh, dan buah tropis.",
    },
    "Sandy Soil": {
        "nama_id": "Tanah Berpasir (Regosol / Arenosol)",
        "ciri_visual": "Warna cokelat muda terang hingga kekuningan, butiran pasir kasar tampak jelas dan mudah lepas tidak menggumpal.",
        "tekstur": "Dominan fraksi pasir (> 70%)",
        "ph": "5,5 – 7,0 (Agak masam hingga netral)",
        "drainase": "Sangat cepat (daya simpan air dan hara sangat rendah)",
        "kesuburan": "Rendah — mudah kehilangan hara melalui pencucian (leaching) dan miskin bahan organik.",
        "rekomendasi": "Perbaiki kapasitas menahan air dengan pembenah tanah organik (kompos, biochar, pupuk kandang) dan berikan pupuk secara bertahap (split application) atau fertigrasi. Cocok untuk semangka, melon, wortel, kacang tanah, dan kelapa.",
    },
}


@st.cache_resource
def load_soil_model():
    """Memuat model klasifikasi tanah yang sudah dilatih di Google Colab."""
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
    """Menjalankan inferensi batch untuk seluruh sampel tanah yang diunggah."""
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
    """Ekspor laporan ke CSV UTF-8 BOM agar rapi saat dibuka di Microsoft Excel."""
    clean_df = df.drop(columns=["_probs"], errors="ignore")
    return clean_df.to_csv(index=False).encode("utf-8-sig")


def main():
    st.title("🌱 Soil Profiler AI — Klasifikasi Jenis & Profil Tanah")
    st.markdown(
        "Unggah foto sampel tanah dari galeri atau ambil foto langsung di lahan untuk mengidentifikasi "
        "**jenis tanah**, **karakteristik fisik-kimia**, serta **rekomendasi pengelolaan agronomis**."
    )

    model, class_names, meta = load_soil_model()

    # --- SIDEBAR ---
    with st.sidebar:
        st.header("Informasi Model AI")
        if meta is not None:
            st.success(f"Model Aktif ({len(class_names)} Jenis Tanah)")
            st.caption(
                f"Dilatih dari **{meta.get('total_images', '-')} foto** dataset | "
                f"Akurasi Validasi: **{meta.get('val_accuracy', '-')}%**"
            )
        st.markdown("**Kelas Tanah yang Dikenali:**")
        for c in class_names:
            st.markdown(f"- **{c}** ({PROFIL_TANAH[c]['nama_id'].split('(')[0].strip()})")

        st.divider()
        conf_threshold = st.slider(
            "Ambang Batas Keyakinan (%)",
            min_value=45,
            max_value=95,
            value=65,
            step=5,
        )

    if model is None:
        st.error(
            f"File model `{MODEL_PATH}` belum ditemukan. Jalankan Langkah 2 dan Langkah 3 di Google Colab terlebih dahulu."
        )
        st.stop()

    # --- INPUT SAMPEL LAHAN ---
    tab_upload, tab_cam = st.tabs([
        "📁 Unggah Foto Sampel Lahan (Galeri / Batch)",
        "📷 Foto Tanah Langsung (Kamera HP)",
    ])
    loaded_images: list[tuple[str, Image.Image]] = []

    with tab_upload:
        uploaded_files = st.file_uploader(
            "Pilih satu atau banyak foto sampel tanah dari galeri/komputer (JPG, JPEG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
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
        cam_buf = st.camera_input("Arahkan kamera ke permukaan tanah (jarak 15–20 cm dengan cahaya terang)")
        if cam_buf is not None:
            img = Image.open(cam_buf)
            loaded_images.append((f"kamera_tanah_{datetime.now().strftime('%H%M%S')}.jpg", img))

    # --- HASIL ANALISIS ---
    if loaded_images:
        st.divider()
        with st.spinner(f"Menganalisis tekstur dan warna pada {len(loaded_images)} sampel tanah..."):
            df_res = predict_batch(model, class_names, loaded_images, conf_threshold)

        st.subheader("Ringkasan Hasil Analisis Lahan")
        m1, m2, m3 = st.columns(3)
        m1.metric("Total Sampel Dianalisis", f"{len(df_res)} sampel")
        m2.metric("Prediksi Valid", f"{int((df_res['Status Validasi'] == 'Valid').sum())} sampel")
        m3.metric("Jenis Tanah Dominan", df_res["Jenis Tanah"].mode()[0])

        img_lookup = {name: img for name, img in loaded_images}

        for _, row in df_res.iterrows():
            with st.container(border=True):
                col_img, col_info = st.columns([1, 1.65], gap="large")
                soil_cls = row["Jenis Tanah"]
                prof = PROFIL_TANAH[soil_cls]

                with col_img:
                    st.image(
                        img_lookup[row["Nama File"]],
                        caption=f"#{row['No']} — {row['Nama File']}",
                        use_container_width=True,
                    )

                with col_info:
                    st.subheader(f"#{row['No']} — {soil_cls} ({prof['nama_id']})")
                    c_left, c_right = st.columns(2)
                    c_left.metric("Tingkat Keyakinan AI", f"{row['Keyakinan (%)']:.2f}%")
                    c_right.metric("Status Validasi", row["Status Validasi"])

                    df_chart = pd.DataFrame({
                        "Jenis Tanah": class_names,
                        "Probabilitas (%)": [round(float(p) * 100, 2) for p in row["_probs"]],
                    }).sort_values(by="Probabilitas (%)", ascending=False)
                    st.bar_chart(df_chart.set_index("Jenis Tanah"), y="Probabilitas (%)", color="#6D4C41", height=185)

                    st.markdown(
                        f"- **Ciri Visual:** {prof['ciri_visual']}\n"
                        f"- **Tekstur & Struktur:** {prof['tekstur']}\n"
                        f"- **Kisaran pH Alami:** {prof['ph']}\n"
                        f"- **Karakteristik Drainase:** {prof['drainase']}\n"
                        f"- **Status Kesuburan:** {prof['kesuburan']}"
                    )
                    st.info(f"**Rekomendasi Pengelolaan & Komoditas:** {prof['rekomendasi']}")

        # Tabel & Unduh CSV
        st.divider()
        col_t, col_dl = st.columns([2, 1])
        with col_t:
            st.subheader("Tabel Rekapitulasi Soil Profiler")
        with col_dl:
            csv_bytes = convert_df_to_csv(df_res)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            st.download_button(
                label="📥 Unduh Laporan Profil Tanah (CSV)",
                data=csv_bytes,
                file_name=f"laporan_soil_profiler_{ts}.csv",
                mime="text/csv",
                type="primary",
                use_container_width=True,
            )

        display_df = df_res.drop(columns=["_probs"], errors="ignore")
        st.dataframe(display_df, hide_index=True, use_container_width=True)


if __name__ == "__main__":
    main()
