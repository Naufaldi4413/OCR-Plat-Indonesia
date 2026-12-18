import re
import cv2
import easyocr
import numpy as np
import streamlit as st
from PIL import Image

st.set_page_config(page_title="OCR Plat Nomor Indonesia", page_icon="🚘", layout="wide")
st.title("🚘 Sistem Pengenalan Plat Nomor Kendaraan Indonesia")
st.write("Unggah gambar plat nomor. Sistem akan mencoba beberapa preprocessing dan membandingkan hasil EasyOCR.")

@st.cache_resource
def load_reader():
    return easyocr.Reader(["en"], gpu=False, verbose=False)

def make_variants(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # Perbesar gambar agar karakter kecil lebih mudah dibaca.
    scale = 3
    enlarged = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    # Tingkatkan kontras lokal.
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    contrast = clahe.apply(enlarged)

    # Sharpen ringan.
    blur = cv2.GaussianBlur(contrast, (0, 0), 1.0)
    sharp = cv2.addWeighted(contrast, 1.5, blur, -0.5, 0)

    # Dua alternatif threshold; tidak selalu lebih baik dari grayscale.
    adaptive = cv2.adaptiveThreshold(
        sharp, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 31, 7
    )
    _, otsu = cv2.threshold(
        sharp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    return {
        "Grayscale diperbesar": enlarged,
        "CLAHE + Sharpen": sharp,
        "Adaptive Threshold": adaptive,
        "Otsu Threshold": otsu,
    }

def clean_text(text):
    return re.sub(r"[^A-Z0-9]", "", str(text).upper())

def plate_like(text):
    # Pola umum plat Indonesia: 1-2 huruf, 1-4 angka, 1-3 huruf.
    return bool(re.fullmatch(r"[A-Z]{1,2}\d{1,4}[A-Z]{1,3}", text))

def read_variant(reader, image):
    detections = reader.readtext(
        image,
        detail=1,
        paragraph=False,
        allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
        decoder="beamsearch",
        beamWidth=5,
        text_threshold=0.45,
        low_text=0.25,
        link_threshold=0.25,
        contrast_ths=0.05,
        adjust_contrast=0.7,
        mag_ratio=1.0
    )

    if not detections:
        return "", 0.0, []

    # Urutkan kotak deteksi dari kiri ke kanan.
    items = []
    for bbox, text, confidence in detections:
        cleaned = clean_text(text)
        if not cleaned:
            continue
        x_center = sum(point[0] for point in bbox) / len(bbox)
        items.append((x_center, cleaned, float(confidence)))

    items.sort(key=lambda item: item[0])
    candidate = "".join(item[1] for item in items)
    confidence = (
        float(np.mean([item[2] for item in items])) if items else 0.0
    )
    return candidate, confidence, detections

uploaded = st.file_uploader("Unggah gambar plat nomor", type=["jpg", "jpeg", "png", "webp", "bmp"])

if uploaded:
    pil = Image.open(uploaded).convert("RGB")
    rgb = np.array(pil)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    st.image(rgb, caption="Gambar asli", use_container_width=True)

    variants = make_variants(bgr)
    st.subheader("Perbandingan preprocessing")
    cols = st.columns(4)
    for col, (name, image) in zip(cols, variants.items()):
        with col:
            st.image(image, caption=name, clamp=True, use_container_width=True)

    with st.spinner("Menjalankan beberapa percobaan EasyOCR..."):
        reader = load_reader()
        results = []
        for name, image in variants.items():
            candidate, confidence, raw = read_variant(reader, image)
            results.append({
                "Versi gambar": name,
                "Hasil OCR": candidate or "(tidak terbaca)",
                "Confidence": confidence,
                "Sesuai pola umum": plate_like(candidate),
                "raw": raw
            })

    st.subheader("Hasil setiap percobaan")
    for result in results:
        status = "Sesuai pola" if result["Sesuai pola umum"] else "Perlu diperiksa"
        st.write(
            f"**{result['Versi gambar']}** — "
            f"`{result['Hasil OCR']}` — "
            f"confidence {result['Confidence'] * 100:.1f}% — {status}"
        )

    valid = [r for r in results if r["Sesuai pola umum"]]
    if valid:
        best = max(valid, key=lambda r: r["Confidence"])
        st.success(f"Kandidat terbaik: **{best['Hasil OCR']}**")
        st.caption("Kandidat dipilih dari hasil yang cocok dengan pola umum dan memiliki confidence tertinggi; tetap periksa secara visual.")
    else:
        best = max(results, key=lambda r: r["Confidence"])
        st.warning(f"Belum ada hasil yang cocok dengan pola umum. Hasil confidence tertinggi: {best['Hasil OCR']}")
        st.caption("Jangan anggap hasil ini pasti benar. Coba unggah crop plat yang lebih tajam dan tidak terpotong.")

    st.info("Pola format hanya membantu menyaring kandidat, bukan membuktikan bahwa karakter sudah benar.")
else:
    st.info("Silakan unggah gambar plat nomor untuk memulai.")
