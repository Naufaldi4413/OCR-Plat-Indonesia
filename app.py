import re
import cv2
import easyocr
import numpy as np
import streamlit as st
from PIL import Image

st.set_page_config(
    page_title="Pengenalan Plat Nomor Indonesia",
    page_icon="🚘",
    layout="wide"
)

st.title("🚘 Sistem Pengenalan Plat Nomor Kendaraan Indonesia")
st.write(
    "Unggah gambar plat nomor untuk menjalankan preprocessing "
    "dan membaca karakter menggunakan EasyOCR."
)

@st.cache_resource
def load_reader():
    # Model EasyOCR menggunakan bahasa Inggris agar mengenali huruf Latin dan angka.
    return easyocr.Reader(["en"], gpu=False, verbose=False)

def deskew_plat(gray_img):
    edges = cv2.Canny(gray_img, 50, 150)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180,
        threshold=40,
        minLineLength=max(1, gray_img.shape[1] // 4),
        maxLineGap=10
    )
    if lines is None:
        return gray_img

    angles = [
        np.degrees(np.arctan2(y2 - y1, x2 - x1))
        for x1, y1, x2, y2 in lines.reshape(-1, 4)
    ]
    angles = [a for a in angles if -15.0 <= a <= 15.0]
    if not angles:
        return gray_img

    median_angle = float(np.median(angles))
    if abs(median_angle) < 1.5:
        return gray_img

    h, w = gray_img.shape
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), median_angle, 1.0)
    return cv2.warpAffine(
        gray_img, matrix, (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE
    )

def preprocessing_citra(image_bgr):
    if image_bgr is None:
        raise ValueError("Gambar tidak dapat dibaca.")

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    bilateral = cv2.bilateralFilter(
        gray, d=5, sigmaColor=50, sigmaSpace=50
    )
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(bilateral)

    h, w = enhanced.shape
    target_h = 160
    scale = target_h / float(h)
    new_w = max(1, int(round(w * scale)))
    interpolation = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
    resized = cv2.resize(
        enhanced, (new_w, target_h), interpolation=interpolation
    )

    max_w = 1200
    if resized.shape[1] > max_w:
        scale_w = max_w / float(resized.shape[1])
        resized = cv2.resize(
            resized,
            (max_w, max(1, int(round(resized.shape[0] * scale_w)))),
            interpolation=cv2.INTER_AREA
        )

    deskewed = deskew_plat(resized)
    blur = cv2.GaussianBlur(deskewed, (0, 0), sigmaX=1.0)
    sharpened = cv2.addWeighted(deskewed, 1.25, blur, -0.25, 0)

    binary = cv2.adaptiveThreshold(
        sharpened,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        -5
    )
    return gray, deskewed, binary

def baca_plat_easyocr(reader, image):
    if image is None or image.size == 0:
        return "", 0.0, []

    detections = reader.readtext(
        image,
        allowlist="0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        detail=1,
        paragraph=False,
        text_threshold=0.5,
        low_text=0.3,
        link_threshold=0.3,
        contrast_ths=0.1,
        adjust_contrast=0.5
    )

    h, w = image.shape[:2]
    candidates = []

    for bbox, text, confidence in detections:
        clean_text = re.sub(r"[^A-Z0-9]", "", str(text).upper())
        if not clean_text:
            continue

        xs = [float(point[0]) for point in bbox]
        ys = [float(point[1]) for point in bbox]
        y_min, y_max = min(ys), max(ys)
        box_height = max(1.0, y_max - y_min)
        center_y = (y_min + y_max) / 2.0

        # Mengabaikan teks yang terlalu kecil, misalnya tulisan masa berlaku.
        if box_height < max(8.0, 0.08 * h):
            continue

        candidates.append({
            "x": min(xs),
            "y": center_y,
            "h": box_height,
            "text": clean_text,
            "confidence": float(confidence)
        })

    if not candidates:
        return "", 0.0, []

    median_h = float(np.median([item["h"] for item in candidates]))
    main_row = [
        item for item in candidates
        if item["h"] >= 0.55 * median_h and item["y"] <= 0.82 * h
    ]
    if not main_row:
        main_row = candidates

    y_ref = float(np.median([item["y"] for item in main_row]))
    h_ref = float(np.median([item["h"] for item in main_row]))
    one_row = [
        item for item in main_row
        if abs(item["y"] - y_ref) <= max(0.18 * h, 0.65 * h_ref)
    ]
    if not one_row:
        one_row = main_row

    one_row.sort(key=lambda item: item["x"])
    final_text = "".join(item["text"] for item in one_row)
    mean_confidence = float(
        np.mean([item["confidence"] for item in one_row])
    )
    return final_text, mean_confidence, detections

uploaded_file = st.file_uploader(
    "Pilih gambar plat nomor",
    type=["jpg", "jpeg", "png", "bmp", "webp"]
)

if uploaded_file is not None:
    pil_image = Image.open(uploaded_file).convert("RGB")
    image_rgb = np.array(pil_image)
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    st.subheader("Gambar yang diunggah")
    st.image(image_rgb, caption="Gambar asli", use_container_width=True)

    try:
        gray, processed, binary = preprocessing_citra(image_bgr)

        st.subheader("Hasil preprocessing")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.image(gray, caption="Grayscale", clamp=True, use_container_width=True)
        with col2:
            st.image(processed, caption="Resize + Deskew + Sharpening",
                     clamp=True, use_container_width=True)
        with col3:
            st.image(binary, caption="Adaptive Threshold",
                     clamp=True, use_container_width=True)

        with st.spinner("Memuat EasyOCR dan membaca plat nomor..."):
            reader = load_reader()
            prediction, confidence, raw_detections = baca_plat_easyocr(
                reader, processed
            )

        st.subheader("Hasil pembacaan OCR")
        if prediction:
            st.success(f"Karakter terdeteksi: **{prediction}**")
            st.metric("Rata-rata confidence", f"{confidence * 100:.2f}%")
        else:
            st.warning(
                "Karakter belum berhasil terbaca. Coba unggah gambar plat "
                "yang lebih jelas, tidak terpotong, dan diambil dari arah depan."
            )

        with st.expander("Detail hasil deteksi EasyOCR"):
            if raw_detections:
                for index, detection in enumerate(raw_detections, start=1):
                    st.write(
                        f"{index}. {detection[1]} — "
                        f"confidence {float(detection[2]) * 100:.2f}%"
                    )
            else:
                st.write("Tidak ada teks yang terdeteksi.")

        st.caption(
            "Catatan: unggah crop plat nomor yang memenuhi sebagian besar "
            "gambar. Hasil OCR merupakan prediksi otomatis dan perlu diperiksa "
            "kembali, terutama jika gambar buram, miring, atau kurang terang."
        )

    except Exception as error:
        st.error(f"Terjadi kesalahan saat memproses gambar: {error}")
else:
    st.info("Silakan unggah gambar plat nomor untuk memulai.")
