import streamlit as st
import requests
from PIL import Image
import numpy as np
import cv2

API_URL = "http://localhost:8000/api/predict/"

st.set_page_config(page_title="Deteksi Harga Gadai Kendaraan", layout="centered")

st.title("🚗 Deteksi Harga Gadai Kendaraan")
st.write("Unggah gambar kendaraan, lalu sistem akan memprediksi model, kondisi, dan estimasi harga.")

uploaded_file = st.file_uploader("Upload gambar kendaraan", type=["jpg", "jpeg", "png"])

# ===============================
# Preview Gambar
# ===============================
if uploaded_file:
    img = Image.open(uploaded_file)
    st.image(img, caption="Preview Gambar", use_container_width=True)

# ===============================
# Tombol Prediksi (ONLY API CALL)
# ===============================
if uploaded_file and st.button("🔍 Prediksi"):
    with st.spinner("Mengirim gambar ke API..."):
        files = {"image": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}

        try:
            response = requests.post(API_URL, files=files, timeout=60)
            response.raise_for_status()
            st.session_state["prediction_result"] = response.json()
        except Exception as e:
            st.error(f"Gagal: {e}")

# ===============================
# TAMPILKAN HASIL (DI LUAR BUTTON)
# ===============================
if "prediction_result" in st.session_state:
    data = st.session_state["prediction_result"]

    st.success("Prediksi berhasil!")
    st.subheader("📌 Hasil Prediksi")

    st.write(f"**Model Kendaraan:** {data['predicted_model']}")
    st.write(f"**Confidence:** {data['confidence']:.2f}")
    st.write(f"**Harga Dasar Estimasi:** Rp {data['estimated_price_base']:,}")
    st.write(f"**Kategori Kondisi:** {data['condition_category']}")
    st.write(f"**Skor Kerusakan:** {data['damage_points']}")
    st.write(f"**Multiplier Kondisi:** {data['condition_multiplier']}")
    st.markdown(f"### 💰 Harga Estimasi Akhir: **Rp {data['final_estimated_price']:,}**")

    # ===============================
    # Kerusakan
    # ===============================
    if data["damage_classes_detected"]:
        st.markdown("### 🔧 Kerusakan Terdeteksi")
        for d in data["damage_classes_detected"]:
            st.write(f"- {d}")

        if st.checkbox("Tampilkan kotak kerusakan (bounding box)"):
            img_cv = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

            for box in data["damage_boxes"]:
                x1, y1, x2, y2 = box["box"]
                cls = box["class_name"]

                cv2.rectangle(img_cv, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(img_cv, cls, (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            st.image(img_cv[:, :, ::-1], caption="Bounding Box Kerusakan", use_container_width=True)
    else:
        st.info("Tidak ada kerusakan terdeteksi.")