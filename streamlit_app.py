from pathlib import Path
from datetime import datetime
import tempfile
import os

import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "plant_disease_best.pt"
RECORD_PATH = BASE_DIR / "prediction_records.csv"

st.set_page_config(page_title="Plant Disease Prediction System", layout="wide")

st.title("Plant Disease Prediction System")
st.write("Upload plant leaf images or use your camera to detect plant diseases.")

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        st.error(f"Model not found: {MODEL_PATH}")
        st.stop()
    return YOLO(str(MODEL_PATH))

model = load_model()

def save_records(records):
    new_df = pd.DataFrame(records)

    if RECORD_PATH.exists():
        old_df = pd.read_csv(RECORD_PATH)
        new_df = pd.concat([old_df, new_df], ignore_index=True)

    new_df.to_csv(RECORD_PATH, index=False)

def predict_image(image, image_name, confidence):
    image = image.convert("RGB")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as temp:
        image.save(temp.name)
        temp_path = temp.name

    results = model.predict(
        source=temp_path,
        imgsz=416,
        conf=confidence,
        save=False
    )

    result = results[0]
    annotated_array = result.plot()
    annotated_image = Image.fromarray(annotated_array[:, :, ::-1])

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    records = []

    if len(result.boxes) == 0:
        records.append({
            "time": now,
            "image": image_name,
            "disease": "No disease detected",
            "confidence": 0,
            "confidence_percent": 0,
            "x1": "",
            "y1": "",
            "x2": "",
            "y2": ""
        })
    else:
        for box in result.boxes:
            class_id = int(box.cls[0])
            score = float(box.conf[0])
            disease_name = model.names[class_id]
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            records.append({
                "time": now,
                "image": image_name,
                "disease": disease_name,
                "confidence": round(score, 4),
                "confidence_percent": round(score * 100, 2),
                "x1": round(x1, 2),
                "y1": round(y1, 2),
                "x2": round(x2, 2),
                "y2": round(y2, 2)
            })

    os.remove(temp_path)
    save_records(records)

    return annotated_image, pd.DataFrame(records)

with st.sidebar:
    st.header("Settings")

    confidence = st.slider(
        "Confidence Threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.25,
        step=0.05
    )

    st.write("Algorithm: YOLOv8 Object Detection")
    st.write("Total Classes:", len(model.names))

    if RECORD_PATH.exists():
        st.download_button(
            "Download Prediction Records",
            data=RECORD_PATH.read_bytes(),
            file_name="plant_disease_prediction_records.csv",
            mime="text/csv"
        )

tab1, tab2, tab3, tab4 = st.tabs([
    "Upload Prediction",
    "Camera Prediction",
    "Prediction Records",
    "About"
])

with tab1:
    uploaded_files = st.file_uploader(
        "Upload plant leaf image/images",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True
    )

    if uploaded_files:
        for uploaded_file in uploaded_files:
            image = Image.open(uploaded_file)

            predicted_image, prediction_table = predict_image(
                image=image,
                image_name=uploaded_file.name,
                confidence=confidence
            )

            st.subheader(uploaded_file.name)

            col1, col2 = st.columns(2)

            with col1:
                st.image(image, caption="Original Image", use_container_width=True)

            with col2:
                st.image(predicted_image, caption="Prediction Result", use_container_width=True)

            st.dataframe(prediction_table, use_container_width=True)

with tab2:
    camera_image = st.camera_input("Capture plant leaf image")

    if camera_image is not None:
        image = Image.open(camera_image)

        predicted_image, prediction_table = predict_image(
            image=image,
            image_name="camera_leaf_image.jpg",
            confidence=confidence
        )

        col1, col2 = st.columns(2)

        with col1:
            st.image(image, caption="Captured Image", use_container_width=True)

        with col2:
            st.image(predicted_image, caption="Prediction Result", use_container_width=True)

        st.dataframe(prediction_table, use_container_width=True)

with tab3:
    st.subheader("Prediction History")

    if RECORD_PATH.exists():
        records_df = pd.read_csv(RECORD_PATH)
        st.dataframe(records_df.tail(200).iloc[::-1], use_container_width=True)
    else:
        st.info("No prediction records yet.")

with tab4:
    st.subheader("Algorithm Used")
    st.write(
        "This project uses YOLOv8 object detection. YOLO predicts disease class "
        "names and bounding boxes directly from leaf images."
    )

    st.subheader("Libraries Used")
    st.write(
        "- Streamlit: web app interface and camera input\n"
        "- Ultralytics: YOLOv8 prediction\n"
        "- Pillow: image loading\n"
        "- Pandas: prediction records\n"
        "- OpenCV/Numpy: image processing support"
    )
