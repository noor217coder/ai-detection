

import streamlit as st
import cv2
import torch
import numpy as np
import tempfile
import os
import time

from collections import deque
from ultralytics import YOLO

from scripts.pose_features import extract_pose_features
from scripts.train_lstm import FallLSTM


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Fall Detection Dashboard",
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #0b1120;
    color: #f1f5f9;
}

header[data-testid="stHeader"] {
    background-color: #0b1120;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1450px;
}

section[data-testid="stSidebar"] {
    background-color: #111c32;
    border-right: 1px solid #263650;
}

section[data-testid="stSidebar"] * {
    color: #e2e8f0;
}

.main-title {
    font-size: 36px;
    font-weight: 800;
    color: #ffffff;
    margin-bottom: 5px;
}

.subtitle {
    color: #94a3b8;
    font-size: 15px;
    margin-bottom: 25px;
}

.section-title {
    font-size: 21px;
    font-weight: 700;
    color: #f8fafc;
    margin-top: 15px;
    margin-bottom: 15px;
}

.metric-card {
    background: linear-gradient(135deg, #17243d, #1c2c4a);
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #304362;
    min-height: 115px;
}

.metric-label {
    color: #94a3b8;
    font-size: 13px;
}

.metric-value {
    color: #ffffff;
    font-size: 27px;
    font-weight: 800;
    margin-top: 8px;
}

.normal-card {
    background: #10352b;
    border: 1px solid #16a34a;
    border-radius: 14px;
    padding: 22px;
    color: #bbf7d0;
    font-size: 20px;
    font-weight: 700;
}

.fall-card {
    background: #451a24;
    border: 1px solid #ef4444;
    border-radius: 14px;
    padding: 22px;
    color: #fecaca;
    font-size: 20px;
    font-weight: 700;
}

.info-card {
    background: #17243d;
    border: 1px solid #304362;
    padding: 18px;
    border-radius: 12px;
}

div.stButton > button {
    background: linear-gradient(90deg, #6366f1, #8b5cf6);
    color: white;
    border: none;
    border-radius: 9px;
    height: 48px;
    font-weight: 700;
    width: 100%;
}

div.stButton > button:hover {
    background: linear-gradient(90deg, #4f46e5, #7c3aed);
    color: white;
    border: none;
}

div[data-testid="stFileUploader"] {
    background: #17243d;
    border-radius: 10px;
    padding: 10px;
}

hr {
    border-color: #263650;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# DEVICE AND MODEL SETTINGS
# ==========================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

SEQUENCE_LEN = 30


# ==========================================
# LOAD AI MODELS
# ==========================================

@st.cache_resource
def load_models():

    pose_model = YOLO("yolov8s-pose.pt")

    lstm_model = FallLSTM().to(DEVICE)

    lstm_model.load_state_dict(
        torch.load(
            "models/fall_lstm.pt",
            map_location=DEVICE
        )
    )

    lstm_model.eval()

    return pose_model, lstm_model


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("## 🚨 FALL DETECTOR")

    st.caption("AI-powered safety monitoring")

    st.divider()

    st.markdown("### ⚙️ Detection Settings")

    source = st.radio(
        "Select Video Source",
        ["Webcam", "Upload Video"]
    )

    uploaded_file = None

    if source == "Upload Video":

        uploaded_file = st.file_uploader(
            "Choose Video",
            type=["mp4", "avi", "mov"]
        )

    max_duration = st.slider(
        "Maximum Detection Duration (seconds)",
        min_value=10,
        max_value=300,
        value=60,
        step=10
    )

    st.divider()

    st.markdown("### 🖥️ System Information")

    st.write(
        f"**Processing Device:** {DEVICE.upper()}"
    )

    st.write("**Pose Model:** YOLOv8s-Pose")

    st.write("**Classification:** LSTM")

    st.write(f"**Sequence Length:** {SEQUENCE_LEN}")

    st.divider()

    st.caption("AI Fall Detection System | Project Dashboard")


# ==========================================
# HEADER
# ==========================================

st.markdown(
    '<div class="main-title">🚨 AI-Based Fall Detection System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Real-time human activity monitoring using YOLOv8 Pose + LSTM'
    '</div>',
    unsafe_allow_html=True
)


# ==========================================
# LOAD MODELS
# ==========================================

try:

    with st.spinner("Loading AI models..."):

        pose_model, lstm_model = load_models()

    st.success("✓ YOLO and LSTM models loaded successfully!")

except Exception as e:

    st.error(f"Model Loading Error: {e}")
    st.stop()


# ==========================================
# TOP METRIC CARDS
# ==========================================

col1, col2, col3 = st.columns(3)

with col1:

    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">AI POSE DETECTION</div>
        <div class="metric-value">YOLOv8</div>
    </div>
    """, unsafe_allow_html=True)

with col2:

    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">FALL CLASSIFICATION</div>
        <div class="metric-value">LSTM</div>
    </div>
    """, unsafe_allow_html=True)

with col3:

    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">PROCESSING DEVICE</div>
        <div class="metric-value">{DEVICE.upper()}</div>
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# MAIN DASHBOARD
# ==========================================

st.markdown(
    '<div class="section-title">📹 Live Detection Monitor</div>',
    unsafe_allow_html=True
)

video_col, status_col = st.columns([2.2, 1])


with video_col:

    st.markdown("#### Camera / Video Feed")

    frame_area = st.empty()


with status_col:

    st.markdown("#### Detection Status")

    status_area = st.empty()

    confidence_area = st.empty()

    st.markdown("#### 📊 Detection Statistics")

    total_area = st.empty()
    fall_area = st.empty()
    normal_area = st.empty()


# ==========================================
# START DETECTION
# ==========================================

start = st.button(
    "🚀 START FALL DETECTION",
    use_container_width=True
)


if start:

    if source == "Upload Video" and uploaded_file is None:

        st.warning("Please upload a video first.")

        st.stop()

    temp_path = None

    # --------------------------------------
    # OPEN VIDEO SOURCE
    # --------------------------------------

    if source == "Webcam":

        cap = cv2.VideoCapture(0)

    else:

        suffix = os.path.splitext(uploaded_file.name)[1]

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix
        ) as temp:

            temp.write(uploaded_file.read())
            temp_path = temp.name

        cap = cv2.VideoCapture(temp_path)

    if not cap.isOpened():

        st.error("Cannot open webcam or video.")

        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

        st.stop()

    # --------------------------------------
    # INITIALIZE VARIABLES
    # --------------------------------------

    sequence = deque(maxlen=SEQUENCE_LEN)

    fall_count = 0
    normal_count = 0
    total_frames = 0

    last_label = "Waiting for person"

    start_time = time.time()

    # --------------------------------------
    # PROCESS VIDEO
    # --------------------------------------

    try:

        while cap.isOpened():

            ret, frame = cap.read()

            if not ret:
                break

            total_frames += 1

            elapsed = time.time() - start_time

            if elapsed >= max_duration:
                break

            results = pose_model(
                frame,
                verbose=False
            )

            if (
                results[0].keypoints is not None
                and len(results[0].keypoints) > 0
            ):

                kpts = results[0].keypoints.data.cpu().numpy()[0]

                features = extract_pose_features(kpts)

                sequence.append(features)

                # --------------------------
                # LSTM PREDICTION
                # --------------------------

                if len(sequence) == SEQUENCE_LEN:

                    x = torch.tensor(
                        np.array(sequence),
                        dtype=torch.float32
                    ).unsqueeze(0).to(DEVICE)

                    with torch.no_grad():

                        output = lstm_model(x)

                        probabilities = torch.softmax(
                            output,
                            dim=1
                        )

                        prediction = int(
                            torch.argmax(
                                probabilities,
                                dim=1
                            ).item()
                        )

                    confidence = float(
                        probabilities[0, prediction]
                    )

                    if prediction == 1:

                        last_label = "Fall Detected"
                        fall_count += 1

                    else:

                        last_label = "Normal Activity"
                        normal_count += 1

                    # --------------------------
                    # UPDATE STATUS
                    # --------------------------

                    if prediction == 1:

                        status_area.markdown("""
                        <div class="fall-card">
                            🚨 FALL DETECTED
                            <br><br>
                            Immediate attention required!
                        </div>
                        """, unsafe_allow_html=True)

                    else:

                        status_area.markdown("""
                        <div class="normal-card">
                            ✓ NORMAL ACTIVITY
                            <br><br>
                            No fall detected
                        </div>
                        """, unsafe_allow_html=True)

                    confidence_area.metric(
                        "Prediction Confidence",
                        f"{confidence:.2%}"
                    )

                    confidence_area.progress(
                        confidence
                    )

                else:

                    status_area.info(
                        f"Collecting pose sequence: "
                        f"{len(sequence)}/{SEQUENCE_LEN}"
                    )

                # Display YOLO annotated frame

                frame = results[0].plot()

            else:

                sequence.clear()

                last_label = "No Person Detected"

                status_area.warning(
                    "No person detected in the video."
                )

            # ------------------------------
            # DISPLAY VIDEO
            # ------------------------------

            frame_rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            frame_area.image(
                frame_rgb,
                channels="RGB",
                use_container_width=True
            )

            # ------------------------------
            # UPDATE STATISTICS
            # ------------------------------

            total_area.metric(
                "Frames Processed",
                total_frames
            )

            fall_area.metric(
                "Fall Predictions",
                fall_count
            )

            normal_area.metric(
                "Normal Predictions",
                normal_count
            )

    except Exception as e:

        st.error(f"Detection Error: {e}")

    finally:

        cap.release()

        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

    # ======================================
    # FINISHED
    # ======================================

    st.divider()

    st.success("✓ Detection process completed!")

    st.markdown("### 📋 Final Detection Summary")

    a, b, c = st.columns(3)

    a.metric("Total Frames", total_frames)

    b.metric("Fall Predictions", fall_count)

    c.metric("Normal Predictions", normal_count)

    if fall_count > 0:

        st.error(
            "🚨 Fall predictions were recorded. "
            "Please review the video."
        )

    else:

        st.success(
            "No fall predictions were recorded."
        )

else:

    frame_area.info(
        "👆 Select your video source and press START FALL DETECTION."
    )

    status_area.info(
        "Waiting for detection to start..."
    )

    total_area.metric("Frames Processed", 0)

    fall_area.metric("Fall Predictions", 0)

    normal_area.metric("Normal Predictions", 0)
