from streamlit_webrtc import (
    webrtc_streamer,
    WebRtcMode,
    RTCConfiguration,
    VideoProcessorBase
)

import streamlit as st
import av
import cv2
import torch
import numpy as np
import tempfile
import os
import time
import threading

from threading import Lock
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

    inference_lock = Lock()

    return pose_model, lstm_model, inference_lock


# ==========================================
# WEBRTC LAPTOP CAMERA PROCESSOR
# ==========================================

class FallDetectionProcessor(VideoProcessorBase):

    def __init__(
        self,
        pose_model,
        lstm_model,
        inference_lock,
        max_duration
    ):

        self.pose_model = pose_model
        self.lstm_model = lstm_model
        self.inference_lock = inference_lock

        self.max_duration = max_duration

        self.sequence = deque(maxlen=SEQUENCE_LEN)

        self.fall_count = 0
        self.normal_count = 0
        self.total_frames = 0

        self.last_label = "Waiting for person"
        self.confidence = 0.0

        self.start_time = time.time()

        self.lock = Lock()

    def recv(self, frame):

        img = frame.to_ndarray(format="bgr24")

        with self.lock:

            elapsed = time.time() - self.start_time

            if elapsed >= self.max_duration:

                cv2.putText(
                    img,
                    "MAXIMUM DURATION REACHED",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2
                )

                return av.VideoFrame.from_ndarray(
                    img,
                    format="bgr24"
                )

            self.total_frames += 1

            with self.inference_lock:

                results = self.pose_model(
                    img,
                    verbose=False
                )

                if (
                    results[0].keypoints is not None
                    and len(results[0].keypoints) > 0
                ):

                    kpts = results[0].keypoints.data.cpu().numpy()[0]

                    features = extract_pose_features(kpts)

                    self.sequence.append(features)

                    img = results[0].plot()

                    if len(self.sequence) == SEQUENCE_LEN:

                        x = torch.tensor(
                            np.array(self.sequence),
                            dtype=torch.float32
                        ).unsqueeze(0).to(DEVICE)

                        with torch.no_grad():

                            output = self.lstm_model(x)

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

                        self.confidence = float(
                            probabilities[0, prediction].item()
                        )

                        if prediction == 1:

                            self.last_label = "Fall Detected"
                            self.fall_count += 1

                        else:

                            self.last_label = "Normal Activity"
                            self.normal_count += 1

                    else:

                        self.last_label = (
                            f"Collecting sequence: "
                            f"{len(self.sequence)}/{SEQUENCE_LEN}"
                        )

                else:

                    self.sequence.clear()

                    self.last_label = "No Person Detected"
                    self.confidence = 0.0

            # Draw prediction on frame

            if self.last_label == "Fall Detected":

                color = (0, 0, 255)

            else:

                color = (0, 255, 0)

            cv2.putText(
                img,
                self.last_label,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )

        return av.VideoFrame.from_ndarray(
            img,
            format="bgr24"
        )

    def get_stats(self):

        with self.lock:

            return {
                "label": self.last_label,
                "confidence": self.confidence,
                "total": self.total_frames,
                "falls": self.fall_count,
                "normal": self.normal_count,
                "elapsed": time.time() - self.start_time
            }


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
        ["Laptop Built-in Camera", "Upload Video"]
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

    st.write(f"**Processing Device:** {DEVICE.upper()}")

    st.write("**Pose Model:** YOLOv8s-Pose")

    st.write("**Classification:** LSTM")

    st.write(f"**Sequence Length:** {SEQUENCE_LEN}")

    st.divider()

    st.caption("AI Fall Detection System | Project Dashboard")


# ==========================================
# HEADER
# ==========================================

st.markdown(
    '<div class="main-title">'
    '🚨 AI-Based Fall Detection System'
    '</div>',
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

        pose_model, lstm_model, inference_lock = load_models()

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
    '<div class="section-title">'
    '📹 Live Detection Monitor'
    '</div>',
    unsafe_allow_html=True
)


# ==========================================
# LAPTOP BUILT-IN CAMERA MODE
# ==========================================

if source == "Laptop Built-in Camera":

    st.markdown("#### Laptop Built-in Camera Feed")

    st.info(
        "Press START and allow camera access in your browser. "
        "When Chrome asks which camera to use, select your laptop's "
        "Integrated Webcam / User-facing camera."
    )

    ctx = webrtc_streamer(
        key="fall-detection-webcam",
        mode=WebRtcMode.SENDRECV,

        rtc_configuration=RTCConfiguration({
            "iceServers": [
                {
                    "urls": [
                        "stun:stun.l.google.com:19302"
                    ]
                }
            ]
        }),

        video_processor_factory=lambda: FallDetectionProcessor(
            pose_model,
            lstm_model,
            inference_lock,
            max_duration
        ),

        # Ask the browser for the user-facing (front) camera.
        # On a laptop, also select "Integrated Webcam / User-facing"
        # in Chrome's site camera settings if more than one camera exists.
        media_stream_constraints={
            "video": {
                "facingMode": {"ideal": "user"}
            },
            "audio": False
        },

        async_processing=True
    )

    # ======================================
    # LIVE LAPTOP CAMERA DASHBOARD
    # ======================================

    @st.fragment(run_every=1)
    def update_webcam_dashboard():

        processor = ctx.video_processor

        if processor is not None:

            stats = processor.get_stats()

            st.markdown("#### Detection Status")

            if stats["label"] == "Fall Detected":

                st.markdown("""
                <div class="fall-card">
                    🚨 FALL DETECTED
                    <br><br>
                    Immediate attention required!
                </div>
                """, unsafe_allow_html=True)

            elif stats["label"] == "Normal Activity":

                st.markdown("""
                <div class="normal-card">
                    ✓ NORMAL ACTIVITY
                    <br><br>
                    No fall detected
                </div>
                """, unsafe_allow_html=True)

            else:

                st.info(stats["label"])

            st.metric(
                "Prediction Confidence",
                f"{stats['confidence']:.2%}"
            )

            st.progress(stats["confidence"])

            st.markdown("#### 📊 Detection Statistics")

            a, b, c = st.columns(3)

            a.metric(
                "Frames Processed",
                stats["total"]
            )

            b.metric(
                "Fall Predictions",
                stats["falls"]
            )

            c.metric(
                "Normal Predictions",
                stats["normal"]
            )

            if stats["elapsed"] >= max_duration:

                st.warning(
                    "Maximum detection duration reached. "
                    "Stop and restart the camera to begin again."
                )

        else:

            st.info("Waiting for laptop camera to start...")

    update_webcam_dashboard()


# ==========================================
# UPLOAD VIDEO MODE
# ==========================================

else:

    st.markdown("#### Uploaded Video Detection")

    if uploaded_file is None:

        st.info("Please upload a video from the sidebar.")

    else:

        st.success(f"Video selected: {uploaded_file.name}")

        start = st.button(
            "🚀 START FALL DETECTION",
            use_container_width=True
        )

        if start:

            suffix = os.path.splitext(uploaded_file.name)[1]

            temp_path = None
            cap = None

            sequence = deque(maxlen=SEQUENCE_LEN)

            fall_count = 0
            normal_count = 0
            total_frames = 0

            start_time = time.time()

            try:

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=suffix
                ) as temp:

                    temp.write(uploaded_file.getvalue())
                    temp_path = temp.name

                cap = cv2.VideoCapture(temp_path)

                if not cap.isOpened():

                    st.error("Cannot open uploaded video.")
                    st.stop()

                video_col, status_col = st.columns([2.2, 1])

                with video_col:

                    frame_area = st.empty()

                with status_col:

                    status_area = st.empty()
                    confidence_area = st.empty()

                    st.markdown("#### 📊 Detection Statistics")

                    total_area = st.empty()
                    fall_area = st.empty()
                    normal_area = st.empty()

                while cap.isOpened():

                    ret, frame = cap.read()

                    if not ret:
                        break

                    elapsed = time.time() - start_time

                    if elapsed >= max_duration:
                        break

                    total_frames += 1

                    with inference_lock:

                        results = pose_model(
                            frame,
                            verbose=False
                        )

                        if (
                            results[0].keypoints is not None
                            and len(results[0].keypoints) > 0
                        ):

                            kpts = (
                                results[0]
                                .keypoints.data.cpu().numpy()[0]
                            )

                            features = extract_pose_features(kpts)

                            sequence.append(features)

                            frame = results[0].plot()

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
                                    probabilities[0, prediction].item()
                                )

                                if prediction == 1:

                                    fall_count += 1

                                    status_area.markdown("""
                                    <div class="fall-card">
                                        🚨 FALL DETECTED
                                        <br><br>
                                        Immediate attention required!
                                    </div>
                                    """, unsafe_allow_html=True)

                                else:

                                    normal_count += 1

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

                                confidence_area.progress(confidence)

                            else:

                                status_area.info(
                                    f"Collecting sequence: "
                                    f"{len(sequence)}/{SEQUENCE_LEN}"
                                )

                        else:

                            sequence.clear()

                            status_area.warning(
                                "No person detected in the video."
                            )

                    frame_rgb = cv2.cvtColor(
                        frame,
                        cv2.COLOR_BGR2RGB
                    )

                    frame_area.image(
                        frame_rgb,
                        channels="RGB",
                        use_container_width=True
                    )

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

            except Exception as e:

                st.error(f"Detection Error: {e}")

            finally:

                if cap is not None:
                    cap.release()

                if temp_path and os.path.exists(temp_path):
                     os.remove(temp_path)