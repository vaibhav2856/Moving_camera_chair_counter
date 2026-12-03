from __future__ import annotations

import tempfile
import threading
from pathlib import Path
from typing import Any

import av
import cv2
import streamlit as st
from streamlit_webrtc import RTCConfiguration, VideoProcessorBase, webrtc_streamer
from ultralytics import YOLO


# -----------------------------------------------------------------------------
# Page setup
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Moving Camera Chair Counter",
    page_icon="🪑",
    layout="wide",
)

st.title("🪑 Moving-Camera Chair Counter")
st.write(
    "Start the webcam, press **Start scan**, and slowly move the camera around "
    "the room. Press **Stop scan** when you finish. The app will freeze and "
    "show the number of uniquely tracked chairs."
)


# -----------------------------------------------------------------------------
# BoT-SORT configuration. Camera-motion compensation is enabled for a moving
# camera. Each video processor gets its own temporary tracker configuration.
# -----------------------------------------------------------------------------
TRACKER_CONFIG = """\
tracker_type: botsort
track_high_thresh: 0.30
track_low_thresh: 0.10
new_track_thresh: 0.30
track_buffer: 60
match_thresh: 0.80
fuse_score: True
gmc_method: sparseOptFlow
proximity_thresh: 0.5
appearance_thresh: 0.8
with_reid: False
model: auto
"""


class ChairCountingProcessor(VideoProcessorBase):
    """Processes browser webcam frames and counts confirmed chair track IDs."""

    def __init__(
        self,
        model_name: str,
        confidence: float,
        image_size: int,
        min_hits: int,
    ) -> None:
        self.lock = threading.RLock()
        self.model_name = model_name
        self.confidence = confidence
        self.image_size = image_size
        self.min_hits = min_hits

        self.scan_active = False
        self.scan_finished = False
        self.final_count = 0
        self.track_hits: dict[int, int] = {}
        self.confirmed_ids: set[int] = set()
        self.error: str | None = None
        self.model: YOLO | None = None
        self.chair_class_id: int | None = None

        # A separate tracker YAML file prevents sessions from sharing config files.
        tracker_file = tempfile.NamedTemporaryFile(
            mode="w", suffix="_chair_botsort.yaml", delete=False, encoding="utf-8"
        )
        tracker_file.write(TRACKER_CONFIG)
        tracker_file.close()
        self.tracker_path = tracker_file.name

        try:
            self.model = YOLO(self.model_name)
            names = self.model.names
            self.chair_class_id = next(
                (
                    int(class_id)
                    for class_id, class_name in names.items()
                    if str(class_name).lower() == "chair"
                ),
                None,
            )
            if self.chair_class_id is None:
                self.error = "The selected model does not contain a chair class."
        except Exception as exc:
            self.error = f"Could not load model '{self.model_name}': {exc}"

    def start_scan(self) -> None:
        with self.lock:
            if self.error:
                return
            self.scan_active = True
            self.scan_finished = False
            self.final_count = 0

    def stop_scan(self) -> None:
        with self.lock:
            self.scan_active = False
            self.scan_finished = True
            self.final_count = len(self.confirmed_ids)

    def reset_scan(self) -> None:
        with self.lock:
            self.scan_active = False
            self.scan_finished = False
            self.final_count = 0
            self.track_hits.clear()
            self.confirmed_ids.clear()

            # Reset Ultralytics' internal tracker state for the next scan.
            if self.model is not None:
                self.model.predictor = None

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            if self.scan_finished:
                status = "SCAN COMPLETED"
                count = self.final_count
            elif self.scan_active:
                status = "SCANNING"
                count = len(self.confirmed_ids)
            else:
                status = "READY"
                count = len(self.confirmed_ids)

            return {
                "status": status,
                "count": count,
                "confirmed_ids": len(self.confirmed_ids),
                "error": self.error,
            }

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        image = frame.to_ndarray(format="bgr24")

        with self.lock:
            if self.scan_active and self.model is not None and not self.error:
                try:
                    results = self.model.track(
                        image,
                        persist=True,
                        tracker=self.tracker_path,
                        classes=[self.chair_class_id],
                        conf=self.confidence,
                        iou=0.60,
                        imgsz=self.image_size,
                        verbose=False,
                    )

                    result = results[0]
                    boxes = result.boxes

                    if boxes is not None and len(boxes) > 0:
                        coordinates = boxes.xyxy.cpu().numpy()
                        confidences = boxes.conf.cpu().numpy()

                        if boxes.id is not None:
                            track_ids = boxes.id.int().cpu().tolist()
                        else:
                            track_ids = [None] * len(coordinates)

                        for coords, confidence, track_id in zip(
                            coordinates, confidences, track_ids
                        ):
                            x1, y1, x2, y2 = map(int, coords)
                            label = "Chair"
                            box_color = (0, 165, 255)  # Orange: not yet confirmed.

                            if track_id is not None:
                                track_id = int(track_id)
                                self.track_hits[track_id] = (
                                    self.track_hits.get(track_id, 0) + 1
                                )

                                if self.track_hits[track_id] >= self.min_hits:
                                    self.confirmed_ids.add(track_id)

                                if track_id in self.confirmed_ids:
                                    label = f"Chair ID: {track_id}"
                                    box_color = (0, 210, 0)
                                else:
                                    label = "Confirming chair..."

                            cv2.rectangle(
                                image, (x1, y1), (x2, y2), box_color, 2
                            )
                            cv2.putText(
                                image,
                                f"{label} | {confidence:.2f}",
                                (x1, max(y1 - 8, 22)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.58,
                                box_color,
                                2,
                                cv2.LINE_AA,
                            )

                except Exception as exc:
                    self.error = f"Detection error: {exc}"
                    self.scan_active = False

            # Draw a readable status strip on every outgoing frame.
            if self.error:
                status_text = "MODEL / CAMERA ERROR"
                count_to_show = len(self.confirmed_ids)
                status_color = (0, 0, 255)
            elif self.scan_finished:
                status_text = "SCAN COMPLETED"
                count_to_show = self.final_count
                status_color = (0, 220, 0)
            elif self.scan_active:
                status_text = "SCANNING - MOVE CAMERA SLOWLY"
                count_to_show = len(self.confirmed_ids)
                status_color = (0, 220, 0)
            else:
                status_text = "READY - PRESS START SCAN"
                count_to_show = len(self.confirmed_ids)
                status_color = (0, 200, 255)

            cv2.rectangle(image, (0, 0), (image.shape[1], 82), (25, 25, 25), -1)
            cv2.putText(
                image,
                f"CHAIRS IDENTIFIED: {count_to_show}",
                (18, 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.90,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                image,
                status_text,
                (18, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                status_color,
                2,
                cv2.LINE_AA,
            )

        return av.VideoFrame.from_ndarray(image, format="bgr24")

    def on_ended(self) -> None:
        # Remove this processor's temporary tracker config when the webcam stops.
        try:
            Path(self.tracker_path).unlink(missing_ok=True)
        except OSError:
            pass


# -----------------------------------------------------------------------------
# Sidebar settings
# -----------------------------------------------------------------------------
with st.sidebar:
    st.header("Detection settings")

    model_choice = st.selectbox(
        "YOLO model",
        options=[
            "YOLO26n — fastest (yolo26n.pt)",
            "YOLO26s — balanced (yolo26s.pt)",
            "YOLO26m — higher accuracy, slower (yolo26m.pt)",
        ],
        index=2,
        help="The medium model is slower, especially on CPU, but is a stronger starting point for accuracy.",
    )
    model_name = model_choice.split("(")[-1].replace(")", "").strip()

    confidence = st.slider(
        "Detection confidence",
        min_value=0.05,
        max_value=0.80,
        value=0.15,
        step=0.05,
        help="Lower values can detect more partially visible chairs, but may add false detections.",
    )
    image_size = st.select_slider(
        "Processing image size",
        options=[640, 800, 960, 1280],
        value=960,
        help="Higher values may improve small-object detection but require more processing time.",
    )
    min_hits = st.slider(
        "Frames needed to confirm a chair",
        min_value=2,
        max_value=10,
        value=4,
        help="A track is counted only after it is detected in this many processed frames.",
    )

    st.divider()
    st.caption(
        "Tip: use YOLO26m on a capable computer for a stronger detector. "
        "YOLO26n is usually more practical on CPU-only hosting."
    )


# -----------------------------------------------------------------------------
# Browser webcam stream
# -----------------------------------------------------------------------------
RTC_CONFIGURATION = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)

st.subheader("Live camera")
st.caption(
    "1. Click START below to connect your browser camera. "
    "2. Allow camera permission. 3. Use the scan controls under the video."
)

webrtc_ctx = webrtc_streamer(
    key=f"chair-counter-{model_name}-{confidence}-{image_size}-{min_hits}",
    video_processor_factory=lambda: ChairCountingProcessor(
        model_name=model_name,
        confidence=confidence,
        image_size=image_size,
        min_hits=min_hits,
    ),
    rtc_configuration=RTC_CONFIGURATION,
    media_stream_constraints={
        "video": {
            "width": {"ideal": 1280},
            "height": {"ideal": 720},
            "facingMode": "environment",
        },
        "audio": False,
    },
    async_processing=True,
)


# -----------------------------------------------------------------------------
# Scan controls
# -----------------------------------------------------------------------------
processor = webrtc_ctx.video_processor
start_col, stop_col, reset_col = st.columns(3)

with start_col:
    if st.button(
        "▶ Start scan",
        type="primary",
        use_container_width=True,
        disabled=(processor is None),
    ):
        processor.start_scan()

with stop_col:
    if st.button(
        "■ Stop scan",
        use_container_width=True,
        disabled=(processor is None),
    ):
        processor.stop_scan()

with reset_col:
    if st.button(
        "↻ Reset count",
        use_container_width=True,
        disabled=(processor is None),
    ):
        processor.reset_scan()

if processor is None:
    st.info("Start the webcam using the START button in the camera panel above.")


# -----------------------------------------------------------------------------
# Live metrics refresh independently from the main page.
# -----------------------------------------------------------------------------
@st.fragment(run_every="1s")
def live_status() -> None:
    current_processor = webrtc_ctx.video_processor
    if current_processor is None:
        st.metric("Chairs identified", 0)
        st.caption("Waiting for the browser camera to connect.")
        return

    state = current_processor.snapshot()
    metric_col, status_col = st.columns([1, 2])

    with metric_col:
        st.metric("Chairs identified", state["count"])

    with status_col:
        st.write(f"**Status:** {state['status']}")
        st.write(f"**Confirmed chair tracks:** {state['confirmed_ids']}")

    if state["error"]:
        st.error(state["error"])
    elif state["status"] == "SCAN COMPLETED":
        st.success(f"Final result: {state['count']} chair(s) identified.")
    elif state["status"] == "SCANNING":
        st.info("Keep the camera moving slowly and overlap each view with the previous view.")


st.subheader("Scan result")
live_status()

st.divider()
st.warning(
    "Counting limitation: this app counts unique tracker IDs. If a chair leaves "
    "the camera view for a long time and later reappears, the tracker may assign "
    "it a new ID and count it again. Identical chairs are especially difficult "
    "to re-identify after a long gap. Move slowly, keep views overlapping, and "
    "avoid fast camera turns."
)

st.caption(
    "For deployed use, browser camera access requires HTTPS. Localhost is also "
    "allowed by modern browsers. A remote deployment may need working STUN/TURN "
    "network connectivity."
)
