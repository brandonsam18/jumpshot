"""Read a video and track one person's body landmarks with MediaPipe."""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

N_LANDMARKS = 33


@dataclass
class PoseTrack:
    """Landmarks for each frame. Frames where nobody was found are NaN."""

    xy: np.ndarray  # (frames, 33, 2), in pixels, y pointing down
    visibility: np.ndarray  # (frames, 33), 0 to 1
    fps: float  # playback frame rate of the file


def video_fps(path: Path) -> float:
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) if cap.isOpened() else 0
    finally:
        cap.release()
    if not fps or not np.isfinite(fps):
        raise ValueError(f"Could not read {path} as a video.")
    return fps


def read_frames(path: Path, start: float = 0, end: float | None = None) -> Iterator[np.ndarray]:
    """Yield BGR frames between two times, in seconds of playback."""
    fps = video_fps(path)
    first = round(start * fps)
    last = None if end is None else round(end * fps)
    cap = cv2.VideoCapture(str(path))
    try:
        index = 0
        while last is None or index < last:
            ok, frame = cap.read()
            if not ok:
                break
            if index >= first:
                yield frame
            index += 1
    finally:
        cap.release()


def track_pose(path: Path, model: Path, start: float = 0, end: float | None = None) -> PoseTrack:
    # Imported here because MediaPipe is slow to load and only tracking needs it.
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    fps = video_fps(path)
    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.VIDEO,
    )
    xy, visibility = [], []
    timestamp = -1
    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        for i, frame in enumerate(read_frames(path, start, end)):
            height, width = frame.shape[:2]
            image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
            )
            timestamp = max(timestamp + 1, round(i * 1000 / fps))  # must always increase
            result = landmarker.detect_for_video(image, timestamp)
            if result.pose_landmarks:
                body = result.pose_landmarks[0]
                xy.append([(p.x * width, p.y * height) for p in body])
                visibility.append([p.visibility for p in body])
            else:
                xy.append(np.full((N_LANDMARKS, 2), np.nan))
                visibility.append(np.zeros(N_LANDMARKS))
    if not xy:
        raise ValueError("No frames in that part of the video.")
    return PoseTrack(np.array(xy, dtype=float), np.array(visibility, dtype=float), fps)
