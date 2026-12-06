"""Draw the tracked skeleton and measurements onto the video."""

from pathlib import Path

import cv2
import numpy as np

from .pose import read_frames
from .shot import JOINTS, Curves, Shot

WHITE = (255, 255, 255)
ORANGE = (0, 140, 255)  # BGR
BONES = [(11, 12), (23, 24), (11, 23), (12, 24)] + [
    (side[a], side[b])
    for side in JOINTS.values()
    for a, b in [("shoulder", "elbow"), ("elbow", "wrist"), ("hip", "knee"), ("knee", "ankle")]
]


def _text(frame: np.ndarray, text: str, x: float, y: float, scale: float) -> None:
    origin = (int(x), int(y))
    thick = max(1, round(2 * scale))
    cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick * 3, cv2.LINE_AA)
    cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, WHITE, thick, cv2.LINE_AA)


def phase(i: int, shot: Shot) -> str:
    if i < (shot.set_point if shot.dip is None else min(shot.dip, shot.set_point)):
        return ""
    if i < shot.set_point:
        return "Loading"
    if i < shot.release:
        return "Shooting"
    if i == shot.release:
        return "RELEASE (est.)"
    return "Follow-through" if i <= shot.follow_through_end else ""


def draw(frame: np.ndarray, points: np.ndarray, curves: Curves, shot: Shot, i: int, hand: str) -> None:
    size = min(frame.shape[:2]) / 720
    line = max(2, round(4 * size))
    joints = JOINTS[hand]
    if not np.isnan(points).any():
        px = [tuple(int(v) for v in p) for p in points]
        arm = {(joints["shoulder"], joints["elbow"]), (joints["elbow"], joints["wrist"])}
        for a, b in BONES:
            cv2.line(frame, px[a], px[b], ORANGE if (a, b) in arm else WHITE, line, cv2.LINE_AA)
        # The knee number is the average of both knees.
        for joint, curve in [("elbow", curves.elbow), ("knee", curves.knee)]:
            x, y = px[joints[joint]]
            cv2.circle(frame, (x, y), line * 2, ORANGE, -1, cv2.LINE_AA)
            _text(frame, f"{curve[i]:.0f}", x + 20 * size, y - 20 * size, 0.9 * size)
    _text(frame, phase(i, shot), 24 * size, 48 * size, 1.2 * size)


def write_overlay(
    video: Path, out_dir: Path, xy: np.ndarray, curves: Curves, shot: Shot,
    hand: str, fps: float, start: float = 0, end: float | None = None,
) -> None:
    """Save overlay.mp4 and a still of the estimated release."""
    target = out_dir / "overlay.mp4"
    writer = None
    try:
        for i, frame in enumerate(read_frames(video, start, end)):
            # H.264 needs even dimensions.
            frame = frame[: frame.shape[0] // 2 * 2, : frame.shape[1] // 2 * 2].copy()
            if writer is None:
                size = (frame.shape[1], frame.shape[0])
                for codec in ("avc1", "mp4v"):
                    writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*codec), fps, size)
                    if writer.isOpened():
                        break
                else:
                    raise RuntimeError(f"Could not write {target}.")
            draw(frame, xy[i], curves, shot, i, hand)
            writer.write(frame)
            if i == shot.release:
                cv2.imwrite(str(out_dir / "release.jpg"), frame)
    finally:
        if writer is not None:
            writer.release()
