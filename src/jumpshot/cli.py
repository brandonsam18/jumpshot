"""Command line: jumpshot data/my_shot.mp4"""

import argparse
import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path

from .overlay import write_overlay
from .pose import track_pose
from .shot import camera_view, clean, find_problems, find_shot, measure, summarize

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task"
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="jumpshot", description="Measure the jump shot in a video.")
    parser.add_argument("video", type=Path)
    parser.add_argument("--hand", choices=["right", "left"], default="right", help="shooting hand (default: right)")
    parser.add_argument("--start", type=float, default=0, help="start at this many seconds into the video")
    parser.add_argument("--end", type=float, help="stop at this many seconds into the video")
    speed = parser.add_mutually_exclusive_group()
    speed.add_argument("--slow-motion", action="store_true", help="slowed by an unknown amount: skip timing")
    speed.add_argument("--capture-fps", type=float, help="frame rate it was filmed at, if it plays back slowed")
    parser.add_argument("--out", type=Path, default=Path("output"), help="results folder (default: output)")
    parser.add_argument("--model", type=Path, default=Path("models/pose_landmarker_heavy.task"))
    return parser


def run(args: argparse.Namespace) -> None:
    if not args.video.is_file():
        raise ValueError(f"No video at {args.video}.")
    if not args.model.is_file():
        raise ValueError(f"No pose model at {args.model}. Download it with:\n"
                         f"curl -L --create-dirs -o {args.model} {MODEL_URL}")
    if args.start < 0 or (args.end is not None and args.end <= args.start):
        raise ValueError("--end must be after --start, and --start can't be negative.")
    if args.capture_fps is not None and args.capture_fps <= 0:
        raise ValueError("--capture-fps must be above 0.")

    print("Tracking...", file=sys.stderr)
    track = track_pose(args.video, args.model, args.start, args.end)
    xy = clean(track.xy)
    curves = measure(xy, args.hand)
    shot = find_shot(curves)
    real_fps = None if args.slow_motion else args.capture_fps or track.fps
    summary = summarize(curves, shot, real_fps)
    problems = find_problems(track, shot, args.hand)

    out_dir = args.out / args.video.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    write_overlay(args.video, out_dir, xy, curves, shot, args.hand, track.fps, args.start, args.end)
    with open(out_dir / "angles.csv", "w", newline="") as f:
        columns = asdict(curves)
        writer = csv.writer(f)
        writer.writerow(["frame", *columns])
        for i, row in enumerate(zip(*columns.values())):
            writer.writerow([i, *(f"{v:.3f}" for v in row)])
    report = {
        "hand": args.hand,
        "camera_view": camera_view(xy, shot),
        "measurements": summary,
        "frames": asdict(shot),
        "warnings": problems,
    }
    (out_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")

    def show(label: str, key: str, unit: str, prefix: str = "") -> None:
        value = summary[key]
        print(f"  {label:<28}" + ("unknown" if value is None else f"{prefix}{value:g}{unit}"))

    print(f"\n{args.video.name} ({args.hand}-handed; 180° = straight)")
    show("Knee at deepest bend", "knee_angle_at_dip", "°")
    show("Elbow at set point", "elbow_angle_at_set_point", "°")
    show("Elbow at release (est.)", "elbow_angle_at_release", "°")
    show("Elbow at full extension", "elbow_angle_at_full_extension", "°")
    show("Wrist above shoulder", "release_height_torso_lengths", " torso lengths at release")
    show("Forward lean at release", "lean_at_release", "°")
    show("Deepest bend to release", "dip_to_release_seconds", " s")
    show("Set point to release", "set_point_to_release_seconds", " s")
    show("Follow-through held", "follow_through_seconds", " s", "at least " if shot.follow_through_cut_off else "")
    for problem in problems:
        print(f"  Warning: {problem}")
    print(f"\nSaved to {out_dir}/")


def main() -> None:
    try:
        run(build_parser().parse_args())
    except (ValueError, RuntimeError) as error:
        sys.exit(f"Error: {error}")
