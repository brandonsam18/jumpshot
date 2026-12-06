"""Command line: jumpshot-compare output/shot_a output/shot_b

Compares shots already measured by `jumpshot`. Speed doesn't matter: each shot
is stretched to the same length, then dynamic time warping lines up the motion.
"""

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

POINTS = 101  # each shot becomes this many points, from knee dip to full extension
BAND = 15  # how far, in points, the alignment may shift one shot against the other
WRIST_SCALE = 90  # makes one torso length count like 90 degrees when aligning
VIEW_LIMIT = 0.3  # camera views further apart than this get a warning
MAX_MISSING = 0.2
ANGLES = {"elbow": "Elbow", "knee": "Knee", "lean": "Lean"}
MOMENTS = {
    "dip": "deepest knee bend",
    "set_point": "set point",
    "release": "release (est.)",
    "extension": "full extension",
}


@dataclass
class MeasuredShot:
    name: str
    curves: dict[str, np.ndarray]  # POINTS values each
    moments: dict[str, int]  # where each key moment falls, from 0 to POINTS - 1
    view: float
    warnings: list[str]


@dataclass
class Comparison:
    differences: dict[str, float]  # average gap per curve
    biggest: tuple[str, int, int]  # curve, then the point in each shot

    @property
    def overall(self) -> float:
        """Average gap across the joint angles, in degrees. 0 = identical."""
        return float(np.mean([self.differences[name] for name in ANGLES]))


def prepare(name: str, curves: dict[str, np.ndarray], frames: dict, view: float, warnings: list[str]) -> MeasuredShot:
    if frames["dip"] is None:
        raise ValueError(f"{name} has no clear knee bend, so there's no starting point to compare from.")
    first, last = min(frames["dip"], frames["set_point"]), frames["extension"]
    old = np.arange(first, last + 1)
    new = np.linspace(first, last, POINTS)
    resampled = {}
    for key, curve in curves.items():
        part = curve[first : last + 1]
        known = ~np.isnan(part)
        if known.mean() < 1 - MAX_MISSING:
            raise ValueError(f"Tracking lost too much of {name} to compare it.")
        resampled[key] = np.interp(new, old[known], part[known])
    moments = {m: round((frames[m] - first) / (last - first) * (POINTS - 1)) for m in MOMENTS}
    return MeasuredShot(name, resampled, moments, view, warnings)


def load(folder: Path) -> MeasuredShot:
    """Read a results folder, or the single results folder inside it."""
    found = [folder / "summary.json"] if (folder / "summary.json").is_file() else sorted(folder.glob("*/summary.json"))
    if len(found) != 1:
        raise ValueError(f"Expected one measured shot in {folder}, found {len(found)}. Run jumpshot on the video first.")
    report = json.loads(found[0].read_text())
    if "camera_view" not in report:
        raise ValueError(f"{folder} was made by an older version. Run jumpshot on the video again.")
    with open(found[0].parent / "angles.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    curves = {key: np.array([float(row[key]) for row in rows]) for key in rows[0] if key != "frame"}
    return prepare(folder.name, curves, report["frames"], report["camera_view"], report["warnings"])


def align(a: MeasuredShot, b: MeasuredShot) -> np.ndarray:
    """Dynamic time warping. Returns matching (point in a, point in b) pairs."""

    def features(shot: MeasuredShot) -> np.ndarray:
        c = shot.curves
        return np.stack([c["elbow"], c["knee"], c["wrist_height"] * WRIST_SCALE], axis=1)

    gap = np.linalg.norm(features(a)[:, None] - features(b)[None], axis=2)
    total = np.full((POINTS + 1, POINTS + 1), np.inf)
    total[0, 0] = 0
    for i in range(POINTS):
        for j in range(max(0, i - BAND), min(POINTS, i + BAND + 1)):
            total[i + 1, j + 1] = gap[i, j] + min(total[i, j], total[i, j + 1], total[i + 1, j])
    i = j = POINTS
    path = []
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        i, j = min([(i - 1, j - 1), (i - 1, j), (i, j - 1)], key=lambda step: total[step])
    return np.array(path[::-1])


def compare(a: MeasuredShot, b: MeasuredShot) -> Comparison:
    path = align(a, b)
    gaps = {key: np.abs(a.curves[key][path[:, 0]] - b.curves[key][path[:, 1]]) for key in a.curves}
    worst = max(ANGLES, key=lambda key: gaps[key].max())
    i, j = path[int(np.argmax(gaps[worst]))]
    return Comparison({key: float(gap.mean()) for key, gap in gaps.items()}, (worst, int(i), int(j)))


def find_problems(shots: list[MeasuredShot]) -> list[str]:
    problems = [f"{shot.name}: {warning}" for shot in shots for warning in shot.warnings]
    views = [shot.view for shot in shots]
    if max(views) - min(views) > VIEW_LIMIT:
        problems.append("The camera angles look different, so some of the gap may be the camera, not the form.")
    return problems


def print_pair(a: MeasuredShot, b: MeasuredShot) -> None:
    result = compare(a, b)
    width = max(16, len(a.name) + 2, len(b.name) + 2)
    print(f"\n{'':<32}{a.name:>{width}}{b.name:>{width}}{'Difference':>14}")

    def row(label: str, x: float, y: float, unit: str, digits: int = 0) -> None:
        cells = [f"{v:.{digits}f}{unit}" for v in (x, y)]
        change = round(y - x, digits) + 0.0  # adding 0 turns -0 into 0
        print(f"{label:<32}{cells[0]:>{width}}{cells[1]:>{width}}{f'{change:+.{digits}f}{unit}':>14}")

    row("Knee at deepest bend", *(s.curves["knee"][s.moments["dip"]] for s in (a, b)), "°")
    for moment in ("set_point", "release", "extension"):
        row(f"Elbow at {MOMENTS[moment]}", *(s.curves["elbow"][s.moments[moment]] for s in (a, b)), "°")
    row("Lean at release (est.)", *(s.curves["lean"][s.moments["release"]] for s in (a, b)), "°")
    row("Wrist height at release (torsos)", *(s.curves["wrist_height"][s.moments["release"]] for s in (a, b)), "", 2)

    print("\nAverage gap through the whole shot")
    for key, label in ANGLES.items():
        print(f"  {label:<10}{result.differences[key]:.0f}°")
    print(f"  {'Overall':<10}{result.overall:.0f}° (0 = identical)")
    key, i, j = result.biggest
    nearest = min(MOMENTS, key=lambda m: abs(a.moments[m] - i))
    print(f"\nBiggest gap: {key}, {a.curves[key][i]:.0f}° vs {b.curves[key][j]:.0f}°, nearest to {MOMENTS[nearest]}.")


def print_table(shots: list[MeasuredShot]) -> None:
    print("\nAverage gap between each pair, in degrees (0 = identical)\n")
    for n, shot in enumerate(shots, 1):
        print(f"  {n}. {shot.name}")
    print("\n" + " " * 4 + "".join(f"{n:>6}" for n in range(1, len(shots) + 1)))
    gaps = np.zeros((len(shots), len(shots)))
    for i in range(len(shots)):
        for j in range(i + 1, len(shots)):
            gaps[i, j] = gaps[j, i] = compare(shots[i], shots[j]).overall
        print(f"{i + 1:>4}" + "".join("     -" if i == j else f"{gaps[i, j]:6.1f}" for j in range(i + 1)))
    print(f"\nTypical gap: {np.median(gaps[np.triu_indices(len(shots), 1)]):.1f}°")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="jumpshot-compare",
        description="Compare measured shots. Two gives a full breakdown; more gives a table of every pair.",
    )
    parser.add_argument("shots", nargs="+", type=Path, help="results folders made by jumpshot")
    args = parser.parse_args()
    if len(args.shots) < 2:
        parser.error("give at least two shots")
    try:
        shots = [load(folder) for folder in args.shots]
    except ValueError as error:
        sys.exit(f"Error: {error}")
    if len(shots) == 2:
        print_pair(*shots)
    else:
        print_table(shots)
    problems = find_problems(shots)
    if problems:
        print()
    for problem in problems:
        print(f"Warning: {problem}")
