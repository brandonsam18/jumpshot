"""Find a jump shot in tracked landmarks and measure it.

Angles are measured in the 2D image, so they are most accurate from the side
and only comparable between clips filmed from about the same angle.
"""

from dataclasses import dataclass

import numpy as np

from .pose import PoseTrack

NOSE = 0
EARS = (7, 8)
JOINTS = {
    "left": {"shoulder": 11, "elbow": 13, "wrist": 15, "hip": 23, "knee": 25, "ankle": 27},
    "right": {"shoulder": 12, "elbow": 14, "wrist": 16, "hip": 24, "knee": 26, "ankle": 28},
}

ARM_UP = 0.5  # wrist this far above the shoulder, in torso lengths
ARM_EXTENDED = 145  # elbow degrees that count as a finished shooting motion
MIN_EXTENSION = 30  # elbow must straighten at least this much to be a shot
# Release estimate: how far through straightening the elbow is when the ball leaves.
# Set by eye from two side-view clips (Curry and Booker).
RELEASE_FRACTION = 0.7
KNEE_REVERSAL = 20  # degrees of change that separate one knee bend from another
ELBOW_REVERSAL = 4  # same, for finding where the elbow starts its final push
FOLLOW_THROUGH_DROP = 25  # follow-through ends when the elbow bends back this much
MAX_GAP = 5  # fill tracking gaps up to this many frames


class NoShotFound(ValueError):
    pass


@dataclass
class Curves:
    """One value per frame."""

    elbow: np.ndarray  # degrees, 180 = straight
    knee: np.ndarray  # degrees, 180 = straight, average of both knees
    lean: np.ndarray  # degrees from vertical, positive = toward where they face
    wrist_height: np.ndarray  # above the shoulder, in torso lengths


@dataclass
class Shot:
    """Frame numbers count from the start of the analyzed section."""

    dip: int | None  # deepest knee bend, or None if the knees barely bent
    set_point: int  # last deep elbow bend before the push, hand above the shoulder
    release: int  # estimated, because the ball is not tracked
    extension: int  # straightest elbow
    follow_through_end: int
    follow_through_cut_off: bool  # the clip ended first
    attempts: int  # how many shots were found; this is the first


def joint_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Angle at b, in degrees, for arrays of 2D points."""
    u, v = a - b, c - b
    cross = u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    return np.degrees(np.arctan2(np.abs(cross), (u * v).sum(axis=-1)))


def clean(xy: np.ndarray) -> np.ndarray:
    """Fill short tracking gaps and remove single-frame glitches."""
    xy = xy.copy()
    found = np.flatnonzero(~np.isnan(xy[:, 0, 0]))
    for a, b in zip(found, found[1:]):
        if 1 < b - a <= MAX_GAP + 1:
            t = (np.arange(a + 1, b) - a)[:, None, None] / (b - a)
            xy[a + 1 : b] = xy[a] * (1 - t) + xy[b] * t
    if len(xy) < 3:
        return xy
    smoothed = xy.copy()
    middle = np.median(np.stack([xy[:-2], xy[1:-1], xy[2:]]), axis=0)
    smoothed[1:-1] = np.where(np.isnan(middle), xy[1:-1], middle)
    return smoothed


def measure(xy: np.ndarray, hand: str) -> Curves:
    p = {name: xy[:, i] for name, i in JOINTS[hand].items()}
    if np.isnan(xy[:, 0, 0]).all():
        raise NoShotFound("No person was found in the video.")
    spine = p["shoulder"] - p["hip"]
    torso = np.nanmedian(np.linalg.norm(spine, axis=1))
    facing = np.sign(np.nanmedian(xy[:, NOSE, 0] - xy[:, EARS, 0].mean(axis=1))) or 1
    # From the side, tracking often swaps the left and right legs. The average
    # of both knees stays the same when that happens.
    knees = [
        joint_angle(xy[:, side["hip"]], xy[:, side["knee"]], xy[:, side["ankle"]])
        for side in JOINTS.values()
    ]
    return Curves(
        elbow=joint_angle(p["shoulder"], p["elbow"], p["wrist"]),
        knee=np.mean(knees, axis=0),
        lean=np.degrees(np.arctan2(facing * spine[:, 0], -spine[:, 1])),
        wrist_height=(p["shoulder"][:, 1] - p["wrist"][:, 1]) / torso,
    )


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Start and end (exclusive) of each stretch of True."""
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def _last_valley(curve: np.ndarray, first: int, last: int, drop: float, rise: float) -> int | None:
    """Walk back from `last` to the lowest point of the most recent valley.

    The valley must be at least `drop` deep, which skips small wobbles. The walk
    stops once the curve is `rise` above the lowest point on the far side.
    """
    highest = -np.inf
    lowest, where = np.inf, last
    for i in range(last, first - 1, -1):
        value = curve[i]
        if np.isnan(value):
            continue
        if value < lowest:
            lowest, where = value, i
        deep = highest - lowest >= drop
        if deep and value - lowest >= rise:
            break
        if not deep and value >= highest:
            highest = lowest = value
            where = i
    return where if highest - lowest >= drop else None


def find_shot(curves: Curves) -> Shot:
    """Find the first time the arm goes up bent and then straightens."""
    elbow = curves.elbow
    shots = []
    for start, end in _runs(curves.wrist_height > 0):  # NaN counts as not raised
        extended = (elbow[start:end] >= ARM_EXTENDED) & (curves.wrist_height[start:end] >= ARM_UP)
        if not extended.any():
            continue
        first_extended = start + int(np.argmax(extended))
        # Straightest point before the arm bends again.
        extension = first_extended
        for i in range(first_extended, end):
            if elbow[i] > elbow[extension]:
                extension = i
            elif elbow[extension] - elbow[i] > FOLLOW_THROUGH_DROP:
                break
        set_point = _last_valley(elbow, start, extension, MIN_EXTENSION, ELBOW_REVERSAL)
        if set_point is not None:
            shots.append((set_point, extension, end))
    if not shots:
        raise NoShotFound(
            "No jump shot found. The clip needs to show the shooting arm going up bent and "
            "then straightening. Check --hand, and that the whole body is in frame."
        )

    set_point, extension, end = shots[0]
    target = elbow[set_point] + RELEASE_FRACTION * (elbow[extension] - elbow[set_point])
    release = set_point + int(np.argmax(elbow[set_point : extension + 1] >= target))

    held = (elbow[extension:end] >= elbow[extension] - FOLLOW_THROUGH_DROP) & (
        curves.wrist_height[extension:end] >= ARM_UP
    )
    follow_through_end = end - 1 if held.all() else extension + int(np.argmin(held)) - 1
    return Shot(
        dip=_last_valley(curves.knee, 0, release, KNEE_REVERSAL, KNEE_REVERSAL),
        set_point=set_point,
        release=release,
        extension=extension,
        follow_through_end=max(follow_through_end, extension),
        follow_through_cut_off=bool(held.all()) and end == len(elbow),
        attempts=len(shots),
    )


def summarize(curves: Curves, shot: Shot, real_fps: float | None) -> dict:
    """Headline numbers. Times are None when the real frame rate is unknown."""

    def seconds(a: int | None, b: int) -> float | None:
        return None if real_fps is None or a is None else round((b - a) / real_fps, 3)

    def at(curve: np.ndarray, frame: int | None, digits: int = 0) -> float | None:
        return None if frame is None or np.isnan(curve[frame]) else round(float(curve[frame]), digits)

    return {
        "knee_angle_at_dip": at(curves.knee, shot.dip),
        "elbow_angle_at_set_point": at(curves.elbow, shot.set_point),
        "elbow_angle_at_release": at(curves.elbow, shot.release),
        "elbow_angle_at_full_extension": at(curves.elbow, shot.extension),
        "release_height_torso_lengths": at(curves.wrist_height, shot.release, 2),
        "lean_at_release": at(curves.lean, shot.release),
        "dip_to_release_seconds": seconds(shot.dip, shot.release),
        "set_point_to_release_seconds": seconds(shot.set_point, shot.release),
        "follow_through_seconds": seconds(shot.release, shot.follow_through_end),
    }


def camera_view(xy: np.ndarray, shot: Shot) -> float:
    """Sideways gap between the shoulders, in torso lengths.

    Near 0 from the side, negative from the front, positive from behind.
    """
    body = xy[shot.set_point if shot.dip is None else min(shot.dip, shot.set_point) : shot.extension + 1]
    left, right = JOINTS["left"], JOINTS["right"]
    torso = np.linalg.norm(
        (body[:, left["shoulder"]] + body[:, right["shoulder"]] - body[:, left["hip"]] - body[:, right["hip"]]) / 2,
        axis=1,
    )
    gap = body[:, right["shoulder"], 0] - body[:, left["shoulder"], 0]
    return round(float(np.nanmedian(gap / torso)), 2)


def find_problems(track: PoseTrack, shot: Shot, hand: str) -> list[str]:
    """Reasons the numbers might be wrong."""
    problems = []
    joints = JOINTS[hand]
    first = shot.set_point if shot.dip is None else min(shot.dip, shot.set_point)
    window = slice(first, shot.extension + 1)
    xy = track.xy[window]

    missing = np.isnan(xy[:, 0, 0]).mean()
    if missing > 0.1:
        problems.append(f"Tracking lost the shooter in {missing:.0%} of the shot.")
    visibility = track.visibility[window][:, list(joints.values())].mean(axis=0)
    hidden = [name for name, v in zip(joints, visibility) if v < 0.6]
    if hidden:
        problems.append(f"Hard to see during the shot: {hand} {', '.join(hidden)}.")
    hip = xy[:, joints["hip"]]
    torso = np.nanmedian(np.linalg.norm(xy[:, joints["shoulder"]] - hip, axis=1))
    if (np.linalg.norm(np.diff(hip, axis=0), axis=1) > 0.75 * torso).any():
        problems.append("Tracking jumped mid-shot, maybe to another person or across a cut.")
    if shot.dip is None:
        problems.append("No clear knee bend found. Make sure the clip starts before the shooter dips.")
    if shot.release - shot.set_point < 4:
        problems.append("Few frames between set point and release, so release is a rough guess.")
    if shot.attempts > 1:
        problems.append(
            f"Found {shot.attempts} possible shots and measured the first. "
            "Use --start and --end to pick another."
        )
    return problems
