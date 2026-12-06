import numpy as np
import pytest

from jumpshot.pose import PoseTrack
from jumpshot.shot import (
    EARS, JOINTS, NOSE, NoShotFound, clean, find_problems, find_shot, joint_angle, measure, summarize,
)


def make_shot(hand="right", hold=30):
    """A stick figure, facing right, with known joint angles.

    Frames 0-20 stand, 20-40 bend the knees to 110, 40-55 raise the arm with
    the elbow at 70, 55-75 straighten it to 170, then hold and drop the arm.
    """
    end = 75 + hold
    t = np.arange(end + 20)
    knee = np.interp(t, [0, 20, 40, 60], [170, 170, 110, 175])
    elbow = np.interp(t, [0, 40, 55, 75, end, end + 10], [90, 70, 70, 170, 170, 90])
    upper_arm = np.interp(t, [0, 40, 55, 75, end, end + 10], [-80, -60, 30, 60, 60, -80])

    def step(origin, degrees, length):
        a = np.radians(degrees)
        return origin + length * np.stack([np.cos(a), -np.sin(a)], axis=-1)

    xy = np.zeros((len(t), 33, 2))
    hip = np.tile([500.0, 500.0], (len(t), 1))
    shoulder = hip - [0, 100]
    elbow_xy = step(shoulder, upper_arm, 60)
    knee_xy = step(hip, -90 + (180 - knee) / 2, 90)
    points = {
        "hip": hip,
        "shoulder": shoulder,
        "elbow": elbow_xy,
        "wrist": step(elbow_xy, upper_arm + 180 - elbow, 60),
        "knee": knee_xy,
        "ankle": step(knee_xy, -90 - (180 - knee) / 2, 90),
    }
    for name, value in points.items():
        xy[:, JOINTS[hand][name]] = value
    other = "left" if hand == "right" else "right"
    for name in ("hip", "knee", "ankle"):
        xy[:, JOINTS[other][name]] = points[name]
    xy[:, EARS] = [500, 370]
    xy[:, NOSE] = [515, 375]
    return xy


def test_joint_angle():
    a, b = np.array([0.0, 1.0]), np.array([0.0, 0.0])
    assert joint_angle(a, b, np.array([1.0, 0.0])) == pytest.approx(90)
    assert joint_angle(a, b, np.array([0.0, -1.0])) == pytest.approx(180)


@pytest.mark.parametrize("hand", ["right", "left"])
def test_measures_known_shot(hand):
    curves = measure(clean(make_shot(hand)), hand)
    shot = find_shot(curves)
    result = summarize(curves, shot, real_fps=60)
    assert shot.dip == pytest.approx(40, abs=1)
    assert shot.release == pytest.approx(69, abs=1)
    assert shot.attempts == 1
    assert not shot.follow_through_cut_off
    assert result["knee_angle_at_dip"] == pytest.approx(110, abs=3)
    assert result["elbow_angle_at_set_point"] == pytest.approx(70, abs=3)
    assert result["elbow_angle_at_full_extension"] == pytest.approx(170, abs=2)
    assert result["lean_at_release"] == pytest.approx(0, abs=1)
    assert result["dip_to_release_seconds"] == pytest.approx(29 / 60, abs=0.04)


def test_swapped_legs_do_not_change_knee_angle():
    xy = make_shot()
    xy[:, JOINTS["left"]["knee"], 0] += 15  # so the two knees differ
    swapped = xy.copy()
    for joint in ("hip", "knee", "ankle"):
        a, b = JOINTS["left"][joint], JOINTS["right"][joint]
        swapped[30:50, [a, b]] = xy[30:50, [b, a]]
    np.testing.assert_allclose(measure(swapped, "right").knee, measure(xy, "right").knee)


def test_lean_is_positive_toward_facing_direction():
    xy = make_shot()
    xy[:, JOINTS["right"]["shoulder"], 0] += 20
    assert (measure(xy, "right").lean > 5).all()
    xy[..., 0] = 1000 - xy[..., 0]
    assert (measure(xy, "right").lean > 5).all()


def test_ignores_earlier_crouch():
    crouch = make_shot()[20:60]
    xy = np.concatenate([crouch[:21], crouch[20::-1], make_shot()])
    # Make the earlier crouch deeper than the shot's own knee bend.
    for side in JOINTS.values():
        xy[:42, side["hip"], 1] += 20
    shot = find_shot(measure(xy, "right"))
    assert shot.dip == pytest.approx(42 + 40, abs=1)


def test_unknown_speed_skips_timing():
    curves = measure(make_shot(), "right")
    result = summarize(curves, find_shot(curves), real_fps=None)
    assert result["dip_to_release_seconds"] is None
    assert result["elbow_angle_at_release"] is not None


def test_clip_ending_during_follow_through():
    assert find_shot(measure(make_shot()[:90], "right")).follow_through_cut_off


def test_two_shots_measures_first_and_warns():
    xy = np.concatenate([make_shot(), make_shot()])
    shot = find_shot(measure(xy, "right"))
    assert shot.attempts == 2
    assert shot.release < 80
    problems = find_problems(PoseTrack(xy, np.ones(xy.shape[:2]), 60), shot, "right")
    assert len(problems) == 1 and "2 possible shots" in problems[0]


def test_short_gap_is_filled_and_long_gap_is_not():
    xy = make_shot()
    xy[60:63] = np.nan
    xy[90:100] = np.nan
    cleaned = clean(xy)
    assert not np.isnan(cleaned[55:70]).any()
    assert np.isnan(cleaned[92:98]).all()


def test_standing_still_is_not_a_shot():
    with pytest.raises(NoShotFound):
        find_shot(measure(make_shot()[:20], "right"))


def test_no_knee_bend_is_reported_as_unknown():
    xy = make_shot()
    for joint in ("knee", "ankle"):
        for side in JOINTS.values():
            xy[:, side[joint]] = xy[0, side[joint]]
    curves = measure(xy, "right")
    shot = find_shot(curves)
    assert shot.dip is None
    assert summarize(curves, shot, 60)["dip_to_release_seconds"] is None


def test_nobody_in_frame():
    with pytest.raises(NoShotFound):
        measure(np.full((10, 33, 2), np.nan), "right")
