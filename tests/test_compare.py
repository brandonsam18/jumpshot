import csv
import json
from dataclasses import asdict

import numpy as np
import pytest

from jumpshot.compare import compare, find_problems, load, prepare
from jumpshot.shot import find_shot, measure
from test_shot import make_shot


def measured(xy, name="shot", view=0.0):
    curves = measure(xy, "right")
    return prepare(name, asdict(curves), asdict(find_shot(curves)), view, [])


def test_identical_shots_have_no_gap():
    shot = measured(make_shot())
    assert compare(shot, shot).overall == 0


def test_slow_motion_matches_normal_speed():
    xy = make_shot()
    t = np.linspace(0, len(xy) - 1, len(xy) * 4)
    flat = xy.reshape(len(xy), -1)
    slow = np.stack([np.interp(t, np.arange(len(xy)), column) for column in flat.T], axis=1)
    result = compare(measured(xy), measured(slow.reshape(-1, 33, 2)))
    assert result.overall < 2


def test_finds_a_known_difference():
    a, b = measured(make_shot()), measured(make_shot())
    b.curves["lean"] = b.curves["lean"] + 12
    result = compare(a, b)
    assert result.differences["lean"] == pytest.approx(12)
    assert result.differences["elbow"] == pytest.approx(0)
    assert result.biggest[0] == "lean"


def test_gap_is_the_same_both_ways():
    a, b = measured(make_shot()), measured(make_shot())
    b.curves["knee"] = 180 - (180 - b.curves["knee"]) * 0.5
    assert compare(a, b).overall == pytest.approx(compare(b, a).overall, abs=0.5)
    assert compare(a, b).overall > 3


def test_warns_when_camera_angles_differ():
    side, front = measured(make_shot(), view=0.0), measured(make_shot(), view=-0.6)
    assert "camera angles" in find_problems([side, front])[0]
    assert find_problems([side, side]) == []


def test_needs_a_knee_bend():
    curves = measure(make_shot(), "right")
    frames = asdict(find_shot(curves)) | {"dip": None}
    with pytest.raises(ValueError, match="knee bend"):
        prepare("shot", asdict(curves), frames, 0.0, [])


def test_load_reads_saved_results(tmp_path):
    curves = measure(make_shot(), "right")
    folder = tmp_path / "me" / "clip"
    folder.mkdir(parents=True)
    report = {"camera_view": 0.1, "frames": asdict(find_shot(curves)), "warnings": []}
    (folder / "summary.json").write_text(json.dumps(report))
    columns = asdict(curves)
    with open(folder / "angles.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", *columns])
        writer.writerows([i, *row] for i, row in enumerate(zip(*columns.values())))
    shot = load(tmp_path / "me")
    assert shot.name == "me"
    assert compare(shot, measured(make_shot())).overall == pytest.approx(0)
    with pytest.raises(ValueError, match="found 0"):
        load(tmp_path / "missing")
