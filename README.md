# Jumpshot

A Python tool for comparing and analyzing basketball jump shots.

> **Status:** it can measure one jump shot from a video. Comparing shots isn't built yet.

## Setup

Requires Python 3.11 or newer.

```bash
git clone https://github.com/brandonsam18/jumpshot.git
cd jumpshot
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

Then download Google's pose tracking model (31 MB):

```bash
curl -L --create-dirs -o models/pose_landmarker_heavy.task https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task
```

## Measure a shot

```bash
jumpshot data/my_shot.mp4
```

It prints the measurements and saves these to `output/my_shot/`:

- `overlay.mp4`: the video with the skeleton and angles drawn on
- `release.jpg`: the estimated release frame
- `angles.csv`: the angles for every frame
- `summary.json`: the measurements and any warnings

| Option | Use it when |
|---|---|
| `--hand left` | the shooter is left-handed |
| `--start 3 --end 6` | the clip has more than one shot (times in seconds) |
| `--slow-motion` | the clip is slowed down by an unknown amount; skips the timing numbers |
| `--capture-fps 240` | the clip plays back slowed, but you know the frame rate it was filmed at |

### Filming tips

Film from the shooting-arm side with a still camera, the whole body in frame, and 60 fps or higher. Start before the knees bend and keep going until the arm comes down.

### Limits

- Angles are measured in the flat image, so only compare clips filmed from about the same angle.
- The ball isn't tracked. Release is estimated as the moment the elbow is 70% of the way through straightening.
- Knee bend is the average of both knees, because tracking often mixes up the legs from the side.
- It follows one person, so other people in the frame can confuse it.

## Run the tests

```bash
pytest
```

## Layout

```
src/jumpshot/   package code
tests/          tests
models/         pose tracking model (downloaded; ignored by git)
data/           your shot videos (create locally; ignored by git)
output/         generated results (create locally; ignored by git)
```
