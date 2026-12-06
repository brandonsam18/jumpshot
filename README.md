# Jumpshot

A Python tool for comparing and analyzing basketball jump shots.

> **Status:** early setup. The project skeleton is in place; the analysis and comparison features aren't built yet.

## Setup

Requires Python 3.11 or newer.

```bash
git clone https://github.com/brandonsam18/jumpshot.git
cd jumpshot
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

## Run the tests

```bash
pytest
```

## Layout

```
src/jumpshot/   package code
tests/          tests
data/           your shot videos (create locally; ignored by git)
output/         generated results (create locally; ignored by git)
```
