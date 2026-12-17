# Prioritized Lateral Clearance Allocation for Automated Vehicles Navigating Sequential Staggered Work-Zone Gates

`src/` contains the planner and simulator, `configs/` the layouts and protocols, `scripts/` the experiment entry points, and `tests/` the regression tests.

## Installation (Linux, Python 3.8)

```sh
pip install -r requirements.txt
```

## Tests

```sh
pytest
```

## Experiments

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/run_anchors.py
python scripts/run_s1.py --stage s1
python scripts/run_s2_s3_s4.py --stage all
python scripts/run_supplement.py --stage development
python scripts/run_supplement.py --stage test
python scripts/run_supplement.py --stage analyse
```

## Optional S1 replay with development selection

```sh
python scripts/run_s1.py --stage all
```
