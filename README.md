# Learning to Simultaneously Stabilize can be Sample-Efficient

Code for the numerical experiments of the paper. Zeroth-order (two-point) policy gradient with
discount annealing learns one controller that stabilizes several unknown LTI systems, either on all
modes or on their common unstable subspace, and adapts it to a new system by a low-rank update.

## Setup

Python 3.8 or newer.

```bash
git clone https://github.com/LeoToso/Simulataneous_Stabilization.git
cd Simulataneous_Stabilization
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Training

One command per system. Each run learns to simultaneously stabilize H = 50 systems (single system,
all modes, and common unstable subspace), adapts the common controller to new systems, and writes
`results/<system>/fig_<system>.pdf` and `results/<system>/summary.md`.

```bash
python run.py --system pendulum --seeds 10 --workers 10   # inverted pendulum
python run.py --system cartpole --seeds 10 --workers 10   # cart-pole
python run.py --system launch   --seeds 10 --workers 10   # launch vehicle
python run.py --system flexarm  --seeds 10 --workers 10   # flexible arm (about 1.5 h per seed)
```

`--workers` runs the seeds in parallel, one CPU core each. All four systems in one go:

```bash
bash run_all.sh --seeds 10 --workers 10
```

## Other figures

```bash
python run.py --system pendulum --replot             # redraw from results/pendulum/results.pkl
python subspace_study.py --system pendulum           # subspace distance vs trajectory horizon
python figures/illustrations.py                      # geometry and system schematics
```

## Repository

```
run.py, run_all.sh     experiments and main figures
tune.py                step-size grid search used for simstab/configs.py
subspace_study.py      estimation of the common unstable subspace
simstab/               systems, algorithms, exact LQR quantities (evaluation only), plotting
figures/               illustration figures of the paper
notebooks/legacy/      earlier notebooks (one-point estimator with process noise)
```

## Citation

```bibtex
@article{toso2026simultaneous,
  title   = {Learning to Simultaneously Stabilize can be Sample-Efficient},
  author  = {Toso, Leonardo F. and others},
  year    = {2026}
}
```
