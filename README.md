# Silence as a Signal: Disaster Resource Allocation in Far-Western Nepal

**CMPSC 597: Reinforcement Learning, course project.** Nishant Gc and Dewash Dhital

When landslides hit remote villages, the worst-hit areas often lose communication.
This project models rescue-team allocation in Far-Western Nepal as a partially
observable Markov decision process (POMDP) and asks whether communication
**silence** can be used as evidence of damage.

## Current state (Done, December 2026)

| Component | Status |
|---|---|
| POMDP environment: 25 zones, noisy reports, silence for severe damage (`pomdp_env.py`) | Done |
| Hazard map from 8,778 dated landslides, 1992–2018 (`train_agent.py`) | Done |
| Greedy and silence-aware greedy baselines | Done |
| PPO baseline, 5 seeds, with learning curves (`run_experiments.py`) | Done |
| Figures: grid, silence mechanic, greedy deployments (`visualize_deployment.py`) | Done |
| Equity penalty in the reward | Implemented, **off by default** (`equity_penalty_coef=0`) |
| DQN with silence-history features (planned method) | Not started |

**Preliminary results** (mean ± s.d. across 5 seeds, 50 evaluation episodes each):

**Original setting: silence always means severe damage**

| Policy | Mean episode return |
|---|---|
| Silence-aware greedy | −90.7 ± 4.0 |
| Greedy (ignores silence) | −116.7 ± 3.7 |
| PPO, 200k steps | −142.3 ± 6.8 |

**Setting s1: ambiguous silence** (damage-independent outages added; P(severe | silent) = 0.749;
DQN trained with γ = 0.90, reward scale 0.1; mean ± s.d. across 5 seeds, 50 evaluation episodes each)

| Method | Episode return (mean ± s.d.) | Worst / best seed |
|---|---|---|
| Silence-aware greedy | -163.9 ± 2.4 | -166.3 / -159.7 |
| Greedy (ignores silence) | -120.8 ± 2.3 | -123.7 / -116.8 |
| DQN: report only | -152.0 ± 4.6 | -158.7 / -146.5 |
| DQN: + last report, days since visit | -107.3 ± 1.7 | -109.5 / -104.3 |
| DQN: + silence duration (all four) | -107.3 ± 2.9 | -112.8 / -104.7 |

## Repository structure

```
disaster-resource-allocation/
├── pomdp_env.py               # NepalDisasterEnv: the POMDP environment (Gymnasium API)
├── train_agent.py             # hazard map from the landslide data, greedy baselines, single PPO run
├── run_experiments.py         # main experiment: 5 seeds, learning curves, results table
├── visualize_deployment.py    # report figures (grid overlay, silence mechanic, greedy deployments)
├── main.py                    # data exploration: inspects the shapefiles and saves the inventory map
├── requirements.txt
├── results/
│   ├── summary.json           # final scores per seed
│   └── ppo_seed{0-4}/         # learning-curve data for each seed
├── output/                    # figures
└── LandslideInventory_FarWesternNepal/   # dataset (not in git; download below)
```

## Setup

Requires Python 3.10 or newer (developed on 3.13, macOS).

```bash
git clone https://github.com/gcnishant/disaster-resource-allocation.git
cd disaster-resource-allocation
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Data

We use the **Multi-temporal Landslide Inventory for the Far-Western Region of Nepal**
(Muñoz-Torrero Manchado, 2020, CC BY 4.0).

1. Download the zip from Zenodo: https://doi.org/10.5281/zenodo.4290100
2. Unzip it into the repository root, so this folder exists:
   `LandslideInventory_FarWesternNepal/LandslideInventory_FarWesternNepal_AOI.shp`

The scripts use the study-area outline (`_AOI.shp`) and the 8,778 dated landslide
points (`_Points_Dated1992_2018.shp`).

## How to run

Run every command from the repository root.

| Command | What it does | Time (M4 Pro) |
|---|---|---|
| `python run_experiments.py` | Main experiment: trains PPO on 5 seeds, evaluates both greedy baselines, saves `results/` and `output/ppo_learning_curve.png` | ~[X] min |
| `python run_experiments.py --plot-only` | Redraws the learning curve from saved results | seconds |
| `python visualize_deployment.py --data LandslideInventory_FarWesternNepal --out output` | Regenerates the three report figures | under 1 min |
| `python train_agent.py` | Quick single run: greedy vs. PPO (unseeded) | ~[X] min |
| `python main.py` | Inspects the dataset and saves the landslide map | seconds |
|'python run_dqn_experiments.py --gamma 0.9 --lr 5e-4 --target-update 500'

All results in the report come from `run_experiments.py` and are reproducible:
seeds 0–4 for training, 10,000–10,004 for evaluation.

## Environment summary

- **Zones:** the study area is split into a 5×5 grid (25 zones). Each zone's daily
  landslide probability is scaled from its landslide count to 1–25%.
- **Actions:** send the rescue team to one of 25 zones each day (30-day episodes).
- **Observations:** each zone's reported severity in [0, 1] with noise. A zone with
  severe damage (> 0.7) goes **silent (−1.0)** 80% of the time.
- **Reward:** −(total untreated severity) each day, +2 × severity for treating a zone,
  −0.5 for sending the team where there is no disaster.

## Citation for the data

A. Muñoz-Torrero Manchado, "Multi-temporal landslide inventory for the Far-Western
region of Nepal," Zenodo, 2020, doi: 10.5281/zenodo.4290100.