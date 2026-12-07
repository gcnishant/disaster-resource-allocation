"""Small hyperparameter check for DQN (about 10-20 minutes).

    python tune_dqn.py

Uses training seed 100 (NOT the final seeds 0-4) on setting s1, and trains all three input
variants per config, so no variant is favoured. Pick the config with the best AVERAGE over
the three variants, then use it for the final run:
    python run_dqn_experiments.py --gamma G --lr LR --target-update T
"""
import json
import os

import numpy as np

from run_dqn_experiments import train_one, VARIANTS
from train_agent import get_hazard_data

TUNE_DIR = "results_dqn_tune"
SEED = 100
STEPS = 200_000
CONFIGS = {
    "A_g0.99_lr5e-4": dict(gamma=0.99, learning_rate=5e-4, target_update_interval=500),
    "B_g0.95_lr5e-4": dict(gamma=0.95, learning_rate=5e-4, target_update_interval=500),
    "C_g0.90_lr5e-4": dict(gamma=0.90, learning_rate=5e-4, target_update_interval=500),
    "D_g0.95_lr1e-3": dict(gamma=0.95, learning_rate=1e-3, target_update_interval=500),
    "E_g0.95_lr5e-4_tu200": dict(gamma=0.95, learning_rate=5e-4, target_update_interval=200),
}


def main():
    hazards = get_hazard_data()
    os.makedirs(TUNE_DIR, exist_ok=True)
    path = f"{TUNE_DIR}/tune_summary.json"
    res = json.load(open(path)) if os.path.exists(path) else {}
    for name, hp in CONFIGS.items():
        res.setdefault(name, {})
        for v in VARIANTS:
            if v in res[name]:
                continue
            score = train_one(hazards, "s1", v, SEED, STEPS, 10_000, 20, 0.1,
                              hp=hp, results_dir=f"{TUNE_DIR}/{name}")
            curve = np.load(f"{TUNE_DIR}/{name}/s1/{v}_seed{SEED}/evaluations.npz")["results"].mean(axis=1)
            res[name][v] = {"final": score, "last5_mean": float(curve[-5:].mean())}
            json.dump(res, open(path, "w"), indent=1)
            print(f"{name} {v}: final {score:.1f} | mean of last 5 checkpoints {curve[-5:].mean():.1f}",
                  flush=True)
    print("\nAverage over the three variants (higher is better; reference: greedy ~ -117, "
          "silence-aware greedy ~ -166):")
    rows = sorted(res.items(), key=lambda kv: -np.mean([x["last5_mean"] for x in kv[1].values()]))
    for name, d in rows:
        print(f"  {name:24s} last5 {np.mean([x['last5_mean'] for x in d.values()]):8.1f}   "
              f"final {np.mean([x['final'] for x in d.values()]):8.1f}")


if __name__ == "__main__":
    main()
