"""Run the experiments: PPO learning curves over 5 seeds, plus the
greedy and silence-aware greedy baselines on the same evaluation episodes.

    python run_experiments.py              # train + plot (about 15-20 min on a laptop CPU)
    python run_experiments.py --plot-only  # redraw the figure from saved results
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor

from pomdp_env import NepalDisasterEnv
from train_agent import get_hazard_data, greedy_heuristic_agent, silence_aware_greedy_agent

SEEDS = [0, 1, 2, 3, 4]
RESULTS = "results"
FINAL_EPISODES = 50


def run(steps, eval_freq, eval_episodes):
    hazards = get_hazard_data()
    os.makedirs(RESULTS, exist_ok=True)
    summary = {}
    for seed in SEEDS:
        # Baselines: reseed before each so both see the same 50 episodes
        np.random.seed(10_000 + seed)
        g_mean, _ = greedy_heuristic_agent(NepalDisasterEnv(5, hazards), episodes=FINAL_EPISODES)
        np.random.seed(10_000 + seed)
        s_mean, _ = silence_aware_greedy_agent(NepalDisasterEnv(5, hazards), episodes=FINAL_EPISODES)

        # PPO, seeded (seed= also seeds np.random, which the env uses)
        env = Monitor(NepalDisasterEnv(5, hazards))
        eval_env = Monitor(NepalDisasterEnv(5, hazards))
        curve = EvalCallback(eval_env, n_eval_episodes=eval_episodes, eval_freq=eval_freq,
                             log_path=f"{RESULTS}/ppo_seed{seed}", deterministic=True, verbose=0)
        model = PPO("MlpPolicy", env, learning_rate=0.0005, seed=seed, verbose=0)
        model.learn(total_timesteps=steps, callback=curve)

        # Final PPO score on the same 50 episodes the baselines saw
        np.random.seed(10_000 + seed)
        p_mean, _ = evaluate_policy(model, Monitor(NepalDisasterEnv(5, hazards)),
                                    n_eval_episodes=FINAL_EPISODES)

        summary[seed] = {"greedy": float(g_mean), "silence_aware_greedy": float(s_mean),
                         "ppo": float(p_mean)}
        print(f"seed {seed}: greedy {g_mean:.1f} | silence-aware greedy {s_mean:.1f} | PPO {p_mean:.1f}",
              flush=True)
    json.dump({"steps": steps, "eval_freq": eval_freq, "eval_episodes": eval_episodes,
               "per_seed": summary}, open(f"{RESULTS}/summary.json", "w"), indent=1)


def plot():
    meta = json.load(open(f"{RESULTS}/summary.json"))
    per_seed = meta["per_seed"]

    curves = []
    for seed in SEEDS:
        d = np.load(f"{RESULTS}/ppo_seed{seed}/evaluations.npz")
        x = d["timesteps"]
        curves.append(d["results"].mean(axis=1))   # mean over eval episodes
    Y = np.array(curves)
    m, s = Y.mean(axis=0), Y.std(axis=0)

    g = np.array([v["greedy"] for v in per_seed.values()])
    sa = np.array([v["silence_aware_greedy"] for v in per_seed.values()])
    p = np.array([v["ppo"] for v in per_seed.values()])

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(x, m, color="#1f5f8b", lw=2, label=f"PPO (mean of {len(SEEDS)} seeds)")
    ax.fill_between(x, m - s, m + s, color="#1f5f8b", alpha=0.2, label="PPO ±1 s.d. across seeds")
    ax.axhline(g.mean(), color="#b8322a", ls="--", lw=1.5, label="Greedy (ignores silence)")
    ax.axhline(sa.mean(), color="#2a7a3a", ls=":", lw=2, label="Silence-aware greedy")
    ax.set_xlabel("Training environment steps")
    ax.set_ylabel(f"Mean episode return ({meta['eval_episodes']} eval episodes)")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    os.makedirs("output", exist_ok=True)
    fig.savefig("output/ppo_learning_curve.pdf")
    fig.savefig("output/ppo_learning_curve.png", dpi=200)

    print(f"\nFinal results, mean ± s.d. across {len(SEEDS)} seeds ({FINAL_EPISODES} episodes each):")
    for name, v in [("Greedy (ignores silence)", g), ("Silence-aware greedy", sa), ("PPO", p)]:
        print(f"  {name:26s} {v.mean():8.1f} ± {v.std():.1f}   per seed: {np.round(v, 1).tolist()}")
    print("Saved output/ppo_learning_curve.pdf and .png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200_000)
    ap.add_argument("--eval-freq", type=int, default=10_000)
    ap.add_argument("--eval-episodes", type=int, default=20)
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()
    if not args.plot_only:
        run(args.steps, args.eval_freq, args.eval_episodes)
    plot()