"""DQN experiments: three input variants x seeds x outage settings, plus baselines.

    python run_dqn_experiments.py --steps 5000 --seeds 0 --settings s1     # smoke test
    python run_dqn_experiments.py                                          # main run (s1, 5 seeds)
    python run_dqn_experiments.py --settings s0 s1 s2 --seeds 0 1 2        # outage-rate sweep

Results are saved after EVERY run to results_dqn/summary_dqn.json, and finished runs are
skipped if you start the script again, so a crash or closed laptop loses at most one run.
"""
import argparse
import json
import os
import time

import gymnasium as gym
import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor

from pomdp_env import NepalDisasterEnv
from history_wrapper import HistoryWrapper
from train_agent import get_hazard_data, greedy_heuristic_agent, silence_aware_greedy_agent

RESULTS = "results_dqn"
SUMMARY = os.path.join(RESULTS, "summary_dqn.json")
FINAL_EPISODES = 50
VARIANTS = ["obs", "obs_ld", "full"]

# s0 = original environment (sanity check), s1 = main ambiguous-silence setting, s2 = heavy outages
SETTINGS = {
    "s0": dict(base_outage=0.00, regional_outage_prob=0.00),
    "s1": dict(base_outage=0.05, regional_outage_prob=0.05),
    "s2": dict(base_outage=0.15, regional_outage_prob=0.05),
}


def raw_env(hazards, setting):
    return NepalDisasterEnv(grid_size=5, base_hazard=hazards, **SETTINGS[setting])


class ScaleReward(gym.RewardWrapper):
    """Rescales rewards the DQN LEARNS from. It sits OUTSIDE Monitor, so Monitor (and every
    reported return) still sees the original, unscaled reward."""

    def __init__(self, env, scale):
        super().__init__(env)
        self.scale = scale

    def reward(self, reward):
        return reward * self.scale


def dqn_env(hazards, setting, variant, reward_scale=1.0):
    env = Monitor(HistoryWrapper(raw_env(hazards, setting), mode=variant))
    return ScaleReward(env, reward_scale) if reward_scale != 1.0 else env


def p_severe_given_silent(hazards, setting, episodes=200):
    """P(zone is severe | it reports -1), measured under random deployments."""
    env = raw_env(hazards, setting)
    np.random.seed(123)
    silent_n = severe_silent_n = 0
    for _ in range(episodes):
        env.reset()
        done = False
        while not done:
            obs, _, term, trunc, info = env.step(np.random.randint(env.num_zones))
            silent = obs == -1.0
            silent_n += int(silent.sum())
            severe_silent_n += int((silent & (info["true_state"] > 0.7)).sum())
            done = term or trunc
    return severe_silent_n / silent_n if silent_n else float("nan")


def load_summary():
    if os.path.exists(SUMMARY):
        return json.load(open(SUMMARY))
    return {"settings": {}}


def save_summary(summary):
    os.makedirs(RESULTS, exist_ok=True)
    json.dump(summary, open(SUMMARY, "w"), indent=1)


DEFAULT_HP = dict(learning_rate=5e-4, gamma=0.99, target_update_interval=500)


def train_one(hazards, setting, variant, seed, steps, eval_freq, eval_episodes, reward_scale,
              hp=None, results_dir=None):
    hp = {**DEFAULT_HP, **(hp or {})}
    run_dir = f"{results_dir or RESULTS}/{setting}/{variant}_seed{seed}"
    env = dqn_env(hazards, setting, variant, reward_scale)   # scaled: used for learning only
    eval_env = dqn_env(hazards, setting, variant)             # unscaled: reported returns
    curve = EvalCallback(eval_env, n_eval_episodes=eval_episodes, eval_freq=eval_freq,
                         log_path=run_dir, deterministic=True, verbose=0)
    model = DQN("MlpPolicy", env,
                learning_rate=hp["learning_rate"], buffer_size=100_000, learning_starts=1_000,
                batch_size=64, gamma=hp["gamma"], train_freq=4, gradient_steps=1,
                target_update_interval=hp["target_update_interval"],
                exploration_fraction=0.3, exploration_final_eps=0.05,
                policy_kwargs=dict(net_arch=[64, 64]),
                seed=seed, device="cpu", verbose=0)
    model.learn(total_timesteps=steps, callback=curve)
    np.random.seed(10_000 + seed)  # same evaluation seeds as the baselines / PPO
    mean, _ = evaluate_policy(model, dqn_env(hazards, setting, variant),
                              n_eval_episodes=FINAL_EPISODES)
    return float(mean)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200_000)
    ap.add_argument("--eval-freq", type=int, default=10_000)
    ap.add_argument("--eval-episodes", type=int, default=20)
    ap.add_argument("--reward-scale", type=float, default=0.1,
                    help="multiply rewards by this while LEARNING (reported returns stay unscaled)")
    ap.add_argument("--gamma", type=float, default=DEFAULT_HP["gamma"])
    ap.add_argument("--lr", type=float, default=DEFAULT_HP["learning_rate"])
    ap.add_argument("--target-update", type=int, default=DEFAULT_HP["target_update_interval"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--settings", nargs="+", default=["s1"], choices=list(SETTINGS))
    ap.add_argument("--variants", nargs="+", default=VARIANTS, choices=VARIANTS)
    args = ap.parse_args()

    hp = dict(gamma=args.gamma, learning_rate=args.lr, target_update_interval=args.target_update)
    hazards = get_hazard_data()
    summary = load_summary()
    summary["config"] = {"steps": args.steps, "eval_freq": args.eval_freq,
                         "eval_episodes": args.eval_episodes, "reward_scale": args.reward_scale, "gamma": args.gamma, "lr": args.lr,
                         "target_update": args.target_update,
                         "settings": SETTINGS}

    for setting in args.settings:
        S = summary["settings"].setdefault(setting, {"baselines": {}, "dqn": {v: {} for v in VARIANTS}})
        if "p_severe_given_silent" not in S:
            S["p_severe_given_silent"] = p_severe_given_silent(hazards, setting)
            save_summary(summary)
        print(f"[{setting}] P(severe | silent) = {S['p_severe_given_silent']:.3f}", flush=True)

        for seed in args.seeds:
            if str(seed) not in S["baselines"]:
                np.random.seed(10_000 + seed)
                g, _ = greedy_heuristic_agent(raw_env(hazards, setting), episodes=FINAL_EPISODES)
                np.random.seed(10_000 + seed)
                s, _ = silence_aware_greedy_agent(raw_env(hazards, setting), episodes=FINAL_EPISODES)
                S["baselines"][str(seed)] = {"greedy": float(g), "silence_aware_greedy": float(s)}
                save_summary(summary)
                print(f"[{setting}] seed {seed}: greedy {g:.1f} | silence-aware greedy {s:.1f}", flush=True)

            for variant in args.variants:
                if str(seed) in S["dqn"][variant]:
                    print(f"[{setting}] seed {seed} {variant}: already done, skipping", flush=True)
                    continue
                t0 = time.time()
                score = train_one(hazards, setting, variant, seed,
                                  args.steps, args.eval_freq, args.eval_episodes,
                                  args.reward_scale, hp=hp)
                S["dqn"][variant][str(seed)] = score
                save_summary(summary)
                print(f"[{setting}] seed {seed} {variant}: DQN {score:.1f} "
                      f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    print("\nAll done. Results in", SUMMARY)


if __name__ == "__main__":
    main()
