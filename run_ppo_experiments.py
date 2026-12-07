"""PPO experiments in setting s1: same envs, variants, seeds and evaluation as the DQN runs.

    python run_ppo_experiments.py --tune                 # pick hyperparameters on seed 100
    python run_ppo_experiments.py --gamma G --ent E --lr LR   # final: 3 variants x seeds 0-4
Results are saved after every run (results_ppo/summary_ppo.json); finished runs are skipped on restart.
"""
import argparse, json, os, time, platform
import numpy as np, torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.evaluation import evaluate_policy
from run_dqn_experiments import dqn_env, VARIANTS, FINAL_EPISODES
from train_agent import get_hazard_data

RESULTS = "results_ppo"
SETTING = "s1"
CONFIGS = {
    "A_g0.99_ent0":        dict(gamma=0.99, ent_coef=0.0,  learning_rate=3e-4),
    "B_g0.95_ent0":        dict(gamma=0.95, ent_coef=0.0,  learning_rate=3e-4),
    "C_g0.90_ent0":        dict(gamma=0.90, ent_coef=0.0,  learning_rate=3e-4),
    "D_g0.90_ent0.01":     dict(gamma=0.90, ent_coef=0.01, learning_rate=3e-4),
    "E_g0.90_ent0.01_lr1e-3": dict(gamma=0.90, ent_coef=0.01, learning_rate=1e-3),
}

def train_one(hazards, variant, seed, steps, hp, out_dir, reward_scale=0.1):
    run_dir = f"{out_dir}/{SETTING}/{variant}_seed{seed}"
    env = dqn_env(hazards, SETTING, variant, reward_scale)       # scaled: learning only
    cb = EvalCallback(dqn_env(hazards, SETTING, variant), n_eval_episodes=20, eval_freq=10_000,
                      log_path=run_dir, deterministic=True, verbose=0)
    model = PPO("MlpPolicy", env, seed=seed, device="cpu", verbose=0,
                policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64])), **hp)
    model.learn(steps, callback=cb)
    np.random.seed(10_000 + seed)                                # same eval seeds as DQN/baselines
    mean, _ = evaluate_policy(model, dqn_env(hazards, SETTING, variant), n_eval_episodes=FINAL_EPISODES)
    curve = np.load(f"{run_dir}/evaluations.npz")["results"].mean(axis=1)
    return float(mean), float(curve[-5:].mean())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--steps", type=int, default=200_000)
    ap.add_argument("--gamma", type=float, default=0.9)
    ap.add_argument("--ent", type=float, default=0.0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    a = ap.parse_args()
    torch.set_num_threads(1)
    hazards = get_hazard_data()
    os.makedirs(RESULTS, exist_ok=True)
    path = f"{RESULTS}/{'tune_summary' if a.tune else 'summary_ppo'}.json"
    res = json.load(open(path)) if os.path.exists(path) else {}
    res["hardware"] = dict(cpu=platform.processor() or platform.machine(), threads_per_run=1,
                           python=platform.python_version(), torch=torch.__version__, device="cpu")
    t_all = time.time()
    if a.tune:
        for name, hp in CONFIGS.items():
            for v in VARIANTS:
                if v in res.get(name, {}): continue
                t0 = time.time()
                f, l5 = train_one(hazards, v, 100, a.steps, hp, f"{RESULTS}/tune/{name}")
                res.setdefault(name, {})[v] = {"final": f, "last5_mean": l5, "minutes": (time.time()-t0)/60}
                json.dump(res, open(path, "w"), indent=1)
                print(f"{name} {v}: final {f:.1f} | last5 {l5:.1f} ({(time.time()-t0)/60:.1f} min)", flush=True)
        rows = {k: v for k, v in res.items() if k != "hardware"}
        for name, d in sorted(rows.items(), key=lambda kv: -np.mean([x["last5_mean"] for x in kv[1].values()])):
            print(f"  {name:26s} avg last5 {np.mean([x['last5_mean'] for x in d.values()]):8.1f}")
    else:
        hp = dict(gamma=a.gamma, ent_coef=a.ent, learning_rate=a.lr)
        res["config"] = {**hp, "steps": a.steps, "reward_scale": 0.1}
        res.setdefault("ppo", {v: {} for v in VARIANTS})
        for seed in a.seeds:
            for v in VARIANTS:
                if str(seed) in res["ppo"][v]: continue
                t0 = time.time()
                f, _ = train_one(hazards, v, seed, a.steps, hp, RESULTS)
                res["ppo"][v][str(seed)] = f
                res["hardware"]["total_minutes"] = (time.time() - t_all) / 60
                json.dump(res, open(path, "w"), indent=1)
                print(f"seed {seed} {v}: PPO {f:.1f} ({(time.time()-t0)/60:.1f} min)", flush=True)
    print(f"total {(time.time()-t_all)/60:.1f} min")

if __name__ == "__main__":
    main()