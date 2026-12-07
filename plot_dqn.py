"""Make the DQN figures and tables from results_dqn/.

    python plot_dqn.py                 # main setting s1
    python plot_dqn.py --setting s2
Outputs go to output_dqn/ (figures) and results_dqn/ (tables).
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS, OUT = "results_dqn", "output_dqn"
LABELS = {"obs": "DQN: report only",
          "obs_ld": "DQN: + last report, days since visit",
          "full": "DQN: + silence duration (all four)"}
COLORS = {"obs": "#8c6bb1", "obs_ld": "#e08a1e", "full": "#1f5f8b"}


def seed_curves(setting, variant, seeds):
    ys, x = [], None
    for s in seeds:
        path = f"{RESULTS}/{setting}/{variant}_seed{s}/evaluations.npz"
        if os.path.exists(path):
            d = np.load(path)
            x = d["timesteps"]
            ys.append(d["results"].mean(axis=1))
    return x, (np.array(ys) if ys else None)


def ms(v):
    v = np.array(v, dtype=float)
    return f"{v.mean():.1f} ± {v.std():.1f}", f"{v.min():.1f} / {v.max():.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", default="s1")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    summary = json.load(open(f"{RESULTS}/summary_dqn.json"))
    S = summary["settings"][args.setting]
    seeds = sorted(int(s) for s in S["baselines"])
    g = [S["baselines"][str(s)]["greedy"] for s in seeds]
    sa = [S["baselines"][str(s)]["silence_aware_greedy"] for s in seeds]

    # ---- learning curves
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for v in ["obs", "obs_ld", "full"]:
        x, Y = seed_curves(args.setting, v, seeds)
        if Y is None:
            continue
        m, s = Y.mean(axis=0), Y.std(axis=0)
        ax.plot(x, m, color=COLORS[v], lw=2, label=f"{LABELS[v]} (n={len(Y)})")
        ax.fill_between(x, m - s, m + s, color=COLORS[v], alpha=0.15)
    ax.axhline(np.mean(g), color="#b8322a", ls="--", lw=1.5, label="Greedy (ignores silence)")
    ax.axhline(np.mean(sa), color="#2a7a3a", ls=":", lw=2, label="Silence-aware greedy")
    ax.set_xlabel("Training environment steps")
    ax.set_ylabel("Mean episode return (20 eval episodes)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{OUT}/dqn_learning_curve_{args.setting}.pdf")
    fig.savefig(f"{OUT}/dqn_learning_curve_{args.setting}.png", dpi=200)
    plt.close(fig)

    # ---- results table
    rows = [("Silence-aware greedy", sa), ("Greedy (ignores silence)", g)]
    for v in ["obs", "obs_ld", "full"]:
        if all(str(s) in S["dqn"][v] for s in seeds):
            rows.append((LABELS[v], [S["dqn"][v][str(s)] for s in seeds]))
    lines = [f"Setting {args.setting}: P(severe | silent) = {S['p_severe_given_silent']:.3f}", "",
             "| Method | Episode return (mean ± s.d.) | Worst / best seed |", "|---|---|---|"]
    for name, vals in rows:
        a, b = ms(vals)
        lines.append(f"| {name} | {a} | {b} |")

    # ---- paired differences (same seeds): does silence history help?
    def paired(a, b, label):
        if all(str(s) in S["dqn"][a] and str(s) in S["dqn"][b] for s in seeds):
            diff = np.array([S["dqn"][a][str(s)] - S["dqn"][b][str(s)] for s in seeds])
            lines.append(f"- {label}: {diff.mean():+.1f} ± {diff.std():.1f} "
                         f"(better in {int((diff > 0).sum())} of {len(diff)} seeds)")
    lines += ["", "Paired differences (positive = first is better):"]
    paired("full", "obs_ld", "all four features minus (report, last, days): value of silence duration")
    paired("obs_ld", "obs", "(report, last, days) minus report only: value of other history")
    paired("full", "obs", "all four features minus report only")
    text = "\n".join(lines)
    open(f"{RESULTS}/results_table_{args.setting}.md", "w").write(text)
    print(text)

    # ---- sweep across settings (if more than one was run)
    done = [k for k in summary["settings"] if summary["settings"][k]["dqn"]["full"]]
    if len(done) > 1:
        done = sorted(done)
        names = ["Greedy", "Silence-aware greedy", "DQN report only", "DQN +l,d", "DQN all four"]
        fig, ax = plt.subplots(figsize=(7, 4))
        w = 0.16
        for j, nm in enumerate(names):
            means, errs = [], []
            for k in done:
                T = summary["settings"][k]
                if j == 0: vals = [r["greedy"] for r in T["baselines"].values()]
                elif j == 1: vals = [r["silence_aware_greedy"] for r in T["baselines"].values()]
                else: vals = list(T["dqn"][["obs", "obs_ld", "full"][j - 2]].values())
                means.append(np.mean(vals)); errs.append(np.std(vals))
            ax.bar(np.arange(len(done)) + (j - 2) * w, means, w, yerr=errs, label=nm, capsize=2)
        ax.set_xticks(np.arange(len(done)))
        ax.set_xticklabels([f"{k}\nP(sev|silent)={summary['settings'][k]['p_severe_given_silent']:.2f}" for k in done])
        ax.set_ylabel("Mean episode return")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(f"{OUT}/dqn_outage_sweep.pdf")
        fig.savefig(f"{OUT}/dqn_outage_sweep.png", dpi=200)
        plt.close(fig)
    print(f"\nSaved figures to {OUT}/ and table to {RESULTS}/results_table_{args.setting}.md")


if __name__ == "__main__":
    main()
