# DQN run notes

Date of runs: 2026-12-06. Machine: MacBook Air (Apple silicon), CPU only, Python 3.13.
Setting s1 = base_outage 0.05, regional_outage_prob 0.05 (2x2 block, 3-5 days).
P(severe | silent) under random deployments in s1: 0.749.

## What was run (in order)

1. Smoke test: `python run_dqn_experiments.py --steps 5000 --seeds 0 --settings s1` (worked; results deleted).
2. First full run (gamma 0.99, lr 5e-4, no reward scaling): learning curves were flat at about -230 to -270
   for all three variants, no better than an untrained policy. Saved as `results_dqn_v1_unscaled/` and
   `output_dqn_v1_unscaled/`. Likely cause: the per-step reward is dominated by an uncontrollable term
   (total untreated severity), so Q-values are large and the small advantage of a good action is swamped.
3. Fix: reward multiplied by 0.1 while LEARNING only (reported returns stay unscaled). A 60,000-step test
   (seed 0, `full`) improved to about -207, still noisy and below greedy.
4. Tuning: `python tune_dqn.py` (training seed 100, setting s1, 200,000 steps, all three variants, 5 configs).
   Results in `results_dqn_tune/`. Best average over the three variants: gamma 0.90, lr 5e-4, target update 500.
   Lower gamma helped most (gamma 0.99 averaged about -156, gamma 0.90 about -125).
5. Final run: `python run_dqn_experiments.py --gamma 0.9 --lr 5e-4 --target-update 500`
   (3 variants x seeds 0-4, 200,000 steps each, about 0.8 min per run, about 12 min total).
   Evaluation seeds 10,000-10,004, 50 episodes each (same as the baselines).
6. Figures and table: `python plot_dqn.py --setting s1`

## Final results (mean +/- s.d. across 5 seeds)

 Silence-aware greedy | -163.9 ± 2.4 | -166.3 / -159.7 |
 Greedy (ignores silence) | -120.8 ± 2.3 | -123.7 / -116.8 |
 DQN: report only | -152.0 ± 4.6 | -158.7 / -146.5 |
 DQN: + last report, days since visit | -107.3 ± 1.7 | -109.5 / -104.3 |
 DQN: + silence duration (all four) | -107.3 ± 2.9 | -112.8 / -104.7 |


## Problems and caveats

- First run did not learn (see step 2).
- DQN uses gamma 0.90 and reward scale 0.1 while learning; PPO (partner) used gamma 0.99.
- gamma 0.90 was the lowest value tried, so a lower value might do better.
- Greedy baselines break ties by picking zone 0 when nothing is reported.
- obs_ld and full both contain last-report (l) and days-since-visit (d), so the gain over report-only
  cannot be attributed to silence alone; silence duration (k) added no measurable benefit in s1.
