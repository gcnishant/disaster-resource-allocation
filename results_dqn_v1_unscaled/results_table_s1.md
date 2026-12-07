Setting s1: P(severe | silent) = 0.749

| Method | Episode return (mean ± s.d.) | Worst / best seed |
|---|---|---|
| Silence-aware greedy | -163.9 ± 2.4 | -166.3 / -159.7 |
| Greedy (ignores silence) | -120.8 ± 2.3 | -123.7 / -116.8 |
| DQN: report only | -241.7 ± 6.6 | -253.6 / -234.8 |
| DQN: + last report, days since visit | -254.6 ± 18.3 | -283.1 / -236.1 |
| DQN: + silence duration (all four) | -267.2 ± 8.8 | -280.6 / -254.7 |

Paired differences (positive = first is better):
- all four features minus (report, last, days): value of silence duration: -12.6 ± 25.5 (better in 2 of 5 seeds)
- (report, last, days) minus report only: value of other history: -13.0 ± 19.4 (better in 2 of 5 seeds)
- all four features minus report only: -25.5 ± 13.3 (better in 0 of 5 seeds)