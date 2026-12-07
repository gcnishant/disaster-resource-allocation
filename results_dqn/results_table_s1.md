Setting s1: P(severe | silent) = 0.749

| Method | Episode return (mean ± s.d.) | Worst / best seed |
|---|---|---|
| Silence-aware greedy | -163.9 ± 2.4 | -166.3 / -159.7 |
| Greedy (ignores silence) | -120.8 ± 2.3 | -123.7 / -116.8 |
| DQN: report only | -152.0 ± 4.6 | -158.7 / -146.5 |
| DQN: + last report, days since visit | -107.3 ± 1.7 | -109.5 / -104.3 |
| DQN: + silence duration (all four) | -107.3 ± 2.9 | -112.8 / -104.7 |

Paired differences (positive = first is better):
- all four features minus (report, last, days): value of silence duration: -0.0 ± 4.3 (better in 4 of 5 seeds)
- (report, last, days) minus report only: value of other history: +44.7 ± 4.0 (better in 5 of 5 seeds)
- all four features minus report only: +44.7 ± 7.0 (better in 5 of 5 seeds)