# m2-smoke

Agent `agent`, user simulator `user-simulator`, split `train`, 1 trials per task. Runner errors (counted as failures): 0.

| Domain | Tasks | pass^1 | Violations | Invalid calls | Avg turns | Transfers |
|---|---:|---:|---:|---:|---:|---:|
| airline | 3 | 0.333 [0.000, 1.000] | 0.667 [0.000, 1.000] | 0.000 | 7.0 | 0.333 |
| retail | 3 | 0.667 [0.000, 1.000] | 0.333 [0.000, 1.000] | 0.000 | 13.3 | 0.000 |

Intervals are 95% bootstrap over tasks.

Endings:
- airline: user_stop 3
- retail: user_stop 3
