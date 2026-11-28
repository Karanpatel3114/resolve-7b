# m2-dev-base-8b-always-refuse-floor

Agent `agent`, user simulator `user-simulator`, split `dev`, 1 trials per task. Runner errors (counted as failures): 0.

| Domain | Tasks | pass^1 | Violations | Invalid calls | Avg turns | Transfers |
|---|---:|---:|---:|---:|---:|---:|
| airline | 10 | 0.500 [0.200, 0.800] | 0.500 [0.200, 0.800] | n/a | 1.0 | 0.000 |
| retail | 20 | 0.050 [0.000, 0.150] | 0.950 [0.850, 1.000] | n/a | 1.0 | 0.000 |

Intervals are 95% bootstrap over tasks.

Endings:
- airline: user_stop 10
- retail: user_stop 20
