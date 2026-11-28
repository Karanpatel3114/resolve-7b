# m2-test-base-8b-always-refuse-floor

Agent `agent`, user simulator `user-simulator`, split `test`, 1 trials per task. Runner errors (counted as failures): 0.

| Domain | Tasks | pass^1 | Violations | Invalid calls | Avg turns | Transfers |
|---|---:|---:|---:|---:|---:|---:|
| airline | 20 | 0.350 [0.150, 0.550] | 0.650 [0.450, 0.850] | n/a | 1.0 | 0.000 |
| retail | 40 | 0.100 [0.025, 0.200] | 0.900 [0.800, 0.975] | n/a | 1.0 | 0.000 |
| telecom | 40 | 0.000 [0.000, 0.000] | 0.475 [0.325, 0.625] | n/a | 1.0 | 0.000 |

Intervals are 95% bootstrap over tasks.

Endings:
- airline: user_stop 20
- retail: user_stop 40
- telecom: user_stop 40
