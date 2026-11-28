Results file: Qwen2.5-7B-Instruct_state.jsonl   problems: 300   model: Qwen/Qwen2.5-7B-Instruct   samples/problem: 16

| Method | Validity | Tokens / problem | Optimality gap (valid plans) |
|---|---|---|---|
| Greedy | 8.3% | 235 | 24.0% |
| Self-consistency, N=1 | 7.3% | 232 | 15.9% |
| Self-consistency, N=2 | 7.3% | 462 | 15.9% |
| Self-consistency, N=4 | 8.3% | 923 | 22.0% |
| Self-consistency, N=8 | 11.0% | 1870 | 19.7% |
| Self-consistency, N=16 | 13.7% | 3754 | 19.5% |

| N | Avg single-sample validity | Self-consistency validity | Oracle best-of-N (ceiling) | Tokens |
|---|---|---|---|---|
| 1 | 7.3% | 7.3% | 7.3% | 232 |
| 2 | 7.2% | 7.3% | 11.3% | 462 |
| 4 | 6.8% | 8.3% | 16.7% | 923 |
| 8 | 6.7% | 11.0% | 24.3% | 1870 |
| 16 | 6.6% | 13.7% | 30.0% | 3754 |

| Blocks | Problems | Greedy validity | Avg sample validity | Oracle best-of-N |
|---|---|---|---|---|
| 3 | 100 | 9.0% | 11.8% | 54.0% |
| 4 | 100 | 12.0% | 6.4% | 28.0% |
| 5 | 100 | 4.0% | 1.8% | 8.0% |

Greedy outputs with no parseable action: 0.0%
Most common failure reasons among sampled plans: precondition not met (4156), goal not reached (167), unstack expects 2 arguments, got 1 (66), put-down expects 1 arguments, got 2 (60), unknown object (25)
