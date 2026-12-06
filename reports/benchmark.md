Environment: Python 3.12.3, x86_64, 1 thread, seed 1

**Bond maths** (100,000 bonds): price from spread 3,184,615 bonds/s; spread from price (80-step solver) 48,975 bonds/s

| bonds used to fit | fit time (s) |
|---|---|
| 3,000 | 0.84 |
| 10,000 | 1.5 |
| 30,000 | 3.8 |

**Single-bond valuation latency:** p50 4.18 ms, p95 4.82 ms, p99 6.81 ms

| batch size | seconds | bonds/s |
|---|---|---|
| 1,000 | 0.029 | 34,100 |
| 10,000 | 0.246 | 40,701 |
| 100,000 | 2.448 | 40,854 |
