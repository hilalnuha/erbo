# ERBO — Elevator Rush Behavior Optimization

Minimal Python implementation of **Elevator Rush Behavior Optimization (ERBO)** for
weighted sum rate (WSR) maximization in a downlink multi-carrier NOMA (MC-NOMA) system.

ERBO is inspired by how students compete for elevators at the Telkom University
Landmark Tower (TULT): they head for the fastest elevator, follow the queue that looks
quickest nearby, and avoid elevators that are already crowded.

## Update rule

$$
X_i(t+1) = X_i(t) + \alpha r_1 (G_{best} - X_i) + \beta r_2 (L_{best} - X_i) - \gamma r_3\, Crowd_i
$$

| Term | Elevator behavior | Implementation |
|---|---|---|
| $G_{best}$ | choose the fastest elevator | best solution in the population |
| $L_{best}$ | follow the quickest queue nearby | best solution among ring neighbours |
| $Crowd_i$ | avoid a full elevator | population mean minus $X_i$ (pushes away from the crowd) |

Candidates are projected onto the feasible power region ($p_{k,n}\ge 0$, $\sum p_{k,n}\le P_{max}$)
and accepted greedily.

## System model

- $K$ users, $N$ subcarriers, power allocation $p_{k,n}$
- Rate: $R_{k,n} = W_n \log_2\left(1 + \frac{g_{k,n}p_{k,n}}{\sum_{j:\,g_{j,n}>g_{k,n}} g_{k,n}p_{j,n} + \sigma^2}\right)$
- Objective: $\max \sum_k w_k \sum_n R_{k,n}$

## Usage

```bash
pip install numpy
python erbo.py
```

Example output (K = 6, N = 8, P_max = 0.1 W):

```
Uniform power WSR : 36.789 Mbps
ERBO best WSR     : 37.633 Mbps
Total power used  : 0.1000 W (P_max = 0.1 W)
Convergence (Mbps every 10 iterations): [37.313, 37.597, 37.629, 37.633, 37.633]
```

Use ERBO on your own problem:

```python
from erbo import erbo
best_x, best_f, history = erbo(fitness, project, shape, pop=30, iters=50)
```
