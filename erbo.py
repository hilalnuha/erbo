"""
Minimal Elevator Rush Behavior Optimization (ERBO) for weighted sum rate (WSR)
maximization in a downlink multi-carrier NOMA (MC-NOMA) system.

ERBO update (one step per agent):
    X_i <- X_i + a*r1*(Gbest - X_i) + b*r2*(Lbest_i - X_i) - g*r3*Crowd_i
where
    Gbest   : best solution in the whole population (fastest elevator)
    Lbest_i : best solution among the agent's ring neighbours (quickest queue nearby)
    Crowd_i : mean position of the population minus X_i, so the minus sign
              pushes the agent away from the crowded centre (avoid full elevators)

Only NumPy is required.
"""
import numpy as np

# ---------------------------------------------------------------- system model
class MCNOMA:
    """Downlink MC-NOMA with K users and N subcarriers (power allocation p[k, n])."""

    def __init__(self, K=6, N=8, bandwidth=5e6, p_max=0.1, seed=0):
        rng = np.random.default_rng(seed)
        self.K, self.N, self.p_max = K, N, p_max
        self.Wn = bandwidth / N                                   # Hz per subcarrier
        noise_psd = 10 ** ((-174 - 30) / 10)                      # -174 dBm/Hz in W/Hz
        self.noise = noise_psd * self.Wn                          # noise power per subcarrier
        d = rng.uniform(200, 1000, K)                               # user distance (m)
        pathloss = 10 ** (-(128.1 + 37.6 * np.log10(d / 1000)) / 10)
        fading = rng.exponential(1.0, (K, N))                     # Rayleigh power gain
        self.g = pathloss[:, None] * fading                       # channel gain g[k, n]
        self.w = np.ones(K)                                       # user weights

    def project(self, p):
        """Keep power non-negative and within the total budget P_max."""
        p = np.clip(p, 0.0, None)
        s = p.sum()
        return p * (self.p_max / s) if s > self.p_max else p

    def wsr(self, p):
        """Weighted sum rate (bps). SIC: user k is interfered only by users with a stronger channel."""
        total = 0.0
        for n in range(self.N):
            g, pn = self.g[:, n], p[:, n]
            stronger = g[None, :] > g[:, None]                    # stronger[k, j] = g_j > g_k
            interf = g * (stronger * pn[None, :]).sum(axis=1)
            rate = self.Wn * np.log2(1 + g * pn / (interf + self.noise))
            total += (self.w * rate).sum()
        return total


# ---------------------------------------------------------------- ERBO
def erbo(fitness, project, shape, pop=30, iters=50, alpha=1.5, beta=1.0,
         gamma=0.3, neighbours=2, seed=1):
    """Maximise `fitness` over arrays of `shape`; returns (best_x, best_f, history)."""
    rng = np.random.default_rng(seed)
    X = np.array([project(rng.random(shape)) for _ in range(pop)])
    F = np.array([fitness(x) for x in X])
    history = []
    for _ in range(iters):
        g = X[F.argmax()].copy()
        centre = X.mean(axis=0)
        for i in range(pop):
            ring = [(i + k) % pop for k in range(-neighbours, neighbours + 1)]
            l = X[ring[int(np.argmax(F[ring]))]]
            r1, r2, r3 = rng.random(3)
            crowd = centre - X[i]
            cand = project(X[i] + alpha * r1 * (g - X[i])
                           + beta * r2 * (l - X[i]) - gamma * r3 * crowd)
            fc = fitness(cand)
            if fc > F[i]:                                         # greedy acceptance
                X[i], F[i] = cand, fc
        history.append(F.max())
    b = F.argmax()
    return X[b], F[b], history


if __name__ == "__main__":
    sysm = MCNOMA()
    best_p, best_wsr, hist = erbo(sysm.wsr, sysm.project, (sysm.K, sysm.N))
    uniform = sysm.wsr(np.full((sysm.K, sysm.N), sysm.p_max / (sysm.K * sysm.N)))
    print(f"Uniform power WSR : {uniform / 1e6:.3f} Mbps")
    print(f"ERBO best WSR     : {best_wsr / 1e6:.3f} Mbps")
    print(f"Total power used  : {best_p.sum():.4f} W (P_max = {sysm.p_max} W)")
    print("Convergence (Mbps every 10 iterations):",
          [round(float(h) / 1e6, 3) for h in hist[::10]])
