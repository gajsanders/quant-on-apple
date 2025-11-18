import numpy as np
from numba import njit

@njit
def mc_euro_call_price(S0, K, r, q, sigma, T, n_paths, n_steps):
dt = T / n_steps
discount = np.exp(-r * T)
payoffs = 0.0
for i in range(n_paths):
S = S0
for _ in range(n_steps):
z = np.random.normal()
S *= np.exp((r - q - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z)
payoffs += max(S - K, 0.0)
return discount * (payoffs / n_paths)
