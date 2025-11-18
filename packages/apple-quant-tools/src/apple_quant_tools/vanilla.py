import numpy as np
from scipy.stats import norm

def bs_price_vectorized(S, K, r, q, sigma, T, call=True):
"""Vectorized Black-Scholes pricing (European options)."""
S = np.asarray(S, dtype=float)
K = np.asarray(K, dtype=float)
sigma = np.asarray(sigma, dtype=float)
T = np.asarray(T, dtype=float)

d1 = (np.log(S/K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
d2 = d1 - sigma * np.sqrt(T)

if call:
return S * np.exp(-q*T) * norm.cdf(d1) - K * np.exp(-r*T) * norm.cdf(d2)
else:
return K * np.exp(-r*T) * norm.cdf(-d2) - S * np.exp(-q*T) * norm.cdf(-d1)

