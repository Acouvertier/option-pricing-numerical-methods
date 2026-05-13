import numpy as np
import numpy.random as rd
from scipy.stats import norm

def _d_n(n:int, K:float, S:float, T:int, r:float, sigma:float, ppy:int):
    dt = T / ppy
    sign = 1 if n == 1 else -1
    return (np.log(S/K) + (r + sign * 0.5 * sigma ** 2) * dt) / (sigma * np.sqrt(dt))
    
    
def call_price(K:float, S:float, T:int, r:float, sigma:float, ppy:int):
    d_1 = _d_n(1, K, S, T, r, sigma, ppy)
    d_2 = _d_n(2, K, S, T, r, sigma, ppy)
    return norm.cdf(d_1) * S - norm.cdf(d_2) * K * np.exp(-r * T / ppy)

def put_price(K:float, S:float, T:int, r:float, sigma:float, ppy:int):
    d_1 = _d_n(1, K, S, T, r, sigma, ppy)
    d_2 = _d_n(2, K, S, T, r, sigma, ppy)
    return -1 * norm.cdf(-1 * d_1) * S + norm.cdf(-1 * d_2) * K *np.exp(-r * T / ppy)

def delta(K:float, S:float, T:int, r:float, sigma:float, ppy:int, is_call: bool = True):
    d_1 = _d_n(1, K, S, T, r, sigma, ppy)
    if is_call:
        return norm.cdf(d_1)
    else:
        return -1 * norm.cdf(-1 * d_1)

def gamma(K:float, S:float, T:int, r:float, sigma:float, ppy:int):
    d_1 = _d_n(1, K, S, T, r, sigma, ppy)

    return norm.pdf(d_1) * (1 / (S * sigma * np.sqrt(T / ppy)))

def vega(K:float, S:float, T:int, r:float, sigma:float, ppy:int):
    d_1 = _d_n(1, K, S, T, r, sigma, ppy)
    return S * np.sqrt(T / ppy) * norm.pdf(d_1)