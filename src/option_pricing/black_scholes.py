import numpy as np
from scipy.stats import norm

def _d_1(K:float, S:float, T:float, r:float, sigma:float):
    return (np.log(S/K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))

def _d_2(K:float, S:float, T:float, r:float, sigma:float):
    return _d_1(K, S, T, r, sigma) - sigma*np.sqrt(T)
    
def call_price(K:float, S:float, T:float, r:float, sigma:float):
    d_1 = _d_1(K, S, T, r, sigma)
    d_2 = _d_2(K, S, T, r, sigma)
    return norm.cdf(d_1) * S - norm.cdf(d_2) * K * np.exp(-r * T)

def put_price(K:float, S:float, T:float, r:float, sigma:float):
    d_1 = _d_1(K, S, T, r, sigma)
    d_2 = _d_2(K, S, T, r, sigma)
    return -1 * norm.cdf(-1 * d_1) * S + norm.cdf(-1 * d_2) * K *np.exp(-r * T)

def delta(K:float, S:float, T:float, r:float, sigma:float, is_call: bool = True):
    d_1 = _d_1(K, S, T, r, sigma)
    if is_call:
        return norm.cdf(d_1)
    else:
        return -1 * norm.cdf(-1 * d_1)

def gamma(K:float, S:float, T:float, r:float, sigma:float):
    d_1 = _d_1(K, S, T, r, sigma)
    return norm.pdf(d_1) * (1 / (S * sigma * np.sqrt(T)))

def vega(K:float, S:float, T:float, r:float, sigma:float):
    d_1 = _d_1(K, S, T, r, sigma)
    return S * np.sqrt(T) * norm.pdf(d_1)