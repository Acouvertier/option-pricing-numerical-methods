import numpy as np
from scipy.signal import savgol_filter

def _price_increment(s_span: tuple[float, float], prices: np.ndarray):
    dS = (s_span[1] - s_span[0])/(len(prices) - 1)
    return dS

def _adaptive_window(n: int, order: int) -> int:
    frac = 0.10 if order == 1 else 0.20
    w = int(np.ceil(frac * n))
    w = max(7 if order == 1 else 9, w)
    w = min(15 if order == 1 else 25, w)
    if w % 2 == 0:
        w += 1
    if w >= n:
        w = n - 1 if n % 2 == 0 else n
        if w % 2 == 0:
            w -= 1
    return w

def first_order_centered_finite_difference(s_span: tuple[float, float], prices: np.ndarray):
    dS = _price_increment(s_span, prices)
    difference_filter = [1, 0, -1]
    denom = 2*dS
    return np.convolve(prices, difference_filter, mode = 'valid') / denom

def second_order_smoothed_centered_finite_difference(s_span: tuple[float, float], prices: np.ndarray):
    dS = _price_increment(s_span, prices)
    w = _adaptive_window(len(prices), 2)
    smoothed_data = savgol_filter(prices, window_length = w, polyorder = 5, mode = 'interp')
    return np.convolve(smoothed_data, [1, -2, 1], mode = 'valid') / (dS**2)
    

def delta(s_span: tuple[float, float], prices: np.ndarray) -> np.ndarray:
    return first_order_centered_finite_difference(s_span, prices)

def gamma(s_span: tuple[float, float], prices: np.ndarray) -> np.ndarray:
    return second_order_smoothed_centered_finite_difference(s_span, prices)

def vega(sigma_span: tuple[float, float], prices: np.ndarray) -> np.ndarray:
    return first_order_centered_finite_difference(sigma_span, prices)