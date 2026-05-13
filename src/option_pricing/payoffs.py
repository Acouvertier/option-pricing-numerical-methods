import numpy as np

def call_payout(K: float, S: float | np.ndarray) -> float | np.ndarray:
    return np.maximum(S - K, 0.0)

def put_payout(K: float, S: float | np.ndarray) -> float | np.ndarray:
    return np.maximum(K - S, 0.0)