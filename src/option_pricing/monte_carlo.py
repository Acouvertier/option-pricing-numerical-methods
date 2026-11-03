import numpy as np
import numpy.random as rd
from .payoffs import call_payoff, put_payoff

def gbm_paths(X0:float, mu:float, sigma:float, t_span:tuple[float,float], grid_size:int, path_count:int, seed: int | None = None):
    
    dt = (t_span[1] - t_span[0])/(grid_size - 1)
    
    X = np.zeros((path_count, grid_size))
    X[:, 1:] = (mu - (sigma**2 / 2)) * dt

    rng = rd.default_rng(seed)
    X[:, 1:] += rng.normal(0, sigma*np.sqrt(dt), size=(path_count, grid_size - 1))
    np.cumsum(X, axis=1, out=X)
    np.exp(X, out=X)
    X *= X0
    
    return X

def terminal_gbm(X0:float, mu:float, sigma:float, T:float, path_count:int, seed: int | None = None):
    rng = rd.default_rng(seed)
    return X0 * np.exp(rng.normal(mu * T - (sigma**2 / 2) * T, sigma*np.sqrt(T), size=path_count))

def payoff(strike:float, price_dist:np.ndarray, is_call:bool = True):
    if is_call:
        return call_payoff(strike, price_dist)
    else:
        return put_payoff(strike, price_dist)

class MCOptionSimulator:
    def __init__(self, risk_free_rate:float, T:float, path_count:int, seed: int | None = None):
        self.risk_free_rate = risk_free_rate
        self.T = T 
        self.n_steps = int(np.ceil(252 * T))
        self.dt = T / self.n_steps 
        self.path_count = path_count
        self.n_grid = self.n_steps + 1
        self.seed = seed

    def simulate_paths(self, S:float, sigma:float):
        return gbm_paths(S, self.risk_free_rate, sigma,(0,self.T), self.n_grid, self.path_count, self.seed)

    def simulate_terminal(self, S:float, sigma:float):
        return terminal_gbm(S, self.risk_free_rate, sigma, self.T, self.path_count, self.seed)

    def price_stats(self, K:float, S:float, sigma:float, is_call:bool=True):
        payoff_dist = payoff(K, self.simulate_terminal(S, sigma), is_call) * np.exp(-self.risk_free_rate * self.T)
        price = np.mean(payoff_dist)
        se = np.std(payoff_dist, ddof=1) / np.sqrt(self.path_count)
        return (price, se)

    def option_price(self, K:float, S:float, sigma:float, is_call:bool=True):
        return self.price_stats(K, S, sigma, is_call)[0]

    def option_v_price(self, K:float, S_span:tuple[float,float], m:int, sigma:float, is_call:bool = True):
        
        S_array = np.linspace(S_span[0], S_span[1], m)
        unscaled_terminal = self.simulate_terminal(1, sigma)
                
        return np.array([np.mean(payoff(K, S*unscaled_terminal, is_call))*np.exp(-self.risk_free_rate * self.T) for S in S_array])

    def option_v_std(self, K:float, S:float, sigma_span:tuple[float,float], m:int, is_call:bool = True):
        
        sigma_array = np.linspace(sigma_span[0], sigma_span[1], m)
        rng = rd.default_rng(self.seed)
        unscaled_normal = rng.normal(size=self.path_count)

        def single_sigma_distribution(sigma):
            return S*np.exp((self.risk_free_rate - (sigma**2 / 2))*self.T)*np.exp(sigma*np.sqrt(self.T)*unscaled_normal)
        
        return np.array([np.mean(payoff(K, single_sigma_distribution(sigma), is_call)) * np.exp(-self.risk_free_rate * self.T) for sigma in sigma_array])