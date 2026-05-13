import numpy as np
import numpy.random as rd
from .payoffs import call_payout, put_payout

def deterministic_mean_increments(mu:float, dt:float, grid_size:int, path_count:int):

    sample_paths = np.concatenate(
    (
        np.zeros((path_count, 1)), 
        np.full(fill_value = mu*dt, shape = (path_count,grid_size-1))
    ),
    axis = 1
    )

    return sample_paths

def deterministic_volatility_increments(sigma:float, dt:float, grid_size:int, path_count:int):

    sample_paths = np.concatenate(
    (
        np.zeros((path_count, 1)), 
        np.full(fill_value = - 0.5 * sigma**2 * dt, shape = (path_count,grid_size-1))
    ),
    axis = 1
    )

    return sample_paths

def stochastic_volatility_increments(sigma:float, dt:float, grid_size:int, path_count:int, seed: int | None = None):
    
    rng = rd.default_rng(seed)

    sample_paths = np.concatenate(
    (
        np.zeros((path_count, 1)), 
        rng.normal(0, sigma*np.sqrt(dt), size=(path_count,grid_size-1))
    ),
    axis = 1
    )

    return sample_paths

def gbm_paths(X0:float, mu:float, sigma:float, t_span:tuple[float,float], grid_size:int, path_count:int, seed: int | None = None):
    
    dt = (t_span[1] - t_span[0])/(grid_size - 1)
    
    mean_increment = deterministic_mean_increments(mu, dt, grid_size, path_count)
    vol_correction_increment = deterministic_volatility_increments(sigma, dt, grid_size, path_count)
    stochastic_increment = stochastic_volatility_increments(sigma, dt, grid_size, path_count, seed)

    return X0 * np.cumprod( np.exp(mean_increment + vol_correction_increment + stochastic_increment), axis = 1)

class MC_option_simulator:
    def __init__(self, risk_free_rate:float, dt:float, n:int, path_count:int, seed: int | None = None):
        self.risk_free_rate = risk_free_rate
        self.dt = dt
        self.n = n
        self.path_count = path_count
        self.risk_free_path = deterministic_mean_increments(risk_free_rate, dt, n, path_count)
        self.seed = seed

    def simulate_single_distribution(self, S:float, T:int, sigma:float):
        vol_correction = deterministic_volatility_increments(sigma, self.dt, self.n, self.path_count)
        stochastic_path = stochastic_volatility_increments(sigma, self.dt, self.n, self.path_count, self.seed)

        simulation_trajectories = S * np.cumprod( np.exp(self.risk_free_path + vol_correction + stochastic_path), axis = 1)
        return simulation_trajectories[:,T]

    def call_price(self, K:float, S:float, T:int, sigma:float, dtpy:int):
        return np.mean(call_payout(K, self.simulate_single_distribution(S, T, sigma))) * np.exp(-self.risk_free_rate * (T / dtpy))

    def put_price(self, K:float, S:float, T:int, sigma:float, dtpy:int):
        return np.mean(put_payout(K, self.simulate_single_distribution(S, T, sigma))) * np.exp(-self.risk_free_rate * (T / dtpy))

    def call_v_price(self, K:float, S_span:tuple[float,float], m:int, T:int, sigma:float, dtpy:int):
        
        S_array = np.linspace(S_span[0], S_span[1], m)
        unscaled_distribution = self.simulate_single_distribution(1, T, sigma)

        return np.array([np.mean(call_payout(K, S * unscaled_distribution)) * np.exp(-self.risk_free_rate * (T / dtpy))  for S in S_array])

    def call_v_std(self, K:float, S:float, T:int, sigma_span:tuple[float,float], m:int, dtpy:int):
        
        sigma_array = np.linspace(sigma_span[0], sigma_span[1], m)

        unscaled_volatility = deterministic_volatility_increments(1, self.dt, self.n, self.path_count)
        unscaled_stochastic = stochastic_volatility_increments(1, self.dt, self.n, self.path_count, self.seed)

        def single_sigma_distribution(sigma):
            return (S * np.cumprod( np.exp(sigma**2 * unscaled_volatility + sigma * unscaled_stochastic + self.risk_free_path), axis = 1))[:, T]  
        
        return np.array([np.mean(call_payout(K, single_sigma_distribution(sigma))) * np.exp(-self.risk_free_rate * (T / dtpy)) for sigma in sigma_array])


