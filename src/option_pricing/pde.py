import numpy as np
from scipy.sparse import diags_array
from scipy.sparse.linalg import spsolve

def a_i(i, sigma, risk_free_rate, dt):
    return -0.25*dt*(sigma**2 * i**2 - risk_free_rate * i)

def c_i(i, sigma, risk_free_rate, dt):
    return -0.25*dt*(sigma**2 * i**2 + risk_free_rate * i)

def a_diag(price_grid, sigma, risk_free_rate, dt):
    return np.array([a_i(i, sigma, risk_free_rate, dt) for i in range(2,price_grid-1)])
    
def b_diag(price_grid, sigma, risk_free_rate, dt):
    return np.array([1 + 0.5*dt*(sigma**2 * i**2 + risk_free_rate) for i in range(1,price_grid-1)])

def c_diag(price_grid, sigma, risk_free_rate, dt):
    return np.array([c_i(i, sigma, risk_free_rate, dt) for i in range(1,price_grid-2)])

def d_diag(price_grid, sigma, risk_free_rate, dt):
    return np.array([-a_i(i, sigma, risk_free_rate, dt) for i in range(1,price_grid-1)])

def e_diag(price_grid, sigma, risk_free_rate, dt):
    return 2 - b_diag(price_grid, sigma, risk_free_rate, dt)

def f_diag(price_grid, sigma, risk_free_rate, dt):
    return  np.array([-c_i(i, sigma, risk_free_rate, dt) for i in range(1,price_grid-1)])

def construct_implicit_band(price_grid, sigma, risk_free_rate, dt):
    return diags_array(
        [
            a_diag(price_grid, sigma, risk_free_rate, dt),
            b_diag(price_grid, sigma, risk_free_rate, dt),
            c_diag(price_grid, sigma, risk_free_rate, dt)
        ],
        offsets = [-1,0,1],
        shape = (price_grid - 2, price_grid - 2)
    )

def construct_explicit_band(price_grid, sigma, risk_free_rate, dt):
    return diags_array(
        [
            d_diag(price_grid, sigma, risk_free_rate, dt),
            e_diag(price_grid, sigma, risk_free_rate, dt),
            f_diag(price_grid, sigma, risk_free_rate, dt)
        ],
        offsets = [0,1,2],
        shape = (price_grid - 2, price_grid)
    )

def iterate_forward(sigma, risk_free_rate, dt, implicit_band, explicit_band, option_time_slice, v_n1, is_call:bool = True):
    generic_rhs = explicit_band @ option_time_slice
    update_vector = np.zeros(len(option_time_slice)-2)
    if is_call:
        update_vector[-1] = - c_i(len(option_time_slice) - 1, sigma, risk_free_rate, dt) * v_n1[-1]
    else:
        update_vector[0] = - a_i(1, sigma, risk_free_rate, dt) * v_n1[0]

    return spsolve(implicit_band, generic_rhs + update_vector)
        

class PDE_option_simulator:
    def __init__(self, sigma, risk_free_rate, strike, t_end, ppy):
        self.sigma = sigma
        self.risk_free_rate = risk_free_rate
        self.strike = strike
        self.ppy = ppy
        self.t_end = t_end

    def get_mesh(self, time_grid, price_grid):
        ts = np.linspace(0, self.t_end/self.ppy, time_grid)
        dt = ts[1] - ts[0]
        
        S_max = self.strike * np.exp((self.risk_free_rate - 0.5 * self.sigma**2)*(self.t_end/self.ppy) + 5 * self.sigma * np.sqrt(self.t_end/self.ppy))
        Ss = np.linspace(0, S_max, price_grid)

        return ts, Ss, dt

    def construct_surface(self, time_grid, price_grid, is_call:bool = True):

        ts, Ss, dt = self.get_mesh(time_grid, price_grid)

        t_mesh, S_mesh = np.meshgrid(ts, Ss)

        implicit_band = construct_implicit_band(price_grid, self.sigma, self.risk_free_rate, dt)
        explicit_band = construct_explicit_band(price_grid, self.sigma, self.risk_free_rate, dt)

        option_surface = np.zeros((price_grid, time_grid))

        option_surface[:, 0] = np.maximum(Ss - self.strike, 0.0) if is_call else np.maximum(self.strike - Ss, 0.0)

        if is_call:
            option_surface[-1, :] = Ss[-1] - self.strike * np.exp(-self.risk_free_rate * ts)
        else:
            option_surface[0, :] = self.strike * np.exp(-self.risk_free_rate * ts)

        for i in range(0, time_grid-1):
            v_n = option_surface[:, i]
            v_n1 = option_surface[:, i + 1]
            option_surface[1:-1, i + 1] = iterate_forward(
                self.sigma, 
                self.risk_free_rate, 
                dt, 
                implicit_band, 
                explicit_band, 
                v_n, 
                v_n1,
                is_call
            )

        return t_mesh, S_mesh, option_surface

        

        

    

    
    