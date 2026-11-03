import numpy as np
from scipy.sparse import diags_array
from scipy.sparse.linalg import splu

def a_i(i, sigma, risk_free_rate, dt):
    return -0.25*dt*(sigma**2 * i**2 - risk_free_rate * i)

def b_i(i, sigma, risk_free_rate, dt):
    return 1 + 0.5*dt*(sigma**2 * i**2 + risk_free_rate)
    
def c_i(i, sigma, risk_free_rate, dt):
    return -0.25*dt*(sigma**2 * i**2 + risk_free_rate * i)

def a_diag(price_grid, sigma, risk_free_rate, dt):
    i = np.arange(2, price_grid - 1)
    return a_i(i, sigma, risk_free_rate, dt)
    
def b_diag(price_grid, sigma, risk_free_rate, dt):
    i = np.arange(1, price_grid - 1)
    return b_i(i, sigma, risk_free_rate, dt)

def c_diag(price_grid, sigma, risk_free_rate, dt):
    i = np.arange(1, price_grid - 2)
    return c_i(i, sigma, risk_free_rate, dt)

def d_diag(price_grid, sigma, risk_free_rate, dt):
    i = np.arange(1, price_grid - 1)
    return -a_i(i, sigma, risk_free_rate, dt)

def e_diag(price_grid, sigma, risk_free_rate, dt):
    return 2 - b_diag(price_grid, sigma, risk_free_rate, dt)

def f_diag(price_grid, sigma, risk_free_rate, dt):
    i = np.arange(1, price_grid - 1)
    return  -c_i(i, sigma, risk_free_rate, dt)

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

def crank_nicolson_rhs(sigma, risk_free_rate, dt, explicit_band, v_n, v_n1, price_grid, is_call:bool = True):
    generic_rhs = explicit_band @ v_n
    update_vector = np.zeros(price_grid-2)
    if is_call:
        update_vector[-1] = - c_i(price_grid - 2, sigma, risk_free_rate, dt) * v_n1[-1]
    else:
        update_vector[0] = - a_i(1, sigma, risk_free_rate, dt) * v_n1[0]
    return generic_rhs + update_vector

def iterate_forward(implicit_lu_factor, rhs):

    return implicit_lu_factor.solve(rhs)
        

class PDEOptionSimulator:
    def __init__(self, sigma, risk_free_rate, strike, t_end):
        self.sigma = sigma
        self.risk_free_rate = risk_free_rate
        self.strike = strike
        self.t_end = t_end
        

    def get_mesh(self, time_grid, price_grid):
        ts = np.linspace(0, self.t_end, time_grid)
        dt = ts[1] - ts[0]
        
        S_max = self.strike * np.exp((self.risk_free_rate - 0.5 * self.sigma**2)*(self.t_end) + 5 * self.sigma * np.sqrt(self.t_end))
        Ss = np.linspace(0, S_max, price_grid)

        return ts, Ss, dt

    def construct_surface(self, time_grid, price_grid, is_call:bool = True):

        ts, Ss, dt = self.get_mesh(time_grid, price_grid)

        t_mesh, S_mesh = np.meshgrid(ts, Ss)

        implicit_band = construct_implicit_band(price_grid, self.sigma, self.risk_free_rate, dt)
        implicit_lu_factor = splu(implicit_band.tocsc())
        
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
            rhs = crank_nicolson_rhs(self.sigma, self.risk_free_rate, dt, explicit_band, v_n, v_n1, price_grid, is_call)
            option_surface[1:-1, i + 1] = iterate_forward(
                implicit_lu_factor, 
                rhs
            )

        return t_mesh, S_mesh, option_surface

        

        

    

    
    