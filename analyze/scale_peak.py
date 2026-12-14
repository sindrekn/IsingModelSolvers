#!/usr/bin/env python
# encoding: utf-8
import h5py
import json
import argparse
import numpy as np
import pandas as pd
import scipy.optimize
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import plot_metrics as pm
from dataclasses import dataclass
from scipy.special import logsumexp

# ----------------------------------------------------------------------------
# Common: dataclass declarations for parameters and models
# ----------------------------------------------------------------------------

@dataclass
class Param: 
    name: str
    p0: float
    bounds: tuple = (None, None)

@dataclass
class ScalingModel:
    """
    func: callable      # func(L, p: dict) -> array
    params: list        # list[Param]
    """
    func: callable      
    params: list        

@dataclass
class CollapseModel:
    """
    x_func(L, rho, p)    -> scaled x      (2-D, shape (L.size, rho.size))
    y_func(L, a, da, p)  -> (y, dy)       scaled data and errors
    params               -> list[Param]
    """
    x_func: callable
    y_func: callable
    params: list

# ----------------------------------------------------------------------------
# Helper functions, not supposed to be called directly
# ----------------------------------------------------------------------------

def _split(params, fixed): 
    """
    Split the parameters into free and fixed parameters.
    """
    fixed = dict(fixed or {})
    unknown = set(fixed) - {p.name for p in params}
    if unknown:
        raise ValueError(f"Unknown fixed parameters: {unknown}")
    return [p for p in params if p.name not in fixed], fixed

def _assemble(theta, free, fixed):
    """
    Assemble the parameters into a dictionary.
    """
    p = dict(fixed)
    p.update({q.name: v for q, v in zip(free, theta)})
    return p

def _wham_energy(H_E, E, beta, logZ0=None, max_iterations=1000, tol=1e-6):
    """Weighted Histogram Analysis Method on the energy marginal only.
 
    The WHAM denominator depends on E alone, so iterating over (E, M) cells is
    redundant: solve for logZ on the n_E energy bins, then recover g(E, M) once.

    Parameters: 
    - H_E: (n_temps, n_E) counts
    - E: (n_E,) bin centers (all bins non-empty)
    - beta: (n_temps,) inverse temperatures
    - logZ0: initial guess for the partition function (if None, use zeros)
    - max_iterations: maximum number of iterations
    - tol: convergence tolerance
    
    Returns:
    - logZ: Logarithm of the partition function for each temperature
    - D(E): Logarithm of the denominator of the density of states for each energy bin
    - log H_tot(E): Logarithm of the total histogram for each energy bin

    LLM-assisted
    ------------
    Tool: Claude (October 2026)
    Role: Created the _wham_energy function to perform WHAM on the energy 
    marginal only, based on my orginal implementation.
    """
    logn = np.log(H_E.sum(axis=1))
    logH_tot = np.log(H_E.sum(axis=0))
    A = -beta[:, None] * E[None, :]
 
    logZ = np.zeros(len(beta)) if logZ0 is None else np.asarray(logZ0, float).copy()
    for _ in range(max_iterations):
        D = logsumexp(A + (logn - logZ)[:, None], axis=0)
        new = logsumexp(A + (logH_tot - D)[None, :], axis=1)
        new -= new[0]
        done = np.max(np.abs(new - logZ)) < tol
        logZ = new
        if done:
            break
    D = logsumexp(A + (logn - logZ)[:, None], axis=0)
    return logZ, D, logH_tot

# ----------------------------------------------------------------------------
# Histogram reweighting using WHAM and jackknife resampling
# ----------------------------------------------------------------------------

def multi_histogram_reweight(quantity, H, E_bins, M_bins, temps, N, n_eval=1000, i=1,
                        logZ0=None, return_logZ=False):
    """
    Estimate the curve of a Blotzman distribution using multi-histogram reweighting.

    Parameters:
    - quantity: The physical quantity to estimate (e.g., "susceptibility", "dlnm", "dU")
    - H: 3D array of histograms (n_temps, n_E_bins, n_M_bins)
    - E_bins: 1D array of energy bin edges
    - M_bins: 1D array of magnetization bin edges
    - temps: 1D array of temperatures
    - N: System size (number of spins)
    - n_eval: Number of evaluation points for reweighting
    - i: order of the derivative (default is 1 for first derivative)
    - logZ0: initial guess for the partition function (if None, use zeros)
    - return_logZ: if True, also return the logarithm of the partition function

    Returns:
    - T_eval: Evaluation temperatures
    - data: The estimated physical quantity
    - logZ (optional): Logarithm of the partition function for each temperature
    """
    beta = 1.0 / temps
    E_c = 0.5 * (E_bins[:-1] + E_bins[1:])
    m_c = 0.5 * (M_bins[:-1] + M_bins[1:]) / N
 
    H_tot = H.sum(axis=0)
    valid = H_tot.sum(axis=1) > 0
    E = E_c[valid]
    H_tot = H_tot[valid]
 
    logZ, D, _ = _wham_energy(H[:, valid].sum(axis=2), E, beta, logZ0)

    if quantity == "susceptibility":
        H_E = H_tot.sum(axis=1)
        logA = np.log(H_tot.sum(axis=1)) - D

        m_E = (H_tot @ m_c) / H_E
        m2_E = (H_tot @ m_c**2) / H_E
    
        T_eval = np.linspace(temps.min(), temps.max(), n_eval)
        be = (1.0 / T_eval)[:, None]
        lw = logA[None, :] - be * E[None, :]
        lw -= lw.max(axis=1, keepdims=True)
        w = np.exp(lw)

        def mean(X):
            return (w @ X) / w.sum(axis=1)

        m = mean(m_E)
        m2 = mean(m2_E)

        data = (m2 - m**2) * N / T_eval

    elif quantity == "dlnm":
        logA0 = np.log(H_tot.sum(axis=1)) - D
        logA1 = np.log(H_tot @ m_c**i) - D
    
        T_eval = np.linspace(temps.min(), temps.max(), n_eval)
        be = (1.0 / T_eval)[:, None]
    
        def mean_E(logA):
            lw = logA[None, :] - be * E[None, :]
            lw -= lw.max(axis=1, keepdims=True)
            w = np.exp(lw)
            return (w @ E) / w.sum(axis=1)
    
        data = mean_E(logA0) - mean_E(logA1)

    elif quantity == "dU": 
        H_E = H_tot.sum(axis=1)
        logA = np.log(H_tot.sum(axis=1)) - D

        m_i_E = (H_tot @ m_c**i) / H_E
        m_2i_E = (H_tot @ m_c**(2*i)) / H_E
    
        T_eval = np.linspace(temps.min(), temps.max(), n_eval)
        be = (1.0 / T_eval)[:, None]
        lw = logA[None, :] - be * E[None, :]
        lw -= lw.max(axis=1, keepdims=True)
        w = np.exp(lw)

        def mean(X):
            return (w @ X) / w.sum(axis=1)

        m = mean(m_i_E)
        m2 = mean(m_2i_E)

        me = mean(m_i_E * E)
        m2e = mean(m_2i_E * E)

        e = mean(E)

        dm = m * e - me
        dm2 = m2 * e - m2e

        data = 2*m2*dm / (3*m**3) - dm2 / (3*m**2) 

    elif quantity == "binder": 
        H_E = H_tot.sum(axis=1)
        logA = np.log(H_tot.sum(axis=1)) - D

        m_2_E = (H_tot @ m_c**2) / H_E
        m_4_E = (H_tot @ m_c**(4)) / H_E
    
        T_eval = np.linspace(temps.min(), temps.max(), n_eval)
        be = (1.0 / T_eval)[:, None]
        lw = logA[None, :] - be * E[None, :]
        lw -= lw.max(axis=1, keepdims=True)
        w = np.exp(lw)

        def mean(X):
            return (w @ X) / w.sum(axis=1)

        m2 = mean(m_2_E)
        m4 = mean(m_4_E)

        data = 1 - m4 / (3 * m2**2) 

    out = (T_eval, data)
    return (*out, logZ) if return_logZ else out

def jackknife_multi_histogram(quantity, E, m, temps, N, num_bins=50, num_blocks=20,
                              n_eval=1000, i=1):
    """
    Perform a jackknife resampling on a multi-histogram dataset.

    Parameters:
    - quantity: The physical quantity to estimate (e.g., "susceptibility", "dlnm", "dU")
    - E: 2D array of energy values (n_samples, n_temps)
    - m: 2D array of magnetization values (n_samples, n_temps)
    - temps: 1D array of temperatures
    - N: System size (number of spins)
    - num_bins: Number of bins for the histograms
    - num_blocks: Number of blocks for the jackknife resampling
    - n_eval: Number of evaluation points for reweighting
    - i: order of the derivative (default is 1 for first derivative)
    - verbose: If True, print progress information

    Returns: 
    - T_eval: Evaluation temperatures
    - obs: The estimated physical quantity
    - obs_error: The error estimate for the physical quantity
    - jk_obs: The jackknife resampled estimates of the physical quantity
    """
    M = np.abs(m * N)
    n_samples, n_temps = E.shape
    if num_blocks < 2 or n_samples < num_blocks:
        raise ValueError("Not enough samples for jackknife resampling.")

    block_size = n_samples // num_blocks
    n_samples = block_size * num_blocks
    E = E[:n_samples]
    M = M[:n_samples]
 
    E_bins = np.linspace(E.min(), E.max(), num_bins + 1)
    M_bins = np.linspace(M.min(), M.max(), num_bins + 1)

    iE = np.clip(np.digitize(E, E_bins) - 1, 0, num_bins - 1)
    iM = np.clip(np.digitize(M, M_bins) - 1, 0, num_bins - 1)

    t = np.arange(n_temps)[None, :]
    flat = (t * num_bins + iE) * num_bins + iM

    H = np.bincount(flat.ravel(), minlength=n_temps * num_bins * num_bins
                    ).reshape(n_temps, num_bins, num_bins)

    T_eval, obs = multi_histogram_reweight(quantity, H, E_bins, M_bins, temps, N, n_eval=n_eval, i=i)

    blk = np.arange(n_samples) // block_size
    flat_blocks = (((blk[:, None] * n_temps + t) * num_bins + iE) * num_bins + iM)

    Hb = np.bincount(flat_blocks.ravel(), minlength=num_blocks * n_temps * num_bins**2
                    ).reshape(num_blocks, n_temps, num_bins, num_bins)

    jk_T_eval = np.zeros((num_blocks, n_eval))
    jk_obs = np.zeros((num_blocks, n_eval))

    for b in range(num_blocks):
        H_jack = H - Hb[b]
        jk_T_eval[b], jk_obs[b] = multi_histogram_reweight(quantity, H_jack, E_bins, M_bins, temps, N, n_eval=n_eval, i=i)
    
    obs_error = np.zeros(n_eval)

    f = (num_blocks - 1) / num_blocks
    for j in range(n_eval):
        obs_error[j] = np.sqrt(f * np.sum((jk_obs[:, j] - jk_obs[:, j].mean())**2))

    return T_eval, obs, obs_error, jk_obs

# ----------------------------------------------------------------------------
# Peak scaling model and fitting routines
# ----------------------------------------------------------------------------

def peak_model(n_corr=1, x0=1.0, y=1.0, a0=0.1, w0=1.0):
    """
    Create a scaling model for the peak of a quantity as a function of 
    system size L.
    X_max(L) = x0 L^y * (1 + sum_{i=1..n_corr} a_i L^(-w_i))
    
    Parameters:
    - n_corr: Number of correction terms to include in the model
    - x0: Initial guess for the amplitude
    - y: Initial guess for the critical exponent
    - a0: Initial guess for the amplitude of the correction terms
    - w0: Initial guess for the exponent of the correction terms

    Returns:
    - ScalingModel: A scaling model object containing the function and parameters
    """
    params = [Param("x0", x0), Param("y", y, (1e-3, None))]
    for i in range(1, n_corr + 1):
        params.append(Param(f"a{i}", float(a0)))
        params.append(Param(f"w{i}", float(w0), (1e-3, None)))

    def func(L, p): 
        L = np.add(L, 0.0)
        corr = 1.0
        for i in range(1, n_corr + 1): 
            corr += p[f"a{i}"] * L**(-p[f"w{i}"])
        return p["x0"] * L**(p["y"]) * corr

    return ScalingModel(func, params)

def guess_power_law(L, X): 
    """ 
    Initial guess for a power law fit of the form X(L) = x0 L^y
    We use a linear fit of log(X) vs log(L) to get the initial guess for x0 and y.

    Parameters:
    - L: Array of system sizes
    - X: Array of peak values corresponding to the system sizes

    Returns:
    - x0: Initial guess for the amplitude
    - y: Initial guess for the critical exponent
    """
    coeffs = np.polyfit(np.log(L), np.log(np.abs(X)), 1)
    return np.exp(coeffs[1]) * np.sign(X[0]), coeffs[0]

def fit_scaling(L, X , dX, model, fixed=None, method="least_squares", options=None):
    """
    Weighted fit of X(L) to 'model'

    Parameters:
    - L: Array of system sizes
    - X: Array of peak values corresponding to the system sizes
    - dX: Array of errors corresponding to the peak values
    - model: ScalingModel object containing the function and parameters
    - fixed: Dictionary of fixed parameters (optional)
    - method: Optimization method to use ("least_squares" or "minimize")
    - options: Dictionary of options to pass to the optimizer (optional)

    Returns:
    - Dictionary containing the fitted parameters, errors, covariance matrix,
      chi-squared value, degrees of freedom, reduced chi-squared value, success flag,
      message from the optimizer, and raw result from the optimizer.

    LLM-assisted
    ------------
    Tool: Claude (October 2026)
    Role: Improved the origianl fit_scaling function to handle both least squares and minimize methods
    """
    L, X, dX = np.asanyarray(L), np.asanyarray(X), np.asanyarray(dX)
    free, fixed = _split(model.params, fixed)
    theta0 = np.array([p.p0 for p in free], float)
    lo = np.array([-np.inf if q.bounds[0] is None else q.bounds[0] for q in free])
    hi = np.array([np.inf if q.bounds[1] is None else q.bounds[1] for q in free])

    def resid(theta): 
        p = _assemble(theta, free, fixed)
        return (X - model.func(L, p)) / dX

    if method == "least_squares":
        res = scipy.optimize.least_squares(
            fun=resid,
            x0=theta0,
            bounds=(lo, hi),
            **(options or {})
        )
        theta, chi = res.x, 2*res.cost
        try: 
            cov = np.linalg.inv(res.jac.T @ res.jac)
            err = np.sqrt(np.diag(cov))
        except np.linalg.LinAlgError:
            cov, err = None, np.full(len(theta), np.nan)
    else: 
        res = scipy.optimize.minimize(
            fun=lambda theta: np.sum(resid(theta)**2),
            x0=theta0,
            bounds = list(zip([None if np.isinf(v) else v for v in lo], 
                              [None if np.isinf(v) else v for v in hi])),
                              options=options or {})
        theta, chi = res.x, res.fun
        cov, err = None, np.full(len(theta), np.nan)

    dof = len(L) - len(free)
    return dict(
        params=_assemble(theta, free, fixed),
        errors={q.name: e for q, e in zip(free, err)},
        cov=cov, 
        chi=chi,
        dof=dof,
        red_chi2=chi / dof if dof > 0 else np.nan,
        success=res.success,
        message=res.message,
        raw=res,
    )

# ----------------------------------------------------------------------------
# Helper functions for storing and preforming the weighted fit results
# ----------------------------------------------------------------------------

def preform_histogram_reweighting(args):
    shape = len(args.energy_file)
    Ts = np.zeros((shape, args.n_eval))
    Vs = np.zeros((shape, args.n_eval))
    V_errs = np.zeros((shape, args.n_eval))
    num_blocks = np.zeros(shape, dtype=int)
    jk_obs_all = {}

    for a in range(len(args.energy_file)):
        E = pd.read_csv(args.energy_file[a], index_col=0, header=None)
        E = E.drop(index="temp").to_numpy()
        m = pd.read_csv(args.file_path[a], index_col=0, header=None)
        temps = m.loc["temp"].values
        m = m.drop(index="temp").to_numpy()

        if args.skip: 
            m = m[:, 1:]
            temps = temps[1:]
        E = E[:, 1:]

        T_eval, obs, obs_err, jk_obs = jackknife_multi_histogram(
            args.quantity, E, m, temps, args.N[a], num_bins=args.num_bins,
            num_blocks=args.num_blocks, n_eval=args.n_eval, i=args.deriv_order
        )

        print(f"Max {args.quantity} for N={args.N[a]}: {obs.max():.2f} at T={T_eval[np.argmax(obs)]:.2f}")

        Ts[a] = T_eval
        Vs[a] = obs
        V_errs[a] = obs_err
        jk_obs_all[(a)] = jk_obs
        num_blocks[a] = jk_obs.shape[0]

    return {
        "Ts": Ts, "Vs": Vs, "V_errs": V_errs,
        "jk_obs_all": jk_obs_all,
        "Ns": args.N, 
        "num_bins": args.num_bins, "n_eval": args.n_eval, "quantity": args.quantity, "deriv_order": args.deriv_order,
        "Ls": args.L,
    }

def write_data_h5(path, data, **extra_meta):
    with h5py.File(path, "w") as f:
        for k in ("Ts", "Vs", "V_errs", "Ls"):
            f.create_dataset(k, data=data[k], compression="gzip")

        g = f.create_group("jk_obs")
        for a, jk in data["jk_obs_all"].items():
            L = data["Ls"][a]
            g.create_dataset(f"L{L}", data=jk, compression="gzip")

        f.attrs["num_bins"] = data["num_bins"]
        f.attrs["n_eval"] = data["n_eval"]
        f.attrs["quantity"] = data["quantity"]
        f.attrs["deriv_order"] = data["deriv_order"]
        for k, v in extra_meta.items():
            f.attrs[k] = v

def read_data_h5(path):
    with h5py.File(path, "r") as f:
        data = {k: f[k][()] for k in f if k != "jk_obs"}
        data["jk_obs"] = {k: f["jk_obs"][k][()] for k in f["jk_obs"]}
        meta = dict(f.attrs)
    return data, meta

def _to_serializable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_serializable(v) for v in obj]
    return obj

def save_fit(result, path):
    out = {k: v for k, v in result.items() if k != "raw"}   # drop OptimizeResult
    with open(path, "w") as f:
        json.dump(_to_serializable(out), f, indent=2)

def load_fit(path):
    with open(path) as f:
        return json.load(f)

def plot_quantity_vs_T(args):
    data = read_data_h5(args.h5)[0]
    Ts = data["Ts"]
    Vs = data["Vs"]
    V_errs = data["V_errs"]
    Ls = data["Ls"]

    colors = cm.viridis(np.linspace(0, 0.7, len(args.L)))
    markers = ["o", "s", "^", "D", "v", "P", "X", "*"]

    plt.figure(figsize=(8, 6))
    for a, L in enumerate(Ls):
        m = pd.read_csv(args.file_path[a], index_col=0, header=None)
        temps = m.loc["temp"].values
        m = m.drop(index="temp").abs().to_numpy()

        if args.skip:
            m = m[:, 1:]
            temps = temps[1:]

        if args.quantity == "dlnm":
            e = pd.read_csv(args.energy_file[a], index_col=0, header=None)
            e = e.drop(index="temp").to_numpy()[:, 1:]
            y, y_err, _ = pm.block_jackknife_dlnm(m, e, power=args.deriv_order, num_blocks=args.num_blocks)

        elif args.quantity == "dU":
            e = pd.read_csv(args.energy_file[a], index_col=0, header=None)
            e = e.drop(index="temp").to_numpy()[:, 1:]
            y, y_err, _ = pm.block_jackknife_dU(m, e, power=args.deriv_order, num_blocks=args.num_blocks)

        else: 
            stat = pm.get_metric(args.quantity, args.N[a], temps)
            y, y_err = pm.block_jackknife(m, stat, num_blocks=args.num_blocks)

        plt.errorbar(temps, y, yerr=y_err, label=f"L={L}", color=colors[a], fmt=markers[a])

        plt.plot(Ts[a], Vs[a], color=colors[a], linestyle="--")
        plt.fill_between(Ts[a], Vs[a] - V_errs[a], Vs[a] + V_errs[a], alpha=0.4, color=colors[a])
    
    plt.xlabel("T")
    plt.ylabel(f"{args.quantity}")
    plt.legend()
    plt.grid(True)
    
    if args.plot_path:
        plt.savefig(args.plot_path, dpi=300)
    else:
        plt.show()

def scale_peaks(args):
    data = read_data_h5(args.h5)[0]
    Ls = data["Ls"]
    fitted_data = data["Vs"]
    fitted_errs = data["V_errs"]

    peak_values = np.array([np.max(fitted_data[a]) for a in range(len(Ls))])
    peak_errors = np.array([fitted_errs[a, np.argmax(fitted_data[a])] for a in range(len(Ls))])

    x0, y = guess_power_law(Ls, peak_values)

    model = peak_model(n_corr=args.n_corr, x0=x0, y=y)

    if args.a1 != 0 and args.w1 != 0: 
        r1 = fit_scaling(Ls, peak_values, peak_errors, model, fixed={"a1": args.a1, "w1": args.w1})
    else: 
        r1 = fit_scaling(Ls, peak_values, peak_errors, model)

    save_fit(r1, args.save_fit)

def plot_peak_scaling(args): 
    colors = cm.viridis(np.linspace(0, 0.7, len(args.save_fit_paths)))
    markers = ["o", "s", "^", "D", "v", "P", "X", "*", "8"]

    plt.figure(figsize=(8, 6))
    model = peak_model(n_corr=args.n_corr)

    Ls = args.L
    L_fit = np.linspace(min(Ls), max(Ls), 100)
    for i in range(len(args.save_fit_paths)): 
        r1 = load_fit(f"{args.save_fit_paths[i]}.json")
        plt.plot(L_fit, model.func(L_fit, r1["params"]), color=colors[i], linestyle="--")

        data = read_data_h5(f"{args.save_fit_paths[i]}.h5")[0]
        data_values = np.array(data["Vs"])
        data_err = np.array(data["V_errs"])
        peak_values = np.array([np.max(data_values[a]) for a in range(len(data_values))])
        peak_errors = np.array([data_err[a, np.argmax(data_values[a])] for a in range(len(data_err))])

        peak_temps = np.array([data["Ts"][a, np.argmax(data_values[a])] for a in range(len(data_values))])
        print(f"Peak temperatures for L = {Ls}: {peak_temps}")

        plt.errorbar(Ls, peak_values, yerr=peak_errors, color=colors[i], fmt=markers[i])

    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel(r"$\ln L$")
    plt.ylabel(args.ylabel)
    plt.grid(True)
    
    if args.plot_path:
        plt.savefig(args.plot_path, dpi=300)
    else:
        plt.show()

# ---------- Main ----------
def parse_args(): 
    p = argparse.ArgumentParser(
        description=""
    )
    p.add_argument("--hw", action="store_true", 
                   help="Run and save the histogram reweighting analysis.")
    p.add_argument("--plot-quantity", action="store_true",
                   help="Plot the quantity vs T from the HDF5 file.")
    p.add_argument("--fit-scaling", action="store_true",
                   help="Fit the scaling behavior of the quantity.")
    p.add_argument("--plot-peak", action="store_true",
                   help="Plot the peak values vs lattice size.")

    p.add_argument("-f", "--file-path", nargs="+",
                   help="CSV file(s) with data, one per lattice size")
    p.add_argument("-e", "--energy-file", nargs="+",
                        help="CSV file(s) with total energies, one per lattice size (needed for dlnm)")
    
    p.add_argument("-L", "--lattice-sizes", dest="L", type=int, nargs="+",
                   help="Lattice sizes (e.g. 8 16 32 48)")
    p.add_argument("-N", "--num-spins", dest="N", type=int, nargs="+",
                   help="Spins per lattice (e.g. 64 256 1024 2304)")

    p.add_argument("--h5-file", dest="h5", type=str, default="hist_data.h5",
                   help="Output/input HDF5 file for the histogram data (default: hist_data.h5)")
    p.add_argument("--plot-path", dest="plot_path", type=str, default=None,
                   help="Path to save the plot (default: None, show plot instead)")
    p.add_argument("--save-fit", dest="save_fit", type=str, default=None,
                   help="Path to save the fit results (default: None, don't save)")
    p.add_argument("--save-fit-paths", dest="save_fit_paths", type=str, nargs="+",
                   help="Path to save the fit results to be plotted")

    p.add_argument("--skip", action="store_true",
                   help="Skip the first column of the CSV files (e.g. for time index)")
    p.add_argument("--quantity", choices=["susceptibility", "dlnm", "dU", "binder"],
                   help="Quantity to analyze: susceptibility, dlnm, dU, binder")
    p.add_argument("--num-blocks", dest="num_blocks", type=int, default=20,
                   help="Number of blocks for jackknife resampling")
    p.add_argument("--num-bins", dest="num_bins", type=int, default=80,
                   help="Number of bins for histograms (default: 80)")
    p.add_argument("--n-eval", dest="n_eval", type=int, default=10000,
                   help="Number of evaluation points for reweighting (default: 10000)")
    p.add_argument("--deriv-order", dest="deriv_order", type=int, default=1,
                   help="Order of the derivative for dlnm and dU (default: 1)")
    
    p.add_argument("--n-corr", dest="n_corr", type=int, default=0,
                   help="Number of correlations to include in the model (default: 0)")
    p.add_argument("--a1", dest="a1", type=float, default=0.0,
                   help="First parameter for the scaling model (default: 0.0)")
    p.add_argument("--w1", dest="w1", type=float, default=0.0,
                   help="Second parameter for the scaling model (default: 0.0)")

    p.add_argument("--ylabel", dest="ylabel", type=str, default="",
                   help="Label for the y-axis (default: '')")

    args = p.parse_args()

    return args

if __name__ == "__main__":
    args = parse_args()

    if args.hw:
        if not args.file_path or not args.energy_file or not args.N or not args.L or not args.num_blocks:
            raise ValueError("Please provide --file-path, --energy-file, --num-spins, --lattice-sizes, and --num_blocks when using --hw.")
        if len(args.file_path) != len(args.energy_file) or len(args.file_path) != len(args.N) != len(args.N):
            raise ValueError("The number of --file-path, --energy-file and --num-spins must match.")
        if args.quantity is None:
            raise ValueError("Please specify the quantity to analyze using --quantity.")
        data = preform_histogram_reweighting(args)

        write_data_h5(args.h5, data)

    if args.plot_quantity:
        plot_quantity_vs_T(args)

    if args.fit_scaling: 
        scale_peaks(args)

    if args.plot_peak:
        plot_peak_scaling(args)

