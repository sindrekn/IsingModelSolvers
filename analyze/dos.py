#!/usr/bin/env python
# encoding: utf-8
"""
Density of states g(E, M) from multi-histogram reweighting (WHAM) with
jackknife errors. Observables (susceptibility, Binder, ...) can then be
computed from the stored log g(E, M) afterwards.
"""
import argparse
import h5py
import numpy as np
import pandas as pd
from scipy.special import logsumexp


# ----------------------------------------------------------------------------
# WHAM on the energy marginal
# ----------------------------------------------------------------------------
def _wham_energy(H_E, E, beta, logZ0=None, max_iterations=1000, tol=1e-10):
    """
    Parameters:
    - H_E: (n_temps, n_E) counts
    - E: (n_E,) bin centers (all bins non-empty)
    - beta: (n_temps,) inverse temperatures
    - logZ0: initial guess for log Z (None -> zeros)

    Returns:
    - logZ: log partition function per temperature (logZ[0] = 0)
    - D: log of the WHAM denominator per energy bin
    - logH_tot: log of the total histogram per energy bin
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
# Density of states
# ----------------------------------------------------------------------------
def compute_dos(H, E_bins, temps, logZ0=None):
    """
    log g(E, M) from a joint histogram H of shape (n_temps, n_E, n_M).
    Bins with no counts get -inf. The normalisation is fixed by logZ[0] = 0,
    i.e. Z(T[0]) = 1, which keeps all jackknife samples on the same scale.
    """
    beta = 1.0 / temps
    E_c = 0.5 * (E_bins[:-1] + E_bins[1:])

    H_tot = H.sum(axis=0)                       # (n_E, n_M)
    valid = H_tot.sum(axis=1) > 0               # energy bins with any data

    logZ, D, _ = _wham_energy(H[:, valid].sum(axis=2), E_c[valid], beta, logZ0)

    logg = np.full(H_tot.shape, -np.inf)
    with np.errstate(divide="ignore"):
        logg[valid] = np.log(H_tot[valid]) - D[:, None]
    return logg, logZ


def jackknife_dos(E, m, temps, N, num_bins=80, num_blocks=20):
    """
    Parameters:
    - E: (n_samples, n_temps) total energies
    - m: (n_samples, n_temps) magnetization per spin
    - temps: (n_temps,)
    - N: number of spins

    Returns dict with E_bins, M_bins, logg, logg_err, jk_logg, logZ
    """
    M = np.abs(m * N)
    n_samples, n_temps = E.shape
    if num_blocks < 2 or n_samples < num_blocks:
        raise ValueError("Not enough samples for jackknife resampling.")

    block_size = n_samples // num_blocks
    n_samples = block_size * num_blocks
    E, M = E[:n_samples], M[:n_samples]

    E_bins = np.linspace(E.min(), E.max(), num_bins + 1)
    M_bins = np.linspace(M.min(), M.max(), num_bins + 1)
    iE = np.clip(np.digitize(E, E_bins) - 1, 0, num_bins - 1)
    iM = np.clip(np.digitize(M, M_bins) - 1, 0, num_bins - 1)

    t = np.arange(n_temps)[None, :]
    flat = (t * num_bins + iE) * num_bins + iM
    H = np.bincount(flat.ravel(), minlength=n_temps * num_bins**2
                    ).reshape(n_temps, num_bins, num_bins)

    blk = np.arange(n_samples) // block_size
    flat_b = ((blk[:, None] * n_temps + t) * num_bins + iE) * num_bins + iM
    Hb = np.bincount(flat_b.ravel(), minlength=num_blocks * n_temps * num_bins**2
                     ).reshape(num_blocks, n_temps, num_bins, num_bins)

    # Full-data estimate
    logg, logZ = compute_dos(H, E_bins, temps)

    # Leave-one-block-out estimates (warm-started from the full logZ)
    jk = np.empty((num_blocks, num_bins, num_bins))
    for b in range(num_blocks):
        jk[b], _ = compute_dos(H - Hb[b], E_bins, temps, logZ0=None)

    # Jackknife error, only where every sample (and the full estimate) is finite
    finite = np.isfinite(jk).all(axis=0) & np.isfinite(logg)
    jk_safe = np.where(finite[None], jk, 0.0)
    mean = jk_safe.mean(axis=0)
    f = (num_blocks - 1) / num_blocks
    err = np.sqrt(f * (((jk_safe - mean) ** 2) * finite[None]).sum(axis=0))
    err[~finite] = np.nan

    return dict(E_bins=E_bins, M_bins=M_bins, logg=logg, logg_err=err,
                jk_logg=jk, logZ=logZ)


# ----------------------------------------------------------------------------
# I/O
# ----------------------------------------------------------------------------
def load_data(energy_file, lattice_file, skip=False):
    E = pd.read_csv(energy_file, index_col=0, header=None)
    E = E.drop(index="temp").to_numpy(dtype=float)

    m = pd.read_csv(lattice_file, index_col=0, header=None)
    temps = m.loc["temp"].to_numpy(dtype=float)
    m = m.drop(index="temp").to_numpy(dtype=float)

    if skip:
        E, m, temps = E[:, 1:], m[:, 1:], temps[1:]
    return E, m, temps


def save_dos(path, res, temps, T_eval, N, num_blocks, num_bins, n_eval):
    E_bins, M_bins = res["E_bins"], res["M_bins"]
    with h5py.File(path, "w") as f:
        for k in ("logg", "logg_err", "logZ", "E_bins", "M_bins"):
            f.create_dataset(k, data=res[k], compression="gzip")
        f.create_dataset("E_c", data=0.5 * (E_bins[:-1] + E_bins[1:]))
        f.create_dataset("m_c", data=0.5 * (M_bins[:-1] + M_bins[1:]) / N)  # per spin
        f.create_dataset("temps", data=temps)
        f.create_dataset("T_eval", data=T_eval)
        f.create_dataset("jk_logg", data=res["jk_logg"], compression="gzip")
        f.attrs.update(N=N, num_blocks=num_blocks, num_bins=num_bins, n_eval=n_eval)


def load_dos(path):
    with h5py.File(path, "r") as f:
        data = {k: f[k][()] for k in f}
        meta = dict(f.attrs)
    return data, meta


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Density of states via WHAM + jackknife.")
    p.add_argument("-e", "--energy-file", required=True,
                   help="CSV with total energies (rows: samples, columns: temperatures)")
    p.add_argument("-f", "--file-path", required=True,
                   help="CSV with magnetization per spin (same layout, has the 'temp' row)")
    p.add_argument("-N", "--num-spins", dest="N", type=int, required=True,
                   help="Number of spins in the lattice")
    p.add_argument("-s", "--save-path", required=True, help="Output HDF5 file")
    p.add_argument("--num-blocks", type=int, default=20)
    p.add_argument("--num-bins", type=int, default=80)
    p.add_argument("--n-eval", type=int, default=10000,
                   help="Number of points in the stored T_eval grid for later reweighting")
    p.add_argument("--skip", action="store_true",
                   help="Skip the first temperature column in both files")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    E, m, temps = load_data(args.energy_file, args.file_path, args.skip)
    if E.shape != m.shape:
        raise ValueError(f"Shape mismatch: energy {E.shape} vs lattice {m.shape}.")

    res = jackknife_dos(E, m, temps, args.N,
                        num_bins=args.num_bins, num_blocks=args.num_blocks)

    T_eval = np.linspace(temps.min(), temps.max(), args.n_eval)
    save_dos(args.save_path, res, temps, T_eval, args.N,
             args.num_blocks, args.num_bins, args.n_eval)

    n_ok = np.isfinite(res["logg_err"]).sum()
    print(f"Saved log g(E, M) to {args.save_path} "
          f"({n_ok} / {res['logg'].size} bins with finite error)")