#!/usr/bin/env python
# encoding: utf-8
"""
Plot observables from density-of-states HDF5 files produced by dos.py.
One file per lattice size; all are overlaid.

- Curves: reweighted from log g(E, M), jackknife band over the stored blocks.
- Points (optional): direct estimates from the raw CSV data at the simulated
  temperatures, with block-jackknife errors. Enabled by passing -f (and -e
  for dlnm / dU).
"""
import argparse
import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from scipy.special import logsumexp

QUANTITIES = ["susceptibility", "dlnm", "dU", "binder", "direct"]
NEEDS_ENERGY = {"dlnm", "dU"}
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]

YLABELS = {
    "susceptibility": r"$\chi$",
    "dlnm": r"$\partial_\beta \ln \langle |m|^i \rangle$",
    "dU": r"$\partial_\beta U$",
    "binder": r"$U_L$",
    "direct": r"$\langle |m| \rangle$",
}


# ----------------------------------------------------------------------------
# I/O
# ----------------------------------------------------------------------------
def load_dos(path):
    with h5py.File(path, "r") as f:
        data = {k: f[k][()] for k in ("logg", "jk_logg", "E_c", "m_c", "T_eval")}
        meta = dict(f.attrs)
    return data, meta


def load_raw(mag_file, energy_file=None, skip=False):
    """Raw samples: |m| per spin, total energy (or None), temperatures."""
    m = pd.read_csv(mag_file, index_col=0, header=None)
    temps = m.loc["temp"].to_numpy(dtype=float)
    m = np.abs(m.drop(index="temp").to_numpy(dtype=float))

    E = None
    if energy_file is not None:
        E = pd.read_csv(energy_file, index_col=0, header=None)
        E = E.drop(index="temp").to_numpy(dtype=float)
        if E.shape != m.shape:
            raise ValueError(f"Shape mismatch: energy {E.shape} vs lattice {m.shape}.")

    if skip:
        m, temps = m[:, 1:], temps[1:]
        E = None if E is None else E[:, 1:]
    return m, E, temps


# ----------------------------------------------------------------------------
# Observable formulas (shared by the curves and the points)
# ----------------------------------------------------------------------------
def _formula(quantity, mom, momE, N, T, i):
    """
    mom(k)  -> <|m|^k>
    momE(k) -> <E |m|^k>
    """
    if quantity == "direct":
        return mom(1)

    if quantity == "susceptibility":
        return (mom(2) - mom(1) ** 2) * N / T

    if quantity == "binder":
        return 1 - mom(4) / (3 * mom(2) ** 2)

    if quantity == "dlnm":
        return momE(0) - momE(i) / mom(i)

    if quantity == "dU":
        m, m2 = mom(i), mom(2 * i)
        me, m2e, e = momE(i), momE(2 * i), momE(0)
        dm = m * e - me
        dm2 = m2 * e - m2e
        return 2 * m2 * dm / (3 * m**3) - dm2 / (3 * m**2)

    raise ValueError(f"Unknown quantity: {quantity}")


# ----------------------------------------------------------------------------
# Curves: observables from log g(E, M)
# ----------------------------------------------------------------------------
def observable(quantity, logg, E_c, m_c, N, T, i=1):
    """
    Observable on the temperature grid T from log g(E, M).

    - logg: (n_E, n_M) log density of states (-inf for empty bins)
    - E_c: (n_E,) energy bin centers (total energy)
    - m_c: (n_M,) |m| bin centers (per spin)
    """
    be = (1.0 / T)[:, None]

    # W_k(E) = sum_M g(E, M) m^k, kept in log form
    def logW(k):
        with np.errstate(divide="ignore", invalid="ignore"):
            return logsumexp(logg, axis=1, b=m_c**k)

    # One common shift per temperature, so ratios of moments stay exact
    shift = (logW(0)[None, :] - be * E_c[None, :]).max(axis=1, keepdims=True)

    def w(k):
        return np.exp(logW(k)[None, :] - be * E_c[None, :] - shift)

    Z = w(0).sum(axis=1)

    def mom(k):
        return w(k).sum(axis=1) / Z

    def momE(k):
        return (w(k) @ E_c) / Z

    return _formula(quantity, mom, momE, N, T, i)


def jackknife_observable(quantity, data, N, i=1):
    """Curve and jackknife error from the full and leave-one-block-out log g."""
    E_c, m_c, T = data["E_c"], data["m_c"], data["T_eval"]
    obs = observable(quantity, data["logg"], E_c, m_c, N, T, i)

    jk = np.array([observable(quantity, g, E_c, m_c, N, T, i)
                   for g in data["jk_logg"]])
    nb = jk.shape[0]
    err = np.sqrt((nb - 1) / nb * ((jk - jk.mean(axis=0)) ** 2).sum(axis=0))
    return T, obs, err


# ----------------------------------------------------------------------------
# Points: direct estimates from raw samples with block jackknife
# ----------------------------------------------------------------------------
def _stat(quantity, m, E, N, T, i):
    """Observable from the samples at one temperature."""
    def mom(k):
        return np.mean(m**k)

    def momE(k):
        return np.mean(E * m**k)

    return _formula(quantity, mom, momE, N, T, i)


def jackknife_points(quantity, m, E, temps, N, num_blocks=20, i=1):
    """
    Observable at each simulated temperature with block-jackknife error.

    - m: (n_samples, n_temps) |m| per spin
    - E: (n_samples, n_temps) total energy (only needed for dlnm and dU)
    """
    n_samples, n_temps = m.shape
    if num_blocks < 2 or n_samples < num_blocks:
        raise ValueError("Not enough samples for jackknife resampling.")

    block_size = n_samples // num_blocks
    n = block_size * num_blocks
    blk = np.arange(n) // block_size
    f = (num_blocks - 1) / num_blocks

    vals, errs = np.empty(n_temps), np.empty(n_temps)
    for j, T in enumerate(temps):
        mj = m[:n, j]
        Ej = None if E is None else E[:n, j]

        vals[j] = _stat(quantity, mj, Ej, N, T, i)
        jk = np.array([
            _stat(quantity, mj[blk != b], None if Ej is None else Ej[blk != b], N, T, i)
            for b in range(num_blocks)
        ])
        errs[j] = np.sqrt(f * ((jk - jk.mean()) ** 2).sum())
    return temps, vals, errs


# ----------------------------------------------------------------------------
# Plotting
# ----------------------------------------------------------------------------
def plot(args):
    colors = cm.viridis(np.linspace(0, 0.7, len(args.h5_files)))
    quantities = args.quantities
    fig, axes = plt.subplots(1, len(quantities),
                             figsize=(6 * len(quantities), 5), squeeze=False)

    for a, path in enumerate(args.h5_files):
        data, meta = load_dos(path)
        N = int(meta["N"])
        label = args.labels[a] if args.labels else f"N={N}"

        raw = None
        if args.file_path:
            energy_file = args.energy_file[a] if args.energy_file else None
            raw = load_raw(args.file_path[a], energy_file, args.skip)

        for ax, q in zip(axes[0], quantities):
            T, obs, err = jackknife_observable(q, data, N, args.deriv_order)
            ax.plot(T, obs, color=colors[a], label=label)
            ax.fill_between(T, obs - err, obs + err, color=colors[a], alpha=0.4)

            print(f"{label}: max {q} = {obs.max():.4g} "
                  f"+/- {err[np.argmax(obs)]:.2g} at T = {T[np.argmax(obs)]:.4f}")

            if raw is not None:
                m, E, temps = raw
                Tp, vp, ep = jackknife_points(q, m, E, temps, N,
                                              args.num_blocks, args.deriv_order)
                ax.errorbar(Tp, vp, yerr=ep, fmt=MARKERS[a % len(MARKERS)],
                            markersize=3, markerfacecolor="white",
                            markeredgecolor=colors[a], markeredgewidth=1.2,
                            color=colors[a], capsize=3, capthick=1.2,
                            elinewidth=1.2, zorder=3)
                print(f"Error ratio: {max(ep) / max(err):.2g} (max point error / max curve error)")

    for ax, q in zip(axes[0], quantities):
        ax.set_xlabel("T")
        ax.set_ylabel(YLABELS[q])
        ax.grid(True)
        ax.legend()

    fig.tight_layout()
    if args.plot_path:
        fig.savefig(args.plot_path, dpi=300)
    else:
        plt.show()


def parse_args():
    p = argparse.ArgumentParser(description="Plot observables from DOS HDF5 files.")
    p.add_argument("h5_files", nargs="+", help="HDF5 file(s) from dos.py, one per lattice size")
    p.add_argument("--quantities", nargs="+", default=["susceptibility", "dlnm", "dU"],
                   choices=QUANTITIES,
                   help="Quantities to plot (default: susceptibility dlnm dU)")
    p.add_argument("--deriv-order", type=int, default=1,
                   help="Order of the moment for dlnm and dU (default: 1)")
    p.add_argument("--labels", nargs="+", default=None,
                   help="Legend labels, one per file (default: N=<num spins>)")
    p.add_argument("--plot-path", default=None,
                   help="Save the figure here instead of showing it")

    # Optional raw data for the points
    p.add_argument("-f", "--file-path", nargs="+", default=None,
                   help="Magnetization CSV(s), one per h5 file; enables the points")
    p.add_argument("-e", "--energy-file", nargs="+", default=None,
                   help="Energy CSV(s), one per h5 file (needed for dlnm and dU points)")
    p.add_argument("--skip", action="store_true",
                   help="Skip the first temperature column of the CSV files")
    p.add_argument("--num-blocks", type=int, default=20,
                   help="Jackknife blocks for the points (default: 20)")

    args = p.parse_args()
    n = len(args.h5_files)
    if args.labels and len(args.labels) != n:
        p.error("--labels must have one entry per HDF5 file.")
    if args.file_path and len(args.file_path) != n:
        p.error("--file-path must have one entry per HDF5 file.")
    if args.energy_file and len(args.energy_file) != n:
        p.error("--energy-file must have one entry per HDF5 file.")
    if args.energy_file and not args.file_path:
        p.error("--energy-file requires --file-path.")
    if args.file_path and not args.energy_file and NEEDS_ENERGY & set(args.quantities):
        p.error("dlnm and dU points need --energy-file.")
    return args


if __name__ == "__main__":
    plot(parse_args())