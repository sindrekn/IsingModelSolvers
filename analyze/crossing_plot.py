import dos
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib.cm as cm
import matplotlib.pyplot as plt
from scipy.interpolate import PchipInterpolator
from matplotlib.ticker import FormatStrFormatter
from latqcdtools.statistics.jackknife import jackknife


def ReLU(x):
    return np.maximum(0, x)

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def simple_model(m, w1, b1, w2, b2):
    m = np.abs(np.asarray(m))
    h = ReLU(m * w1 + b1)
    return sigmoid(h * w2 + b2)

def get_metric(name, N, T=None):
    metrics = {
        "direct":         lambda O: O[1],
        "susceptibility": lambda O: (O[2] - O[1]**2) * N / T,
        "specific_heat":  lambda O: (O[2] - O[1]**2) / (N * T**2),
        "binder":         lambda O: 1 - O[4] / (3 * O[2]**2),
    }
    return metrics[name]

def make_stat(name, N, T):
    metric = get_metric(name, N, T)
    def stat(x):
        x = np.asarray(x)                        # 1D: samples at one temperature
        O = [np.mean(x**k) for k in range(5)]    # O[k] = <x^k>
        return metric(O)
    return stat

def _prepare(T, U, window):
    T = np.asarray(T, dtype=float)
    U = np.asarray(U, dtype=float)
    mask = (T >= window[0]) & (T <= window[1]) & np.isfinite(T) & np.isfinite(U)
    T, U = T[mask], U[mask]
    order = np.argsort(T)
    T, U = T[order], U[order]
    if np.any(np.diff(T) <= 0):
        raise ValueError("Temperatures must be unique.")
    return T, U

def crossing_point(T1, U1, T2, U2, window, target=None, n_grid=None):
    """
    Crossing of two curves sampled on different temperature grids.
    Each curve is PCHIP-interpolated separately, both are evaluated on a
    common grid in the overlap of their data ranges (within `window`),
    and the roots of the difference are found.
    Returns the crossing temperature or np.nan if none is found.
    """
    T1w, U1w = _prepare(T1, U1, window)
    T2w, U2w = _prepare(T2, U2, window)

    if len(T1w) < 2 or len(T2w) < 2:
        return np.nan

    # Overlap of the two data ranges (no extrapolation)
    lo = max(T1w.min(), T2w.min())
    hi = min(T1w.max(), T2w.max())
    if lo >= hi:
        return np.nan

    f1 = PchipInterpolator(T1w, U1w)
    f2 = PchipInterpolator(T2w, U2w)

    # Common grid: union of both original points inside the overlap,
    # optionally densified
    Tc = np.union1d(T1w, T2w)
    Tc = Tc[(Tc >= lo) & (Tc <= hi)]
    if n_grid is not None:
        Tc = np.union1d(Tc, np.linspace(lo, hi, n_grid))
    if len(Tc) < 2:
        return np.nan

    dU = f1(Tc) - f2(Tc)
    roots = PchipInterpolator(Tc, dU).roots(extrapolate=False)
    roots = roots[(roots >= lo) & (roots <= hi)]

    if len(roots) == 0:
        return np.nan

    if target is None:
        target = 0.5 * (window[0] + window[1])

    return roots[np.argmin(np.abs(roots - target))]

def jackknife_crossing(T1, th1, rep1, T2, th2, rep2, window):
    """
    Crossing temperature and jackknife error for two independent data sets.
    T: (n_T,) array of temperatures
    th1, th2: (n_T,) arrays of observables for the two data sets
    rep1, rep2: (n_bins, n_T) arrays of jackknife replicates for the two data sets
    window: (T_min, T_max) tuple for the fitting range
    deg: degree of the polynomial fit
    Returns the crossing temperature and its jackknife error.

    LLM-assisted
    ------------
    Tool: Claude (October 2026)
    Role: Generated the initial layout structure, which later was modified and 
    improved by the user
    """
    rep1 = np.asarray(rep1)
    rep2 = np.asarray(rep2)

    # Full-data crossing
    Tx = crossing_point(T1, th1, T2, th2, window)

    if not np.isfinite(Tx):
        raise ValueError("No valid crossing found for full datasets.")

    B1 = len(rep1)
    B2 = len(rep2)

    # Dataset 1: leave one block out
    c1 = np.array([
        crossing_point(T1, r, T2, th2, window, target=Tx)
        for r in rep1
    ])

    # Dataset 2: leave one block out
    c2 = np.array([
        crossing_point(T1, th1, T2, r, window, target=Tx)
        for r in rep2
    ])

    # Check for missing crossings
    if not np.all(np.isfinite(c1)):
        raise ValueError(
            f"Dataset 1: {np.sum(~np.isfinite(c1))}/{B1} "
            "jackknife replicates have no valid crossing."
        )

    if not np.all(np.isfinite(c2)):
        raise ValueError(
            f"Dataset 2: {np.sum(~np.isfinite(c2))}/{B2} "
            "jackknife replicates have no valid crossing."
        )

    # Independent jackknife variances
    var1 = (B1 - 1) * np.var(c1, ddof=0)
    var2 = (B2 - 1) * np.var(c2, ddof=0)

    Terr = np.sqrt(var1 + var2)

    return Tx, Terr

def plot_metric(args, parameter_data, parameter_error, temps, Tmean=None, Terr=None):
    """
    Plots a given metric (e.g., magnetization, susceptibility) against temperature 
    for different lattice sizes.

    Parameters:
    - args: Command-line arguments containing plot settings.
    - parameter_data: List of arrays containing the metric data for each lattice size.
    - parameter_error: List of arrays containing the error for each metric data point.
    - temps: Array of temperature values.
    - Tmean: Optional vertical line for the theoretical or estimated critical temperature.
    - Terr: Optional error in the estimated critical temperature for a shaded region.

    LLM-assisted
    ------------
    Tool: Claude (October 2026)
    Role: Helped with the aesthetics of the plot.    
    """
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, ax = plt.subplots(figsize=(4.2, 2.8), dpi=300)
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))

    colors = cm.viridis(np.linspace(0, 0.7, len(args.L)))
    markers = ["o", "s", "^", "D", "v", "P", "X", "*"]

    for i, L in enumerate(args.L):
        ax.errorbar(
            temps[i], parameter_data[i], yerr=parameter_error[i],
            linestyle="-", marker=markers[i], markersize=3,
            markerfacecolor="white", markeredgecolor=colors[i], markeredgewidth=1.2,
            lw=1.4, color=colors[i], label=f"$L = {L}$",
            capsize=3, capthick=1.2, elinewidth=1.2, zorder=3,
        )

    if Tmean is not None and Terr is not None:
        label_=fr"$T^* = {Tmean:.5f} \pm {Terr:.5f}$"
    elif Tmean is not None:
        label_=fr"$T^* = {Tmean:.5f}$"

    if Tmean is not None:
        ax.axvline(
            Tmean,
            color="#d62728",
            linestyle="--",
            linewidth=1.5,
            alpha=0.85,
            # label=label_,
            zorder=2,
        )
    if Tmean is not None and Terr is not None:
        ax.fill_between(
            [Tmean - Terr, Tmean + Terr],
            ax.get_ylim()[0], ax.get_ylim()[1],
            color="#d62728",
            alpha=0.2,
            zorder=2,
        )
    # print("Biggest err: ")
    # for i, L in enumerate(args.L):
    #     print(f"L {L}: {max(parameter_error[i])}")

    # Labels and Aesthetics
    ax.set_xlabel(args.xlabel, fontsize=12, labelpad=8)
    ax.set_ylabel(args.ylabel if args.ylabel is not None else args.metric, fontsize=12, labelpad=8)

    ax.grid(True, linestyle=":", alpha=0.6)
    ax.tick_params(axis="both", which="major", labelsize=10)
    ax.legend(frameon=False, fontsize=10)

    if args.title is not None:
        ax.set_title(args.title, fontsize=14, pad=10)
    if args.xlim is not None:
        ax.set_xlim(args.xlim)
    if args.ylim is not None:
        ax.set_ylim(args.ylim)

    plt.tight_layout()
    plt.savefig(args.save_path + ".pdf", bbox_inches="tight")
    if args.show:
        plt.show()

def parse_args():
    p = argparse.ArgumentParser(
        description="Plot a metric vs temperature for given lattice sizes and solver."
    )
    p.add_argument("--show", action="store_true",
                   help="Display the plot")
    p.add_argument("--skip", action="store_true",
                   help="Skip the first line of parameter data")

    # Required inputs
    p.add_argument("-f", "--file-path", nargs="+", required=True,
                   help="CSV file(s) with data, one per lattice size")
    p.add_argument("-L", "--lattice-sizes", dest="L", type=int, nargs="+", required=True,
                   help="Lattice sizes (e.g. 8 16 32 48)")
    p.add_argument("--op", dest="op", type=str, choices=["mag", "simple_ann"], default="mag",
                   help="Observable to plot: 'mag' for magnetization, 'simple_ann' for simple ANN order parameter")
    p.add_argument("-m", "--metric", required=True, 
                   help="Metric to plot (e.g. direct, binder, susceptibility)")
    
    # Output / analysis
    p.add_argument("-s", "--save-path", default="plot",
                   help="Path to save the plot")
    p.add_argument("--tc", dest="t_c", type=float,
                   help="Critical temperature for the Ising model")
    p.add_argument("--bins", dest="bins", type=int, default=20,
                   help="Number of bins for jackknife resampling")
    p.add_argument("--cw", type=float, nargs=2, metavar=("LO", "HI"),
                   help="T window around the Binder crossing, e.g. 2.2 2.35")

    # Parameters for simple ANN order parameter
    p.add_argument("--w1", type=float, nargs="+", default=[1.0],
                   help="Weights for the first layer of the simple ANN")
    p.add_argument("--b1", type=float, nargs="+", default=[0.0],
                   help="Biases for the first layer of the simple ANN")
    p.add_argument("--w2", type=float, nargs="+", default=[1.0],
                   help="Weights for the second layer of the simple ANN")
    p.add_argument("--b2", type=float, nargs="+", default=[0.0],
                   help="Biases for the second layer of the simple ANN")
    p.add_argument("--json-path", nargs="+",
                   help="Path to a JSON file containing the ANN parameters (overrides --w1, --b1, --w2, --b2)")

    # Optional plot aesthetics
    p.add_argument("--xlim", type=float, nargs=2, default=None,
                   help="X-axis limits (e.g. 2.0 2.5)")
    p.add_argument("--ylim", type=float, nargs=2, default=None,
                   help="Y-axis limits (e.g. 0.0 1.0)")
    p.add_argument("--xlabel", type=str, default="Temperature ($T$)", 
                   help="Label for the x-axis")
    p.add_argument("--ylabel", type=str, default=None,
                   help="Label for the y-axis (default: metric name)")
    p.add_argument("--title", type=str, default=None,
                   help="Title for the plot")
    # p.add_argument("--legend", type=str, default=None,
    #                help="Legend for the plot (default: lattice sizes)")
    
    args = p.parse_args()
    if not (len(args.file_path) == len(args.L)):
        p.error("--file-path and --lattice-sizes must have the same length")
    
    return args

if __name__ == "__main__":
    args = parse_args()

    parameter_data = []
    parameter_errors = []
    replicates = []
    temps = []

    for i, L in enumerate(args.L):

        file_path = args.file_path[i]

        df = pd.read_csv(file_path, index_col=0, header=None)
        temp = df.loc["temp"].values
        df = df.drop(index="temp")

        stat = get_metric(args.metric, args.L[i]**2, T=temp)

        if args.op == "simple_ann":
            if args.json_path is not None:
                with open(args.json_path[i], "r") as f:
                    ann_params = json.load(f)
                input_array = simple_model(df.values, ann_params["w1"], ann_params["b1"], ann_params["w2"], ann_params["b2"])
            else:
                input_array = simple_model(df.values, args.w1, args.b1, args.w2, args.b2)
        else:
            input_array = df.abs().to_numpy()

        if args.skip:
            input_array = input_array[:, 1:] 
            temp = temp[1:]

        N = L**2
        params, errs = [], []
        for j in range(input_array.shape[1]):
            stat = make_stat(args.metric, N, temp[j])
            p, e = jackknife(stat, input_array[:, j],
                                numb_blocks=args.bins, conf_axis=0)
            params.append(p)
            errs.append(e)


        parameter_data.append(np.array(params))
        parameter_errors.append(np.array(errs))
        temps.append(temp)

        res = jackknife_dos(E, m, temps, args.N,
                    num_bins=args.num_bins, num_blocks=args.num_blocks)

    plot_metric(args, parameter_data, parameter_errors, temps, Tmean=args.t_c, Terr=None)




