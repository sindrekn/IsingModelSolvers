import json
import argparse
import numpy as np
import pandas as pd
import matplotlib.cm as cm
import matplotlib.pyplot as plt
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

    plot_metric(args, parameter_data, parameter_errors, temps, Tmean=args.t_c, Terr=None)




