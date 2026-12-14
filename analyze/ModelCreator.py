import os
import argparse
import numpy as np
import pandas as pd
import plot_metrics as pm
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import layers, callbacks
from scipy.optimize import minimize
import json

# =============================================================================
# UTILITY FUNCTION
# =============================================================================

def read_snapshots(path, num_spins):
    # Read snapshots from a binary file, yielding one snapshot at a time
    expected = (num_spins + 63) // 64

    with open(path, "rb") as f:
        while True:
            hdr = f.read(8)
            if not hdr:
                return
            if len(hdr) < 8:
                raise ValueError("Truncated header")
            n = int.from_bytes(hdr, "little")
            if n != expected:
                f.seek(n * 8, 1)
                continue
            state = np.fromfile(f, dtype="<u8", count=n)
            if state.size != n:
                raise ValueError("Truncated snapshot data")
            yield state

def unpack_spins(states, num_spins):
    # (n, words) uint64 -> (n, num_spins) float32 ±1; only called on small batches
    bits = np.unpackbits(states.view(np.uint8), axis=1, bitorder="little")[:, :num_spins]
    return bits.astype(np.float32) * 2 - 1

def load_packed(path, num_spins):
    chunks = list(read_snapshots(path, num_spins))
    if not chunks:
        return np.empty((0, (num_spins + 63) // 64), dtype="<u8")
    return np.stack(chunks)

def load_data(DATA_PATH, N_NODES, N_RUNS, TEMP_FILE):
    temps = pm.read_temperatures(TEMP_FILE)[1:]
    packed_by_temp = []
    for i in range(len(temps)):
        runs = [load_packed(os.path.join(DATA_PATH, f"temp_{i}/Snapshots_{r}.dat"), N_NODES)
                for r in range(N_RUNS)]
        packed_by_temp.append(np.concatenate(runs))
    return temps, packed_by_temp

# ---------- Batch generator ----------

class SpinSequence(keras.utils.Sequence):
    def __init__(self, packed, labels, idx, num_spins, batch_size=32, shuffle=False):
        super().__init__()
        self.packed, self.labels = packed, labels
        self.idx, self.n, self.bs, self.shuffle = idx.copy(), num_spins, batch_size, shuffle

    def __len__(self):
        return int(np.ceil(len(self.idx) / self.bs))

    def __getitem__(self, i):
        b = self.idx[i * self.bs:(i + 1) * self.bs]
        return unpack_spins(self.packed[b], self.n), self.labels[b]

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.idx)

# ---------- Training ----------

def create_and_train_model(temps, packed_by_temp, N_NODES, T_c):
    packed = np.concatenate(packed_by_temp)           # small: packed bits only
    labels = np.concatenate([np.full(len(p), t < T_c, dtype=np.float32)
                             for t, p in zip(temps, packed_by_temp)])

    idx = np.arange(len(packed))
    train_idx, test_idx = train_test_split(idx, test_size=0.20, random_state=50, stratify=labels)
    train_idx, val_idx = train_test_split(train_idx, test_size=0.10, random_state=50,
                                          stratify=labels[train_idx])

    train_seq = SpinSequence(packed, labels, train_idx, N_NODES, shuffle=True)
    val_seq   = SpinSequence(packed, labels, val_idx, N_NODES)
    test_seq  = SpinSequence(packed, labels, test_idx, N_NODES)


    model = keras.Sequential([
        keras.Input(shape=(N_NODES,)),
        layers.Dense(2, activation='relu', kernel_initializer='he_normal'),
        layers.Dense(1, activation='sigmoid'),
        ])

    model.compile(optimizer=keras.optimizers.Adam(5e-4),
                  loss='binary_crossentropy', metrics=['accuracy'])

    history = model.fit(
        train_seq, validation_data=val_seq, epochs=100,
        callbacks=[callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
                   callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3)],
        verbose=1,
    )
    test_loss, test_acc = model.evaluate(test_seq, verbose=0)
    print(f'Test Loss: {test_loss:.4f}  Test Accuracy: {test_acc:.4f}')
    return model, history

# ---------- Simple model ----------

def ReLU(x):
    return np.maximum(0, x)

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def simple_model(m, w1, b1, w2, b2):
    m = abs(m)
    h = ReLU(m @ w1 + b1)
    return sigmoid(h @ w2 + b2)

def simple_model_creator(mag_path, tc=None, n_hidden=1, n_restarts=20, seed=0):
    df = pd.read_csv(mag_path, index_col=0, header=None)
    temp = df.loc["temp"].values.astype(float)
    df = df.drop(index="temp").astype(float)

    if tc is None:
        tc = 2 / np.log(1 + np.sqrt(2))

    # One data point per (sample, temperature) entry
    n_rows, n_cols = df.shape
    X = np.abs(df.values.reshape(-1, 1))             # (N, 1)
    T = np.tile(temp, n_rows)                        # temperature of each entry
    y = (T < tc).astype(float)                       # 1 = ordered, 0 = disordered
    N, H = X.shape[0], n_hidden

    def unpack(p):
        w1 = p[:H].reshape(1, H)
        b1 = p[H:2*H]
        w2 = p[2*H:3*H]
        b2 = p[3*H]
        return w1, b1, w2, b2

    def loss_and_grad(p):
        w1, b1, w2, b2 = unpack(p)
        z1 = X @ w1 + b1                             # (N, H)
        h = ReLU(z1)
        z2 = h @ w2 + b2                             # (N,)

        # Numerically stable binary cross-entropy
        loss = np.mean(np.logaddexp(0, z2) - y * z2)

        dz2 = (sigmoid(z2) - y) / N
        dw2 = h.T @ dz2
        db2 = dz2.sum()
        dz1 = np.outer(dz2, w2) * (z1 > 0)
        dw1 = (X.T @ dz1).ravel()
        db1 = dz1.sum(axis=0)
        return loss, np.concatenate([dw1, db1, dw2, [db2]])

    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_restarts):
        p0 = np.concatenate([
            rng.normal(0, 1, H),                     # w1
            rng.uniform(0, 0.5, H),                  # b1 (positive: avoid dead ReLU)
            rng.normal(0, 1, H),                     # w2
            [rng.normal(0, 1)],                      # b2
        ])
        res = minimize(loss_and_grad, p0, jac=True, method="L-BFGS-B")
        if best is None or res.fun < best.fun:
            best = res

    w1, b1, w2, b2 = unpack(best.x)
    pred = simple_model(X, w1, b1, w2, b2) > 0.5
    acc = np.mean(pred == y.astype(bool))
    print(f"loss={best.fun:.4f}, accuracy={acc:.4f}")

    return {"w1": w1[0, 0], "b1": b1[0], "w2": w2[0], "b2": b2, "tc": tc, "accuracy": acc}


# ---------- Plot ----------

def get_metric(name, N, T):
    metrics = {
        "direct":         lambda M: M[1],
        "susceptibility": lambda M: (M[2] - M[1]**2) * N / T,
        "specific_heat":  lambda M: (M[2] - M[1]**2) / (N * T**2),
        "binder":         lambda M: 1 - M[4] / (3 * M[2]**2),
    }
    return metrics[name]

def block_jackknife(x, stat, n_blocks=20, return_replicates=False):
    """
    Returns the jackknife estimate of the statistic and its error.

    x: data of size (n_samples, n_T) 
    stat: function of moment dict -> (n_T,) array 
    (Ex of stat: stat = lambda M: 1.0 - M[4] / (3.0 * M[2]**2), 
    the Binder cumulant)
    
    LLM-assisted
    ------------
    Tool: Claude (October 2026)
    Role: Generated the block jackknife function 
    for computing statistics and errors from data.
    """
    n = (x.shape[0] // n_blocks) * n_blocks
    b = n // n_blocks
    x = x[:n]
    S = {k: (x**k).reshape(n_blocks, b, -1).sum(axis=1) for k in (1, 2, 4)}
    full = {k: S[k].sum(axis=0) / n for k in S}
    loo  = {k: (S[k].sum(axis=0) - S[k]) / (n - b) for k in S}
    theta, theta_i = stat(full), stat(loo)
    err = np.sqrt((n_blocks - 1) * np.var(theta_i, axis=0, ddof=0))
    if return_replicates:
        return theta, err, theta_i
    return theta, err

def plot_result(temps, N_NODES, T_c, bs=256, model=None, packed_by_temp=None, preds=None):
    import matplotlib.pyplot as plt
    if preds is None:
        preds = []
        for p in packed_by_temp:
            preds.append(np.concatenate([model.predict_on_batch(unpack_spins(p[j:j + bs], N_NODES))
                                    for j in range(0, len(p), bs)]).squeeze(-1))
        preds = np.array(preds).T
        print(preds.shape)

    mean, err = block_jackknife(preds, get_metric("direct", N_NODES, temps))
    print(len(mean))
    print(len(temps))

    plt.figure(figsize=(10, 6))
    plt.errorbar(temps, mean, yerr=err, marker='o', label='Mean prediction')
    plt.axvline(T_c, ls='--', color='k', label='$T_c$')
    plt.xlabel('Temperature')
    plt.ylabel('Mean P(ordered)')
    plt.legend()
    plt.show()

def model_pred(model, packed_by_temp, n_nodes, bs=256):
    preds = []
    for p in packed_by_temp:
        preds.append(np.concatenate([model.predict_on_batch(unpack_spins(p[j:j + bs], n_nodes))
                                for j in range(0, len(p), bs)]).squeeze(-1))
    return np.array(preds).T

# ---------- Main ----------
def parse_args(): 
    p = argparse.ArgumentParser(
        description="Train a neural network to predict the phase of an Ising model."
    )
    p.add_argument("--model-path", help="Directory to save and load the trained model (keras file).")
    p.add_argument("--data-path", default=None, help="Directory containing the training data (dat file).")
    p.add_argument("--temp-path", default=None, help="Path to the temperature index file (txt file).")
    p.add_argument("--pred-path", default=None, help="Path to the prediction data file (csv file).")
    p.add_argument("--mag-path", default=None, help="Path to the magnetization data file (csv file).")
    p.add_argument("--simple-model-path", default=None, help="Path to the simple model data file (csv file).")

    p.add_argument("--train", action="store_true", help="Flag to indicate training mode.")
    p.add_argument("--plot", action="store_true", help="Flag to indicate plotting mode.")
    p.add_argument("--pred", action="store_true", help="Flag to indicate prediction mode.")
    p.add_argument("--simple", action="store_true", help="Flag to indicate simple model mode.")

    p.add_argument("-L", type=int, default=64, help="Lattice size.")

    p.add_argument("--t-c", type=float, help="Critical temperature.")
    args = p.parse_args()

    return args

if __name__ == "__main__":
    args = parse_args()
    n_nodes = args.L**2

    if args.data_path is not None:
        if not os.path.exists(args.data_path):
            raise FileNotFoundError("Data path does not exist.")
        if not os.path.exists(args.temp_path):
            raise FileNotFoundError("Temperature index path does not exist.")
        temps, packed_by_temp = load_data(args.data_path, n_nodes, 1, args.temp_path)

    if args.simple:
        if not os.path.exists(args.mag_path):
            raise FileNotFoundError("Magnetization data path does not exist.")
        simple_model_params = simple_model_creator(args.mag_path, args.t_c)
        print("Simple model parameters:", simple_model_params)
        with open(args.simple_model_path, "w") as f:
            json.dump(simple_model_params, f, indent=4)

    if args.train:
        model, _ = create_and_train_model(temps, packed_by_temp, n_nodes, args.t_c)
        model.save(args.model_path)
    else:
        if args.model_path is not None:
            if not os.path.exists(args.model_path):
                raise FileNotFoundError("Model path does not exist.")
            model = keras.models.load_model(args.model_path)

    if args.pred: 
        preds = model_pred(model, packed_by_temp, n_nodes, bs=256)
        print(preds.shape)

        df = pd.DataFrame(
            np.vstack([temps, preds]),
            index=["temp"] + [f"snapshot_{i}" for i in range(len(preds))],
        )
        df.to_csv(args.pred_path, index=True, header=False)
        print("Predictions saved to: ", args.pred_path)

    if args.plot:
        if args.pred_path is None: 
            plot_result(temps, n_nodes, args.t_c, model=model, packed_by_temp=packed_by_temp)
        else: 
            df = pd.read_csv(args.pred_path, header=None, index_col=0)
            temps = df.loc["temp"].to_numpy()
            preds = df.drop(index="temp").to_numpy()

            plot_result(temps, n_nodes, args.t_c, preds=preds)

