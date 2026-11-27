"""Inti federated learning untuk aplikasi Streamlit FL-IDS.

Memakai komponen Flower yang sama dengan aplikasi @frengki/fl-ids:
- strategi agregasi resmi Flower (FedAvg, FedMedian, FedTrimmedAvg, Krum)
- model, pra-pemrosesan KronoDroid, pembagian data per cabang, dan serangan model poisoning yang sama

Bedanya, di sini setiap ronde dijalankan di dalam satu proses (tanpa Ray), supaya bisa
berjalan di Streamlit Community Cloud dan menampilkan hasil ronde demi ronde.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from flwr.common import Code, FitRes, Status, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server.strategy import FedAvg, FedMedian, FedTrimmedAvg, Krum
from torch.utils.data import DataLoader, TensorDataset

HERE = Path(__file__).resolve().parent
DATASET_FILE = HERE / "kronodroid-2021-real-v1.parquet"

# Kolom yang tidak boleh dipakai sebagai fitur: identitas aplikasi, tanggal,
# dan hasil pemindaian antivirus (membocorkan label).
DROP_COLUMNS = [
    "Package", "sha256", "EarliestModDate", "HighestModDate",
    "MalFamily", "Scanners", "Detection_Ratio", "TimesSubmitted",
]
CLASS_NAMES = ["Benign", "Malware"]

STRATEGIES = {
    "fedavg": "FedAvg",
    "fedmedian": "FedMedian",
    "trimmedavg": "TrimmedAvg",
    "krum": "Krum",
}

torch.set_num_threads(max(1, min(4, torch.get_num_threads())))


# ---------------------------------------------------------------- data
def dirichlet_partition(y, n_clients, alpha, seed=42):
    """Bagi indeks data ke cabang dengan distribusi Dirichlet (non-IID)."""
    rng = np.random.default_rng(seed)
    parts = [[] for _ in range(n_clients)]
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        props = rng.dirichlet([alpha] * n_clients)
        cuts = (np.cumsum(props) * len(idx)).astype(int)[:-1]
        for i, chunk in enumerate(np.split(idx, cuts)):
            parts[i].extend(chunk.tolist())
    return [np.array(rng.permutation(p), dtype=np.int64) for p in parts]


def load_kronodroid(path=DATASET_FILE, n_clients=5, alpha=1.0, test_size=0.15, seed=42):
    """Muat KronoDroid, buang kolom bocor, log1p + standardisasi, bagi ke cabang."""
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    df = pd.read_parquet(path)
    y = df["Malware"].astype(np.int64).to_numpy()
    feats = df.drop(columns=[c for c in DROP_COLUMNS + ["Malware"] if c in df.columns])
    feats = feats.apply(pd.to_numeric, errors="coerce").fillna(0)
    X = np.log1p(feats.clip(lower=0).to_numpy(dtype=np.float64)).astype(np.float32)

    X_rest, X_test, y_rest, y_test = train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)
    scaler = StandardScaler().fit(X_rest)
    X_rest = scaler.transform(X_rest).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)

    clients = []
    for idx in dirichlet_partition(y_rest, n_clients, alpha, seed):
        Xi, yi = X_rest[idx], y_rest[idx]
        n_val = max(1, int(0.2 * len(yi)))
        clients.append({
            "X_train": Xi[n_val:], "y_train": yi[n_val:],
            "n": int(len(yi)), "malware": int(yi.sum()),
        })
    return {
        "clients": clients,
        "X_test": X_test, "y_test": y_test,
        "n_total": int(len(y)), "n_malware": int(y.sum()), "n_benign": int((y == 0).sum()),
        "num_features": int(X.shape[1]), "feature_names": list(feats.columns),
        "dropped": [c for c in DROP_COLUMNS if c in df.columns],
    }


# ---------------------------------------------------------------- model
class IDSNet(nn.Module):
    """MLP: 297 fitur -> 128 -> 64 -> 2 (Benign / Malware)."""

    def __init__(self, in_features, num_classes=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def get_weights(model):
    return [v.cpu().numpy().copy() for v in model.state_dict().values()]


def set_weights(model, weights):
    keys = model.state_dict().keys()
    model.load_state_dict({k: torch.tensor(w) for k, w in zip(keys, weights)}, strict=True)


def train(model, X, y, epochs, lr, batch_size=256, seed=0):
    g = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(y)), batch_size=batch_size, shuffle=True, generator=g)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(epochs):
        for xb, yb in loader:
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()


@torch.no_grad()
def evaluate(model, X, y):
    """Loss, akurasi, detection rate (malware tertangkap), false alarm (normal dianggap malware)."""
    model.eval()
    out = model(torch.from_numpy(X))
    yt = torch.from_numpy(y)
    loss = nn.functional.cross_entropy(out, yt).item()
    pred = out.argmax(1)
    mal, ben = yt == 1, yt == 0
    return {
        "loss": float(loss),
        "acc": float((pred == yt).float().mean()),
        "dr": float(((pred == 1) & mal).sum() / max(int(mal.sum()), 1)),
        "fa": float(((pred == 1) & ben).sum() / max(int(ben.sum()), 1)),
    }


# ---------------------------------------------------------------- Flower
def make_strategy(name, init_weights, malicious):
    common = dict(
        fraction_fit=1.0, fraction_evaluate=0.0,
        min_fit_clients=2, min_available_clients=2,
        initial_parameters=ndarrays_to_parameters(init_weights),
        fit_metrics_aggregation_fn=lambda metrics: {},
    )
    if name == "fedmedian":
        return FedMedian(**common)
    if name == "trimmedavg":
        return FedTrimmedAvg(beta=0.2, **common)
    if name == "krum":
        return Krum(num_malicious_clients=max(1, malicious), **common)
    return FedAvg(**common)


def run_federated(data, strategy="fedavg", malicious=0, rounds=10, local_epochs=2, lr=1e-3, boost=10.0, seed=42):
    """Jalankan federated learning ronde demi ronde. Menghasilkan (ronde, metrik, info) tiap ronde.

    Ronde 0 = model global awal (acak). Cabang dengan indeks < `malicious` melakukan
    model poisoning: mengirim w_global - boost * (w_lokal - w_global).
    """
    torch.manual_seed(seed)
    nf = data["num_features"]
    global_model = IDSNet(nf)
    weights = get_weights(global_model)
    strat = make_strategy(strategy, weights, malicious)
    Xt, yt = data["X_test"], data["y_test"]

    yield 0, evaluate(global_model, Xt, yt), {"poisoned": []}
    for rnd in range(1, rounds + 1):
        results = []
        for cid, c in enumerate(data["clients"]):
            local = IDSNet(nf)
            set_weights(local, weights)
            train(local, c["X_train"], c["y_train"], local_epochs, lr, seed=seed * 1000 + rnd * 10 + cid)
            w_local = get_weights(local)
            if cid < malicious:
                w_local = [g - boost * (w - g) for w, g in zip(w_local, weights)]
            fit_res = FitRes(
                status=Status(code=Code.OK, message="ok"),
                parameters=ndarrays_to_parameters(w_local),
                num_examples=len(c["y_train"]),
                metrics={"malicious": int(cid < malicious)},
            )
            results.append((None, fit_res))
        params, _ = strat.aggregate_fit(rnd, results, [])
        weights = parameters_to_ndarrays(params)
        set_weights(global_model, weights)
        yield rnd, evaluate(global_model, Xt, yt), {"poisoned": list(range(malicious))}
