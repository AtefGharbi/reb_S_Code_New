"""Noise-augmented training data for the false-alarm remedy (R4.6, R5.5): the true plant uses per-window
efficiency U(0.92, 0.97), capacity error U(-5%, +5%) and 3% command-tracking error, while the residual is
computed, as in operation, from the commanded power with nominal parameters (eta = 0.95, nameplate capacity)
and truncated at the SoC bounds. Attacks, labels, padding and model are as in detector.py."""
import numpy as np, torch, torch.nn as nn
from detector import WINDOW, FEATS, NOISE_STD, _gen_benign_power_trace, TransformerDetector
from attacks import soc_spoofing_bias


def generate_dataset_aug(n_windows, rng, delta_range=(0.02, 0.10), dt=0.5):
    X = np.zeros((n_windows, WINDOW, FEATS), dtype=np.float32); y = np.zeros(n_windows, dtype=np.float32)
    n_steps = WINDOW + 1
    ev_pairs = [(50.0, 7.4), (62.0, 7.4), (75.0, 11.0), (62.0, 11.0)]
    bess_pairs = [(100.0, 50.0), (150.0, 75.0), (200.0, 100.0)]
    for n in range(n_windows):
        cap, p_max = ev_pairs[rng.integers(len(ev_pairs))] if rng.random() < 0.7 else bess_pairs[rng.integers(len(bess_pairs))]
        pch, pdis = _gen_benign_power_trace(n_steps, p_max, rng)
        ec, ed = rng.uniform(0.92, 0.97), rng.uniform(0.92, 0.97)
        capt = cap * (1 + rng.uniform(-0.05, 0.05))
        a_ch = np.clip(pch * (1 + rng.normal(0, 0.03, n_steps)), 0, p_max)
        a_dis = np.clip(pdis * (1 + rng.normal(0, 0.03, n_steps)), 0, p_max)
        true = np.zeros(n_steps); true[0] = rng.uniform(0.35, 0.65)
        for t in range(n_steps - 1):
            true[t + 1] = float(np.clip(true[t] + (ec * a_ch[t] - a_dis[t] / ed) * dt / capt, 0.0, 1.0))
        attacked = rng.random() < 0.5
        if attacked:
            dm = rng.uniform(*delta_range); dd = dm / rng.uniform(3, 6)
            onset = rng.integers(-WINDOW, WINDOW)
            active = np.zeros(n_steps, dtype=bool); active[max(onset, 0):] = True
            delta = soc_spoofing_bias(n_steps, dm, dd, active, rng)
        else:
            delta = np.zeros(n_steps)
        rep = true + delta + rng.normal(0, NOISE_STD, n_steps)
        res = np.zeros(n_steps)
        for t in range(1, n_steps):
            inc = (0.95 * pch[t - 1] - pdis[t - 1] / 0.95) * dt / cap
            pred = min(max(rep[t - 1] + inc, 0.0), 1.0)
            res[t] = rep[t] - pred
        X[n, :, 0] = rep[:WINDOW]; X[n, :, 1] = res[:WINDOW] * 10.0; X[n, :, 2] = res[:WINDOW] ** 2 * 100.0
        X[n, :, 3] = pch[:WINDOW] / p_max; X[n, :, 4] = pdis[:WINDOW] / p_max
        y[n] = 1.0 if attacked else 0.0
        if rng.random() < 0.25:
            v = int(rng.integers(5, WINDOW)); X[n, :WINDOW - v, :] = 0.0
    return X, y


def train_aug(seed=1, n_train=8000, epochs=45, batch_size=64):
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    Xtr, ytr = generate_dataset_aug(n_train, rng)
    Xt, yt = torch.tensor(Xtr), torch.tensor(ytr)
    m = TransformerDetector(); opt = torch.optim.Adam(m.parameters(), lr=2e-3); lf = nn.BCELoss()
    for ep in range(epochs):
        perm = torch.randperm(len(Xt)); m.train()
        for i in range(0, len(Xt), batch_size):
            idx = perm[i:i + batch_size]; opt.zero_grad(); l = lf(m(Xt[idx]), yt[idx]); l.backward(); opt.step()
    m.eval(); return m


if __name__ == "__main__":
    import time, json
    from detector import risk_scores
    t = time.time(); torch.set_num_threads(1)
    m = train_aug()
    torch.save(m.state_dict(), "trained_aug.pt")
    Xv, yv = generate_dataset_aug(3000, np.random.default_rng(502))
    s = risk_scores(m, Xv); best = (0.5, -1, 1)
    for th in np.linspace(0.01, 0.99, 197):
        p = s >= th; fpr = np.sum(p & (yv == 0)) / np.sum(yv == 0); rec = np.sum(p & (yv == 1)) / np.sum(yv == 1)
        if fpr <= 0.05 and rec > best[1]: best = (float(th), float(rec), float(fpr))
    json.dump(dict(aug_threshold=best[0], aug_val_recall=best[1], aug_val_fpr=best[2], train_s=time.time() - t), open("results/aug_calibration.json", "w"))
    print(best, time.time() - t)
