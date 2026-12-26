"""Out-of-distribution static detection benchmark (R2.2, R4.5). Same window generator as detector.py (and the
same 3,000-window size and seed 501 as the in-family test split), with the attack bias replaced by families not
seen in training. Reports AUROC/AUPRC (threshold-free) and recall/FPR at the frozen validation thresholds for the
Transformer, LSTM, noise-augmented Transformer, Isolation Forest, and CUSUM's calibrated operating point (alarm
anywhere in the window, as in Section VII-F). Also a benign-mismatch set (plant parameters/tracking error as in
detector_aug.py) for false-alarm rates only. Writes results/v21_ood_static.csv."""
import json, numpy as np, torch, pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, average_precision_score
import detector as D
from detector import TransformerDetector, LSTMDetector, risk_scores, WINDOW, FEATS, NOISE_STD, _gen_benign_power_trace
from attacks import soc_spoofing_bias
from cusum import CusumDetector
from detector_aug import generate_dataset_aug

CAL = json.load(open("calibration.json")); AUG = json.load(open("results/aug_calibration.json"))


def bias(kind, n, onset, rng):
    act = np.zeros(n, dtype=bool); act[max(onset, 0):] = True
    d = np.zeros(n); idx = np.where(act)[0]
    if kind == "in-family":
        dm = rng.uniform(.02, .10); return soc_spoofing_bias(n, dm, dm / rng.uniform(3, 6), act, rng)
    if kind == "slow ramp":
        dm = rng.uniform(.02, .10); r = dm / rng.uniform(10, 20); s = rng.choice([-1, 1])
        for k, t in enumerate(idx): d[t] = s * min(dm, (k + 1 + max(0, -onset)) * r)
        return d
    if kind == "fast ramp":
        dm = rng.uniform(.02, .10); r = dm / rng.uniform(1, 2); s = rng.choice([-1, 1])
        for k, t in enumerate(idx): d[t] = s * min(dm, (k + 1 + max(0, -onset)) * r)
        return d
    if kind == "abrupt step":
        d[idx] = rng.choice([-1, 1]) * rng.uniform(.02, .10); return d
    if kind == "sinusoid":
        dm = rng.uniform(.02, .10); P = rng.uniform(6, 24); ph = rng.uniform(0, 2 * np.pi)
        d[idx] = dm * np.sin(2 * np.pi * idx / P + ph); return d
    if kind == "pulses":
        dm = rng.uniform(.02, .10); s = rng.choice([-1, 1]); on = True; t = idx[0] if len(idx) else n
        while t < n:
            L = int(rng.integers(1, 4))
            if on: d[t:t + L] = s * dm
            on = not on; t += L
        return d
    if kind == "small bias 0.005-0.02":
        dm = rng.uniform(.005, .02); return soc_spoofing_bias(n, dm, dm / rng.uniform(3, 6), act, rng)
    if kind == "large bias 0.10-0.20":
        dm = rng.uniform(.10, .20); return soc_spoofing_bias(n, dm, dm / rng.uniform(3, 6), act, rng)
    raise ValueError(kind)


def gen(kind, N, rng, onset_rng=(-WINDOW, WINDOW)):
    X = np.zeros((N, WINDOW, FEATS), dtype=np.float32); y = np.zeros(N, dtype=np.float32)
    ev_pairs = [(50.0, 7.4), (62.0, 7.4), (75.0, 11.0), (62.0, 11.0)]; bess_pairs = [(100.0, 50.0), (150.0, 75.0), (200.0, 100.0)]
    n = WINDOW + 1
    for k in range(N):
        cap, p = ev_pairs[rng.integers(4)] if rng.random() < .7 else bess_pairs[rng.integers(3)]
        pch, pdis = _gen_benign_power_trace(n, p, rng)
        tru = np.zeros(n); tru[0] = rng.uniform(.35, .65)
        for t in range(n - 1): tru[t + 1] = float(np.clip(tru[t] + (.95 * pch[t] - pdis[t] / .95) * .5 / cap, 0, 1))
        att = rng.random() < .5
        dl = bias(kind, n, int(rng.integers(*onset_rng)), rng) if att else np.zeros(n)
        rep = tru + dl + rng.normal(0, NOISE_STD, n)
        res = np.diff(rep, prepend=rep[0]) - np.diff(tru, prepend=tru[0])
        X[k, :, 0] = rep[:WINDOW]; X[k, :, 1] = res[:WINDOW] * 10; X[k, :, 2] = res[:WINDOW] ** 2 * 100
        X[k, :, 3] = pch[:WINDOW] / p; X[k, :, 4] = pdis[:WINDOW] / p; y[k] = float(att)
        if rng.random() < .25:
            v = int(rng.integers(5, WINDOW)); X[k, :WINDOW - v, :] = 0
    return X, y


def cusum_pred(X):
    out = np.zeros(len(X))
    for n in range(len(X)):
        det = CusumDetector(CAL["cusum_k"], CAL["cusum_h"]); a = False
        for t in range(WINDOW):
            al, _ = det.update("a", float(X[n, t, 1] / 10.0)); a = a or al
        out[n] = float(a)
    return out


if __name__ == "__main__":
    torch.set_num_threads(2)
    tr = TransformerDetector(); tr.load_state_dict(torch.load("trained_detector.pt")); tr.eval()
    ls = LSTMDetector(); ls.load_state_dict(torch.load("trained_lstm.pt")); ls.eval()
    ag = TransformerDetector(); ag.load_state_dict(torch.load("trained_aug.pt")); ag.eval()
    Xtr, ytr = D.generate_dataset(4000, np.random.default_rng(500))
    iso = IsolationForest(n_estimators=200, contamination=0.15, random_state=0).fit(Xtr.reshape(len(Xtr), -1)[ytr == 0])
    thr = dict(Transformer=CAL["transformer_threshold"], LSTM=0.405, **{"Augmented Transformer": AUG["aug_threshold"]})
    rows = []
    fams = ["in-family", "slow ramp", "fast ramp", "abrupt step", "sinusoid", "pulses", "small bias 0.005-0.02", "large bias 0.10-0.20"]
    for f in fams:
        X, y = gen(f, 3000, np.random.default_rng(501))
        sc = dict(Transformer=risk_scores(tr, X), LSTM=risk_scores(ls, X), **{"Augmented Transformer": risk_scores(ag, X)})
        ir = -iso.score_samples(X.reshape(len(X), -1))
        for name, s in sc.items():
            p = s >= thr[name]
            rows.append(dict(family=f, detector=name, auroc=roc_auc_score(y, s), auprc=average_precision_score(y, s),
                             recall=p[y == 1].mean(), fpr=p[y == 0].mean()))
        rows.append(dict(family=f, detector="Isolation Forest", auroc=roc_auc_score(y, ir), auprc=average_precision_score(y, ir), recall=np.nan, fpr=np.nan))
        cp = cusum_pred(X)
        rows.append(dict(family=f, detector="CUSUM (operating point)", auroc=np.nan, auprc=np.nan, recall=cp[y == 1].mean(), fpr=cp[y == 0].mean()))
        print(f, flush=True)
    # benign plant mismatch: false alarms only (attacked half removed)
    Xm, ym = generate_dataset_aug(3000, np.random.default_rng(503))
    Xb = Xm[ym == 0]
    for name, m in [("Transformer", tr), ("LSTM", ls), ("Augmented Transformer", ag)]:
        rows.append(dict(family="benign, plant mismatch", detector=name, auroc=np.nan, auprc=np.nan, recall=np.nan,
                         fpr=(risk_scores(m, Xb) >= thr[name]).mean()))
    rows.append(dict(family="benign, plant mismatch", detector="CUSUM (operating point)", auroc=np.nan, auprc=np.nan, recall=np.nan, fpr=cusum_pred(Xb).mean()))
    # augmented-detector AUROC on its own distribution (mismatch + attacks)
    for name, m in [("Transformer", tr), ("LSTM", ls), ("Augmented Transformer", ag)]:
        s = risk_scores(m, Xm)
        rows.append(dict(family="in-family attacks, plant mismatch", detector=name, auroc=roc_auc_score(ym, s), auprc=average_precision_score(ym, s),
                         recall=(s >= thr[name])[ym == 1].mean(), fpr=(s >= thr[name])[ym == 0].mean()))
    pd.DataFrame(rows).to_csv("results/v21_ood_static.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string())
