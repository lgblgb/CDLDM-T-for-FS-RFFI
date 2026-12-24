"""ORACLE generation quality metrics for one trial (no training).

For each class c, choose m=min(n_real,n_gen) in each group independently
without replacement, and pair rows in sampled order. N is the number of
complex samples per waveform and b indexes the real-valued I and Q channels.
RMSE_c = sqrt(sum_{i,b,n} (real[i,b,n] - gen[i,b,n])**2 / (2*m*N)).
PSNR_c = 20*log10(max_{i,b,n}|real[i,b,n]| / RMSE_c).
FSCS_c = dot(v_real,v_gen)/(norm(v_real)*norm(v_gen)), where each v is the
flattened FFT magnitude of its complex I+jQ batch.
FD_c = ||mu_r-mu_g||_2**2 + tr(C_r+C_g-2*sqrt(sqrt(C_r)@C_g@sqrt(C_r))).
Means and sample covariances use one PCA basis fitted to the combined batches.

For a fixed independently trained evaluator h, let u(x) be the unit-L2
128-dimensional penultimate feature, G_c generated signals, S_c same-class
training supports, and R_c held-out same-class real reference signals.
LF = (100/C)*sum_c mean_{g in G_c} 1[h(g)==c].
d_c(x) = min_{s in S_c} ||u(x)-u(s)||_2.
NNR = mean_{pooled generated} d_c(g) / mean_{pooled real reference} d_c(r).
D(A) = 2/(|A|*(|A|-1))*sum_{i<j} ||u(a_i)-u(a_j)||_2.
DR = (1/C)*sum_c D(G_c)/D(R_c).

Requires numpy, scipy, scikit-learn. See --help, --self-test.
"""
import argparse
import json
import numpy as np
from scipy.spatial.distance import cdist, pdist
from sklearn.decomposition import PCA
from config import PCA_DIM


def _iq(a, name):
    a = np.asarray(a)
    if a.ndim != 3 or a.shape[1] != 2 or a.shape[2] == 0 or np.iscomplexobj(a):
        raise ValueError(f"{name} must be real with shape (batch, 2, N)")
    a = a.astype(np.float64)
    if not np.isfinite(a).all():
        raise ValueError(f"{name} has nonfinite samples")
    return a


def _labels(a, n, name):
    a = np.asarray(a)
    if a.shape != (n,) or a.dtype.kind not in "iu":
        raise ValueError(f"{name} must be a one-dimensional integer array of length {n}")
    return a


def _groups(*labels):
    groups = np.unique(labels[0])
    if len(groups) == 0 or any(not np.array_equal(groups, np.unique(x)) for x in labels[1:]):
        raise ValueError("Every compared set must contain the same nonempty class set")
    return groups


def _sqrt_psd(x):
    x = (x + x.T) * 0.5
    w, q = np.linalg.eigh(x)
    return (q * np.sqrt(np.maximum(w, 0))) @ q.T


def _fd(x, y, pca_dim):
    if min(len(x), len(y)) < 2 or not 1 <= pca_dim <= min(len(x) + len(y), x.shape[1]):
        raise ValueError("FD requires >=2 waveforms per set and PCA dimension <= min(2m, 2N)")
    z = PCA(n_components=pca_dim, svd_solver="full").fit_transform(np.vstack((x, y)))
    r, g = z[:len(x)], z[len(x):]
    delta = r.mean(axis=0) - g.mean(axis=0)
    cr = np.atleast_2d(np.cov(r, rowvar=False, ddof=1))
    cg = np.atleast_2d(np.cov(g, rowvar=False, ddof=1))
    sr = _sqrt_psd(cr)
    return float(max(0, delta @ delta + np.trace(cr + cg - 2*_sqrt_psd(sr @ cg @ sr))))


def signal_metrics(real_iq, real_labels, generated_iq, generated_labels, *, seed, pca_dim=PCA_DIM):
    """Return classwise four metrics; RNG seed and PCA dimension are explicit."""
    real_iq, generated_iq = _iq(real_iq, "real_iq"), _iq(generated_iq, "generated_iq")
    if real_iq.shape[2] != generated_iq.shape[2]:
        raise ValueError("Waveform lengths differ")
    real_labels = _labels(real_labels, len(real_iq), "real_labels")
    generated_labels = _labels(generated_labels, len(generated_iq), "generated_labels")
    rng = np.random.RandomState(seed)
    out = {}
    for c in _groups(real_labels, generated_labels):
        ri, gi = np.flatnonzero(real_labels == c), np.flatnonzero(generated_labels == c)
        m = min(len(ri), len(gi))
        r = real_iq[rng.choice(ri, m, replace=False)]
        g = generated_iq[rng.choice(gi, m, replace=False)]
        rmse = float(np.sqrt(np.mean((r-g)**2)))
        peak = float(np.max(np.abs(r)))
        psnr = None if peak == 0 else (float("inf") if rmse == 0 else float(20*np.log10(peak/rmse)))
        vr = np.abs(np.fft.fft(r[:, 0] + 1j*r[:, 1], axis=-1)).ravel()
        vg = np.abs(np.fft.fft(g[:, 0] + 1j*g[:, 1], axis=-1)).ravel()
        dn = np.linalg.norm(vr)*np.linalg.norm(vg)
        fscs = float(np.clip((vr @ vg)/dn, 0, 1)) if dn > 0 else None
        out[int(c)] = dict(RMSE=rmse, PSNR=psnr, FSCS=fscs, FD=_fd(r.reshape(m, -1), g.reshape(m, -1), pca_dim))
    return out


def device_average(results):
    return {key: (float(np.mean([row[key] for row in results.values()]))
                  if all(row[key] is not None for row in results.values()) else None)
            for key in ('RMSE', 'PSNR', 'FSCS', 'FD')}


def _unit_features(a, name):
    a = np.asarray(a)
    if np.iscomplexobj(a):
        raise ValueError(f"{name} must be real")
    a = a.astype(np.float64)
    if a.ndim != 2 or a.shape[1] != 128 or not np.isfinite(a).all():
        raise ValueError(f"{name} must have finite shape (batch, 128)")
    lengths = np.linalg.norm(a, axis=1, keepdims=True)
    if np.any(lengths <= 1e-12):
        raise ValueError(f"{name} has a zero or near-zero feature norm")
    return a/lengths


def _nearest(a, s, batch_size=256):
    return np.concatenate([cdist(a[i:i+batch_size], s).min(axis=1)
                           for i in range(0, len(a), batch_size)])


def _pair_mean(a, batch_size=256):
    if len(a) < 2:
        raise ValueError("Diversity Ratio requires at least two samples per class and group")
    total = 0.0
    for i in range(0, len(a), batch_size):
        block = a[i:i+batch_size]
        total += float(pdist(block).sum())
        for j in range(i+batch_size, len(a), batch_size):
            total += float(cdist(block, a[j:j+batch_size]).sum())
    return total / (len(a)*(len(a)-1)/2)


def feature_metrics(generated_features, generated_labels, predicted_labels,
                    support_features, support_labels, reference_features, reference_labels):
    """Consume features/predictions exported from the same frozen evaluator."""
    g = _unit_features(generated_features, "generated_features")
    r = _unit_features(reference_features, "reference_features")
    s = _unit_features(support_features, "support_features")
    gy = _labels(generated_labels, len(g), "generated_labels")
    ry = _labels(reference_labels, len(r), "reference_labels")
    sy = _labels(support_labels, len(s), "support_labels")
    p = _labels(predicted_labels, len(g), "predicted_labels")
    classes = _groups(gy, ry, sy)
    fidelity, diversity = [], []
    gd = rd = 0.0
    for c in classes:
        gc, rc, sc = g[gy == c], r[ry == c], s[sy == c]
        fidelity.append(float(np.mean(p[gy == c] == c)))
        gd += _nearest(gc, sc).sum()
        rd += _nearest(rc, sc).sum()
        dr = _pair_mean(rc)
        if dr <= 1e-12:
            raise ValueError(f"Zero within-device real-reference dispersion for class {c}")
        diversity.append(_pair_mean(gc) / dr)
    mean_real_distance = rd / len(r)
    if mean_real_distance <= 1e-12:
        raise ValueError("Pooled real-reference nearest-neighbor distance is zero")
    return {"Label Fidelity": 100*float(np.mean(fidelity)),
            "NN Ratio": float((gd/len(g))/mean_real_distance),
            "Diversity Ratio": float(np.mean(diversity))}



def summarize_runs(trials):
    """Summarize LF/NNR/DR over already evaluated independent trial records.

    Each entry is one dictionary returned by feature_metrics(). No SD is
    reported for a single trial. Pairing/independence comes from trial design.
    """
    trials = list(trials)
    if not trials:
        raise ValueError("No trial records")
    keys = ("Label Fidelity", "NN Ratio", "Diversity Ratio")
    a = np.asarray([[row[k] for k in keys] for row in trials], dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite trial statistic")
    return {k: {"n": len(a), "mean": float(a[:, i].mean()),
                "sample_sd": float(a[:, i].std(ddof=1)) if len(a)>1 else None}
            for i,k in enumerate(keys)}


def self_test():
    # Synthetic inputs, not measurement data. Both batches are the same set;
    # one may be randomly ordered differently from the other.
    real = np.array([[[1, 3], [0, 0]], [[1, 3], [0, 0]]], dtype=float)
    gen = 2*real
    labels = np.zeros(2, dtype=np.int64)
    result = signal_metrics(real, labels, gen, labels, seed=42, pca_dim=1)[0]
    np.testing.assert_allclose([result[k] for k in ("RMSE", "PSNR", "FSCS", "FD")],
                               [np.sqrt(2.5), 20*np.log10(3/np.sqrt(2.5)), 1, 10], atol=1e-7)
    features = np.eye(128, dtype=float)[:2]
    result = feature_metrics(features, labels, labels, features[:1], labels[:1],
                             features, labels)
    np.testing.assert_allclose(list(result.values()), [100, 1, 1])
    assert summarize_runs([result])["Label Fidelity"]["sample_sd"] is None
    print("All seven metric checks passed with synthetic inputs.")


def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, float) and np.isinf(x):
        return "Infinity" if x > 0 else "-Infinity"
    return x


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--signal-npz", help="Keys: real_iq, real_labels, generated_iq, generated_labels")
    p.add_argument("--feature-npz", help="Keys: generated_features, generated_labels, predicted_labels, support_features, support_labels, reference_features, reference_labels")
    p.add_argument("--seed", type=int, help="Seed for waveform diagnostic permutations")
    p.add_argument("--pca-dim", type=int, default=PCA_DIM, help="Components per device (paper: 10)")
    p.add_argument("--self-test", action="store_true", help="Exercise all seven metrics on synthetic arrays only")
    args = p.parse_args(argv)
    if args.self_test:
        self_test()
        return
    if not (args.signal_npz or args.feature_npz):
        p.error("provide --signal-npz, --feature-npz or --self-test")
    out = {}
    if args.signal_npz:
        if args.seed is None:
            p.error("--signal-npz requires --seed")
        with np.load(args.signal_npz, allow_pickle=False) as data:
            keys = "real_iq real_labels generated_iq generated_labels".split()
            out["signal_metrics_by_class"] = signal_metrics(
                *(data[k] for k in keys), seed=args.seed, pca_dim=args.pca_dim)
        out["signal_metrics_device_mean"] = device_average(out["signal_metrics_by_class"])
    if args.feature_npz:
        with np.load(args.feature_npz, allow_pickle=False) as data:
            keys = "generated_features generated_labels predicted_labels support_features support_labels reference_features reference_labels".split()
            out["device_metrics"] = feature_metrics(*(data[k] for k in keys))
    print(json.dumps(_jsonable(out), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

