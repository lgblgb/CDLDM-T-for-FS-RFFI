"""Train a real-only RFF evaluator and export frozen 128-D features."""
from __future__ import annotations

import argparse
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

DEFAULT_SEED = 20260906
WIDTHS = (32, 64, 96, 128, 128)
FORMAT = "oracle-real-only-evaluator-v1"


def iq_array(array):
    array = np.asarray(array)
    if array.ndim == 2 and array.shape[1] == 1024 and np.iscomplexobj(array):
        array = np.stack((array.real, array.imag), axis=1)
    if array.ndim != 3 or array.shape[1:] != (2, 1024) or np.iscomplexobj(array):
        raise ValueError("Expected raw real (B, 2, 1024) or complex (B, 1024) I/Q.")
    array = np.ascontiguousarray(array, dtype=np.float32)
    if not len(array) or not np.isfinite(array).all():
        raise ValueError("IQ arrays must be non-empty and finite.")
    return array


def labels(array, n):
    array = np.asarray(array)
    if array.shape != (n,) or array.dtype.kind not in "iu":
        raise ValueError("Expected a matching one-dimensional integer label array.")
    return array.astype(np.int64, copy=False)


@dataclass
class Real:
    x: np.ndarray
    y: np.ndarray
    index: np.ndarray
    device: np.ndarray
    recording: np.ndarray

    @property
    def keys(self):
        return list(zip(self.device.tolist(), self.recording.tolist(), self.index.tolist()))


def read_real(path):
    with np.load(path, allow_pickle=False) as f:
        x = iq_array(f["x"])
        y = labels(f["y"], len(x))
        index = labels(f["index"], len(x))
        device = np.asarray(f["device"]).astype(str)
        recording = np.asarray(f["recording"]).astype(str)
        if recording.ndim == 0:
            recording = np.full(y.shape, recording.item())
    if device.shape != y.shape or recording.shape != y.shape:
        raise ValueError("Metadata arrays must identify every row.")
    if np.any(index < 0) or np.any(device == "") or np.any(recording == ""):
        raise ValueError("Recording, device, and nonnegative index metadata are required.")
    result = Real(x, y, index, device, recording)
    if len(set(result.keys)) != len(x):
        raise ValueError("Duplicate recording/device/index identifier.")
    return result


def split_real(pool: Real, support: Real, seed: int):
    expected = set(range(6))
    if set(pool.y.tolist()) != expected or set(support.y.tolist()) != expected:
        raise ValueError("ORACLE target labels must be integers 0..5, all represented.")
    if np.any(pool.index >= 1000):
        raise ValueError("Provide the P1 target pool only, indices 0..999.")
    def is_run1(recording):
        return all(value in {"1", "run1"} or "_run1." in value or value.endswith("_run1")
                   for value in recording.tolist())
    if not is_run1(pool.recording) or not is_run1(support.recording):
        raise ValueError("Target pool and support must both come from run1.")
    mapping = set(zip(pool.device.tolist(), pool.y.tolist()))
    if len(mapping) != 6 or len({device for device, _ in mapping}) != 6:
        raise ValueError("Pool device names and integer labels must map one-to-one.")
    lookup = dict(zip(pool.keys, range(len(pool.x))))
    for i, key in enumerate(support.keys):
        j = lookup.get(key)
        if j is None or pool.y[j] != support.y[i] or not np.array_equal(pool.x[j], support.x[i]):
            raise ValueError("Every support sample must match its declared pool row exactly.")
    rng = np.random.default_rng(seed)
    # Also exclude exact duplicates of support, regardless of segment index.
    digest = lambda row: hashlib.sha256(row.tobytes()).digest()
    seen = {digest(row) for row in support.x}
    available = [[] for _ in range(6)]
    for i in sorted(range(len(pool.x)), key=pool.keys.__getitem__):
        h = digest(pool.x[i])
        if h not in seen:
            available[pool.y[i]].append(i)
            seen.add(h)
    parts = [[], [], []]
    for c in range(6):
        rows = np.asarray(available[c], dtype=np.int64)[rng.permutation(len(available[c]))]
        n = len(rows)
        i, j = int(0.60*n), int(0.80*n)
        if i < 2 or j-i < 2 or n-j < 2:
            raise ValueError(f"Not enough distinct non-support waveforms for class {c}.")
        for out, group in zip(parts, (rows[:i], rows[i:j], rows[j:])):
            out.extend(group)
    return tuple(np.asarray(x, dtype=np.int64) for x in parts)


def signature(pool, support):
    h = hashlib.sha256()
    for obj in (pool, support):
        for a in (obj.x, obj.y, obj.index, obj.device, obj.recording):
            h.update(str(a.shape).encode())
            h.update(a.dtype.str.encode())
            h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


class IndependentEvaluator(nn.Module):
    def __init__(self, classes=6):
        super().__init__()
        blocks = []
        in_channels = 2
        for width in WIDTHS:
            blocks.extend((nn.Conv1d(in_channels, width, kernel_size=5, padding=2),
                           nn.BatchNorm1d(width), nn.ReLU(), nn.AvgPool1d(2)))
            in_channels = width
        self.encoder = nn.Sequential(*blocks, nn.AdaptiveAvgPool1d(8), nn.Flatten())
        self.penultimate = nn.Sequential(nn.Linear(128*8, 128), nn.ReLU())
        self.head = nn.Linear(128, classes)
        self.register_buffer("channel_mean", torch.zeros(1, 2, 1))
        self.register_buffer("channel_std", torch.ones(1, 2, 1))

    def forward(self, x):
        feature = self.penultimate(self.encoder((x-self.channel_mean)/self.channel_std))
        return self.head(feature), feature


def loader(x, y, batch_size, *, shuffle=False, seed=0):
    dataset = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(seed))


@torch.inference_mode()
def validation(model, data, device):
    model.eval()
    correct = np.zeros(6, dtype=np.int64)
    total = np.zeros(6, dtype=np.int64)
    loss = 0.0
    for xb, yb in data:
        score, _ = model(xb.to(device))
        loss += nn.functional.cross_entropy(score, yb.to(device), reduction="sum").item()
        yy = yb.numpy()
        predicted = score.argmax(1).cpu().numpy()
        total += np.bincount(yy, minlength=6)
        correct += np.bincount(yy[predicted == yy], minlength=6)
    if not np.all(total > 0):
        raise ValueError("Evaluator validation must contain all six devices.")
    return float(np.mean(correct / total)), loss / total.sum()


def new_file(path, suffix):
    path = Path(path)
    if path.suffix.lower() != suffix:
        raise ValueError(f"Output must end in {suffix}: {path}")
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def fit(args, pool, support, parts):
    if min(args.epochs, args.batch_size, args.patience) <= 0 or args.batch_size < 2:
        raise ValueError("Positive epochs/patience and batch size >= 2 required.")
    out = new_file(args.checkpoint, ".pt")
    train, val, _ = parts
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)
    model = IndependentEvaluator().to(device)
    x_train, y_train = pool.x[train], pool.y[train]
    mean = x_train.mean(axis=(0, 2), dtype=np.float64)
    sd = x_train.std(axis=(0, 2), dtype=np.float64)
    if not np.all(np.isfinite(sd) & (sd > 0)):
        raise ValueError("Training-only channel standard deviations must be positive.")
    model.channel_mean.copy_(torch.as_tensor(mean, device=device).view(1, 2, 1))
    model.channel_std.copy_(torch.as_tensor(sd, device=device).view(1, 2, 1))
    training = loader(x_train, y_train, args.batch_size, shuffle=True, seed=args.seed)
    validation_data = loader(pool.x[val], pool.y[val], args.batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    best, state, stale = (-math.inf, -math.inf), None, 0
    for epoch in range(args.epochs):
        model.train()
        for xb, yb in training:
            opt.zero_grad(set_to_none=True)
            score, _ = model(xb.to(device))
            loss = nn.functional.cross_entropy(score, yb.to(device))
            loss.backward()
            opt.step()
        schedule.step()
        a, l = validation(model, validation_data, device)
        if not math.isfinite(l):
            raise RuntimeError("Nonfinite evaluator validation loss.")
        if (a, -l) > best:
            best = (a, -l)
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if epoch + 1 >= 20 and stale >= args.patience:
            break
    # Produce user's explicit output only; no evaluation on reference/test here.
    with out.open("xb") as handle:
        torch.save({"format": FORMAT, "state": state, "seed": args.seed,
                    "signature": signature(pool, support)}, handle)


@torch.inference_mode()
def infer(model, x, device, batch):
    feature, predictions = [], []
    for i in range(0, len(x), batch):
        score, f = model(torch.from_numpy(x[i:i+batch]).to(device))
        # generation_metrics normalizes again to protect callers with external features.
        f = f.to(torch.float64)
        norm = torch.linalg.vector_norm(f, dim=1, keepdim=True)
        if not torch.isfinite(norm).all() or torch.any(norm <= 0):
            raise ValueError("Evaluator returned an invalid or zero-norm feature.")
        feature.append((f / norm).cpu().numpy())
        predictions.append(score.argmax(1).cpu().numpy())
    return np.concatenate(feature), np.concatenate(predictions)


def export(args, pool, support, parts):
    if args.batch_size <= 0:
        raise ValueError("Batch size must be positive.")
    out = new_file(args.out, ".npz")
    cp = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if (cp.get("format") != FORMAT or cp.get("seed") != args.seed
            or cp.get("signature") != signature(pool, support)):
        raise ValueError("The checkpoint does not match this evaluator split and support set.")
    with np.load(args.generated, allow_pickle=False) as f:
        if {"generated_iq", "generated_labels"} <= set(f.files):
            gx = iq_array(f["generated_iq"])
            gy = labels(f["generated_labels"], len(gx))
        elif {"x", "y"} <= set(f.files):
            gx = iq_array(f["x"])
            gy = labels(f["y"], len(gx))
        elif set(f.files) == {str(c) for c in range(6)}:
            batches = [iq_array(f[str(c)]) for c in range(6)]
            gx = np.concatenate(batches)
            gy = np.repeat(np.arange(6), [len(batch) for batch in batches])
        else:
            raise ValueError("Generated NPZ must contain generated_iq/generated_labels, x/y, or keys 0..5.")
    if args.generated_space == "support-minmax":
        lo, hi = float(support.x.min()), float(support.x.max())
        if not np.isfinite(hi-lo) or hi <= lo:
            raise ValueError("Invalid support extrema for inverse min-max transform.")
        gx = iq_array(gx * (hi-lo) + lo)
    if set(gy.tolist()) != set(range(6)):
        raise ValueError("Generated data must include all six intended device labels.")
    device = torch.device(args.device)
    model = IndependentEvaluator().to(device)
    model.load_state_dict(cp["state"], strict=True)
    model.eval().requires_grad_(False)
    reference = parts[2]
    gf, gp = infer(model, gx, device, args.batch_size)
    sf, _ = infer(model, support.x, device, args.batch_size)
    rf, _ = infer(model, pool.x[reference], device, args.batch_size)
    with out.open("xb") as handle:
        np.savez_compressed(handle, generated_features=gf, generated_labels=gy,
                            predicted_labels=gp, support_features=sf, support_labels=support.y,
                            reference_features=rf, reference_labels=pool.y[reference],
                            reference_recording=pool.recording[reference],
                            reference_index=pool.index[reference])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("split", "fit", "export"):
        p = sub.add_parser(name)
        p.add_argument("--pool", required=True)
        p.add_argument("--support", required=True)
        p.add_argument("--seed", type=int, default=DEFAULT_SEED)
        if name in ("fit", "export"):
            p.add_argument("--checkpoint", required=True)
            p.add_argument("--batch-size", type=int, default=256)
            p.add_argument("--device", default="cpu")
        if name in ("split", "export"):
            p.add_argument("--out", required=True)
        if name == "fit":
            p.add_argument("--epochs", type=int, default=60)
            p.add_argument("--patience", type=int, default=12)
        if name == "export":
            p.add_argument("--generated", required=True)
            p.add_argument("--generated-space", choices=("raw", "support-minmax"), default="raw")
    args = parser.parse_args(argv)
    pool, support = read_real(args.pool), read_real(args.support)
    parts = split_real(pool, support, args.seed)
    if args.command == "split":
        out = new_file(args.out, ".npz")
        with out.open("xb") as handle:
            np.savez_compressed(handle, **{
                f"{name}_{key}": getattr(pool, key)[part]
                for name, part in zip(("evaluator_fit", "evaluator_val", "real_reference"), parts)
                for key in ("device", "recording", "index", "y")
            })
    elif args.command == "fit":
        fit(args, pool, support, parts)
    else:
        export(args, pool, support, parts)


if __name__ == "__main__":
    main()

