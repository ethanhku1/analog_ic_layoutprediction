"""Report dataset splits and test RMSE, MAE and layout regret for the OSIRIS families."""

import argparse
from contextlib import ExitStack, chdir, redirect_stdout
import hashlib
from importlib.metadata import version
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import pandas as pd

import selection


ROOT = Path(__file__).resolve().parent
CACHE = Path(tempfile.gettempdir()) / "osiris-tables" / hashlib.sha256(str(ROOT).encode()).hexdigest()
SPLITS = ("train", "validation", "test")
TARGETS = ["pex_1", "pex_2", "pex_3"]
FAMILIES = {
    "miller_ota": "Miller OTA",
    "ahuja_ota": "Ahuja OTA",
    "five_transistors_ota": "Five-transistor OTA",
    "ota_ff": "OTA FF",
    "ota_lpf": "OTA LPF",
}
EXPERIMENTS = [
    ("Ridge", "ridge_pex.py", False),
    ("Ridge + geometry", "ridge_addgeom.py", True),
    ("RBF", "rbf.py", False),
    ("RBF + geometry", "rbf.py", True),
    ("Neural network", "smallneural.py", False),
    ("Neural network + geometry", "smallneural.py", True),
]


def load_family(family):
    raw = pd.read_csv(ROOT / f"{family}_features.csv")
    if set(raw["split"]) != set(SPLITS):
        raise ValueError(f"{family} needs train, validation and test labels for every row")
    for key in ("group_id", "circuit_instance"):
        if raw[key].isna().any() or raw.groupby(key)["split"].nunique().max() != 1:
            raise ValueError(f"{family} has a missing {key} or one spanning multiple splits")

    # Preserve the original order inside each split for the seeded neural network.
    parts = [raw[raw["split"] == split] for split in SPLITS]
    return pd.concat(parts, ignore_index=True)


def family_stats(raw):
    by_split = raw.groupby("split")
    return {
        "layouts": by_split.size().loc[list(SPLITS)].to_numpy(),
        "circuits": by_split["circuit_instance"].nunique().loc[list(SPLITS)].to_numpy(),
        "groups": by_split["group_id"].nunique().loc[list(SPLITS)].to_numpy(),
        "devices": raw.columns.str.startswith("device_").sum(),
        "geometry": raw.columns.str.startswith("geom_").sum(),
    }


def shared_rbf_fit(original_fit, targets):
    """Solve each kernel ridge grid point once for all three PEX columns."""
    from scipy.linalg.lapack import dposv
    from sklearn.metrics.pairwise import rbf_kernel

    datasets, fits = {}, {}
    kernel = kernel_key = None

    def fit(model, X, y, sample_weight=None):
        nonlocal kernel, kernel_key
        if (model.kernel != "rbf" or sample_weight is not None or np.ndim(model.alpha) != 0
                or not isinstance(X, np.ndarray) or np.ndim(y) != 1):
            return original_fit(model, X, y, sample_weight=sample_weight)
        Y = targets[:len(X)]
        col = next((j for j in range(3) if np.array_equal(y, Y[:, j])), None)
        if col is None:
            return original_fit(model, X, y)

        key = (X.shape, X.dtype, hashlib.sha256(X.tobytes()).digest())
        if key not in datasets:
            # Repeated inputs contribute their mean target with their full row count.
            features, inv, counts = np.unique(X, axis=0, return_inverse=True, return_counts=True)
            sums = np.zeros((len(features), 3))
            np.add.at(sums, inv, Y)
            datasets[key] = features, sums / counts[:, None], counts
        features, means, counts = datasets[key]
        params = (key, model.gamma, model.alpha)
        if params not in fits:
            if kernel_key != (key, model.gamma):
                kernel = None  # Release the preceding large matrix before building the next.
                kernel = rbf_kernel(features, gamma=model.gamma)
                kernel_key = (key, model.gamma)
            # Weighted kernel ridge solves (K + alpha * diag(1/count)) b = mean(y).
            kernel.flat[::len(features) + 1] = 1 + model.alpha / counts
            factor, coef, info = dposv(kernel.T.copy(order="F"), means, overwrite_a=True)
            del factor
            if info:
                raise np.linalg.LinAlgError(f"Kernel ridge solve failed (LAPACK info {info})")
            fits[params] = coef
        model.X_fit_ = features
        model.n_features_in_ = X.shape[1]
        model.dual_coef_ = fits[params][:, col]
        return model

    return fit


def scores(actual, predicted, groups):
    if predicted.shape != actual.shape or not np.isfinite(predicted).all():
        raise ValueError("Expected one finite prediction per test layout and PEX column")
    error = predicted - actual
    gaps = [[selection.regret(actual[i, j], predicted[i, j]) for j in range(3)] for i in groups]
    return np.array([np.sqrt(np.mean(error**2, axis=0)),
                     np.mean(np.abs(error), axis=0), np.mean(gaps, axis=0)])


def run_experiment(raw, filename, geometry):
    """Run the saved model with this family's split boundaries, without editing its file."""
    from sklearn.kernel_ridge import KernelRidge

    train_end = int((raw["split"] == "train").sum())
    test_start = int((raw["split"] != "test").sum())
    targets = raw[TARGETS].to_numpy(dtype=float)
    test = targets[test_start:]
    # LPF has several different circuits with the same finger signature.
    groups = list(raw.iloc[test_start:].groupby("circuit_instance").indices.values())
    predictions = []

    def capture_prediction(frame, actual, predicted):
        # The first three calls are PEX 1/2/3. Ridge also prints a zero-score baseline.
        if len(predictions) < 3:
            if not np.array_equal(actual, test[:, len(predictions)]):
                raise ValueError(f"{filename} used different test rows or PEX order")
            predictions.append(predicted.copy())
        return np.mean([selection.regret(actual[i], predicted[i]) for i in groups])

    path = ROOT / filename
    source = path.read_text()
    # The standalone scripts read Miller and use literal row indices. Bind those
    # inputs only for this run, leaving their own tuning grids and training intact.
    source = re.sub(r"""pd\.read_csv\(["']miller_ota_features\.csv["']\)""", "_family", source)
    source = re.sub(r"\b10418\b", "_train_end", source)
    source = re.sub(r"\b12648\b", "_test_start", source)
    if not all(name in source for name in ("_family", "_train_end", "_test_start")):
        raise ValueError(f"Check the CSV and split boundaries in {filename}")

    def select_features(*args, **kwargs):
        selected = pd.DataFrame.filter(raw, *args, **kwargs)
        if not selected.columns.str.startswith("device_").any():
            return selected
        is_geom = selected.columns.str.startswith("geom_")
        if not geometry:
            return selected.loc[:, ~is_geom]
        if not is_geom.any():
            return pd.concat([selected, pd.DataFrame.filter(raw, regex="^geom_")], axis=1)
        return selected

    inputs = {"__name__": "__main__", "__file__": str(path), "_family": raw,
              "_train_end": train_end, "_test_start": test_start}
    with ExitStack() as stack:
        stack.enter_context(redirect_stdout(io.StringIO()))
        stack.enter_context(np.printoptions())
        stack.enter_context(patch.object(selection, "mean", capture_prediction))
        if filename in ("rbf.py", "smallneural.py"):
            stack.enter_context(patch.object(raw, "filter", select_features))
        if filename == "rbf.py":
            import matplotlib.pyplot as plt
            stack.enter_context(patch.object(KernelRidge, "fit", shared_rbf_fit(KernelRidge.fit, targets)))
            stack.callback(plt.close, "all")
        exec(compile(source, str(path), "exec"), inputs)

    if len(predictions) != 3:
        raise ValueError(f"Expected three PEX predictions from {filename}")
    return scores(test, np.column_stack(predictions), groups)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def collect_results(family, raw, refresh):
    cache = CACHE / family
    cache.mkdir(parents=True, exist_ok=True)
    common = [digest(Path(__file__)), digest(ROOT / f"{family}_features.csv"),
              digest(ROOT / "selection.py"), sys.version, sys.executable,
              [version(p) for p in ("numpy", "pandas", "scipy", "scikit-learn")]]
    test = raw["split"] == "test"
    baseline = raw.loc[~test, TARGETS].mean().to_numpy()
    targets = raw.loc[test, TARGETS].to_numpy()
    groups = list(raw.loc[test].groupby("circuit_instance").indices.values())
    result = {"Mean baseline": scores(targets, np.broadcast_to(baseline, targets.shape), groups)}
    for name, filename, geometry in EXPERIMENTS:
        key = [*common, digest(ROOT / filename), geometry]
        path = cache / f"{filename}-{geometry}.json"
        try:
            saved = json.loads(path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            saved = {}
        if refresh or saved.get("key") != key:
            print(f"Running {FAMILIES[family]} / {name}", file=sys.stderr, flush=True)
            computed = run_experiment(raw, filename, geometry)
            saved = {"key": key, "scores": computed.tolist()}
            with tempfile.NamedTemporaryFile("w", dir=cache, delete=False) as f:
                json.dump(saved, f, allow_nan=False)
            os.replace(f.name, path)
        result[name] = np.array(saved["scores"])
    return result


def pooled_results(results, stats):
    """Pool test errors across layouts and regret across circuits, after separate fits."""
    layouts = [stats[f]["layouts"][2] for f in results]
    circuits = [stats[f]["circuits"][2] for f in results]
    pooled = {}
    for model in next(iter(results.values())):
        values = np.stack([r[model] for r in results.values()])
        pooled[model] = np.array([
            np.sqrt(np.average(values[:, 0] ** 2, axis=0, weights=layouts)),
            np.average(values[:, 1], axis=0, weights=layouts),
            np.average(values[:, 2], axis=0, weights=circuits),
        ])
    return pooled


def print_table(headers, rows, best=None):
    widths = [max(map(len, column)) for column in zip(headers, *rows)]

    def display(row, index=None):
        cells = [row[0].ljust(widths[0])]
        for i, cell in enumerate(row[1:], 1):
            cell = cell.rjust(widths[i])
            if index is not None and best is not None and best[index, i - 1] and sys.stdout.isatty():
                cell = f"\033[1m{cell}\033[0m"
            cells.append(cell)
        print("| " + " | ".join(cells) + " |")

    display(headers)
    print("|" + "-" * (widths[0] + 2) + "|" + "".join("-" * (w + 1) + ":|" for w in widths[1:]))
    for index, row in enumerate(rows):
        display(row, index)


def print_summary(stats):
    for key, title in (("layouts", "Layouts by split"), ("circuits", "Circuit instances by split"),
                       ("groups", "Finger configurations by split")):
        counts = {FAMILIES[f]: s[key] for f, s in stats.items()}
        if len(stats) > 1:
            counts["Total"] = np.sum(list(counts.values()), axis=0)
        rows = []
        for name, values in counts.items():
            total = sum(values)
            cells = [f"{n:,} ({n / total:.2%})" if key == "layouts" else f"{n:,}" for n in values]
            rows.append([name, *cells, f"{total:,}"])
        print(f"\n{title}")
        print_table(["Family", "Train", "Validation", "Test", "Total"], rows)
    print("\nInput features")
    print_table(["Family", "Device", "Geometry", "Combined"],
                [[FAMILIES[f], str(s["devices"]), str(s["geometry"]), str(s["devices"] + s["geometry"])]
                 for f, s in stats.items()])


def print_results(title, result):
    print(f"\n=== {title} ===")
    for i, metric in enumerate(("Test RMSE", "Test MAE", "Mean layout regret")):
        print(f"\n{metric}")
        rows = [[name, *(f"{v:.6g}" for v in values[i])] for name, values in result.items()]
        scores = np.stack([values[i] for values in result.values()])
        print_table(["Model", "PEX 1", "PEX 2", "PEX 3"], rows, scores == scores.min(axis=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="Recompute cached scores")
    parser.add_argument("--summary-only", action="store_true", help="Show dataset counts without training")
    parser.add_argument("--family", choices=FAMILIES, help="Report one family (default is all five)")
    args = parser.parse_args()
    families = [args.family] if args.family else FAMILIES
    stats = {family: family_stats(load_family(family)) for family in families}
    print_summary(stats)
    if args.summary_only:
        return

    results = {}
    with chdir(ROOT), patch.dict(os.environ, MPLBACKEND="Agg", MPLCONFIGDIR=str(CACHE / "mpl")):
        for family in families:
            sys.stdout.flush()
            results[family] = collect_results(family, load_family(family), args.refresh)
            print_results(FAMILIES[family], results[family])
    if len(results) > 1:
        print_results("All families (errors per layout, regret per circuit)", pooled_results(results, stats))


if __name__ == "__main__":
    main()
