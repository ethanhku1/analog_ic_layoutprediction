"""Print test RMSE, MAE and mean layout regret. Use --refresh to rerun unchanged experiments."""

import argparse
from contextlib import ExitStack, chdir, redirect_stdout
import hashlib
from importlib.metadata import version
import io
import json
import math
import os
from pathlib import Path
import re
import runpy
import sys
import tempfile
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent
CSV = ROOT / "miller_ota_features.csv"
EXPERIMENTS = [
    # The two ridge scripts already select their own feature sets.
    ("Ridge", "ridge_pex.py", None),
    ("Ridge + geometry", "ridge_addgeom.py", None),
    ("RBF", "rbf.py", False),
    ("RBF + geometry", "rbf.py", True),
    ("Neural network", "smallneural.py", False),
    ("Neural network + geometry", "smallneural.py", True),
]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def shared_rbf_fit(original_fit, targets):
    """Share validation grid fits across PEX columns, keeping final fits independent."""
    import numpy as np

    datasets = {}
    fits = {}

    def fit(model, X, y, sample_weight=None):
        # Keep the script's original solver for any nonstandard fit.
        if (model.kernel != "rbf" or sample_weight is not None or np.ndim(model.alpha) != 0 or
                not isinstance(X, np.ndarray) or np.ndim(y) != 1 or not targets):
            return original_fit(model, X, y, sample_weight=sample_weight)
        Y = targets[0][:len(X)]
        column = next((i for i in range(Y.shape[1]) if np.array_equal(Y[:, i], y)), None)
        if column is None:
            return original_fit(model, X, y)

        data_key = (X.shape, X.dtype, hashlib.sha256(X.tobytes()).digest())
        # rbf.py uses the first matrix for tuning and a larger one for the final
        # fit. Keep the original final solver since rounding can break layout ties.
        if datasets and data_key not in datasets:
            return original_fit(model, X, y)
        if data_key not in datasets:
            # Identical device rows contribute their mean target with their
            # multiplicity as weight. This avoids a huge repeated kernel.
            unique, inv, counts = np.unique(X, axis=0, return_inverse=True, return_counts=True)
            if len(unique) < len(X) // 2:
                sums = np.zeros((len(unique), Y.shape[1]))
                np.add.at(sums, inv, Y)
                datasets[data_key] = (unique, sums / counts[:, None], counts)
            else:
                datasets[data_key] = (X, Y, None)

        key = (data_key, repr(model.get_params()))
        if key not in fits:
            features, outputs, weights = datasets[data_key]
            original_fit(model, features, outputs, sample_weight=weights)
            fits[key] = (model.X_fit_, model.dual_coef_)
        model.X_fit_, coefficients = fits[key]
        model.n_features_in_ = X.shape[1]
        model.dual_coef_ = coefficients[:, column]
        return model

    return fit


def run_experiment(filename, geometry):
    """Run a saved script, keeping its model, splits, tuning and evaluation."""
    import numpy as np
    import pandas as pd

    original_filter = pd.DataFrame.filter
    targets = []

    def select_features(frame, *args, **kwargs):
        selected = original_filter(frame, *args, **kwargs)
        if not any(str(c).startswith("device_") for c in selected.columns):
            return selected
        if not targets:
            targets.append(frame[["pex_1", "pex_2", "pex_3"]].to_numpy(dtype=float))
        # Respect any device subset or geometry subset in the model source.
        is_geom = selected.columns.str.startswith("geom_")
        if not geometry:
            return selected.loc[:, ~is_geom]
        if is_geom.any():
            return selected
        return pd.concat([selected, original_filter(frame, regex="^geom_")], axis=1)

    output = io.StringIO()
    with ExitStack() as stack:
        stack.enter_context(redirect_stdout(output))
        stack.enter_context(np.printoptions())
        if geometry is not None:
            stack.enter_context(patch.object(pd.DataFrame, "filter", select_features))
        if filename == "rbf.py":
            from sklearn.kernel_ridge import KernelRidge
            stack.enter_context(patch.object(KernelRidge, "fit", shared_rbf_fit(KernelRidge.fit, targets)))
        runpy.run_path(str(ROOT / filename), run_name="__main__")
        if geometry is not None and not targets:
            raise ValueError(f"{filename} did not select device columns with DataFrame.filter")

    def scores(label):
        # Accept three scalar lines or one vector, in PEX column order.
        pattern = rf"^\s*{label}\d*\s*=\s*(\[[^\]]+\]|[^\n]+)"
        matches = re.findall(pattern, output.getvalue(), flags=re.MULTILINE | re.IGNORECASE)
        values = [float(v) for match in matches for v in match.strip("[] ").replace(",", " ").split()]
        if len(values) != 3 or not all(math.isfinite(v) and v >= 0 for v in values):
            raise ValueError(f"Expected three finite {label} scores from {filename}, got {values}")
        return values

    result = {"rmse": scores("rmse"), "mae": scores("mae"), "regret": scores("regret")}
    if filename == "ridge_pex.py":
        result["baseline_rmse"] = scores("baseline_rmse")
        result["baseline_mae"] = scores("baseline_mae")
        result["baseline_regret"] = scores("baseline_reg")
    return result


def collect_results(refresh):
    # Cache only computed scores outside the project. Each model has its own
    # fingerprint so changing one script doesn't rerun the other models.
    cache = Path(tempfile.gettempdir()) / "miller-ota-rmse" / hashlib.sha256(str(ROOT).encode()).hexdigest()
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    packages = [version(p) for p in ("numpy", "pandas", "scipy", "scikit-learn")]
    common = (digest(Path(__file__)), digest(CSV), digest(ROOT / "selection.py"),
              sys.version, sys.executable, packages)
    rmse_rows = []
    mae_rows = []
    regret_rows = []
    for name, filename, geometry in EXPERIMENTS:
        key = [*common, digest(ROOT / filename), geometry]
        path = cache / f"{filename}-{geometry}.json"
        try:
            saved = json.loads(path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            saved = {}
        if refresh or saved.get("key") != key:
            result = run_experiment(filename, geometry)
            saved = {"key": key, **result}
            with tempfile.NamedTemporaryFile("w", dir=cache, delete=False) as f:
                json.dump(saved, f, allow_nan=False)
            os.replace(f.name, path)
        if "baseline_rmse" in saved:
            rmse_rows.append(("Mean baseline", *saved["baseline_rmse"]))
            mae_rows.append(("Mean baseline", *saved["baseline_mae"]))
            regret_rows.append(("Mean baseline", *saved["baseline_regret"]))
        rmse_rows.append((name, *saved["rmse"]))
        mae_rows.append((name, *saved["mae"]))
        regret_rows.append((name, *saved["regret"]))
    return rmse_rows, mae_rows, regret_rows


def print_table(rows, decimals=5):
    width = max(len(model) for model, *_ in rows)
    best = [min(row[i] for row in rows) for i in (1, 2, 3)]
    score_width = decimals + 2

    headers = " | ".join(f"PEX {i}".rjust(score_width) for i in (1, 2, 3))
    print(f"| {'Model':<{width}} | {headers} |")
    print(f"|{'-' * (width + 2)}|" + ("-" * (score_width + 1) + ":|") * 3)
    for model, *scores in rows:
        cells = []
        for score, minimum in zip(scores, best):
            cell = f"{score:.{decimals}f}"
            if sys.stdout.isatty() and score == minimum:
                cell = f"\033[1m{cell}\033[0m"
            cells.append(cell)
        print(f"| {model:<{width}} | {' | '.join(cells)} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="Ignore cached scores")
    args = parser.parse_args()
    with chdir(ROOT), patch.dict(os.environ, MPLBACKEND="Agg"):
        os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "miller-ota-rmse" / "mpl"))
        os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "miller-ota-rmse"))
        rmse_rows, mae_rows, regret_rows = collect_results(args.refresh)
        print("Test RMSE")
        print_table(rmse_rows)
        print("\nTest MAE")
        print_table(mae_rows)
        print("\nMean layout regret")
        print_table(regret_rows, decimals=6)


if __name__ == "__main__":
    main()
