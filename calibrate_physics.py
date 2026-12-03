"""Calibrate the two micro-turning resultant coefficients from steady file means."""

import argparse
import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import torch


DEFAULT_EXCLUDE_GROUPS = (
    "0-800-1-4", "0-800-2-2", "0-1000-1-2", "0-1000-2-4",
    "0-1200-1-4", "0-1000-2-6", "0-1000-2-7",
)


def dual_means(train_files):
    import config
    from data_loader_dual import crop_to_steady_2s, load_dual_channels
    from data_utils import load_cutting_parameters, strip_abnormal_mark

    params = load_cutting_parameters(config.CUTTING_PARAMS_FILE)
    for name in train_files:
        t_fc, force, t_vib, vib, _, _ = load_dual_channels(config.DUAL_DATA_DIR, name)
        _, force, _, _, _ = crop_to_steady_2s(name, t_fc, force, t_vib, vib)
        fc, ft = force.mean(axis=0)
        p = params[name if name in params else strip_abnormal_mark(name)]
        yield name, p["n"], p["v_f"], p["alpha_p"], float(fc), float(ft)


def csv_means(directory, train_files, exclude_groups):
    for path in sorted(directory.glob("*_steady.csv")):
        name = path.stem.removesuffix("_steady")
        if train_files is not None and name not in train_files:
            continue
        group, _ = name.rsplit("_", 1)
        if train_files is None and group in exclude_groups:
            continue
        _, rpm, vf, ap = group.split("-")
        fc_sum = ft_sum = 0.0
        n = 0
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                fc_sum += float(row["force_ch3_N"])
                ft_sum += float(row["force_ch1_N"])
                n += 1
        if not n:
            raise ValueError(f"Empty steady CSV: {path}")
        yield name, float(rpm), float(vf), float(ap), fc_sum / n, ft_sum / n


def force_terms(rpm, vf, ap, fc, eps, edot):
    import config
    import formulas

    feed = formulas.feed_um_from_params(rpm, vf)
    temp_k = formulas.window_temperature_k(feed, ap, fc)
    temp = torch.tensor(temp_k, dtype=torch.float64).clamp(config.T_MIN, config.T_MAX)
    stress = (
        formulas.formula_2_sigma_ah(eps, edot, temp),
        formulas.formula_3_sigma_ath(temp),
        formulas.formula_4_sigma_d(edot),
    )
    shear = formulas.formula_1_turning_shear(ap, feed, *stress)
    legacy = formulas.formula_1_complete(ap, *stress)
    return float(shear), formulas.tool_contact_arc_mm(ap), float(legacy)


def fit_nonnegative(design, observed):
    """Solve OLS without an intercept, then check both axes if it is infeasible."""
    coeffs = torch.linalg.lstsq(design, observed, driver="gelsd").solution
    if (coeffs >= 0).all():
        return coeffs
    candidates = []
    for i, column in enumerate(design.T):
        candidate = torch.zeros_like(coeffs)
        norm_sq = column.dot(column)
        if norm_sq > 0:
            candidate[i] = (column.dot(observed) / norm_sq).clamp_min(0)
        candidates.append(candidate)
    return min(candidates, key=lambda c: (design @ c - observed).square().sum().item())


def metrics(observed, predicted):
    residual = predicted - observed
    sst = (observed - observed.mean()).square().sum()
    return {
        "rmse": residual.square().mean().sqrt().item(),
        "r2": (1 - residual.square().sum() / sst).item() if sst > 0 else None,
        "bias": residual.mean().item(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-steady-csv", type=Path, metavar="DIR", help="read DIR/*_steady.csv")
    parser.add_argument("--exclude-groups", nargs="*", default=DEFAULT_EXCLUDE_GROUPS,
                        help="groups to skip in CSV mode when the train split is unavailable")
    parser.add_argument("--edot-ref", type=float, help="reference strain rate (default: config.PHYS_CALIB_EDOT_REF)")
    parser.add_argument("--out", type=Path, help="output JSON (default: config.PHYSICS_CALIBRATION_JSON)")
    parser.add_argument("--dry-run", action="store_true", help="print the fit without writing JSON")
    args = parser.parse_args()

    import config
    import formulas

    edot_ref = config.PHYS_CALIB_EDOT_REF if args.edot_ref is None else args.edot_ref
    if not math.isfinite(edot_ref) or edot_ref <= 0:
        parser.error("--edot-ref must be finite and positive")
    split_path = config.DUAL_SPLIT_JSON
    train_files = None
    if args.from_steady_csv is None or split_path.exists():
        train_files = json.loads(split_path.read_text(encoding="utf-8"))["train"]
    if args.from_steady_csv is None:
        source = "dual_train"
        samples = dual_means(train_files)
    else:
        if train_files is None:
            print(f"WARNING: {split_path} is missing. After group exclusion, val files may be included.")
            source = "steady_csv_exclude_groups"
        else:
            source = "steady_csv_train"
            train_files = set(train_files)
        samples = csv_means(args.from_steady_csv, train_files, set(args.exclude_groups))

    eps = torch.tensor(formulas.formula_6_epsilon_ref(), dtype=torch.float64)
    edot = torch.tensor(edot_ref, dtype=torch.float64)
    names, rows = [], []
    for name, rpm, vf, ap, fc, ft in samples:
        if not all(map(math.isfinite, (rpm, vf, ap, fc, ft))):
            raise ValueError(f"Non-finite cutting parameter or mean force in {name}")
        shear, le, legacy = force_terms(rpm, vf, ap, fc, eps, edot)
        names.append(name)
        rows.append((ap, math.hypot(fc, ft), shear, le, legacy))
    if not rows:
        parser.error("no eligible steady files for calibration")
    depths, observed, shear, le, legacy = torch.tensor(rows, dtype=torch.float64).T
    design = torch.column_stack((shear, le))
    coeffs = fit_nonnegative(design, observed)
    predicted = design @ coeffs
    c_s, k_p = coeffs.tolist()
    scores = {"micro_turning_res": metrics(observed, predicted), "legacy_eq15": metrics(observed, legacy)}

    print(f"n_files={len(names)}  c_s={c_s:.8g}  k_p={k_p:.8g} N/mm")
    for model, score in scores.items():
        r2 = "undefined" if score["r2"] is None else f"{score['r2']:.6g}"
        print(f"{model}  RMSE={score['rmse']:.6g} N  R2={r2}  bias(pred-obs)={score['bias']:.6g} N")
    print("ap_um  n  mean_F_res_N  legacy_pred_N  new_pred_N")
    for ap in depths.unique():
        mask = depths == ap
        print(f"{ap:g}  {mask.sum():d}  {observed[mask].mean():.6g}  "
              f"{legacy[mask].mean():.6g}  {predicted[mask].mean():.6g}")

    if not args.dry_run:
        report = {
            "c_s": c_s, "k_p_n_per_mm": k_p, "edot_ref": edot_ref,
            "heat_to_chip": config.HEAT_TO_CHIP, "eps_ref": eps.item(),
            "n_files": len(names), "train_files": names, "metrics": scores,
            "source": source, "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        out = args.out or config.PHYSICS_CALIBRATION_JSON
        payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(payload + "\n", encoding="utf-8")
        print(f"Wrote {out}")


if __name__ == "__main__":
    main()
