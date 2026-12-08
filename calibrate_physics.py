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


def dual_means(train_files, data_dir=None):
    import config
    from data_loader_dual import crop_to_steady_2s, load_dual_channels
    from data_utils import load_cutting_parameters, resolve_cutting_params, strip_abnormal_mark

    data_dir = Path(config.DUAL_DATA_DIR if data_dir is None else data_dir)
    params = load_cutting_parameters(config.CUTTING_PARAMS_FILE)
    for name in train_files:
        t_fc, force, t_vib, vib, _, _ = load_dual_channels(data_dir, name)
        _, force, _, _, _ = crop_to_steady_2s(name, t_fc, force, t_vib, vib)
        fc, ft = force.mean(axis=0)
        p = params[name] if name in params else resolve_cutting_params(strip_abnormal_mark(name), params)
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


def calibrate_dual_from_files(
    train_files, data_dir=None, *, max_iter: int = 15, tol: float = 1e-6,
    train_fraction: float | None = None, subset_seed: int | None = None,
) -> dict:
    """Fit the dual force coefficients and self-consistent temperatures from steady file means."""
    import config
    import formulas

    if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter < 1:
        raise ValueError("max_iter must be an int >= 1")
    if isinstance(tol, bool) or not isinstance(tol, (int, float)) or not 0.0 <= tol < math.inf:
        raise ValueError("tol must be finite and non-negative")
    train_files = list(train_files)
    if not train_files:
        raise ValueError("train_files must not be empty")

    records = list(dual_means(train_files, data_dir=data_dir))
    if not records:
        raise ValueError("No steady file means for dual calibration")
    for name, rpm, vf, ap, fc, ft in records:
        if not all(map(math.isfinite, (rpm, vf, ap, fc, ft))) or min(rpm, vf, ap) <= 0:
            raise ValueError(f"Invalid cutting parameter or mean force in {name}")

    names, rpms, speeds, depths, fc_means, ft_means = zip(*records)
    feeds = [formulas.feed_um_from_params(rpm, vf) for rpm, vf in zip(rpms, speeds)]
    eps = torch.tensor(formulas.formula_6_epsilon_ref(), dtype=torch.float64)
    edot = torch.tensor([
        formulas.kinematic_strain_rate(rpm, ap) for rpm, ap in zip(rpms, depths)
    ], dtype=torch.float64)
    le = torch.tensor([formulas.tool_contact_arc_mm(ap) for ap in depths], dtype=torch.float64)
    depth = torch.tensor(depths, dtype=torch.float64)
    feed = torch.tensor(feeds, dtype=torch.float64)
    obs_fc = torch.tensor(fc_means, dtype=torch.float64)
    obs_ft = torch.tensor(ft_means, dtype=torch.float64)

    def build_design(temperatures):
        temp = torch.tensor(temperatures, dtype=torch.float64)
        shear = formulas.formula_1_turning_shear(
            depth, feed, formulas.formula_2_sigma_ah(eps, edot, temp),
            formulas.formula_3_sigma_ath(temp), formulas.formula_4_sigma_d(edot),
        )
        design = torch.column_stack((shear, le))
        if not torch.isfinite(design).all():
            raise ValueError("Dual calibration design matrix must be finite")
        if (torch.linalg.vector_norm(design, dim=0) == 0).any():
            raise ValueError("Dual calibration design matrix must have nonzero column norms")
        if int(torch.linalg.matrix_rank(design).item()) != 2:
            raise ValueError("Dual calibration design matrix must have rank 2")
        return design

    def fit_coefficients(design):
        coeffs = torch.cat((fit_nonnegative(design, obs_fc), fit_nonnegative(design, obs_ft)))
        if not torch.isfinite(coeffs).all() or (coeffs < 0).any():
            raise ValueError("Dual calibration coefficients must be finite and non-negative")
        return coeffs

    t_min, t_max = float(config.T_MIN), float(config.T_MAX)
    temperatures = [
        min(t_max, max(t_min, float(formulas.window_temperature_k(f, ap, fc))))
        for f, ap, fc in zip(feeds, depths, fc_means)
    ]
    coeffs = fit_coefficients(build_design(temperatures))
    keys = ("c_s_fc", "k_p_fc", "c_s_ft", "k_p_ft")
    calibration = {"workpiece_diameter_mm": float(config.workpiece_diameter_mm), "schema": "dual_v1"}
    converged = False
    for iter_idx in range(1, max_iter + 1):
        candidate = {**calibration, **dict(zip(keys, coeffs.tolist()))}
        temperatures = [
            formulas.solve_process_refs(ap, rpm, vf, calibration=candidate)["T_ref_K"]
            for ap, rpm, vf in zip(depths, rpms, speeds)
        ]
        new_coeffs = fit_coefficients(build_design(temperatures))
        max_delta = (new_coeffs - coeffs).abs().max().item()
        coeffs = new_coeffs
        n_iter_done = iter_idx
        if max_delta <= tol:
            converged = True
            break

    calibration.update(zip(keys, coeffs.tolist()))
    calibration.update(
        source="subset_dual_v1", n_files=len(names), train_files=list(names),
        n_iter=int(n_iter_done), converged=bool(converged), max_coeff_delta=float(max_delta),
    )
    if train_fraction is not None:
        calibration["train_fraction"] = float(train_fraction)
    if subset_seed is not None:
        calibration["subset_seed"] = int(subset_seed)
    return calibration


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
