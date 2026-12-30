"""
config.py — 物理常数、双速率窗口与训练超参
"""

import json
import math
import re
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

BASE_DIR = Path(__file__).parent
DATASET_DIR = BASE_DIR / "Dataset"
DATA_PROCESSED_DIR = DATASET_DIR / "Processed_dual"
CONSTANTS_FILE = DATASET_DIR / "PINN_constants.json"
if not CONSTANTS_FILE.exists():
    CONSTANTS_FILE = BASE_DIR / "PINN_constants.json"
CUTTING_PARAMS_FILE = DATASET_DIR / "cutting_parameters.csv"

# ---------------------------------------------------------------------------
# 物理常数（PINN_constants.json）
# ---------------------------------------------------------------------------

def load_constants():
    with open(CONSTANTS_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


CONSTANTS = load_constants()
d_m = CONSTANTS["material_constants"]["d_m"]
d_um = CONSTANTS["material_constants"]["d_um"]
T_m_K = CONSTANTS["material_constants"]["T_m_K"]
T_r_K = CONSTANTS["material_constants"]["T_r_K"]
epsilon_dot_0 = CONSTANTS["material_constants"]["epsilon_dot_0_s"]
rho = CONSTANTS["material_constants"]["rho_m"]
b_m = CONSTANTS["material_constants"]["b_m"]

alpha_0_rad = CONSTANTS["geometric_constants"]["alpha_0_rad"]
r_e_m = CONSTANTS["geometric_constants"]["r_e_m"]
_geo = CONSTANTS.get("geometric_constants", {})
workpiece_diameter_m = float(_geo.get("workpiece_diameter_m", 0.0029))
workpiece_diameter_mm = float(_geo.get("workpiece_diameter_mm", workpiece_diameter_m * 1000.0))

f_alpha = CONSTANTS["volume_fractions"]["f_alpha"]
f_beta = CONSTANTS["volume_fractions"]["f_beta"]

k_alpha = CONSTANTS["strengthening_coefficients"]["k_alpha"]
k_beta = CONSTANTS["strengthening_coefficients"]["k_beta"]

C3 = CONSTANTS["ZA_model_parameters"]["C3"]
C4 = CONSTANTS["ZA_model_parameters"]["C4"]
C5 = CONSTANTS["ZA_model_parameters"]["C5"]
C6 = CONSTANTS["ZA_model_parameters"]["C6"]
n = CONSTANTS["ZA_model_parameters"]["n"]
a_MPa = CONSTANTS["ZA_model_parameters"]["a_MPa"]
k_MPa_m05 = CONSTANTS["ZA_model_parameters"]["k_MPa_m05"]
B_MPa = CONSTANTS["ZA_model_parameters"]["B_MPa"]
D0_s = CONSTANTS["ZA_model_parameters"]["D0_s"]
n1 = CONSTANTS["ZA_model_parameters"]["n1"]
alpha_d_MPa_s = CONSTANTS["ZA_model_parameters"]["alpha_d_MPa_s"]

alpha_g = CONSTANTS["hall_petch_parameters"]["alpha_g"]
alpha_rho = CONSTANTS["hall_petch_parameters"]["alpha_rho"]
phi_rad = CONSTANTS["derived_constants"]["shear_angle_rad"]

PHYSICS_FORCE_MODEL: str = "micro_turning_dual"  # legacy_eq15 用于消融
# 非测试 steady_2s 拟合值，对应 PHYS_CALIB_EDOT_REF=3162.3；若存在 physics_calibration_train.json，则优先使用。
PHYS_C_S: float = 0.6746
PHYS_K_P_N_PER_MM: float = 13.454
PHYS_CALIB_EDOT_REF: float = 3162.3  # 应变率上下界的几何均值，与模型初始化一致
PHYS_C_S_FC: float = 0.27064
PHYS_K_P_FC_N_PER_MM: float = 5.27725
PHYS_C_S_FT: float = 0.78040
PHYS_K_P_FT_N_PER_MM: float = 11.88109

# ---------------------------------------------------------------------------
# 双速率窗口（力 10 kHz + 振动原生）
# 0.15 s 上下文预测接下来的 0.005 s（50 点）。训练滑窗步长 101 点，推理步长 50 点（不重叠）。
# ---------------------------------------------------------------------------

DUAL_DATA_DIR = DATASET_DIR / "Processed_dual"
PHYSICS_CALIBRATION_JSON = DUAL_DATA_DIR / "physics_calibration_train.json"
DUAL_SPLIT_JSON = DUAL_DATA_DIR / "split_dual.json"
DUAL_NORM_STATS_JSON = DUAL_DATA_DIR / "normalization_stats_train_dual.json"

FORCE_FS_HZ: float = 10000.0
CONTEXT_LEN_FC: int = 1500  # 0.15 s
PRED_LEN_FC: int = 50  # 0.005 s (5 ms)
TOTAL_LEN_FC: int = CONTEXT_LEN_FC + PRED_LEN_FC
TRAIN_SLIDE_STEP_FC: int = 101  # 与整转采样点数互素，约 1.05 万个训练窗口
INFER_STRIDE_FC: int = 50  # 等于预测长度，验证和测试预测块不重叠

MODEL_ARCH: str = "patch_phase_slim"
PATCH_SIZE_FC: int = 10  # 每块 1 ms（20 个振动点），150 个上下文块、5 个预测节点
SPINDLE_HARMONICS: int = 4  # 每阶各取 sin 和 cos，共 8 维
D_MODEL: int = 96  # 每个分支 48 维
NHEAD: int = 4
NUM_LAYERS: int = 2
DIM_FF: int = 192

# 测量列从 1 起数，时间列不算。
# 力第 1 列 Ft=Fx，第 3 列 Fc=Fz；振动第 1 列 Vc=vib_x，第 3 列 Vt=vib_z。
# 两路是 Fc+Vc、Ft+Vt。
FORCE_FT_CHANNEL: str = "Fx"
FORCE_FC_CHANNEL: str = "Fz"
VIB_VC_CHANNEL: str = "vib_x"
VIB_VT_CHANNEL: str = "vib_z"
BATCH_SIZE_DUAL: int = 16
VIB_RATIO_MODEL: int = 2

# 物理损失固定权重，从第 1 轮起不变。data_driven 不受影响。
# 上次原始 L_physics≈1.24、L_data≈2e-4～3e-4。λ=0.15 会把物理项放大到数据项的几千倍。
# 2e-4 使加权物理项和数据项同量级；应变、温度原始损失已经很小，λ=0.01 只作轻约束。
LAMBDA_PHYSICS: float = 0.0002
LAMBDA_STRAIN: float = 0.001
LAMBDA_TEMP: float = 0.0001
PHYSICS_FIXED_WEIGHTS: bool = True
# 固定权重从第 1 轮生效，选模不再等到课程开启。
PHYSICS_CURRICULUM_START: int = 1

# 只留在运行名里。解码器不读未来真实力。
SS_FINAL_RATIO: float = 0.2

BEST_METRIC_PHYSICS: str = "data"
EARLY_STOPPING_METRIC_PHYSICS: str = "data"
DROPOUT: float = 0.15
WEIGHT_DECAY: float = 1e-4
EARLY_STOPPING_PATIENCE: int = 15
EARLY_STOPPING_MIN_DELTA: float = 1e-6
VARIANCE_PENALTY_WEIGHT: float = 0.15
LOSS_WEIGHT_FC: float = 0.5
LOSS_WEIGHT_FT: float = 0.5

# ---------------------------------------------------------------------------
# 训练循环读取的超参。窗口长度用上面的 CONTEXT_LEN_FC 等常量。
# ---------------------------------------------------------------------------

DUAL_SCHEMA_VERSION: int = 2
FORCE_MASK_P: float = 0.0
TRAIN_FRACTION: float = 1.0
SUBSET_SEED: int = 42
ABLATION_SPECS: dict[str, dict] = {
    "m0": {
        "ablation_mode": "m0", "training_mode": "data_driven",
        "pe_kind": "sinusoidal", "anchor_kind": "window_mean", "force_in_channels": 1,
        "use_phys_ctx": False, "use_phys_heads": False, "use_phys_loss": False,
    },
    "m1": {
        "ablation_mode": "m1", "training_mode": "data_driven",
        "pe_kind": "spindle_harmonics", "anchor_kind": "one_rev", "force_in_channels": 1,
        "use_phys_ctx": False, "use_phys_heads": False, "use_phys_loss": False,
    },
    "m2": {
        "ablation_mode": "m2", "training_mode": "physics_guided",
        "pe_kind": "spindle_harmonics", "anchor_kind": "one_rev", "force_in_channels": 3,
        "use_phys_ctx": True, "use_phys_heads": True, "use_phys_loss": True,
    },
    "m2_ch1": {
        "ablation_mode": "m2_ch1", "training_mode": "physics_guided",
        "pe_kind": "spindle_harmonics", "anchor_kind": "one_rev", "force_in_channels": 1,
        "use_phys_ctx": False, "use_phys_heads": True, "use_phys_loss": True,
    },
    "m2_ch1_lp0": {
        "ablation_mode": "m2_ch1_lp0", "training_mode": "physics_guided",
        "pe_kind": "spindle_harmonics", "anchor_kind": "one_rev", "force_in_channels": 1,
        "use_phys_ctx": False, "use_phys_heads": True, "use_phys_loss": True,
        "lambda_physics_override": 0.0,
    },
    "m2_ch1_lp0_det": {
        "ablation_mode": "m2_ch1_lp0_det", "training_mode": "physics_guided",
        "pe_kind": "spindle_harmonics", "anchor_kind": "one_rev", "force_in_channels": 1,
        "use_phys_ctx": False, "use_phys_heads": True, "use_phys_loss": True,
        "lambda_physics_override": 0.0,
        "detach_phys_heads": True,
    },
}

HYPERPARAMS = {
    "training_mode": "physics_guided",
    "ablation_mode": "m2",
    "force_mask_p": FORCE_MASK_P,
    "train_fraction": TRAIN_FRACTION,
    "subset_seed": SUBSET_SEED,
    "run_id": "",
    "model_arch": MODEL_ARCH,
    "patch_size_fc": PATCH_SIZE_FC,
    "spindle_harmonics": SPINDLE_HARMONICS,
    "d_model": D_MODEL,
    "nhead": NHEAD,
    "num_layers": NUM_LAYERS,
    "dim_ff": DIM_FF,
    "physics_force_model": PHYSICS_FORCE_MODEL,
    "lambda_data": 1.0,
    "lambda_temp_ref_coeff": 1.0,
    "lambda_physics": LAMBDA_PHYSICS,
    "lambda_strain": LAMBDA_STRAIN,
    "lambda_temp": LAMBDA_TEMP,
    "physics_fixed_weights": PHYSICS_FIXED_WEIGHTS,
    "physics_curriculum_start": PHYSICS_CURRICULUM_START,
    "batch_size": BATCH_SIZE_DUAL,
    "lr": 2e-4,
    "min_lr": 1e-5,
    "warmup_epochs": 2,
    "warmup_start_factor": 0.1,
    "cosine_epochs": 40,
    "max_epochs": 80,
    "grad_clip": 3.0,
    "dropout": 0.15,
    "weight_decay": 1e-4,
    "early_stopping_patience": EARLY_STOPPING_PATIENCE,
    "early_stopping_min_delta": 1e-6,
    "use_variance_penalty": False,
    "variance_penalty_weight": 0.15,
    "loss_weight_fc": LOSS_WEIGHT_FC,
    "loss_weight_ft": LOSS_WEIGHT_FT,
}

_ACTIVE_DUAL_PHYSICS_CALIBRATION: dict | None = None

F_C_MIN = 0.385845
F_C_MAX = 1.611063

T_MIN = T_r_K          # 室温下界，与 sigmoid 映射一致
T_MAX = 1200.0

ALPHA_P_MIN = 1.0
ALPHA_P_MAX = 5.0

V_F_MIN = 1.0          # mm/min，实验范围
V_F_MAX = 2.0

N_RPM_MIN = 800.0
N_RPM_MAX = 1500.0

EPS_MIN = 0.2
EPS_MAX = 2.5

T_REF_K = 700.0
LAMBDA_TEMP_REF_COEFF = 1.0

# 温度参考，进给量按 μm。微车削（未切削厚度 h ≈ 0.67–2.5 μm，低佩克莱数）下，宏观默认值 0.8 使过半工况在 T_MAX=1200 K 饱和；取 0.25 时 T_ref_K 约为 431–844 K，处于合理范围且未饱和，仍为可调常数。
HEAT_TO_CHIP: float = 0.25
TC4_RHO_KG_M3: float = 4430.0
TC4_CP_J_KG_K: float = 526.0
# 网络给出的应变率限制。10e5 = 1e6 s^-1。
EPS_DOT_MIN: float = 10.0
EPS_DOT_MAX: float = 1.0e6


@lru_cache(maxsize=1)
def get_physics_calibration() -> dict:
    """读取训练集校准的剪切系数和犁削系数（N/mm）。"""
    path = PHYSICS_CALIBRATION_JSON
    if not path.exists():
        return {"c_s": PHYS_C_S, "k_p": PHYS_K_P_N_PER_MM, "source": "config_default"}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        c_s, k_p = data["c_s"], data["k_p_n_per_mm"]
        for value in (c_s, k_p):
            if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                raise ValueError("coefficients must be finite non-negative numbers")
    except (ValueError, KeyError, TypeError, OverflowError) as exc:
        raise ValueError(f"Invalid physics calibration in {path} (c_s, k_p_n_per_mm): {exc}") from exc
    return {"c_s": c_s, "k_p": k_p, "source": str(path)}


def train_fraction() -> float:
    return float(HYPERPARAMS.get("train_fraction", TRAIN_FRACTION))


def subset_seed() -> int:
    return int(HYPERPARAMS.get("subset_seed", SUBSET_SEED))


def set_train_subset(fraction: float = 1.0, seed: int = 42) -> None:
    global _ACTIVE_DUAL_PHYSICS_CALIBRATION
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)) or not 0.0 < fraction <= 1.0:
        raise ValueError("fraction must be finite and in (0, 1]")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative int")
    fraction = 1.0 if fraction >= 1.0 - 1e-12 else float(fraction)
    if fraction == 1.0 or (fraction, int(seed)) != (train_fraction(), subset_seed()):
        _ACTIVE_DUAL_PHYSICS_CALIBRATION = None
    HYPERPARAMS["train_fraction"] = float(fraction)
    HYPERPARAMS["subset_seed"] = int(seed)


def set_dual_physics_calibration(calibration: dict | None) -> None:
    global _ACTIVE_DUAL_PHYSICS_CALIBRATION
    if calibration is None:
        _ACTIVE_DUAL_PHYSICS_CALIBRATION = None
        return
    if not isinstance(calibration, dict) or calibration.get("schema") != "dual_v1":
        raise ValueError("calibration must be a dict with schema 'dual_v1'")

    active = dict(calibration)
    active.setdefault("workpiece_diameter_mm", workpiece_diameter_mm)
    active.setdefault("source", "subset_dual_v1")
    for key in ("c_s_fc", "k_p_fc", "c_s_ft", "k_p_ft", "workpiece_diameter_mm"):
        value = active.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{key} must be a finite number")
        try:
            value = float(value)
        except OverflowError as exc:
            raise ValueError(f"{key} must be a finite number") from exc
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and non-negative")
        active[key] = value
    if active["workpiece_diameter_mm"] <= 0:
        raise ValueError("workpiece_diameter_mm must be positive")
    _ACTIVE_DUAL_PHYSICS_CALIBRATION = active


def get_dual_physics_calibration() -> dict:
    if _ACTIVE_DUAL_PHYSICS_CALIBRATION is not None:
        return dict(_ACTIVE_DUAL_PHYSICS_CALIBRATION)
    return {
        "c_s_fc": PHYS_C_S_FC,
        "k_p_fc": PHYS_K_P_FC_N_PER_MM,
        "c_s_ft": PHYS_C_S_FT,
        "k_p_ft": PHYS_K_P_FT_N_PER_MM,
        "workpiece_diameter_mm": workpiece_diameter_mm,
        "source": "config_default_dual_v1",
        "schema": "dual_v1",
    }


def eps_span() -> float:
    return float(EPS_MAX - EPS_MIN)


def eps_phys_from_unit(eps_unit):
    """head ε 输出 [0,1] → 物理应变。"""
    span = EPS_MAX - EPS_MIN
    if isinstance(eps_unit, torch.Tensor):
        return EPS_MIN + eps_unit * span
    return EPS_MIN + eps_unit * span


def eps_unit_from_phys(eps_abs):
    """物理应变 → [0,1]（供 L_strain / context 占位）。"""
    span = max(eps_span(), 1e-12)
    if isinstance(eps_abs, torch.Tensor):
        return (eps_abs - EPS_MIN) / span
    return (eps_abs - EPS_MIN) / span


def temp_phys_from_unit(T_unit):
    """head T 输出 [0,1] → 物理温度 (K)。"""
    span = T_MAX - T_MIN
    if isinstance(T_unit, torch.Tensor):
        return T_MIN + T_unit * span
    return T_MIN + T_unit * span


def temp_unit_from_phys(T_abs):
    """物理温度 (K) → [0,1]。"""
    span = max(float(T_MAX - T_MIN), 1e-12)
    if isinstance(T_abs, torch.Tensor):
        return (T_abs - T_MIN) / span
    return (T_abs - T_MIN) / span


def get_lambdas(epoch: int) -> dict:
    """物理损失权重。固定值，不随 epoch 变化；禁用物理损失时三项全程为 0。"""
    del epoch
    spec = get_ablation_spec()
    if not spec["use_phys_loss"]:
        return {
            "lambda_data": 1.0,
            "lambda_physics": 0.0,
            "lambda_strain": 0.0,
            "lambda_temp": 0.0,
            "lambda_temp_range": 0.0,
            "lambda_temp_cont": 0.0,
        }

    lam_p = _effective_lambda_physics(spec, HYPERPARAMS.get("lambda_physics", LAMBDA_PHYSICS))
    lam_s = float(HYPERPARAMS.get("lambda_strain", LAMBDA_STRAIN))
    lam_t = float(HYPERPARAMS.get("lambda_temp", LAMBDA_TEMP))
    return {
        "lambda_data": 1.0,
        "lambda_physics": lam_p,
        "lambda_strain": lam_s,
        "lambda_temp": lam_t,
        "lambda_temp_range": lam_t,
        "lambda_temp_cont": 0.0,
    }


def training_mode() -> str:
    return str(HYPERPARAMS.get("training_mode", "physics_guided"))


def ablation_mode() -> str:
    return str(HYPERPARAMS.get("ablation_mode", "m2")).lower()


def resolve_ablation_mode(
    training_mode: str | None = None, ablation_mode: str | None = None
) -> str:
    if training_mode is not None and ablation_mode is not None:
        raise ValueError("不能同时指定 training_mode 和 ablation_mode")
    mode = ablation_mode if ablation_mode is not None else training_mode
    if mode is None:
        return str(HYPERPARAMS.get("ablation_mode", "m2")).lower()
    mode = mode.lower()
    mode = {"data_driven": "m0", "physics_guided": "m2"}.get(mode, mode)
    if mode not in ABLATION_SPECS:
        raise ValueError(f"未知的 ablation_mode: {mode}")
    return mode


def get_ablation_spec(mode: str | None = None) -> dict:
    return dict(ABLATION_SPECS[resolve_ablation_mode(ablation_mode=mode)])


def _effective_lambda_physics(spec: dict, default: float) -> float:
    if spec.get("lambda_physics_override") is not None:
        return float(spec["lambda_physics_override"])
    return float(default)


def set_ablation_mode(mode: str) -> None:
    am = resolve_ablation_mode(ablation_mode=mode)
    HYPERPARAMS["ablation_mode"] = am
    HYPERPARAMS["training_mode"] = ABLATION_SPECS[am]["training_mode"]


def set_training_mode(mode: str) -> None:
    if mode not in ("data_driven", "physics_guided"):
        raise ValueError(f"training_mode 须为 data_driven 或 physics_guided，收到: {mode}")
    set_ablation_mode("m0" if mode == "data_driven" else "m2")


def get_selection_metric(mode: str | None = None) -> str:
    m = mode or training_mode()
    if m == "physics_guided":
        return str(HYPERPARAMS.get("best_metric_physics", BEST_METRIC_PHYSICS))
    return "data"


def get_early_stopping_metric(mode: str | None = None) -> str:
    m = mode or training_mode()
    if m == "physics_guided":
        return str(HYPERPARAMS.get("early_stopping_metric_physics", EARLY_STOPPING_METRIC_PHYSICS))
    return "data"


def _physics_run_tag(mode: str) -> str:
    spec = get_ablation_spec(mode)
    if not spec["use_phys_loss"]:
        return ""
    text = f"{_effective_lambda_physics(spec, LAMBDA_PHYSICS):g}".replace(".", "p")
    return f"_lp{text}"


def _mask_run_tag() -> str:
    p = float(HYPERPARAMS.get("force_mask_p", FORCE_MASK_P))
    return f'_mask{f"{p:g}".replace(".", "p")}' if p > 0 else ""


def _subset_run_tag() -> str:
    fraction = train_fraction()
    if fraction >= 1.0 - 1e-12:
        return ""
    frac_txt = f"{fraction:g}".replace(".", "p")
    return f"_f{frac_txt}_s{subset_seed()}"


def new_run_id() -> str:
    """当前日期时间，如 20261230-035100。"""
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def set_run_id(run_id: str) -> None:
    """设置本次运行编号。它进入检查点、预测、图和报告的名称。"""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        raise ValueError(f"run_id 只能包含字母、数字、下划线和短横线，收到: {run_id!r}")
    HYPERPARAMS["run_id"] = run_id


def _run_id_tag() -> str:
    run_id = HYPERPARAMS["run_id"]
    return f"_{run_id}" if run_id else ""


def ensure_new(path: Path) -> None:
    """输出文件或非空目录已存在时停止，避免覆盖之前的结果。"""
    path = Path(path)
    if path.is_file() or (path.is_dir() and any(path.iterdir())):
        raise FileExistsError(f"输出已存在，已停止以免覆盖：{path}（请换 --run-id，或先移走旧结果）")


def get_dual_norm_stats_path(data_dir: Path | None = None) -> Path:
    base = Path(data_dir) if data_dir is not None else DUAL_DATA_DIR
    tag = _subset_run_tag()
    if not tag:
        return base / DUAL_NORM_STATS_JSON.name if data_dir is not None else DUAL_NORM_STATS_JSON
    return base / f"normalization_stats_train_dual{tag}.json"


def get_run_name(mode: str | None = None) -> str:
    am = resolve_ablation_mode(ablation_mode=mode) if mode is not None else ablation_mode()
    return (
        f"transformer_dual_v2_p0_{am}_c{CONTEXT_LEN_FC}p{PRED_LEN_FC}_r{VIB_RATIO_MODEL}"
        f"{_mask_run_tag()}{_subset_run_tag()}{_physics_run_tag(am)}{_run_id_tag()}"
    )


def get_checkpoint_dir(base_dir: Path | None = None) -> Path:
    root = Path(base_dir) if base_dir is not None else BASE_DIR
    return root / "checkpoints" / get_run_name()


def get_predictions_dir(base_dir: Path | None = None) -> Path:
    root = Path(base_dir) if base_dir is not None else BASE_DIR
    return root / "predictions" / get_run_name()


def get_figures_dir(base_dir: Path | None = None) -> Path:
    root = Path(base_dir) if base_dir is not None else BASE_DIR
    return root / "results" / "figures_data" / get_run_name()


def get_evaluation_report_path(
    base_dir: Path | None = None, mode: str | None = None, infer_mode: str = "tf"
) -> Path:
    root = Path(base_dir) if base_dir is not None else BASE_DIR
    am = resolve_ablation_mode(ablation_mode=mode) if mode is not None else ablation_mode()
    infer_tag = "" if infer_mode == "tf" else f"_{infer_mode}"
    return (
        root
        / "results"
        / (
            f"transformer_evaluation_report_dual_v2_p0_{am}_p{PRED_LEN_FC}"
            f"{_mask_run_tag()}{_subset_run_tag()}{_physics_run_tag(am)}{_run_id_tag()}{infer_tag}.json"
        )
    )


def print_config_dual() -> None:
    hp = HYPERPARAMS
    fraction = train_fraction()
    seed_summary = f" subset_seed={subset_seed()}" if fraction < 1.0 else ""
    print(
        f"mode={hp['training_mode']} ablation={ablation_mode()} "
        f"mask_p={float(hp.get('force_mask_p', FORCE_MASK_P)):g} "
        f"train_frac={fraction:g}{seed_summary} | run={get_run_name()} | "
        f"window={CONTEXT_LEN_FC}->{PRED_LEN_FC} slide={TRAIN_SLIDE_STEP_FC} | "
        f"arch={MODEL_ARCH} patch={PATCH_SIZE_FC} harmonics={SPINDLE_HARMONICS} d_model={D_MODEL} | "
        f"batch={hp['batch_size']} epochs={hp['max_epochs']} lr={hp['lr']}"
    )
    if get_ablation_spec()["use_phys_loss"]:
        print(
            f"lambda physics={get_lambdas(1)['lambda_physics']:g} "
            f"strain={LAMBDA_STRAIN:g} temp={LAMBDA_TEMP:g}"
        )


def print_config() -> None:
    print(f"device={device}")
    print_config_dual()


if __name__ == "__main__":
    print_config()
