# PINN-Transformer 双速率 — TC4 微切削力预测

用双速率力–振信号同时预测 TC4 微切削的主切削力 Fc 和推力 Ft。两种训练模式共用网络，用于比较纯数据监督与物理引导。

## 当前协议

| 项 | 做法 |
|----|------|
| c/t 两路 | c 路为 Fc = Fz、Vc = vib_x，t 路为 Ft = Fx、Vt = vib_z。张量末维固定为力 `[Fc, Ft]`、振动 `[Vc, Vt]` |
| 窗口 | 力 10 kHz，1500 点上下文（0.15 s）→ 50 点预测（0.005 s，即 5 ms）。训练滑窗步长为 101 点，验证、测试及推理步长为 50 点，评估时预测块互不重叠 |
| 振动 | 原生振动 20 kHz，模型内 `VIB_RATIO_MODEL = 2`。原生比率为 1 时按零阶保持重复到 2 |
| 稳态 | 整段稳态滤波后，训练、验证、测试和预测统一按 `Dataset/steady_2s/` 的元数据裁出每个文件的 2 秒段 |
| 归一化 | Fc、Ft、Vc、Vt 分通道 Min-Max，统计量只来自训练文件的 2 秒段，训练范围映射到 `[-1, 1]`。切深 1–5 μm、转速 800–1500 rpm、进给 1–2 mm/min 分别映射到 `[0, 1]`。切深 6、7 μm 可超出归一化范围 |
| 解码 | 非自回归并行块预测。Decoder 在 1–5 ms 的五个节点查询上下文，输入为末点相对力、一转锚点、归一化工况和主轴相位时间特征。未来真实力仅作标签 |
| 训练模式 | `data_driven` 的三项物理损失权重全为 0。`physics_guided` 自第 1 轮起使用固定权重 |
| 选模 | 两种模式均从 epoch 1 起按验证 `L_data` 选 `best.pt`，早停 patience 为 15（2 轮线性 warmup 期不计入早停），余弦退火 40 轮（lr 2e-4 → 1e-5），最大 80 轮 |

运行名中的 `_ss0.2` 来自 `SS_FINAL_RATIO`，预测参数 `--mode tf` 也沿用旧命名。两者仅为兼容标记，当前实现无课程采样或 Teacher Forcing。

`config.py` 的物理权重为

```text
LAMBDA_PHYSICS = 0.002
LAMBDA_STRAIN = 0.001
LAMBDA_TEMP = 0.0001
PHYSICS_FIXED_WEIGHTS = True
PHYSICS_CURRICULUM_START = 1
```

验证以每个 2 秒文件的有效预测点为单位，先计算 Fc/Ft 的 R²、RMSE（N）及 persistence 基线，再跨文件平均，与测试评估口径一致。Persistence 将每块上下文末值保持到预测段末。`pooled_val_r2` 另将全部验证点拼接后分通道计算 R²，再取两通道均值。该值写入 `training_history.json` 的 `val_pooled_r2_scores` 和 `diagnosis_epoch.jsonl` 的 `pooled_val_r2`。旧的 `diagnosis_epoch.jsonl` 在 epoch 1 前清除。

## 数据从哪来

实验 ID 为 `{序号}-{转速}-{进给mm/min}-{切深μm}_{重复试次}`。例如 `0-1000-2-4_000` 是序号 0、1000 rpm、进给 2 mm/min、切深 4 μm、第 0 次重复。序号 `0-`、`1-` 表示不同实验组，原始文件名也允许小数进给。

2026-11-11 采集批次包含 94 个力 CSV 和 88 个振动 CSV，采样率分别为 10 kHz 和 20 kHz。参数表 `Dataset/cutting_parameters.csv` 共 94 行，列为 `file_name, n_rpm, v_f_mm_per_min, a_p_um, abnormal, abnormal_reason`。下图为代码默认路径与该批次的处理记录。

```text
Dataset/Data_raw/data/Data_cutting/ + Dataset/Data_raw/data/data_vibration/
    python data_align.py --realign             → Dataset/aligned/        （88 对）
    python extract_steady.py                    → Dataset/steady/         （87 个整段稳态窗）
    python process_dualrate.py                  → Dataset/Processed_dual/ （87 个 *_dual.npz）
    python extract_steady.py --fixed-duration 2 → Dataset/steady_2s/      （87 个 2 秒段）
```

当前检出中，`Data_raw/`、`steady_2s/`、`cutting_parameters.csv`、`PINN_constants.json` 和 `abnormal_remeasure_list.json` 位于仓库根目录。运行默认命令前需按 `Dataset/` 布局准备输入，训练还需提供该批次的 `Dataset/Processed_dual/split_dual.json`。当前检出缺少该划分文件及 `aligned/`、`steady/`、`Processed_dual/` 的生成物。

力文件 `…_000` 对应振动文件 `…_0000`。无对应振动的试次跳过。按批次记录，88 对中有 62 对截到振动可覆盖的时段，截后最短 44.8 s。当前代码取对齐后前 2 秒的 c/t 力与对应振动绝对值的平均相关系数，低于 0.15 时在 `Dataset/aligned/realign_summary.json` 中标记 `low_corr_warning`。

`process_dualrate.py` 按整段稳态窗裁切 aligned NPZ，在原采样率上分别滤波。两路力均为 Hampel → 100 Hz Butterworth 低通 → SavGol。两路振动默认是 Hampel → Butterworth 低通，目标 5000 Hz，上限为 0.45 倍 Nyquist（20 kHz 采样时约 4500 Hz）。

`*_dual.npz` 写入 `t_fc, Fx, Fz, t_vib, vib_x, vib_z`，四路未滤波信号 `Fx_raw, Fz_raw, vib_x_raw, vib_z_raw`，以及 `fs_fc, fs_vib`。两条时间轴以整段稳态起点为零。整段约 5.3–141.5 s，2 秒窗按 Fx 的局部变异系数选取，从 `Dataset/steady_2s/*_steady_meta.json` 读取并换算到该时间轴。

7 个未进入 `Processed_dual` 的试次记在 `Dataset/abnormal_remeasure_list.json`，参数表标为 `abnormal=True`。

| 文件 | 原因 |
|------|------|
| `0-1200-1.5-4_000/001`、`0-1200-2.4-5_000/001`、`0-1500-1.5-3_000/001` | 缺少对应振动文件，共 6 个 |
| `0-1000-1-1_000` | 已对齐，未找到至少 5 s 且 Fx 的 CV ≤ 0.18 的稳态段 |

`0-1000-1-1_001` 和 `0-1500-1-1_001` 按放宽后的 CV ≤ 0.18 规则保留，整段分别为 5.27 s 和 8.50 s。

### 训练、验证和测试划分

`Dataset/Processed_dual/split_dual.json` 按实验组划分，重复试次留在同一集合。该批次记录中，切深 1–5 μm 的 42 组用种子 42 按 7:2:1 划分。切深 6、7 μm 的两组全部留作外推测试。

| 集合 | 实验组 | 文件 |
|------|-------:|-----:|
| 训练 | 29 | 57 |
| 验证 | 8 | 16 |
| 测试，1–5 μm（`test_in_range`） | 5 | 10 |
| 测试，6–7 μm（`test_unseen_depth`） | 2 | 4 |
| 测试合计（`test`） | 7 | 14 |

范围内测试组为 `0-800-1-4`、`0-800-2-2`、`0-1000-1-2`、`0-1000-2-4`、`0-1200-1-4`。外推组为 `0-1000-2-6`、`0-1000-2-7`。7 个异常试次记在 `unused_abnormal`。四通道训练集统计写入 `Dataset/Processed_dual/normalization_stats_train_dual.json`。

## 模型和损失

`PINN_Transformer_Dual` 采用 Slim P2-A（`patch_phase_slim`），共有 451,589 个可训练参数。锚点 `anchor` 是每个窗口末尾一转内 Fc/Ft 的均值。两路分别对 Fc/Vc、Ft/Vt 分块编码，每块覆盖 1 ms。

```text
每路力 [F_ch − anchor_ch, ε, T] → 1D-CNN（P=10，步长 10）→ 150 个 48 维块
  加入 anchor_ch、归一化工况 (alpha_p, n, v_f) 和 9 维相位时间特征
每路振动 [v, |v|] → 步长 2 和 10 的两层 1D-CNN → 150 个 48 维块
  每块 20 个振动点，加入 mean(|v|) 与 RMS 的线性投影
对应力块和振动块 → 逐块 sigmoid 门控，将振动投影加到力特征上
c/t 两路拼接 → 共享 2 层 Transformer Encoder → memory [B, 150, 96]
5 个节点查询 → 共享 2 层 Transformer Decoder → 节点特征 [B, 5, 96]
  力头 → 5 个相对力节点，前接 t=0 的 last_rel → 分段线性插值并加回 anchor → [B, 50, 2]
  应变和温度头 → 各 5 个 sigmoid 节点 → 线性插值 → 各 [B, 50]
memory 的时间均值与 anchor 拼接 → 每窗应变率 [B]，在配置的对数区间内映射
```

编码器和解码器均使用 `d_model=96`、4 个注意力头、`dim_ff=192`、GELU 和 `norm_first=True`。两者的时钟均以上下文末端为零点。上下文块中心位于 −1495 至 −5 个采样步，预测节点位于 +10、+20、+30、+40、+50 步。每个时刻取主轴前 K=4 阶谐波的正弦与余弦（ω = 2π × rpm/60），再加上相对步数除以 1500，共 9 维。

`last_rel = force_ctx[:, -1:, :] - anchor` 将插值曲线起点固定在最后一次力观测。输出从下一采样点开始，在每个整毫秒处经过对应预测节点。`data_driven` 仅监督力头。

`loss.py` 的总损失为 `L = L_data + λ_physics·L_physics + λ_strain·L_strain + λ_temp·L_temp`。

- `L_data` 为归一化 Fc/Ft 的加权 MSE，默认等权 0.5:0.5（`LOSS_WEIGHT_FC = 0.5`、`LOSS_WEIGHT_FT = 0.5`）。可选的分通道方差惩罚默认关闭，启用时权重为 0.15。`data_fc`、`data_ft` 分别记录各通道的 MSE。
- `L_physics` 约束预测窗均值的合力幅值 `sqrt(Fc^2 + Ft^2 + 1e-12)`（N）。`physics_force_model` 默认取 `micro_turning_res`，目标为 `F_phys = c_s*F_shear + k_p*Le`。剪切项用每转进给 f 代替原式的 α_t = ap，`k_p*Le` 为刃口犁削力。残差按两路力跨度的合成尺度归一化后求 MSE。消融时取 `legacy_eq15`，目标切回原 Eq. 15。 `config.py` 已内置默认值 `c_s = 0.6746`、`k_p = 13.454 N/mm`（`edot_ref = 3162.3`）。可选运行 `calibrate_physics.py`，生成严格仅使用训练集的校准 JSON 以覆盖默认值。
- `L_strain` 约束预测窗内的平均应变接近 Oxley 参考应变（公式 6，`eps_ref = 1`）。
- `L_temp` 包含温度范围项及每窗参考温度项。`T_ref_K` 由过去 0.15 s 的 Fc 均值（N）、切深和每转进给 `f = 1000 * v_f / n_rpm`（μm/rev，`v_f` 为 mm/min）计算，限在 `[T_MIN, T_MAX]`。下界为室温，上界 `T_MAX = 1200 K`。考虑微车削低佩克莱数下的热传导，热量分配系数由宏观默认值 0.8 调为 `HEAT_TO_CHIP = 0.25`，避免小进给工况在 1200 K 上限饱和，仍为可调常数。

`config.py` 从 `Dataset/PINN_constants.json` 读取材料与几何常数。默认 `micro_turning_res` 基于刃口半径（500 μm）接触弧长 Le、每转进给 f 与公式 2、3、4 组合应力计算微车削合力；`legacy_eq15` 消融模式沿用原 Eq. 15 几何因子。公式 9 用 `d_um = 10`，公式 3 的晶界项用 `d_m = 1e-5` m。

## 命令与输出

准备好上述数据和划分后，从仓库根目录运行。独立诊断写入 `results/diagnosis_preflight.json`，训练也会在对应检查点目录写入开训诊断。

```bash
python process_dualrate.py
python data_loader_dual.py --smoke
python diagnose_transformer_dual.py

python calibrate_physics.py  # 可选，默认系数已内置
python train_transformer_dual.py --training-mode data_driven
python train_transformer_dual.py --training-mode physics_guided

python predict_transformer_dual.py --training-mode data_driven --mode tf --split test
python predict_transformer_dual.py --training-mode physics_guided --mode tf --split test

python evaluate_transformer_dual.py --training-mode data_driven
python evaluate_transformer_dual.py --training-mode physics_guided

python plot_exp_vs_baseline_compare.py
```

预测可用 `--split val` 导出验证文件。评估读取测试集预测，只对 `eval_mask` 为真的点计分。

| 模式 | 默认运行名 `{run_name}` |
|------|------------------------|
| `data_driven` | `transformer_dual_data_driven_c1500p50_r2_ss0.2` |
| `physics_guided` | `transformer_dual_physics_guided_c1500p50_r2_ss0.2_lp0p002` |

- 检查点与训练日志位于 `checkpoints/{run_name}/`，预测文件为 `predictions/{run_name}/{file_name}_pred_dual_tf.npz`。
- 评估图位于 `results/figures_data/{run_name}/`。报告为 `results/transformer_evaluation_report_dual_data_driven_p50.json` 和 `results/transformer_evaluation_report_dual_physics_guided_p50_lp0p002.json`。
- 红蓝对比图脚本按当前配置读取两种模式的预测，并按物理权重生成输出目录。当前默认写入 `results/figures_data/compare_tf_2s_lp0p002/`，每个测试文件输出 Fc/Ft 的 `{file_name}_{ch}_tf_overlay.png` 及 `{file_name}_tf_metrics.png`。

## 双通道测试结果（待跑）

两种模式均需从头训练。旧单通道及旧版逐点 `p500` 检查点均与当前 `patch_phase_slim`（`p50`）不兼容，`predict_transformer_dual.py` 会按 `dual.arch`、`pred_len` 与权重维度严格校验。下表待填入各测试范围内逐文件计算后跨文件平均的 Fc/Ft 指标。

| 运行 | 测试范围 | 文件数 | Fc RMSE (N) | Fc R² | Ft RMSE (N) | Ft R² |
|------|----------|-------:|------------:|------:|------------:|------:|
| `data_driven` | 全体 | 14 | — | — | — | — |
| `data_driven` | 1–5 μm | 10 | — | — | — | — |
| `data_driven` | 6–7 μm | 4 | — | — | — | — |
| `physics_guided`（`_lp0p002`） | 全体 | 14 | — | — | — | — |
| `physics_guided`（`_lp0p002`） | 1–5 μm | 10 | — | — | — | — |
| `physics_guided`（`_lp0p002`） | 6–7 μm | 4 | — | — | — | — |

## 代码各管什么

| 文件 | 作用 |
|------|------|
| `config.py` | 通道映射、物理常数、滑窗、训练权重与输出路径 |
| `data_align.py` | 原始力–振配对与时间对齐，输出对齐数据和质量记录 |
| `extract_steady.py` | 按 Fx 找整段稳态窗，并在其内选 2 秒窗 |
| `process_dualrate.py` | 原生速率稳态裁切与四通道滤波，输出 NPZ、元数据和滤波对比图 |
| `data_process_v2.py` | Dynoware CSV 读取及 Butterworth 低通、SavGol、FFT |
| `data_loader_dual.py` | 读划分，裁 2 秒段，统计训练集四通道极值，构建滑窗 DataLoader |
| `data_utils.py` | 工况表、实验组、对齐数据及划分的共用读写与解析 |
| `scaler.py` | 四通道独立 Min-Max、工况和物理量归一化及 scaler 序列化 |
| `model_transformer_dual.py` | c/t 分块卷积、振动包络门控融合、主轴相位条件和节点插值 |
| `formulas.py` | 微车削合力公式（`formula_1_micro_turning_res`）及 Eq. 15 消融公式、材料本构、窗口参考应变与温度 |
| `calibrate_physics.py` | 基于训练集稳态均值非负 OLS 标定微车削合力系数 c_s、k_p（可选，config.py 已内置默认值） |
| `loss.py` | 双通道数据损失及合力、应变、温度约束 |
| `train_transformer_dual.py` | 两种模式训练、逐文件验证、早停、保存检查点及历史 |
| `diagnose_transformer_dual.py` | 开训前检查划分、张量、相位时间轴、解码和梯度，训练中检查数值健康 |
| `predict_transformer_dual.py` | 对 2 秒稳态段逐块预测，输出双通道预测、基线和评估掩码 |
| `evaluate_transformer_dual.py` | 读取测试预测，按文件、通道及切深子集汇总指标，生成报告与图 |
| `eval_utils.py` | 通用回归指标和单文件预测绘图 |
| `plot_exp_vs_baseline_compare.py` | 两种模式的测试集 Fc/Ft 预测叠图和指标对比 |
| `plot_pipeline_stages.py` | 原始、对齐和稳态阶段的示意图 |

## 已移除项

- 物理公式中的 `formula_1_F`、`shear_angle_formula` 与尺寸效应系数。Eq. 15 由 `formula_1_complete` 计算，剪切角来自材料常数文件。
- `USE_FORCE_CHANNEL`、`USE_VIB_CHANNEL` 及旧单通道的模型、归一化与预测接口。`Processed_dual` 的写入字段已去掉 Fy、vib_y 及对应原始信号。
- 分支全局位置编码 `pos_enc_branch`、`_causal_mask`、自回归预测、课程采样及预测力和物理损失路径中的 `[-1.5, 1.5]` 硬截断。
- `t_norm`、旧的 `FILE_SPLIT` 及力降采样到 1 kHz 的入口。
- 逐点高频 `SinusoidalPositionalEncoding` 与 2 子步 `LocalForceVibCrossAttention`（`substep_pos`），已替换为 Slim P2-A 主轴相位特征与局部振动包络门控。
