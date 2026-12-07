# PINN-Transformer 双速率 — TC4 微切削力预测

当前版本 **v2.0.0**（[VERSION](VERSION) · [CHANGELOG.md](CHANGELOG.md)）

用双速率力–振信号同时预测 TC4 微切削的主切削力 Fc 和推力 Ft，通过 M0–M3 比较主轴运动学、软物理约束和解码器物理先验的贡献。

## 当前协议

| 项 | 做法 |
|----|------|
| c/t 两路 | c 路为 Fc = Fz、Vc = vib_x，t 路为 Ft = Fx、Vt = vib_z。张量末维固定为力 `[Fc, Ft]`、振动 `[Vc, Vt]` |
| 窗口 | 力 10 kHz，1500 点上下文（0.15 s）→ 50 点预测（5 ms）。训练滑窗步长为 101 点，验证及单块推理步长为 50 点 |
| 振动 | 原生振动 20 kHz，模型内 `VIB_RATIO_MODEL = 2`。原生比率为 1 时按零阶保持重复到 2 |
| 稳态 | 整段稳态滤波后，训练、验证、测试和预测统一按 `Dataset/steady_2s/` 的元数据裁出每个文件的 2 秒段 |
| 归一化 | Fc、Ft、Vc、Vt 分通道 Min-Max，统计量只来自训练文件的 2 秒段，训练范围映射到 `[-1, 1]`。切深 1–5 μm、转速 800–1500 rpm、进给 1–2 mm/min 分别映射到 `[0, 1]`。切深 6、7 μm 可超出归一化范围 |
| 解码 | 每块并行查询 1–5 ms 的五个节点并线性插值。未来真实力只用于监督或计分 |
| 训练档位 | `--ablation-mode {m0,m1,m2,m3}`，默认 M3。兼容参数 `--training-mode data_driven` 和 `--training-mode physics_guided` 分别映射到 M0 和 M3，两类参数互斥 |
| 力掩码 | 四档均仅在训练中按样本独立均匀抽样，以 `FORCE_MASK_P = 0.15` 的概率同时屏蔽整个 1500 点 Fc/Ft 上下文。振动、工况和未来力标签照常使用，验证关闭随机掩码 |
| 温度闭合 | `solve_process_refs` 只用工况和标定系数求解自洽温度及力先验，温度参考和力先验均不依赖实测力 |
| 推理协议 | `tf` 每块刷新实测力，`cold_start` 全程无实测力输入，`rollout` 从实测上下文启动并递推 250 ms。三者均使用各块的因果振动上下文 |
| 检查点 | `DUAL_SCHEMA_VERSION = 2`，元数据记录档位及 `decoder_mode = 'residual_design_c'` |
| 选模 | 四档默认从第 1 轮按验证 `L_data` 选 `best.pt`。选模和早停指标独立跟踪，默认都用 `L_data`。早停 patience 为 15，2 轮线性 warmup 期不累计 patience，随后 40 轮余弦退火（lr 2e-4 → 1e-5），最多 80 轮 |

### M0–M3 消融

表中力输入通道数按每个分支计，暖态指 `force_valid=True`，冷态也适用于训练中被屏蔽的窗口。

| 档位 | 位置编码（PE） | 暖态锚点 | 冷态锚点 | 力输入通道 | 输出头与损失 | 解码器锚点条件 |
|------|----------------|----------|----------|------------|--------------|----------------|
| M0 Pure Black-Box | 固定正弦 | 全窗口力均值 | 归一化空间的零值 | 1，`F_ch − anchor_ch` | 力头，`L_data` | `effective_anchor` |
| M1 + Spindle Kinematics | 主轴四阶谐波 | 尾段一转力均值 | 归一化空间的零值 | 1，`F_ch − anchor_ch` | 力头，`L_data` | `effective_anchor` |
| M2 + Soft Dual-Component Physics | 主轴四阶谐波 | 尾段一转力均值 | 归一化空间的零值 | 3，相对力、`eps_ctx`、`T_ctx` | 力、应变、温度头，`L_data` + 三项物理损失 | `effective_anchor` |
| M3 Full Phy / Design C | 主轴四阶谐波 | 尾段一转力均值 | `P_mech_norm` | 3，相对力、`eps_ctx`、`T_ctx` | 力、应变、温度头，`L_data` + 三项物理损失 | `effective_anchor - P_mech_norm` |

M0 与 M1 参数量相同，M2 与 M3 参数量相同。四档都使用归一化工况（含转速）。M0 的固定位置编码和暖态锚点对原始 RPM 不敏感。

验证按文件计算 Fc/Ft 的 R²、RMSE（N）及 persistence 基线，再跨文件平均。Persistence 将每块上下文末值保持到预测段末。`pooled_val_r2` 将全部有效验证点拼接后分通道计算 R²，再取两通道均值，分别写入 `training_history.json` 的 `val_pooled_r2_scores` 和 `diagnosis_epoch.jsonl` 的 `pooled_val_r2`。旧的 `diagnosis_epoch.jsonl` 在第 1 轮前清除。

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

当前检出中，`Data_raw/`、`steady_2s/`、`cutting_parameters.csv`、`PINN_constants.json` 和 `abnormal_remeasure_list.json` 位于仓库根目录。运行默认命令前需按 `Dataset/` 布局准备数据输入和划分。`config.py` 优先读取 `Dataset/PINN_constants.json`，缺失时读取根目录的同名文件。当前检出缺少该划分文件及 `aligned/`、`steady/`、`Processed_dual/` 的生成物。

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

`PINN_Transformer_Dual` 沿用 Slim P2-A（`patch_phase_slim`），分别对 Fc/Vc 和 Ft/Vt 分块编码。每块 1 ms，包含 10 个力点和 20 个振动点。

```text
每路力输入（见消融表）→ P=10、步长 10 的 1D-CNN 分块及局部卷积 → 150 个 48 维块
  每块加入有效锚点、归一化工况和 9 维位置／时间特征
每路振动 [v, |v|] → 步长 2 和 10 的两层 1D-CNN → 150 个 48 维块
  每块加入 mean(|v|) 与 RMS 的线性投影
对应力块和振动块 → 逐块 sigmoid 门控融合
c/t 两路拼接 → 共享 2 层 Transformer Encoder → memory [B, 150, 96]
5 个节点查询（last_rel、解码器锚点条件、工况及位置／时间特征）
  → 共享 2 层 Transformer Decoder → 节点特征 [B, 5, 96]
  力头 → 5 个相对力节点，前接 t=0 的 last_rel → 线性插值并加回有效锚点 → [B, 50, 2]
  仅 M2/M3，应变和温度头 → 各 5 个 sigmoid 节点 → 线性插值 → 各 [B, 50]
```

编码器和解码器均使用 `d_model=96`、4 个注意力头、`dim_ff=192`、GELU 和 `norm_first=True`。时钟以上下文末端为零点。上下文块中心位于 −1495 至 −5 步，预测节点位于 +10、+20、+30、+40、+50 步。9 维特征由 4 对正弦／余弦和相对步数除以 1500 构成。M0 用块索引，M1–M3 用主轴相位（ω = 2π × rpm/60）。

暖态下，`last_rel = F_last − effective_anchor`，插值从实测末点开始。冷态下，`force_valid=False` 将相对力输入和 `last_rel` 置零，使用表中的冷态锚点。M3 的 Design C 将 `effective_anchor - P_mech_norm` 送入解码器查询，输出仍以 `effective_anchor` 为基准。

所有档位均已移除可训练的 `head_edot`。M2/M3 返回每窗确定性的 `edot_kin = Vs/(sqrt(3)*Le)`（s⁻¹），M0/M1 只返回力预测及空的物理输出。切削速度 `Vc = π D rpm / 60` 及剪切速度 `Vs = Vc cos(α₀) / cos(φ − α₀)` 以 mm/s 计。工件直径 `D = 2.9 mm` 来自 `PINN_constants.json`，`Le` 为刀尖接触长度（mm），刀尖半径为 500 μm。

`loss.py` 的总损失为 `L = L_data + λ_physics·L_physics + λ_strain·L_strain + λ_temp·L_temp`。M0/M1 的三项物理权重为零。M2/M3 从第 1 轮起使用固定权重 `0.002 / 0.001 / 0.0001`（力／应变／温度）。

- `L_data` 为归一化 Fc/Ft 的加权 MSE，默认等权 0.5:0.5。分通道方差惩罚默认关闭，启用时权重为 0.15。
- `L_physics` 默认使用 `micro_turning_dual`。取预测窗有效点的平均力、应变、温度和应变率，按 `formula_1_micro_turning_dual` 算出两路物理目标 `F_ch = c_s_ch·F_shear + k_p_ch·Le`。反归一化后的预测力残差按各通道力跨度缩放后求 MSE，默认 Fc/Ft 等权。剪切项使用每转进给 `f = 1000*v_f/n_rpm`（μm/rev，`v_f` 为 mm/min）。
- 双分量默认系数由 `get_dual_physics_calibration()` 提供。Fc 的 `c_s_fc = 0.27064`、`k_p_fc = 5.27725 N/mm`，Ft 的 `c_s_ft = 0.78040`、`k_p_ft = 11.88109 N/mm`。旧 `physics_calibration_train.json` 只用于合力标定。`L_physics` 仍保留 `micro_turning_res` 和 `legacy_eq15` 合力分支。M2/M3 推理要求检查点含完整的双分量标定元数据，直接切换合力损失后训练得到的检查点不满足该要求。
- `L_strain` 约束预测窗内的平均应变接近 Oxley 参考应变（公式 6，`eps_ref = 1`）。
- `L_temp` 包含温度范围项和参考温度项。`solve_process_refs` 用切深、转速、进给和双分量标定，在 `[T_MIN, T_MAX] = [293.15, 1200] K` 内二分求解热平衡固定点。闭合使用物理模型给出的 Fc 和 `HEAT_TO_CHIP = 0.25`。同一次求解给出 `T_ref_K`、`edot_kin` 及两路力先验 `P_mech`，归一化后得到 `P_mech_norm`。M2/M3 的 `eps_ctx` 和 `T_ctx` 为按工况生成的归一化参考值。

公式 9 用 `d_um = 10` 动态计算 C1，公式 3 的晶界项用 `d_m = 1e-5` m。

## 命令与输出

准备好数据和划分后，从仓库根目录运行。独立诊断写入 `results/diagnosis_preflight.json`，训练在对应检查点目录写入开训诊断。诊断按档位检查原始 RPM 响应、先验耦合及屏蔽窗口的零泄漏。

```bash
python process_dualrate.py
python data_loader_dual.py --smoke
python diagnose_transformer_dual.py --ablation-mode m3
```

### Phase 1：M0 与 M3

```bash
for am in m0 m3; do
    python train_transformer_dual.py --ablation-mode "$am" || break
    for mode in tf cold_start rollout; do
        python predict_transformer_dual.py --ablation-mode "$am" --mode "$mode" --split test &&
            python evaluate_transformer_dual.py --ablation-mode "$am" --mode "$mode"
    done
done

python plot_exp_vs_baseline_compare.py
```

### Phase 2：M1 与 M2

```bash
for am in m1 m2; do
    python train_transformer_dual.py --ablation-mode "$am" || break
    for mode in tf cold_start rollout; do
        python predict_transformer_dual.py --ablation-mode "$am" --mode "$mode" --split test &&
            python evaluate_transformer_dual.py --ablation-mode "$am" --mode "$mode"
    done
done
```

| 协议 | 可用力历史 | 评估口径 |
|------|------------|----------|
| `tf` | 每个 5 ms 块刷新 150 ms 实测力 | 逐块在线跟踪，使用上下文末值 persistence 基线 |
| `cold_start` | 全程 `force_valid=False`，使用工况和实时振动 | 对照纯先验 `P_mech`，分通道报告有符号偏差（预测 − 真值）和去均值波形 RMSE |
| `rollout` | 每个独立起点用 150 ms 实测力初始化，锁定起点锚点并回填预测 50 块 | 分别统计结束于 5/25/50/100/250 ms 的预测块，含偏差、去均值波形 RMSE、起点锚点及末值 persistence 基线 |

`tf` 和 `cold_start` 按 `eval_mask` 计分。`rollout` 按完整起点和指定提前量计分。预测可用 `--split val` 导出验证文件，评估脚本读取测试集划分。

| 档位 | 默认运行名 `{run_name}` |
|------|-------------------------|
| M0 | `transformer_dual_v2_m0_c1500p50_r2_mask0p15` |
| M1 | `transformer_dual_v2_m1_c1500p50_r2_mask0p15` |
| M2 | `transformer_dual_v2_m2_c1500p50_r2_mask0p15_lp0p002` |
| M3 | `transformer_dual_v2_m3_c1500p50_r2_mask0p15_lp0p002` |

- 检查点和训练日志位于 `checkpoints/{run_name}/`，预测文件为 `predictions/{run_name}/{file_name}_pred_dual_{mode}.npz`。
- 评估图位于 `results/figures_data/{run_name}/`，报告为 `results/transformer_evaluation_report_dual_v2_{am}_p50_mask0p15[_lp0p002][_{cold_start|rollout}].json`。`{am}` 为 `m0`–`m3`，`_lp0p002` 只用于 M2/M3，`tf` 省略协议后缀。
- 对比图脚本默认读取 M0 和 M3 的 `tf` 预测，写入 `results/figures_data/compare_tf_2s_lp0p002/`，每个测试文件输出 Fc/Ft 的 `{file_name}_{ch}_tf_overlay.png` 及 `{file_name}_tf_metrics.png`。

## 双通道测试结果（待跑）

四档均需使用 schema 2 检查点。预测入口严格校验 schema、解码器标记、模型规格和权重，拒绝旧版或未版本化检查点，以及与 CLI 档位不一致的检查点。

`tf` 和 `cold_start` 每格依次为 **Fc RMSE（N）/ R²，Ft RMSE（N）/ R²**，逐文件计算后跨文件平均。

| 协议 | 测试范围 | 文件数 | M0 | M1 | M2 | M3 |
|------|----------|-------:|----|----|----|----|
| `tf` | 全体 | 14 | — | — | — | — |
| `tf` | 1–5 μm | 10 | — | — | — | — |
| `tf` | 6–7 μm | 4 | — | — | — | — |
| `cold_start` | 全体 | 14 | — | — | — | — |
| `cold_start` | 1–5 μm | 10 | — | — | — | — |
| `cold_start` | 6–7 μm | 4 | — | — | — | — |

`rollout` 下表记录全体测试文件的分提前量指标，每格同样按 Fc、Ft 分别填写 RMSE 和 R²。范围内和外推子集按报告的 `in_range` 和 `unseen_depth` 汇总。

| 提前量（ms） | M0 | M1 | M2 | M3 |
|-------------:|----|----|----|----|
| 5 | — | — | — | — |
| 25 | — | — | — | — |
| 50 | — | — | — | — |
| 100 | — | — | — | — |
| 250 | — | — | — | — |

## 代码各管什么

| 文件 | 作用 |
|------|------|
| `VERSION` | 当前仓库版本号 |
| `CHANGELOG.md` | 版本变更记录及版本号约定 |
| `config.py` | 档位、schema、力掩码、标定系数、物理常数路径、训练参数与版本化输出路径 |
| `data_align.py` | 原始力–振配对与时间对齐，输出对齐数据和质量记录 |
| `extract_steady.py` | 按 Fx 找整段稳态窗，并在其内选 2 秒窗 |
| `process_dualrate.py` | 原生速率稳态裁切与四通道滤波，输出 NPZ、元数据和滤波对比图 |
| `data_process_v2.py` | Dynoware CSV 读取及 Butterworth 低通、SavGol、FFT |
| `data_loader_dual.py` | 读取划分和 2 秒窗，校验训练集 scaler 缓存，构建滑窗及无实测力泄漏的工况参考 |
| `data_utils.py` | 工况表、实验组、对齐数据及划分的共用读写与解析 |
| `scaler.py` | 四通道独立 Min-Max、工况和物理量归一化及 scaler 序列化 |
| `model_transformer_dual.py` | 分档编码和锚点、力输入掩码、振动门控融合、Design C 查询与节点插值 |
| `formulas.py` | 双分量微车削、合力兼容公式、材料本构、运动学应变率及自洽温度闭合 |
| `calibrate_physics.py` | 对合力模型的 c_s、k_p 做非负 OLS 标定 |
| `loss.py` | 双通道数据损失、窗口平均力物理损失、应变和温度约束及目标掩码处理 |
| `train_transformer_dual.py` | 四档训练与训练专用力掩码、逐文件验证、独立选模和早停、schema 2 检查点 |
| `diagnose_transformer_dual.py` | 按档位检查划分、相位、先验耦合、零泄漏和梯度，跟踪训练数值健康 |
| `predict_transformer_dual.py` | 严格校验检查点并执行三种推理协议，导出双通道预测与基线 |
| `evaluate_transformer_dual.py` | 按协议、文件、通道和切深子集评估，按提前量汇总滚动指标 |
| `eval_utils.py` | 通用回归指标和单文件预测绘图 |
| `plot_exp_vs_baseline_compare.py` | M0/M3 的 `tf` 测试集 Fc/Ft 叠图和指标对比 |
| `plot_pipeline_stages.py` | 原始、对齐和稳态阶段的示意图 |

## 已移除项

- 物理公式中的 `formula_1_F`、`shear_angle_formula` 与尺寸效应系数。Eq. 15 由 `formula_1_complete` 计算，剪切角来自材料常数文件。
- `USE_FORCE_CHANNEL`、`USE_VIB_CHANNEL` 及旧单通道的模型、归一化与预测接口。`Processed_dual` 的写入字段已去掉 Fy、vib_y 及对应原始信号。
- 分支全局位置编码 `pos_enc_branch`、`_causal_mask`、块内逐点自回归解码、课程采样及预测力和物理损失路径中的 `[-1.5, 1.5]` 硬截断。
- `t_norm`、旧的 `FILE_SPLIT` 及力降采样到 1 kHz 的入口。
- 逐点高频 `SinusoidalPositionalEncoding` 与 2 子步 `LocalForceVibCrossAttention`（`substep_pos`），已替换为 Slim P2-A 的分块位置特征与局部振动包络门控。
- 全部档位的可训练 `head_edot`，以及 M0/M1 的应变／温度头和力 tokenizer 中的 `eps_ctx`、`T_ctx` 输入。
- `PINN_constants.json` 中单位有误的旧 `C1_MPa` 值（约 135127.8）。
- 训练和推理主路径中按窗口实测 Fc 计算参考温度的做法，以及评估中为 M0/M1 合成有限差分 `epsilon_dot` 的后备路径。
