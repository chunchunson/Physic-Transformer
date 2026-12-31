# PINN-Transformer 双速率 — TC4 微切削力预测

当前版本 **v3.4.0**（[VERSION](VERSION) · [CHANGELOG.md](CHANGELOG.md)）

用双速率力–振信号同时预测 TC4 微切削的主切削力 Fc 和推力 Ft，通过 M0–M2 比较主轴运动学和双分量软物理约束的贡献。

## 当前协议

| 项 | 做法 |
|----|------|
| c/t 两路 | c 路为 Fc = Fz、Vc = vib_x，t 路为 Ft = Fx、Vt = vib_z。张量末维固定为力 `[Fc, Ft]`、振动 `[Vc, Vt]` |
| 窗口 | 力 10 kHz，1500 点上下文（0.15 s）→ 50 点预测（5 ms）。训练滑窗步长为 101 点，验证及单块推理步长为 50 点 |
| 振动 | 原生振动 20 kHz，模型内 `VIB_RATIO_MODEL = 2`。原生比率为 1 时按零阶保持重复到 2 |
| 稳态 | 按 `Dataset/steady_2s/` 确定 2 秒段。力和振动输入逐窗独立滤波，预测起点及之后的样本不参与该窗输入 |
| 归一化 | Fc、Ft、Vc、Vt 分通道 Min-Max，统计量只来自训练文件的 2 秒段，训练范围映射到 `[-1, 1]`。切深 1–5 μm、转速 800–1500 rpm、进给 1–2 mm/min 分别映射到 `[0, 1]`。切深 6、7 μm 可超出归一化范围 |
| 解码 | 每块并行查询 1–5 ms 的五个节点并线性插值。未来真实力只用于监督或计分 |
| 训练档位 | `--ablation-mode {m0,m1,m2,m2_ch1,m2_ch1_lp0,m2_ch1_lp0_det,m0s,m1s,m2r,m2r_lr0,m2r_badtau}`，默认档位为 M2，后五个为再生效应对照组，`m2_ch1`、`m2_ch1_lp0` 与 `m2_ch1_lp0_det` 为隔离剪枝与诊断消融档位。`--training-mode data_driven` 和 `--training-mode physics_guided` 分别映射到 M0 和 M2，两类参数互斥。无参训练依次运行 M0 与 M2 |
| 少样本曲线 | `--train-fraction`（默认 `1.0`，支持 `0.25` / `0.50` 等）与 `--subset-seed`（默认 `42`）。按切深分层、轮内均衡转速与进给，确定性嵌套抽样 25%（7 组）⊂ 50%（15 组）⊂ 100%（29 组），验证集和测试集固定。比例低于 `1.0` 时自动使用子集归一化缓存与零泄露双分量自洽标定 |
| 力掩码 | 默认 `FORCE_MASK_P = 0.0`，关闭训练期随机整窗力屏蔽，专注热态跟踪、跨切深外推与滚动预测。保留 `force_valid=False` 接口供 `cold_start` 零样本断传感测试和零泄漏诊断使用 |
| 温度闭合 | `solve_process_refs` 只用工况和标定系数求解自洽温度及力先验，温度参考和力先验均不依赖实测力 |
| 推理协议 | `tf` 每块刷新实测力，`cold_start` 全程无实测力输入，`rollout` 从实测上下文启动并递推 250 ms。三者均使用各块的因果振动上下文 |
| 检查点 | `DUAL_SCHEMA_VERSION = 2`，元数据记录档位及 `decoder_mode = 'residual_anchor'` |
| 选模 | 三档默认从第 1 轮按验证 `L_data` 选 `best.pt`。选模和早停指标独立跟踪，默认都用 `L_data`。早停 patience 为 15，2 轮线性 warmup 期不累计 patience，随后 40 轮余弦退火（lr 2e-4 → 1e-5），最多 80 轮 |

### M0–M2 消融

表中力输入通道数按每个分支计，暖态指 `force_valid=True`，冷态指 `force_valid=False`。

| 档位 | 位置编码（PE） | 暖态锚点 | 冷态锚点 | 力输入通道 | 输出头与损失 | 解码器锚点条件 |
|------|----------------|----------|----------|------------|--------------|----------------|
| M0 Pure Black-Box | 固定正弦 | 全窗口力均值 | 归一化空间的零值 | 1，`F_ch − anchor_ch` | 力头，`L_data` | `effective_anchor` |
| M1 + Spindle Kinematics | 主轴四阶谐波 | 尾段一转力均值 | 归一化空间的零值 | 1，`F_ch − anchor_ch` | 力头，`L_data` | `effective_anchor` |
| M2 + Soft Dual-Component Physics | 主轴四阶谐波 | 尾段一转力均值 | 归一化空间的零值 | 3，相对力、`eps_ctx`、`T_ctx` | 力、应变、温度头，`L_data` + 三项物理损失 | `effective_anchor` |
| M2_ch1 | 主轴四阶谐波 | 尾段一转力均值 | 归一化空间的零值 | 1，`force_in_channels=1`、`use_phys_ctx=False` | 力、应变、温度头，`L_data` + 三项物理损失 | `effective_anchor` |
| M2_ch1_lp0 | 主轴四阶谐波 | 尾段一转力均值 | 归一化空间的零值 | 1，`force_in_channels=1`、`use_phys_ctx=False` | 力、应变、温度头，`L_data + L_strain + L_temp`，`λ_physics=0` | `effective_anchor` |
| M2_ch1_lp0_det | 主轴四阶谐波 | 尾段一转力均值 | 归一化空间的零值 | 1，`force_in_channels=1`、`use_phys_ctx=False` | 力、应变、温度头，`L_data + L_strain + L_temp`，`λ_physics=0`，辅助头输入 `y.detach()` | `effective_anchor` |

M0 与 M1 参数量相同。各档使用归一化工况（含转速）。M0 的固定位置编码和暖态锚点对原始 RPM 不敏感。

### 再生效应对照组（m0s / m1s / m2r）

车削时刀具切过上一转留下的表面，当前力波动与前一转、前两转的力波动相关。`m2r` 把这一关系写成可辨识的物理分支：

```text
δF_phys(t) = a₁·δF(t − τ) + a₂·δF(t − 2τ)，τ = 60 / rpm
F_pred = 锚点 + δF_phys + 网络残差
L = L_data + λ_regen·MSE(F_pred, 锚点 + δF_phys)，λ_regen = 0.05
```

`a₁`、`a₂` 按 Fc/Ft 分别学习，只读取历史力。残差损失等价于限制网络残差的大小，系数主要由 `L_data` 辨识。这是物理引导的混合模型加方程残差约束，不求解微分方程。

| 档位 | 相对上一档的变化 | 用途 |
|------|------------------|------|
| `m0s` | M0 + 力信号放大 25 倍 | 纯数据基线 |
| `m1s` | 主轴谐波编码 + 一转锚点 | 主轴运动学 |
| `m2r` | 再生延迟分支 + `L_regen`，多 4 个参数 | 新 M2 |
| `m2r_lr0` | `m2r` 去掉 `L_regen` | 区分物理分支与损失的贡献 |
| `m2r_badtau` | `m2r` 的延迟改为 0.7 转 | 错误物理对照，参数量相同 |

三档的训练设置和信号放大相同。λ 等选择只看验证集，测试集在方案确定后再用。新档位尚无完整训练结果。评估时自动与同编号、同种子的 `m0s` 比较。每个随机种子使用不同的运行编号：

```bash
for seed in 1 2 3; do
    for am in m0s m1s m2r m2r_badtau; do
        python train_transformer_dual.py --ablation-mode "$am" --seed "$seed" --run-id "regen-s$seed" || break 2
    done
done
```

预测和评估沿用下文命令，把档位换成上表名称，`--run-id` 与训练一致。改过 `--lambda-regen` 时，预测和评估也要传同一数值。

验证按文件计算 Fc/Ft 的 R²、RMSE（N）及 persistence 基线，再跨文件平均。Persistence 将每块上下文末值保持到预测段末。`pooled_val_r2` 将全部有效验证点拼接后分通道计算 R²，再取两通道均值，分别写入 `training_history.json` 的 `val_pooled_r2_scores` 和 `diagnosis_epoch.jsonl` 的 `pooled_val_r2`。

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

**P0 历史输入** 训练、验证和预测从 `*_dual.npz` 的四路 `*_raw` 取数。每个预测起点向前取 150 ms，可再借用此前最多 100 ms 的真实数据预热。先在这段历史内做 Hampel，再使用默认双向低通和力通道 SG 的等效权重（中心两侧各 50 ms）。边界截断后按剩余权重和归一化，只送入最后 150 ms。预热不足时保留完整样本，输入或标签不完整时跳过。

离线平滑力继续用作标签，训练集归一化与物理标定沿用原流程。末值基线取历史窗最后一个滤波值。`rollout` 只在起点读取实测力，之后回填预测力并逐块更新振动。P0 的检查点、预测和评估报告名包含 `_p0_`，下文旧版实测分数不代表 P0 的重训结果。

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

V3 只对训练组做确定性嵌套抽样，25%（7 组）⊂ 50%（15 组）⊂ 100%（29 组）。验证集固定为 8 组，测试集固定为 7 组 / 14 文件。子集归一化统计按比例和种子分别写入 `normalization_stats_train_dual_f0p25_s42.json` 等文件，保留 100% 的统计文件。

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
  M2 及其隔离消融档位，应变和温度头 → 各 5 个 sigmoid 节点 → 线性插值 → 各 [B, 50]
```

编码器和解码器均使用 `d_model=96`、4 个注意力头、`dim_ff=192`、GELU 和 `norm_first=True`。时钟以上下文末端为零点。上下文块中心位于 −1495 至 −5 步，预测节点位于 +10、+20、+30、+40、+50 步。9 维特征由 4 对正弦／余弦和相对步数除以 1500 构成。M0 用块索引，M1–M2 用主轴相位（ω = 2π × rpm/60）。

暖态下，`last_rel = F_last − effective_anchor`，插值从实测末点开始。冷态下，`force_valid=False` 将相对力输入和 `last_rel` 置零，使用表中的冷态锚点。三档均将 `effective_anchor` 直接传入解码器查询，并以该锚点为基准输出力预测。

所有档位均已移除可训练的 `head_edot`。M2 返回每窗确定性的 `edot_kin = Vs/(sqrt(3)*Le)`（s⁻¹），M0/M1 只返回力预测及空的物理输出。切削速度 `Vc = π D rpm / 60` 及剪切速度 `Vs = Vc cos(α₀) / cos(φ − α₀)` 以 mm/s 计。工件直径 `D = 2.9 mm` 来自 `PINN_constants.json`，`Le` 为刀尖接触长度（mm），刀尖半径为 500 μm。

`loss.py` 的总损失为 `L = L_data + λ_physics·L_physics + λ_strain·L_strain + λ_temp·L_temp`。M0/M1 的三项物理权重为零。M2 与 M2_ch1 从第 1 轮起使用固定权重 `0.0002 / 0.001 / 0.0001`（力／应变／温度）。M2_ch1_lp0 通过 `lambda_physics_override=0.0` 仅关闭 `L_physics`，保留应变与温度监督。

- `L_data` 为归一化 Fc/Ft 的加权 MSE，默认等权 0.5:0.5。分通道方差惩罚默认关闭，启用时权重为 0.15。
- `L_physics` 默认使用 `micro_turning_dual`。取预测窗有效点的平均力、应变、温度和应变率，按 `formula_1_micro_turning_dual` 算出两路物理目标 `F_ch = c_s_ch·F_shear + k_p_ch·Le`。反归一化后的预测力残差按各通道力跨度缩放后求 MSE，默认 Fc/Ft 等权。剪切项使用每转进给 `f = 1000*v_f/n_rpm`（μm/rev，`v_f` 为 mm/min）。
- 双分量默认系数由 `get_dual_physics_calibration()` 提供。Fc 的 `c_s_fc = 0.27064`、`k_p_fc = 5.27725 N/mm`，Ft 的 `c_s_ft = 0.78040`、`k_p_ft = 11.88109 N/mm`。旧 `physics_calibration_train.json` 只用于合力标定。`L_physics` 仍保留 `micro_turning_res` 和 `legacy_eq15` 合力分支。M2 推理要求检查点含完整的双分量标定元数据，直接切换合力损失后训练得到的检查点不满足该要求。
- `L_strain` 约束预测窗内的平均应变接近 Oxley 参考应变（公式 6，`eps_ref = 1`）。
- `L_temp` 包含温度范围项和参考温度项。`solve_process_refs` 用切深、转速、进给和双分量标定，在 `[T_MIN, T_MAX] = [293.15, 1200] K` 内二分求解热平衡固定点。闭合使用物理模型给出的 Fc 和 `HEAT_TO_CHIP = 0.25`。同一次求解给出无实测力泄漏的 `T_ref_K`、`edot_kin` 和双分量力先验 `P_mech`。M2 使用求解得到的归一化参考应变和温度作为 `eps_ctx` 和 `T_ctx`，并将 `T_ref_K` 和 `edot_kin` 用于物理损失。`cold_start` 使用 `P_mech` 作为纯物理先验基线。

公式 9 用 `d_um = 10` 动态计算 C1，公式 3 的晶界项用 `d_m = 1e-5` m。

## 命令与输出

准备好数据和划分后，从仓库根目录运行。独立诊断写入 `results/diagnosis_preflight_{日期时间}.json`，训练在对应检查点目录写入开训诊断。诊断按档位检查原始 RPM 响应和屏蔽窗口的零泄漏。

```bash
python process_dualrate.py
python data_loader_dual.py --smoke
python diagnose_transformer_dual.py --ablation-mode m2
```

无参运行 `python train_transformer_dual.py` 依次训练 M0 与 M2。完整消融可按下例训练三档并评估。`tf` 和 `rollout` 为主要协议，`cold_start` 用于零样本断传感压力测试。

**运行编号** 训练默认用当前日期时间作编号（如 `20261230-035100`），结束时打印。预测、评估和对比图必须用 `--run-id` 指定编号。各档分开训练时应共用一个编号，评估才能找到同组 M0 基线。检查点目录、预测文件、评估报告或对比图目录已存在时，程序报错停止，不会覆盖。没有编号的旧检查点可用 `--checkpoint` 指定路径，再用 `--run-id` 给新预测命名。

```bash
run_id=$(date +%Y%m%d-%H%M%S)
for am in m0 m1 m2; do
    python train_transformer_dual.py --ablation-mode "$am" --run-id "$run_id" || break
    for mode in tf rollout cold_start; do
        python predict_transformer_dual.py --ablation-mode "$am" --mode "$mode" --split test --run-id "$run_id" &&
            python evaluate_transformer_dual.py --ablation-mode "$am" --mode "$mode" --run-id "$run_id"
    done
done

python plot_exp_vs_baseline_compare.py --run-id "$run_id"
```

| 协议 | 可用力历史 | 评估口径 |
|------|------------|----------|
| `tf` | 每个 5 ms 块刷新 150 ms 实测力 | 逐块在线跟踪，使用上下文末值 persistence 基线 |
| `cold_start` | 全程 `force_valid=False`，使用工况和实时振动 | 对照纯先验 `P_mech`，分通道报告有符号偏差（预测 − 真值）和去均值波形 RMSE |
| `rollout` | 每个独立起点用 150 ms 实测力初始化，锁定起点锚点并回填预测 50 块 | 分别统计结束于 5/25/50/100/250 ms 的预测块，含偏差、去均值波形 RMSE、起点锚点及末值 persistence 基线 |

`tf` 和 `cold_start` 按 `eval_mask` 计分。`rollout` 按完整起点和指定提前量计分。预测可用 `--split val` 导出验证文件，评估脚本读取测试集划分。

完整运行名 `{run_name}` 为下表名称加 `_{run_id}`，例如 `transformer_dual_v2_p0_m0_c1500p50_r2_20261230-035100`。

| 档位 | 运行名（不含编号） |
|------|-------------------------|
| M0 | `transformer_dual_v2_p0_m0_c1500p50_r2` |
| M1 | `transformer_dual_v2_p0_m1_c1500p50_r2` |
| M2 | `transformer_dual_v2_p0_m2_c1500p50_r2_lp0p0002` |
| M2_ch1 | `transformer_dual_v2_p0_m2_ch1_c1500p50_r2_lp0p0002` |
| M2_ch1_lp0 | `transformer_dual_v2_p0_m2_ch1_lp0_c1500p50_r2_lp0` |
| M2_ch1_lp0_det | `transformer_dual_v2_p0_m2_ch1_lp0_det_c1500p50_r2_lp0` |
| m0s | `transformer_dual_v2_p0_m0s_c1500p50_r2` |
| m1s | `transformer_dual_v2_p0_m1s_c1500p50_r2` |
| m2r | `transformer_dual_v2_p0_m2r_c1500p50_r2_lr0p05` |
| m2r_lr0 | `transformer_dual_v2_p0_m2r_lr0_c1500p50_r2_lr0` |
| m2r_badtau | `transformer_dual_v2_p0_m2r_badtau_c1500p50_r2_lr0p05` |

- 检查点和训练日志位于 `checkpoints/{run_name}/`，预测文件为 `predictions/{run_name}/{file_name}_pred_dual_{mode}.npz`。
- 评估图位于 `results/figures_data/{run_name}/`，报告为 `results/transformer_evaluation_report_dual_v2_p0_{am}_p50[_lp0p0002|_lp0]_{run_id}[_{cold_start|rollout}].json`。`{am}` 为 `m0`、`m1`、`m2`、`m2_ch1`、`m2_ch1_lp0` 或 `m2_ch1_lp0_det`，物理引导档位使用 `_lp0p0002`（M2 / M2_ch1）或 `_lp0`（M2_ch1_lp0 / M2_ch1_lp0_det），`tf` 省略协议后缀。
- 对比图脚本默认读取 M0 与 M2 的 `tf` 预测，写入 `results/figures_data/compare_tf_2s_lp0p0002_{run_id}/`，每个测试文件输出 Fc/Ft 的 `{file_name}_{ch}_tf_overlay.png` 及 `{file_name}_tf_metrics.png`。

### V3 少样本（25%，seed=42）

按 M0、M1、M2 顺序训练，再分别预测和评估 `tf` 与 `rollout`。运行 50% 时只需把 `0.25` 改为 `0.50`。

```bash
subset=(--train-fraction 0.25 --subset-seed 42 --run-id "$(date +%Y%m%d-%H%M%S)")
for am in m0 m1 m2; do
    python train_transformer_dual.py --ablation-mode "$am" "${subset[@]}" || break
    for mode in tf rollout; do
        python predict_transformer_dual.py --ablation-mode "$am" --mode "$mode" --split test "${subset[@]}" &&
            python evaluate_transformer_dual.py --ablation-mode "$am" --mode "$mode" "${subset[@]}"
    done
done
```

当 `train_fraction < 1.0` 时，运行名与评估报告名在物理权重后缀 `_lp0p0002` / `_lp0`（如有）和协议后缀（如有）之前加入 `_f{frac}_s{seed}`，如 `_f0p25_s42`、`_f0p5_s42`。25% 的运行名示例为 `transformer_dual_v2_p0_m0_c1500p50_r2_f0p25_s42` 和 `transformer_dual_v2_p0_m2_c1500p50_r2_f0p25_s42_lp0p0002`。独立开训诊断使用相同子集参数，写入 `results/diagnosis_preflight_f0p25_s42_{日期时间}.json`。以上名称均省略了末尾的运行编号。

## 双通道测试结果（100% 已验证基线 + V3 少样本学习曲线）

三档均需使用解码器标记为 `residual_anchor` 的 schema 2 检查点。预测入口严格校验 schema、解码器标记、模型规格和权重，拒绝旧版或未版本化检查点，以及与 CLI 档位不一致的检查点。

`tf` 和 `cold_start` 每格依次为 **Fc RMSE（N）/ R²，Ft RMSE（N）/ R²**，逐文件计算后跨文件平均。

| 协议 | 测试范围 | 文件数 | M0 | M1 | M2 |
|------|----------|-------:|----|----|----|
| `tf` | 全体 | 14 | 0.0028 / 0.8959，0.0048 / 0.8250（均值 0.0038 / 0.8604） | 0.0029 / 0.8881，0.0041 / 0.8753（均值 0.0035 / 0.8817） | 0.0030 / 0.8866，0.0042 / 0.8703（均值 0.0036 / 0.8784） |
| `tf` | 1–5 μm | 10 | 0.0030 / 0.9101，0.0046 / 0.8618 | 0.0031 / 0.9007，0.0044 / 0.8721 | 0.0031 / 0.9019，0.0045 / 0.8657 |
| `tf` | 6–7 μm | 4 | 0.0024 / 0.8603，0.0055 / 0.7331 | 0.0025 / 0.8565，0.0035 / 0.8834 | 0.0026 / 0.8483，0.0036 / 0.8819 |
| `cold_start` | 全体 | 14 | — | — | — |
| `cold_start` | 1–5 μm | 10 | — | — | — |
| `cold_start` | 6–7 μm | 4 | — | — | — |

`rollout` 下表记录全体测试文件的分提前量指标，每格同样按 Fc、Ft 分别填写 RMSE 和 R²。范围内和外推子集按报告的 `in_range` 和 `unseen_depth` 汇总。

| 提前量（ms） | M0 | M1 | M2 |
|-------------:|----|----|----|
| 5 | 0.0028 / 0.7458，0.0046 / 0.6899 | 0.0029 / 0.7451，0.0041 / 0.7936 | 0.0029 / 0.7343，0.0042 / 0.7575 |
| 25 | 0.0079 / -0.3335，0.0104 / -0.1536 | 0.0072 / -0.0968，0.0082 / 0.3149 | 0.0071 / -0.0878，0.0080 / 0.2963 |
| 50 | 0.0083 / -0.2921，0.0106 / -0.0416 | 0.0083 / -0.3634，0.0095 / -0.0230 | 0.0082 / -0.2947，0.0092 / 0.0668 |
| 100 | 0.0101 / -0.4866，0.0116 / -0.3513 | 0.0096 / -0.3739，0.0105 / -0.3124 | 0.0094 / -0.3441，0.0099 / -0.1068 |
| 250 | 0.0106 / -0.8683，0.0128 / -0.3927 | 0.0103 / -0.7715，0.0116 / -0.1446 | 0.0105 / -0.8649，0.0123 / -0.3717 |

在未见切深 6–7 μm 的 25 / 50 / 100 ms `rollout` 中，平均 R² 按 M0 < M1 < M2 严格递增，平均 RMSE 严格递减（R² / RMSE，25 ms 为 -0.5361 / 8.95 mN → +0.0076 / 6.67 mN → +0.1455 / 6.11 mN，50 ms 为 -0.2871 / 9.89 mN → +0.0936 / 7.47 mN → +0.2053 / 7.00 mN，100 ms 为 -0.5352 / 10.34 mN → +0.0229 / 7.93 mN → +0.1288 / 7.45 mN）。

### V3 少样本学习曲线（tf，seed=42）

| 训练比例 | 训练组 | M0 全体 R² / RMSE | M1 全体 R² / RMSE | M2 全体 R² / RMSE | 6–7 μm 均值 R²（M0 / M1 / M2） |
|----------|-------:|-------------------|-------------------|-------------------|--------------------------------|
| 25% | 7 | 0.6609 / 6.14 mN | 0.7140 / 5.62 mN | 0.6526 / 6.21 mN | 0.5867 / 0.6839 / 0.5756 |
| 50% | 15 | 0.7282 / 5.43 mN | 0.8311 / 4.28 mN | 0.7792 / 4.92 mN | 0.6379 / 0.8196 / 0.7569 |
| 100% | 29 | 0.8604 / 3.82 mN | 0.8817 / 3.55 mN | 0.8784 / 3.60 mN | 0.7967 / 0.8700 / 0.8651 |

50%（seed=42）下，`m2_ch1` 域内 10/10 文件胜 3 通道 `m2`，250 ms 未见切深 `rollout` 亦优于 M0 / M1 / M2。
`m2_ch1_lp0` 实测证实关闭 `L_physics` 后结果几乎无变化。`m2_ch1_lp0_det` 待测，在此基础上将 `y.detach()` 传入辅助头，用于隔离共享干路辅助监督的影响。

| 档位（50%） | 全体 tf R² / RMSE | 域内 tf R² | 6–7 μm tf R² | 6–7 μm rollout R²（250 ms） |
|-------------|-------------------|------------|--------------|-----------------------------|
| M0 | 0.7282 / 5.43 mN | 0.7644 | 0.6379 | -0.898 |
| M1 | 0.8311 / 4.28 mN | 0.8357 | 0.8196 | -0.645 |
| M2 | 0.7792 / 4.92 mN | 0.7882 | 0.7569 | -1.228 |
| M2_ch1 | 0.7909 / 4.75 mN | 0.8068 | 0.7510 | -0.556 |
| M2_ch1_lp0 | 0.7898 / 4.76 mN | 0.8064 | 0.7484 | -0.548 |
| M2_ch1_lp0_det（待测） | — | — | — | — |

50% 隔离消融运行命令（seed=42）：

```bash
subset=(--train-fraction 0.5 --subset-seed 42 --run-id "$(date +%Y%m%d-%H%M%S)")
for am in m2_ch1 m2_ch1_lp0 m2_ch1_lp0_det; do
    python train_transformer_dual.py --ablation-mode "$am" "${subset[@]}" || break
    for mode in tf rollout; do
        python predict_transformer_dual.py --ablation-mode "$am" --mode "$mode" --split test "${subset[@]}" &&
            python evaluate_transformer_dual.py --ablation-mode "$am" --mode "$mode" "${subset[@]}"
    done
done
```

## 代码各管什么

| 文件 | 作用 |
|------|------|
| `VERSION` | 当前仓库版本号 |
| `CHANGELOG.md` | 版本变更记录及版本号约定 |
| `config.py` | 档位、schema、力掩码、物理常数路径、训练参数、子集配置、运行时标定覆写与版本化输出路径 |
| `data_align.py` | 原始力–振配对与时间对齐，输出对齐数据和质量记录 |
| `extract_steady.py` | 按 Fx 找整段稳态窗，并在其内选 2 秒窗 |
| `process_dualrate.py` | 原生速率稳态裁切与四通道滤波，输出 NPZ、元数据和滤波对比图 |
| `data_process_v2.py` | Dynoware CSV 读取及 Butterworth 低通、SavGol、FFT |
| `data_loader_dual.py` | 读取划分和 2 秒窗，确定性抽取嵌套训练组并隔离归一化缓存，构建滑窗及无实测力泄漏的工况参考 |
| `data_utils.py` | 工况表、实验组、对齐数据及划分的共用读写与解析 |
| `scaler.py` | 四通道独立 Min-Max、工况和物理量归一化及 scaler 序列化 |
| `model_transformer_dual.py` | M0–M2 的编码和锚点、力输入掩码、振动门控融合、解码器查询与节点插值 |
| `formulas.py` | 双分量微车削、合力兼容公式、材料本构、运动学应变率及自洽温度闭合 |
| `calibrate_physics.py` | 合力模型的非负 OLS 标定，以及仅用活跃训练子集 2 秒稳态均值的双分量自洽标定 |
| `loss.py` | 双通道数据损失、窗口平均力物理损失、应变和温度约束及目标掩码处理 |
| `train_transformer_dual.py` | M0–M2 训练（无参运行 M0/M2）、可选力掩码、逐文件验证、独立选模和早停，保存含子集元数据及标定的 schema 2 检查点 |
| `diagnose_transformer_dual.py` | 校验活跃训练子集的归属、互斥性和文件清单，按档位检查相位、零泄漏和梯度，跟踪训练数值健康 |
| `predict_transformer_dual.py` | 校验检查点、子集元数据与标定，执行三种推理协议并导出双通道预测与基线 |
| `evaluate_transformer_dual.py` | 按协议、文件、通道、切深和提前量汇总指标，严格匹配同比例、同种子、同训练组和同计分文件的 M0 基线 |
| `eval_utils.py` | 通用回归指标和单文件预测绘图 |
| `plot_exp_vs_baseline_compare.py` | M0/M2 的 `tf` 测试集 Fc/Ft 叠图和指标对比 |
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
- Design C 的解码器先验偏差覆写、第四个消融档位、训练期默认随机整窗力掩码（原 `FORCE_MASK_P=0.15`）及开训诊断的 `prior_coupling` 探针。
