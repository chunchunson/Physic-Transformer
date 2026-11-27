# PINN-Transformer 双速率 — TC4 微切削力预测

TC4 微切削的主切削力时序模型。力与振动分两路进入 Transformer，物理引导和纯数据各训一版，用来比较物理损失有没有让预测更接近实测。

这份说明描述精简之后、现在仓库里真正在用的协议。训练、预测、评估都按这里走。

## 当前协议

| 项 | 现在的做法 |
|----|------------|
| 材料 / 工况 | TC4。转速 800、1000、1200、1500 rpm；进给 1 或 2 mm/min；切深 1–7 μm。文件名开头的序号（`0-` / `1-`）保留，同一转速、进给、切深的 `0-` 和 `1-` 是不同实验组 |
| 输入 | 力通道 **Fx**，振动通道 **vib_x**。Fy/Fz、vib_y/z 写在 NPZ 里，不进模型 |
| 条件通道 | α_p、转速、进给。没有 t_norm，也没有主轴相位 |
| 窗口 | 力 10 kHz：上下文 0.15 s（1500 点）+ 预测 0.05 s（500 点）。训练滑窗和验证/测试步长都是 500，预测段不重叠 |
| 振动 | 模型内比率 `VIB_RATIO_MODEL=2`。原生比率是 1 的文件用零阶保持补到 2 |
| 训练 / 验证 / 测试 / 预测 | 都裁到 `Dataset/steady_2s` 里已选定的 **2 秒稳态段**。滤波在整段稳态上做完，再裁这 2 秒 |
| 喂法 | 训练、验证、测试预测都是 Teacher Forcing。代码里不再有课程采样和自回归预测 |
| 两种模式 | `data_driven`：物理三项 λ 全为 0。`physics_guided`：同一网络，从第 1 轮使用固定 λ |
| 选模 | 验证集 **L_data**。早停 patience 50。两种模式都从 epoch 1 起可以保存 `best.pt` |
| 归一化 | Fx、vib_x 的 min/max **只**用训练集。切深用实验范围 |

运行名里的 `_ss0.2` 来自 `SS_FINAL_RATIO`，只为和已有检查点目录对齐。训练每轮都是 Teacher Forcing，没有课程采样。

`config.py` 里现在的物理权重是：

```text
LAMBDA_PHYSICS = 2.0e-4
LAMBDA_STRAIN  = 0.001
LAMBDA_TEMP    = 0.0001
PHYSICS_FIXED_WEIGHTS = True
```

按这个配置重跑时，physics 写入 `..._lp0p0002`。`λ=0.15` 会把物理项放大到数据项的几千倍，所以物理权重改成 `2e-4`，让加权后的物理项和数据项同一量级。应变、温度的原始损失已经很小，只用 `0.001` 和 `0.0001` 作轻约束。`_lp0p15` 和 `_lp0p00015` 是以前的对照，不能靠当前配置复现。data 的目录名不含 λ，重跑会覆盖该目录里的 `best.pt`。

## 数据从哪来

实验 ID：`{序号}-{转速}-{进给mm/min}-{切深μm}_{重复试次}`。  
`0-1000-2-4_000` 是序号 0、1000 rpm、进给 2、切深 4 μm、第 0 次重复。进给可以是小数，例如 `0-1200-1.5-4_000`。

这批原始数据是 2026-11-11 新采集的。力 94 个 CSV，振动 88 个 CSV，采样仍是力 10 kHz、振动 20 kHz。旧的对齐结果、稳态结果和 `split_dual.json` 已经删掉，下面的数字只属于这一批。

参数表：`Dataset/cutting_parameters.csv`（94 行）  
列：`file_name, n_rpm, v_f_mm_per_min, a_p_um, abnormal, abnormal_reason`。

```text
Data_cutting（力，10 kHz） + data_vibration（20 kHz）
    data_align.py --realign     → Dataset/aligned/         （88 对）
    extract_steady.py           → Dataset/steady/          （87 个整段稳态窗）
    process_dualrate.py         → Dataset/Processed_dual/  （87 个 *_dual.npz）
    extract_steady.py --fixed-duration 2
                                → Dataset/steady_2s/       （87 个 2 秒段）
```

力、振文件名配对：切削 `…_000` 对振动 `…_0000`（重复序号补成四位）。没有对应振动的文件直接跳过，不参与对齐。

`process_dualrate.py` 从 aligned 上按稳态窗裁切，再滤波，**不降采样**。力：Hampel → 100 Hz 低通 → SavGol。振动：Hampel → 低通（目标约 5000 Hz，且不超过 0.45×Nyquist；这批实际截止约 4500 Hz）。滤波函数在 `data_process_v2.py`。87 个建模文件的振动/力样本比都是 2。

`*_dual.npz` 字段：`t_fc, Fx, Fy, Fz, t_vib, vib_x, vib_y, vib_z`，以及对应 `*_raw`、`fs_fc`、`fs_vib`。`t_fc` 的 0 是该文件整段稳态的起点。2 秒窗在 `steady_2s/*_steady_meta.json` 里，用相对这个起点的时间裁切。稳态时长大约 5.3–141 s。

没有进入 `Processed_dual` 的 7 个文件记在 `Dataset/abnormal_remeasure_list.json`，参数表里 `abnormal=True`：

| 文件 | 原因 |
|------|------|
| `0-1200-1.5-4_000/001`、`0-1200-2.4-5_000/001`、`0-1500-1.5-3_000/001` | 没有振动文件 |
| `0-1000-1-1_000` | 已对齐，但 Fx 的变异系数中位数约 0.25，找不到不少于 5 s 且 CV≤0.18 的稳态段 |

另外两处按原规则留下、但比其余文件更松：`0-1000-1-1_001` 稳态只有 5.27 s（放宽到 CV≤0.18），`0-1500-1-1_001` 稳态 8.50 s（同样放宽）。88 对里有 62 对振动盖不住整段切削，对齐时长截到振动能覆盖的部分，截完后最短仍有 44.8 s。前 2 秒 Fx 与 |vib_x| 相关低于 0.15 的有 46 个，标记在 `Dataset/aligned/realign_summary.json` 的 `low_corr_warning`，文件仍保留。

`Dataset/Processed_dual/split_dual.json` 按实验组整组划分，同一工况的重复试次不拆开。只有切深 6、7 μm 的两组（`0-1000-2-6`、`0-1000-2-7`，4 个文件）只放在测试里，不进训练和验证。转速 800、1000、1200、1500 都是正常工况。切深 1–5 μm 的 42 组用种子 42 按 7:2:1 分成训练 29 组 / 57 个文件、验证 8 组 / 16 个文件、测试 5 组 / 10 个文件。测试合计 7 组 / 14 个文件：范围内的 `0-800-1-4`、`0-800-2-2`、`0-1000-1-2`、`0-1000-2-4`、`0-1200-1-4`，再加上切深 6、7 μm。7 个未进入 `Processed_dual` 的文件写在 `unused_abnormal`。工况归一化：切深 1–5 μm，转速 800–1500 rpm，进给 1–2 mm/min。切深 6、7 μm 会落在切深归一化区间外面。

防泄露仍然是：集合之间文件和实验组都不相交；归一化只用 train；2 秒评估段落在该文件自己的稳态记录里；得分点 \(y_t\) 和预测窗里的振动不进入输入。2 秒段的位置是在稳态段内按 Fx 局部变异系数选的。

## 模型和损失

网络：`model_transformer_dual.py` 的 `PINN_Transformer_Dual`。

```text
力支路 [B, 1500, 6]  → embed + 位置编码
振动支路 [B, 3000, 1] → embed + 位置编码
LocalForceVibCrossAttention（每个力点只看对应的振动点）
→ Transformer Encoder（d_model 256，8 头，3 层）
Decoder，Teacher Forcing：输入是 [start, 真实力直到 t-1]，因果掩码
→ head_fc / head_eps / head_t
```

参数量 4,320,516。`data_driven` 与 `physics_guided` 是同一个类、两套权重。`L_data` 只监督力头；`data_driven` 里 ε、T 头没有损失梯度。

损失在 `loss.py`：

```text
L = L_data + λ_physics·L_physics + λ_strain·L_strain + λ_temp·L_temp
```

- `L_data`：预测力与实测力的 MSE（归一化空间）。训练时再加方差惩罚，权重 `0.15`
- `L_physics`：Zerilli–Armstrong 得到的力与预测力的 MSE
- `L_strain`：预测窗应变均值靠近 Oxley 参考应变（公式 6，ε_ref = 1）
- `L_temp`：温度范围，加上向 `T_REF_K = 700` 的约束

材料常数在 `Dataset/PINN_constants.json`，由 `config.py` 读入。严格切削力是几何项乘应力项，应力来自公式 2、3、4。几何项里已经有刃口半径 \(r_e = 500\,\mu\mathrm{m}\)。

`L_physics` 调用 `formula_1_complete`，不再乘尺寸效应系数。公式 9 的晶粒尺寸按 `d_um = 10` 代入，不换算成米。公式 3 的晶界项仍用 `d_m = 1e-5`，因为柏氏矢量 \(b\) 的单位是米。同一参考状态（ε=1，700 K，应变率 10⁴ s⁻¹）下，切深 5 μm 的公式力约 2.04 N。实测 2 秒平均力大约在 0.3–1.3 N。转速和进给不进入这个力公式；公式力只随切深变化。

训练损失里的 λ 只乘损失项，不乘牛顿力。

## 命令

```bash
python train_transformer_dual.py --training-mode data_driven
python train_transformer_dual.py --training-mode physics_guided
python predict_transformer_dual.py --training-mode physics_guided --mode tf --split test
python predict_transformer_dual.py --training-mode physics_guided --mode tf --split val
python evaluate_transformer_dual.py --training-mode physics_guided
python plot_exp_vs_baseline_compare.py
```

预测只做 Teacher Forcing，并且总是裁 2 秒段。

运行名：

```text
transformer_dual_{data_driven|physics_guided}_c1500p500_r2_ss0.2[_lp{λ}]
```

`physics_guided` 的后缀把 `LAMBDA_PHYSICS` 里的小数点换成 `p`。当前 `2.0e-4` 对应 `_lp0p0002`。`1.5e-4` 是 `_lp0p00015`，`0.15` 是 `_lp0p15`。

## 结果目录

下面这一表是当前划分上的 Teacher Forcing、2 秒稳态测试。测试集 14 个文件，和 `split_dual.json` 一致。平均 R² 会被少数文件拉得很低，RMSE 更适合看整体误差。切深 1–5 μm 的 10 个文件单独看，data 的平均 RMSE 是 0.0152 N，physics 是 0.0194 N。切深 6、7 μm 的 4 个文件更差，physics 的平均 RMSE 到 0.0634 N，温度头在这批评测里贴在 1200 K。

| 运行 | 目录后缀 | 保存轮次 | 测试平均 R² | 测试平均 RMSE | 含义 |
|------|----------|----------|-------------|---------------|------|
| data_driven | （无 lp） | 67 | −1.539 | 0.0179 N | 当前数据对照 |
| physics，λ=2×10⁻⁴ | `_lp0p0002` | 116 | −12.390 | 0.0320 N | 当前物理对照。测试集上差于 data，主要坏在 `0-1000-2-7` |

报告在 `results/transformer_evaluation_report_dual_data_driven_p500.json` 和 `results/transformer_evaluation_report_dual_physics_guided_p500_lp0p0002.json`。

上一批采集（800/1000 rpm，旧的 5 个测试文件）的数字留在这里，不能和上表直接比：

| 运行 | 目录后缀 | 保存轮次 | 测试 R² | 测试 RMSE | 含义 |
|------|----------|----------|---------|-----------|------|
| data_driven | （无 lp） | 39 | 0.426 | 0.0099 N | 上一批数据对照 |
| physics，λ=1.5×10⁻⁴ | `_lp0p00015` | 42 | 0.839 | 0.0065 N | 上一批物理对照。测试集上优于 data，差距主要在两个 `0-800-2-5` |
| physics，λ=0.15 | `_lp0p15` | 15 | −1.610 | 0.0277 N | 加大物理权重的试跑，五个测试文件都差于 data |
| physics，旧课程 | `_lp0p02` | — | — | — | 已从仓库去掉，不是这次固定权重对照 |

红蓝叠图（真值、data、physics）：

- λ=1.5×10⁻⁴：`results/figures_data/compare_tf_2s/`
- λ=0.15：`results/figures_data/compare_tf_2s_lp0p15/`

`plot_exp_vs_baseline_compare.py` 当前把 physics 预测读自 `_lp0p15`，图写到 `compare_tf_2s_lp0p15`。要重画 1.5×10⁻⁴ 那一组，需要改脚本里的 `LP_DIR` 和 `OUT`。

公式力与各文件 2 秒平均力的图有两张，都是上一批数据。`formula_vs_file_mean_edot1e4.png` 还乘了已删除的尺寸效应。`formula_vs_file_mean_edot1e4_d10.png` 是当前公式：d 按 10 代入、不乘尺寸效应、应变率取 10⁴ s⁻¹。

## 代码各管什么

| 文件 | 作用 |
|------|------|
| `config.py` | 常数、窗口、λ、运行名 |
| `data_align.py` | 力与振动对齐 |
| `extract_steady.py` | 整段稳态，以及其中 2 秒段 |
| `process_dualrate.py` | 稳态段滤波，写出 `Processed_dual` |
| `data_process_v2.py` | 滤波函数 |
| `data_loader_dual.py` | 滑窗、2 秒裁切、训练集归一化 |
| `data_utils.py` | 读表、读原始文件等共用函数 |
| `scaler.py` | Fx / vib 归一化 |
| `model_transformer_dual.py` | 网络 |
| `formulas.py` | 物理公式。公式 9 用 `d_um=10`；不再乘尺寸效应 |
| `loss.py` | 四项损失。物理项调用 `formula_1_complete` |
| `train_transformer_dual.py` | 训练 |
| `diagnose_transformer_dual.py` | 开训检查和每轮健康检查 |
| `predict_transformer_dual.py` | 2 秒段预测 |
| `evaluate_transformer_dual.py` | 测试集指标和图 |
| `eval_utils.py` | R²、RMSE 等 |
| `plot_exp_vs_baseline_compare.py` | 测试集红蓝对比图 |
| `plot_pipeline_stages.py` | 预处理阶段示意图 |

## 仓库里留着的对照

这些是当前协议的输入，或已经跑完的对照：

- `Dataset/Data_raw/`、`Dataset/aligned/`、`Dataset/steady/`、`Dataset/Processed_dual/`、`Dataset/steady_2s/`
- `Dataset/cutting_parameters.csv`、`Dataset/PINN_constants.json`、`Dataset/abnormal_remeasure_list.json`
- 上表里的全部 Python 脚本和 `requirements.txt`
- `checkpoints/`、`predictions/`、`results/` 中当前这批的 `data_driven` 和 `_lp0p0002`，以及上一批的 `_lp0p00015`、`_lp0p15`。上一批权重不能直接拿来评估现在的 `Processed_dual`

`Dataset/steady/` 里是这批数据的整段稳态窗。`process_dualrate.py` 用它的时间窗，再从 `aligned` 的双速率 NPZ 上裁切后滤波。

已经从代码里拿掉的部分：自回归预测、课程采样、`t_norm` 和相位特征、旧的 `FILE_SPLIT`，以及把力降到 1 kHz 的入口。`data_process_v2.py` 留下低通、SavGol 和 FFT；`process_dualrate.py` 仍用自己的 Hampel。`formulas.py` 里的 `formula_1_F`、`shear_angle_formula` 和 `loss.py` 里的几何项包装还在。尺寸效应 \(K_{\mathrm{size}}\) 已从力的计算中删除。

新数据的划分在 `Dataset/Processed_dual/split_dual.json`。`config.py` 里不再有旧的 `FILE_SPLIT`，训练入口读这个 json。
