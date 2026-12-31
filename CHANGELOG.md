# 变更日志

本文件记录项目的重要变更。格式遵循 [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/)，版本号遵循 [Semantic Versioning 2.0.0](https://semver.org/spec/v2.0.0.html)。

- **MAJOR** 用于不兼容的数据 schema、检查点或 API 变更。
- **MINOR** 用于向后兼容的新消融档位或评估能力。
- **PATCH** 用于向后兼容的缺陷修复或超参数微调。

发布时可使用 `vMAJOR.MINOR.PATCH` 形式的 Git 附注标签，例如 `git tag -a v2.0.0 -m "v2.0.0"`。以下历史版本按对应提交回溯。

## [Unreleased]

## [3.4.0] - 2026-12-31

### 新增

- 再生效应对照组 `m0s`、`m1s`、`m2r`。三档共用力信号放大 `FORCE_SIGNAL_GAIN = 25`，`m2r` 在 `m1s` 上增加再生延迟分支 `δF(t) ≈ Σ a_k·δF(t − k·τ)`（k = 1、2，τ 为主轴一转），网络只补残差。`a_k` 为 4 个可辨识参数，零初始化。
- 逐点再生残差损失 `L_regen`，权重 `LAMBDA_REGEN = 0.05`，可用 `--lambda-regen` 调整。
- 对照档位 `m2r_lr0`（保留物理分支，关闭残差损失）与 `m2r_badtau`（延迟周期故意取 0.7 转）。
- 训练参数 `--seed`，写入检查点 `dual.train_seed`，默认仍为 42。
- 开训和逐轮诊断检查 `λ_regen`，训练日志和 `training_history.json` 记录再生系数及再生残差。

### 变更

- 评估报告写入 `train_seed` 和 `lambda_regen`。与基线的训练种子不同时不再给出对比，旧报告没有该字段时不检查。
- `VERSION` 与文档版本统一。3.3.0 发布时该文件仍为 3.2.1。

### 兼容性说明

- 原有 `m0`、`m1`、`m2` 及其隔离档位的网络、损失和运行名不变。
- 新档位的评估基线为 `m0s`。新档位尚无完整训练结果。

## [3.3.0] - 2026-12-30

### 新增

- `process_dualrate.py` 新增 `filter_history()`，对每个窗口的历史输入独立滤波。只读取预测起点之前的原始数据，最多借用此前 100 ms 预热，边界按可用权重归一。
- `data_loader_dual.py` 新增 `DualWindows`，训练、验证和预测共用同一窗口边界与滤波方式。
- 新增运行编号 `--run-id`。训练默认取当前日期时间（如 `20261230-035100`），检查点、预测、评估报告和图的名称均带该编号。独立诊断报告自动带日期时间。

### 修复

- 修复输入中的未来信息泄漏。此前力和振动先做整段双向滤波再切窗，预测起点之后的样本会影响历史输入。末值 persistence 基线同步改用历史窗最后一个滤波值。
- 修复重复运行覆盖旧结果的问题。检查点目录、预测文件、评估报告或对比图目录已存在时报错停止。

### 变更

- **不兼容变更**。`predict_transformer_dual.py`、`evaluate_transformer_dual.py` 和 `plot_exp_vs_baseline_compare.py` 必须指定 `--run-id`。各档位分开训练时应共用同一编号，以便匹配 M0 基线。
- 运行名和评估报告名加入 `_p0_`，与旧版结果区分。
- 训练不再生成 `best_before_retrain.pt` 备份，由运行编号和防覆盖检查代替。

### 兼容性说明

- 需要重新训练全部档位。旧版分数使用含未来信息的输入，不能与本版直接比较。`README.md` 中现有的实测结果均为旧版结果。
- 标签仍为离线平滑力，归一化统计与物理标定流程不变。`DUAL_SCHEMA_VERSION` 仍为 `2`，旧检查点仍可通过 `--checkpoint` 加载，但其训练输入的滤波方式与本版不同。

## [3.2.0] - 2026-12-23

### 新增

- 隔离诊断档位 `m2_ch1_lp0_det`（在 `m2_ch1_lp0` 基础上增加 `detach_phys_heads=True`，仅将 `y.detach()` 传入 `head_eps / head_t`，严格保持与 `m2_ch1_lp0` 一致的模块构造与随机数流）。
- `diagnose_transformer_dual.py` 新增零 RNG 成本的 `detached_phys_heads_zero_trunk_grad` 计算图梯度截断校验。
- `predict_transformer_dual.py` 新增 `detach_phys_heads` 检查点元数据校验。

### 变更

- `README.md` 升级至 `v3.2.0`，回填已完成的 50% `m2_ch1_lp0` 实测结果（`tf` 总体 `0.7898 / 4.76 mN`、域内 `0.8064`、未见 6–7 μm `0.7484`、250 ms 未见 `rollout` `-0.548`，证实关闭 `L_physics` 几乎无变化），并补充 `m2_ch1_lp0_det` 档位与运行说明。

## [3.1.0] - 2026-12-21

### 新增

- 新增隔离消融档位 `m2_ch1`（`force_in_channels=1`、`use_phys_ctx=False`，保留物理头与三项物理损失），用于排查 M2 编码器首层常数通道（`eps_ctx`、`T_ctx`）对少样本波形学习的影响，不覆盖原 3 通道 `m2` 权重与报告。
- 新增隔离诊断档位 `m2_ch1_lp0`（在 `m2_ch1` 基础上通过 `lambda_physics_override=0.0` 仅关闭 `L_physics`，保留 `head_eps / head_t` 与 `L_strain / L_temp`），配套 `_effective_lambda_physics()` 与 `_lp0` 运行名后缀，用于隔离本构损失与共享干路辅助监督的影响。

### 修复

- `diagnose_transformer_dual.py` 将 `phase_rpm_response` 与 `masked_force_zero_leakage` 的精确判零（`== 0.0`）放宽为 `< 1e-5`，消除 CUDA float32 约 `1e-8` 舍入噪声导致的开训诊断误拦。
- `diagnose_transformer_dual.py` 在 `check_lambda_schedule()` 与 `check_epoch_health()` 中识别显式 `lambda_physics_override == 0.0` 诊断档位，校验 `w_physics == 0` 且 `L_strain / L_temp` 保持激活，同时维持原有 `m2 / m2_ch1` 的 `λ_physics > 0` 严格检查。

### 变更

- `README.md` 升级至 `v3.1.0`，补充 `m2_ch1` / `m2_ch1_lp0` 档位说明与运行命令，并回填已完成的 25% / 50% 少样本 `M0 / M1 / M2` 及 50% `m2_ch1` 实测结果。

## [3.0.0] - 2026-12-08

### 新增

- 少样本训练组学习曲线协议（`--train-fraction`、`--subset-seed`）。按切深分层、轮内均衡转速与进给，确定性嵌套抽取 25%（7 组）⊂ 50%（15 组）⊂ 100%（29 组），验证集（8 组）与测试集（7 组 / 14 文件）保持不变。
- 零泄露子集双分量自洽标定 `calibrate_dual_from_files()` 与运行时标定覆写 `config.set_dual_physics_calibration()`。当 `train_fraction < 1.0` 时，仅用活跃训练子集的 2 秒稳态均值重拟合 `(c_s_fc, k_p_fc, c_s_ft, k_p_ft)`，并在检查点 `dual` 元数据中记录 `train_fraction`、`subset_seed`、`train_groups`、`train_files` 与子集标定。
- 子集运行名、评估报告、独立开训诊断与归一化统计缓存使用 `_f{frac}_s{seed}`（如 `_f0p25_s42`、`_f0p5_s42`），保留 100% 基线产物。
- 开训诊断 `check_split()` 校验活跃训练子集严格属于完整训练集、与验证和测试集互斥，且与 DataLoader 文件清单一致。预测入口 `DualPredictor` 校验子集元数据与标定。评估入口 `_compare_with_baseline()` 严格匹配训练比例、种子、训练组及计分测试文件集合相同的 M0 基线。

### 变更

- `README.md` 升级为 V3（3.0.0）基线文档，回填 100% 满数据 M0 / M1 / M2 的 `tf` 与 `rollout` 实测结果，新增少样本学习曲线命令与待填结果表。
- `config.set_train_subset()` 与数据加载器统一要求 `subset_seed` 为非负整数。

### 兼容性说明

- 100% 满数据模式（默认 `--train-fraction 1.0`）与 v2.0.1 完全向后兼容，沿用 `DUAL_SCHEMA_VERSION = 2`、`decoder_mode = residual_anchor`、原运行名、原报告路径、`normalization_stats_train_dual.json` 及内建双分量系数。

## [2.0.1] - 2026-12-07

### 变更

- `FORCE_MASK_P` 从 `0.15` 调至 `0.0`，默认关闭训练期随机整窗力屏蔽。
- `LAMBDA_PHYSICS` 从 `0.002` 调至 `0.0002`，将双分量物理损失的加权量级回调至与 v1 相当。
- **破坏性变更**。检查点改用 `decoder_mode = 'residual_anchor'`，`DUAL_SCHEMA_VERSION` 仍为 `2`。预测拒绝旧的 `residual_design_c` 检查点。
- 默认运行名和评估报告去掉 `_mask0p15`，M2 的物理权重后缀改为 `_lp0p0002`。
- 默认档位和 `--training-mode physics_guided` 均指向 M2。无参训练依次运行 M0 与 M2。

### 移除

- 移除 M3 档位，消融精简为 M0 → M1 → M2。
- 移除 Design C 解码器先验偏差覆写（`effective_anchor - P_mech_norm`）、`ABLATION_SPECS` 中的 `use_prior_discrepancy` 和 `cold_anchor_kind` 字段，以及开训诊断中的 `prior_coupling` 探针。

## [2.0.0] - 2026-12-06

提交 `b001623`。四档消融框架与双分量微车削物理模型。

### 变更

- **破坏性变更**。检查点使用 `DUAL_SCHEMA_VERSION = 2` 和 `decoder_mode = 'residual_design_c'`。预测严格校验元数据和权重，拒绝 v1、未版本化检查点及与 CLI 档位不一致的检查点。
- **破坏性变更**。运行名改为 `transformer_dual_v2_{am}_c1500p50_r2_mask0p15[_lp0p002]`，评估报告改为 `transformer_evaluation_report_dual_v2_{am}_p50_mask0p15[_lp0p002][_{cold_start|rollout}].json`。`{am}` 为 `m0`–`m3`，物理权重后缀用于 M2/M3。
- `CONSTANTS_FILE` 在 `Dataset/PINN_constants.json` 缺失时回退至仓库根目录。`get_dual_physics_calibration()` 独立提供双分量系数，旧 `physics_calibration_train.json` 仅供合力标定。

### 新增

- M0 Pure Black-Box、M1 + Spindle Kinematics、M2 + Soft Dual-Component Physics、M3 Full Phy / Design C。M0 与 M1、M2 与 M3 分别保持参数量相同。M3 解码器查询使用先验偏差 `effective_anchor - P_mech_norm`。
- 无新增可训练参数的运动学应变率 `edot_kin = Vs/(sqrt(3)*Le)`。`PINN_constants.json` 增加工件直径 `D = 2.9 mm`。
- 四参数双分量模型 `formula_1_micro_turning_dual`，内置标定默认值为 `c_s_fc = 0.27064`、`k_p_fc = 5.27725`、`c_s_ft = 0.78040`、`k_p_ft = 11.88109`。新增 `solve_process_refs`，仅用工况和标定系数在温度上下界内二分求解自洽温度及力先验。
- 训练时对每个样本独立均匀抽样，以 `FORCE_MASK_P = 0.15` 的概率屏蔽整窗历史力。验证关闭随机掩码。
- 独立评估协议 `--mode tf`、`cold_start`、`rollout`。滚动按 5/25/50/100/250 ms 提前量计分。增加有符号偏差和去均值波形 RMSE，冷启动提供纯物理先验 `P_mech` 基线。
- 开训诊断按档位检查 M0 的原始 RPM 不变性、M2/M3 的先验耦合差异及屏蔽窗口的力输入零泄漏。

### 修复

- `data_loader_dual.py` 和 `predict_transformer_dual.py` 的主路径改用自洽工况参考值，消除实测 Fc 经温度参考泄漏的问题。
- `build_dual_scaler` 复用缓存前校验 `train_files`、`channel_map` 和 `data_dir`。
- `loss.py` 修复空目标 `loss_mask` 导致的 NaN 和回退到无掩码计算的问题。
- `train_transformer_dual.py` 独立跟踪选模指标 `selection_metric` 与早停指标 `es_metric`。

### 移除

- **破坏性变更**。全部档位移除可训练的 `head_edot`。M0/M1 同时移除 `head_eps`、`head_t` 及 `ForcePatchTokenizer` 中的 `eps_ctx`、`T_ctx` 输入。
- 移除 `PINN_constants.json` 中单位有误的旧 `C1_MPa` 值（约 135127.8）。
- `evaluate_transformer_dual.py` 停止为 M0/M1 合成有限差分 `epsilon_dot`。

## [1.4.0] - 2026-12-03

提交 `cc6a797`。

### 变更

- 改用 Slim P2-A 分块 CNN–Transformer，1500 点上下文预测 50 点（5 ms）。块长 `P=10`，使用主轴四阶谐波、局部门控振动包络融合及五个预测节点的线性插值。

## [1.3.0] - 2026-12-03

提交 `adb7529`。

### 新增

- 微车削合力公式 `formula_1_micro_turning_res`，以及 `calibrate_physics.py` 的非负 OLS 合力标定。

### 变更

- 将热量分配系数 `HEAT_TO_CHIP` 由 0.8 调至 0.25。

## [1.2.0] - 2026-12-02

提交 `9ab7801`。

### 变更

- 物理损失改用预测窗均值，温度损失和评估使用动态窗口参考温度。该提交的 `HEAT_TO_CHIP` 为 0.8。

### 新增

- 在逐文件验证和 `pooled_val_r2` 的基础上，增加窗内自相关（AC）及预测塌缩诊断。

## [1.1.0] - 2026-12-01

提交 `377f897`。

### 新增

- 逐文件验证指标及汇总验证 R²（`pooled_val_r2`）。

### 变更

- 重构为 Fc/Ft 双通道，统一使用 2 秒稳态窗，清理 Eq. 15 的 `formula_1_complete`。

### 移除

- 旧单通道接口及 Fy、vib_y 路径。

## [1.0.0] - 2026-11-27

提交 `046d40b`。

### 新增

- 初始双速率 Transformer PINN 流程，力采样率 10 kHz，1500 点上下文预测 500 点。包括力–振对齐、稳态提取、滤波、训练、预测和评估。

<!-- v2.0.1 的比较链接以发布标签为端点。 -->
[Unreleased]: https://github.com/chunchunson/Physic-Transformer/compare/v3.4.0...HEAD
[3.4.0]: https://github.com/chunchunson/Physic-Transformer/compare/v3.3.0...v3.4.0
[3.3.0]: https://github.com/chunchunson/Physic-Transformer/compare/v3.2.0...v3.3.0
[3.2.0]: https://github.com/chunchunson/Physic-Transformer/compare/v3.1.0...v3.2.0
[3.1.0]: https://github.com/chunchunson/Physic-Transformer/compare/v3.0.0...v3.1.0
[3.0.0]: https://github.com/chunchunson/Physic-Transformer/compare/v2.0.1...v3.0.0
[2.0.1]: https://github.com/chunchunson/Physic-Transformer/compare/b001623...v2.0.1
[2.0.0]: https://github.com/chunchunson/Physic-Transformer/compare/cc6a797...b001623
[1.4.0]: https://github.com/chunchunson/Physic-Transformer/compare/adb7529...cc6a797
[1.3.0]: https://github.com/chunchunson/Physic-Transformer/compare/9ab7801...adb7529
[1.2.0]: https://github.com/chunchunson/Physic-Transformer/compare/377f897...9ab7801
[1.1.0]: https://github.com/chunchunson/Physic-Transformer/compare/046d40b...377f897
[1.0.0]: https://github.com/chunchunson/Physic-Transformer/commit/046d40b7f5ecbf9ee15c9d5422a5259b71aa7811
