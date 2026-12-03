# SSMDVFS-Repro (DATE 2025 Unofficial Reproduction)

> 非官方端到端复现代码框架：***SSMDVFS: Microsecond-Scale DVFS on GPGPUs with Supervised and Self-calibrated ML*** (DATE 2025, SJTU UM-SJTU JI & ICT CAS)。  
> 本仓库将 **离线数据采集协议**、**RFE 特征筛选**、**联合 MLP 训练/层压缩/两阶段剪枝**、**零依赖 C++17 GPGPU-Sim 嵌入式推理与分簇 DVFS 引擎**、**对比基线（PCSTALL / F-LEMMA）**、**论文图表自动生成（Fig. 3 / Table II / Fig. 4）** 及 **可选 ASIC Verilog RTL** 全部解耦模块化，既支持无模拟器环境的离线自测（`--mode synthetic`），也可由部署方工程师或 AI Agent 快速对接真实 `GPGPU-Sim + GPUWattch` 集群环境（`--mode gpgpusim`）。

---

## 一、 仓库目录结构

```text
ssmdvfs-repro/
├── README.md                              # 本说明文档（含用法与 AI Agent 适配清单）
├── ADAPTATION_GUIDE.md                    # 逐文件 GPGPU-Sim + GPUWattch + Benchmark 深度适配手册
├── configs/
│   ├── titanx_vf.yaml                     # GTX Titan X (24 Clusters, 6档 V/f, 10us epoch, 300us cap)
│   ├── features.yaml                      # 47 维原始计数器清单 + Table I 的 5 维核心指标映射
│   ├── model.yaml                         # 6960 -> 912 -> 366 FLOPs 结构、剪枝 (0.6, 0.9) 与校准参数
│   └── benchmarks.yaml                    # Rodinia / Parboil / PolyBench 20+ 算子及 Fig. 4 划分
├── ssmdvfs/
│   ├── config.py                          # YAML 配置加载器
│   ├── data_gen/
│   │   ├── protocol.py                    # Sec. III-A 100us 等指令断点 6 档切频采集协议
│   │   ├── simulator_adapter.py           # 抽象模拟器接口 + GPGPUSimAdapter + SyntheticGPUSimAdapter
│   │   └── collect_dataset.py             # 离线数据集构建入口
│   ├── ml/
│   │   ├── dataset.py                     # Z-score 标准化 + PyTorch Dataset
│   │   ├── feature_selection.py           # Sec. IV-A 置换重要性递归特征消除 (Permutation-RFE)
│   │   ├── model.py                       # 联合网络 SSMDVFSNet（精确匹配 6960 / 912 / 366 FLOPs）
│   │   ├── pruning.py                     # Sec. IV-C 细粒度权重剪枝 (x1=0.6) + 神经元结构剪枝 (x2=0.9)
│   │   ├── train.py                       # 训练 + Fig. 3 曲线扫描 + Table II 指标导出
│   │   └── export_cpp.py                  # 导出零依赖 C++17 头文件 `ssmdvfs_weights.hpp` 与 JSON
│   ├── runtime/
│   │   ├── calibrator.py                  # Sec. II & III-C 自校准器 (Calibrator 始终使用 L_0)
│   │   ├── baselines.py                   # Sec. V-B 改造版 PCSTALL 与 F-LEMMA 参考实现
│   │   └── evaluator.py                   # 10% / 20% Preset 下全系统 EDP 与 Latency 评估
│   └── eval/
│       └── plot_figures.py                # 一键生成 Fig. 3、Table II (Markdown) 与 Fig. 4
├── simulator/
│   ├── include/
│   │   ├── ssmdvfs_engine.hpp             # 纯 C++17 嵌入式推理 + 自校准 + 24簇独立时钟累加器 + 功耗缩放
│   │   └── baselines_cpp.hpp              # 纯 C++17 改造版 PCSTALL 与 F-LEMMA 控制器
│   ├── gpgpusim_hooks/
│   │   ├── dvfs_hook_glue.hpp             # 极简 C++ 胶水层（环境变量驱动，自动导出 JSON）
│   │   ├── titanx_dvfs.config             # GTX Titan X 24-Cluster GPGPU-Sim 配置模板
│   │   └── gpgpusim_integration_patch.md  # GPGPU-Sim 4 个代码挂载点精确插桩模板
│   ├── src/test_engine.cpp                # C++17 独立单元测试
│   └── CMakeLists.txt
├── hardware_rtl/                          # (可选) Sec. V-D 192-cycle MAC RTL + 65nm->28nm 缩放脚本
├── scripts/
│   ├── run_full_pipeline.py               # 一键全流程入口（支持 synthetic / gpgpusim 模式）
│   ├── setup_gpgpusim_env.sh              # Linux 服务器环境初始化脚本
│   └── run_benchmarks_template.sh         # 真实 GPGPU-Sim 批量运行模板
└── tests/
    └── test_ssmdvfs_e2e.py                # 完整 pytest 自动化测试套件
```

---

## 二、 快速上手（5 分钟验证全部代码）

### 1. 安装依赖（Python 3.9+）
```bash
pip install -r requirements.txt
pip install -e .
```
或使用 `uv`：
```bash
uv venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
uv pip install -r requirements.txt
uv pip install -e .
```

### 2. 运行离线端到端自检（无需安装 GPGPU-Sim）
内置的 `SyntheticGPUSimAdapter` 模拟了 GTX Titan X（24 Cluster、6 档 V/f、非线性 warp 停顿延迟传递与 $V^2 f$ 功耗缩放），可直接跑通**数据采集 $\rightarrow$ RFE 47 维转 5 维 $\rightarrow$ 6960/912/366 FLOPs 训练剪枝 $\rightarrow$ 导出 C++ 权重 $\rightarrow$ 全系统 EDP/Latency 对比 $\rightarrow$ 绘图**：

```bash
python scripts/run_full_pipeline.py --mode synthetic --output-root outputs/demo
```
产物位于 `outputs/demo/`：
- `models/ssmdvfs_weights.hpp`：可直接编入 GPGPU-Sim 的轻量化 C++17 权重头文件
- `figures/fig3_compression_pruning.png`：层压缩与两阶段剪枝精度/MAPE 曲线
- `figures/table_ii_model_info.md`：压缩前后 FLOPs / Accuracy / MAPE 对比表
- `figures/fig4_edp_latency.png`：10% & 20% 性能损失预设下 6 种方案的归一化 EDP 与 Latency 柱状图

### 3. 运行单元测试（Python + C++17）
```bash
# Python 自动化测试（含精确 FLOPs 6960 / 912 / <400 验证与端到端流水线）
pytest -v tests/test_ssmdvfs_e2e.py

# C++17 嵌入式推理与分簇时钟累加器测试
g++ -std=c++17 -O2 -Isimulator/include -Isimulator/gpgpusim_hooks \
    simulator/src/test_engine.cpp -o test_ssmdvfs_engine
./test_ssmdvfs_engine
```

---

## 三、 给部署环境 AI Agent / 同学的适配指南

> **如果你是运行在目标 Linux/GPU 服务器上的 AI Agent，请按以下 6 个步骤顺序完成真实环境适配（每步详细细节见 [`ADAPTATION_GUIDE.md`](ADAPTATION_GUIDE.md)）：**

### Step 1：探测本地模拟器与基准集路径
检查服务器中已有的：
1. `GPGPU-Sim`（3.x / 4.x 或 `Accel-Sim`）源码路径 `GPGPUSIM_ROOT` 及 `GPUWattch / AccelWattch` 是否已编译通过；
2. CUDA Toolkit 版本（GTX Titan X SM52 配置通常兼容 CUDA 9.1–11.x）；
3. `Rodinia`、`Parboil`、`PolyBench` 的编译产物目录 `BENCHMARK_BIN_DIR` 及输入数据路径，并核对 `configs/benchmarks.yaml` 中 20+ 个程序的二进制名与命令行参数 `args`。

### Step 2：合并 GTX Titan X（24 Clusters）配置
- 将 `simulator/gpgpusim_hooks/titanx_dvfs.config` 中的参数（特别是 `-gpgpu_n_clusters 24`、`-gpgpu_clock_domains 1165.0:...`、`-power_simulation_enabled 1`、`-gpgpu_max_cycle 350000`）合并到本机可用的 `SM52_TITANX/gpgpusim.config` 中。
- 确认默认运行单个 benchmark（如 `2mm` 或 `sgemm`）能在数分钟内完成且正常输出 GPUWattch 功耗日志。

### Step 3：向 GPGPU-Sim 植入 4 处极简 C++ 钩子
阅读 [`simulator/gpgpusim_hooks/gpgpusim_integration_patch.md`](simulator/gpgpusim_hooks/gpgpusim_integration_patch.md) 与 [`ADAPTATION_GUIDE.md`](ADAPTATION_GUIDE.md)：
1. 将 `simulator/include/ssmdvfs_engine.hpp`、`baselines_cpp.hpp`、`simulator/gpgpusim_hooks/dvfs_hook_glue.hpp` 拷贝至 `<GPGPUSIM_ROOT>/src/gpgpu-sim/ssmdvfs/`；
2. 在 `gpu-sim.cc` 挂载初始化、分簇相位步进（`ClusterClockDomain::should_step_cluster`）、$10\,\mu\text{s}$ 边界回调与退出 JSON 导出；
3. 在 `shader.cc` / `l1cache` / `gpgpu_sim_wrapper.cc` 暴露 Table I 的 5 个单簇增量计数器（`IPC`, `PPC`, `MH`, `MH_NL`, `L1CRM`）以及（若需复现 Sec. IV-A 完整 RFE）其余 42 项计数器；
4. 实现 `DATA_GEN_BASELINE` 与 `DATA_GEN_PROBE` 模式（等工作量指令断点 $I_{\text{bp}} \approx 100\,\mu\text{s}$，详见 `ADAPTATION_GUIDE.md` 第 3 节），重新编译 GPGPU-Sim。

### Step 4：用真实 GPGPU-Sim 采集离线数据集并训练剪枝模型
```bash
# 1. 采集真实数据
python -m ssmdvfs.data_gen.collect_dataset \
    --mode gpgpusim \
    --benchmark-bin-dir /path/to/benchmarks/bin \
    --gpgpusim-config simulator/gpgpusim_hooks/titanx_dvfs.config \
    --output-dir outputs/real/data

# 2. 运行 RFE、6960->912->366 FLOPs 训练与两阶段剪枝，自动生成 ssmdvfs_weights.hpp
python -m ssmdvfs.ml.train \
    --dataset outputs/real/data/ssmdvfs_dataset.npz \
    --output-dir outputs/real/models \
    --device cuda
```

### Step 5：回填导出权重并执行全系统闭环评估
1. 将 `outputs/real/models/ssmdvfs_weights.hpp` 覆盖复制到 `<GPGPUSIM_ROOT>/src/gpgpu-sim/ssmdvfs/ssmdvfs_weights.hpp` 并增量重编 GPGPU-Sim（仅需数秒）。
2. 运行全系统评估与绘图：
```bash
python -m ssmdvfs.runtime.evaluator \
    --mode gpgpusim \
    --model-dir outputs/real/models \
    --benchmark-bin-dir /path/to/benchmarks/bin \
    --gpgpusim-config simulator/gpgpusim_hooks/titanx_dvfs.config \
    --output-dir outputs/real/eval

python -m ssmdvfs.eval.plot_figures \
    --model-dir outputs/real/models \
    --eval-dir outputs/real/eval \
    --fig-dir outputs/real/figures
```

### Step 6：（可选）ASIC 硬件面积/功耗评估
若需复现 Sec. V-D（`192 cycles / 0.16 us / 0.0080 mm^2 / 0.0025 W @ 28nm`）：
- 用 `iverilog` / Vivado 仿真 `hardware_rtl/ssmdvfs_mac_engine.v` 与 `tb_ssmdvfs_mac_engine.v`；
- 将综合得到的 65nm 面积与功耗输入 `python hardware_rtl/deepscale_estimate.py --area-65nm <A> --power-65nm <P>` 换算至 28nm。

---

## 四、 复现必须注意的 4 个论文隐含细节（已在代码中处理）

1. **默认 V/f 笔误修正**：论文 Sec. V-A 正文误写默认工作点为 `(1.0 V, 1165 MHz)`，与 Sec. III-A 及文献 `[8]` 矛盾；本代码统一修正为 **`(1.155 V, 1165 MHz)`**。
2. **精确 FLOPs 与拼接结构**：通过反推 `6960 -> 912 -> 366 FLOPs` 唯一确认 `Decision-maker` 输入 6 维（5 计数器 + 1 性能损失预设），`Calibrator` 复用 `Decision-maker` 最后一层隐藏特征并拼接 1 维归一化频率（`20+1=21` 与 `12+1=13`），且推理时 `Calibrator` 始终以**初始预设 $L_0$** 作为基准输入。
3. **10µs 切频窗口与 100µs 断点的尺度换算**：数据采集阶段仅在 100µs 周期内调频 10µs（占 1/10），因此测得的 $(T_f - T_0)/T_0$ 比持续多周期调频的整程序延迟损失小约 10 倍。本代码通过 `loss_horizon_ratio = 0.1` 在标准化推理时自动完成尺度对齐（可在真实 GPGPU-Sim 标定后于 `configs/titanx_vf.yaml` 调整）。
4. **自校准器超参数**：论文定性给出了 $I_{\text{pred}} > I_{\text{true}}$ 下调阈值的规则但未公布步长；`configs/model.yaml` 已将 `k_down`、`k_up`、`deadband_ratio` 参数化，适配真实模拟器后可在验证集算子上微调。

---

## 五、 目标验收指标（对标原论文）

| 验收维度 | 原论文数值 | 代码检查位置 |
| :--- | :--- | :--- |
| 初始网络 FLOPs / Acc / MAPE | `6960` / `69.82%` / `3.43%` | `outputs/*/models/training_report.json` |
| 层压缩网络 FLOPs | `912` | `outputs/*/models/training_report.json` |
| 两阶段剪枝 `(0.6, 0.9)` 最终 FLOPs / Acc / MAPE | `366` (-94.74%) / `67.42%` / `4.61%` | `outputs/*/figures/table_ii_model_info.md` |
| 全系统平均 EDP 降低（压缩版 vs Baseline / PCSTALL / F-LEMMA） | `11.09%` / `13.17%` / `36.80%` | `outputs/*/eval/eval_summary.json` |
| 延迟约束控制（10% / 20% Preset） | 开启 Calibrator 后越界程序延迟回落至阈值内 | `outputs/*/figures/fig4_edp_latency.png` |
