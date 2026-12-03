# GPGPU-Sim + GPUWattch Deep Adaptation Guide (For Engineers & AI Agents)

This manual is specifically written so an autonomous coding agent (or graduate researcher) on a
Linux/CUDA server can adapt `ssmdvfs-repro` to an existing `GPGPU-Sim` (3.x / 4.x / Accel-Sim)
and `GPUWattch / AccelWattch` installation with minimal guesswork.

---

## 1. Environment Checklist (Verify First)

Before touching any simulator source file, run these checks on the target machine:

```bash
# 1. Confirm GPU simulator & CUDA toolchain
echo "GPGPUSIM_ROOT=${GPGPUSIM_ROOT:-UNSET}"
echo "CUDA_INSTALL_PATH=${CUDA_INSTALL_PATH:-UNSET}"
nvcc --version
g++ --version

# 2. Confirm Python environment & repo tests pass in synthetic mode
python -m pytest -v tests/test_ssmdvfs_e2e.py

# 3. Confirm standalone C++17 engine compiles cleanly
g++ -std=c++17 -O2 -Isimulator/include -Isimulator/gpgpusim_hooks \
    simulator/src/test_engine.cpp -o /tmp/test_ssmdvfs_engine && /tmp/test_ssmdvfs_engine
```

---

## 2. Mapping Benchmark Binaries (`configs/benchmarks.yaml`)

`GPGPUSimAdapter` looks up each benchmark executable at:
```text
<BENCHMARK_BIN_DIR>/<suite_lowercase>/<benchmark_name>
```
For example:
- `<BENCHMARK_BIN_DIR>/polybench/2mm`
- `<BENCHMARK_BIN_DIR>/parboil/sgemm`
- `<BENCHMARK_BIN_DIR>/rodinia/LavaMD`

**Adaptation Action for Agent**:
1. Inspect the actual compiled binary paths and dataset paths on the server.
2. Either create symlinks under `<BENCHMARK_BIN_DIR>/{rodinia,parboil,polybench}/` OR edit
   `configs/benchmarks.yaml` (`name` and `args`) and `GPGPUSimAdapter._run_sim_cmd()` in
   `ssmdvfs/data_gen/simulator_adapter.py`.
3. Ensure benchmark input datasets are sized so that default execution takes at least `300 us`
   (~350,000 cycles at 1165 MHz), and cap execution using `-gpgpu_max_cycle 350000` (or
   `SSMDVFS_MAX_US=300`) as specified in paper Sec. V-A.

---

## 3. Implementing the Exact 100 us Data Generation Protocol in GPGPU-Sim

Vanilla GPGPU-Sim runs continuously until kernel completion or `-gpgpu_max_cycle`. To collect real
training data matching paper Sec. III-A (`DATA_GEN_BASELINE` and `DATA_GEN_PROBE` modes in
`simulator/gpgpusim_hooks/dvfs_hook_glue.hpp`), follow these exact rules:

### 3.1 Mode `DATA_GEN_BASELINE`
Environment variables passed by `GPGPUSimAdapter`:
- `SSMDVFS_START_US` (e.g., `0`, `100`, `200`)
- `SSMDVFS_FEATURE_US` (`10.0`)
- `SSMDVFS_HORIZON_US` (`100.0`)
- `SSMDVFS_OUT_JSON` (output file path)

Required behavior inside GPGPU-Sim:
1. Fast-forward at default V/f `(1.155 V, 1165 MHz)` until simulated time reaches `SSMDVFS_START_US`.
2. Reset per-cluster counter deltas; run for `10 us` (`[start, start + 10 us]`) at default V/f and
   snapshot the 47 counters (or at minimum the 5 Table I counters `IPC, PPC, MH, MH_NL, L1CRM`) for
   each cluster `0..23`.
3. Continue running at default V/f until `start + 100 us`; record for each cluster its cumulative
   retired instruction count since `start` as `breakpoint_insts[cid]`, and actual elapsed time
   `t0_us` (`~= 100.0`).
4. Dump JSON matching this exact schema and terminate simulation early:
```json
{
  "t0_us": 100.0,
  "breakpoint_insts": {"0": 152400.0, "1": 151980.0},
  "feature_window_counters": {
    "0": {"IPC": 15210.0, "PPC": 6.82, "MH": 3420.0, "MH_NL": 910.0, "L1CRM": 1120.0}
  }
}
```
> **Shortcut if skipping RFE on real traces**: If you only want to collect the 5 Table I counters
> (instead of all 47), fill the other 42 keys with `0.0` in the JSON and pass `--skip-rfe` to
> `ssmdvfs.ml.train`.

### 3.2 Mode `DATA_GEN_PROBE`
Environment variables passed by `GPGPUSimAdapter`:
- `SSMDVFS_START_US`, `SSMDVFS_FEATURE_US` (`10.0`), `SSMDVFS_SCALING_US` (`10.0`)
- `SSMDVFS_TARGET_VF` (`0..5`)
- `SSMDVFS_BP_FILE` (JSON path containing `breakpoint_insts` from baseline run)
- `SSMDVFS_OUT_JSON` (output file path)

Required behavior inside GPGPU-Sim:
1. Run at default V/f until `start + 10 us`.
2. At `start + 10 us`, switch cluster V/f to `SSMDVFS_TARGET_VF` (using `ClusterClockDomain::set_cluster_vf`)
   and run for **wall-clock `10 us`** (`[start + 10 us, start + 20 us]`). Note: at `683 MHz`,
   `10 us` corresponds to `~6,830` cluster cycles, NOT `11,650`! `ClusterClockDomain::advance_base_tick(10.0)`
   handles wall-clock time automatically.
3. At `start + 20 us`, record the instructions retired during `[start + 10 us, start + 20 us]` as
   `window_inst_by_cluster[cid]`, and revert V/f back to default (`5`: `1165 MHz`).
4. Continue executing until each cluster's cumulative instructions since `start` reach
   `breakpoint_insts[cid]`. Record that cluster's completion time since `start` as
   `tf_us_by_cluster[cid]`.
5. Dump JSON and exit:
```json
{
  "tf_us_by_cluster": {"0": 103.85, "1": 103.62},
  "window_inst_by_cluster": {"0": 11920.0, "1": 11850.0}
}
```

---

## 4. Per-Cluster vs. Global DVFS Staged Rollout

To de-risk GPGPU-Sim modifications, we strongly recommend a **two-stage rollout**:

1. **Stage A (Global DVFS MVP — ~1 hour)**:
   - Apply the same V/f decision across all 24 clusters (or aggregate counters across clusters) so
     all `simt_core_cluster` instances remain lockstep while validating `GPUWattch` power scaling,
     dataset quality, and ML training accuracy (`~67-70%`) / MAPE (`~3-5%`).
2. **Stage B (True Per-Cluster DVFS — Paper Sec. V-A)**:
   - Enable `ClusterClockDomain::should_step_cluster(i)` in `gpu-sim.cc` so each of the 24 SM
     clusters advances its own `core_cycle()` proportionally to `f_i / 1165 MHz`.
   - Note on interconnect/memory boundary: Keep interconnect, L2, and DRAM clocks at their nominal
     frequencies (only SM core clusters scale via IVRs), matching GPGPU-Sim multi-domain modeling
     (Ref `[8]`).

---

## 5. Checking `loss_horizon_ratio` and `Calibrator` Tuning on Real Traces

After collecting real GPGPU-Sim traces:
1. Inspect `outputs/real/data/ssmdvfs_summary.csv`:
   - Check the distribution of `perf_loss` for Class 0 (`683 MHz`) on compute-heavy benchmarks
     (e.g., `sgemm`, `2mm`).
   - Because `[10, 20 us]` is 10% of the `100 us` horizon, typical `perf_loss` values are in
     `[0.0, 0.08]`. Therefore, `loss_horizon_ratio = 0.1` scales a runtime preset of `0.10` (10%)
     to `0.01` when querying the Decision-maker.
   - If your real simulator's `perf_loss` range differs (for example, if you modify data generation
     to normalize by `scaling_us = 10 us` instead of `t0_us = 100 us`), update `loss_horizon_ratio`
     in `ssmdvfs/ml/train.py` (set to `1.0`) and re-export `ssmdvfs_weights.hpp`.
2. Tune `calibrator.k_down` and `calibrator.k_up` in `configs/model.yaml` on 2–3 training benchmarks
   so that normalized latency stays within `1.10x` (for 10% preset) and `1.20x` (for 20% preset)
   without overly throttling power savings.

---

## 6. Switching From Python Closed-Loop to Native C++ Closed-Loop

In `GPGPUSimAdapter.run_closed_loop()`, the C++ controller inside GPGPU-Sim executes natively at
full speed (zero Python IPC overhead per 10 us epoch):
- Copy `outputs/real/models/ssmdvfs_weights.hpp` into `<GPGPUSIM_ROOT>/src/gpgpu-sim/ssmdvfs/`.
- Rebuild GPGPU-Sim.
- Run `python -m ssmdvfs.runtime.evaluator --mode gpgpusim ...`.
- `GPGPUSimHookManager::write_runtime_summary_json()` outputs the exact JSON schema parsed by
  `evaluator.py` and plotted by `plot_figures.py`.
