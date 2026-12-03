# GPGPU-Sim + GPUWattch Integration Patch Guide

This document gives the exact C++ insertion points to connect `simulator/include/ssmdvfs_engine.hpp`
and `simulator/gpgpusim_hooks/dvfs_hook_glue.hpp` into GPGPU-Sim 3.x / 4.x (Accel-Sim).

> **Why not a raw `.patch` file?** Different labs use slightly different commits of GPGPU-Sim 3.x,
> GPGPU-Sim 4.x, or Accel-Sim (different line numbers). The 4 anchor points below are stable across
> all GPGPU-Sim versions and take an AI coding agent ~5 minutes to apply cleanly.

---

## Step 1: Add Headers to GPGPU-Sim Build
Copy or symlink:
- `simulator/include/ssmdvfs_engine.hpp`
- `simulator/include/baselines_cpp.hpp`
- `simulator/gpgpusim_hooks/dvfs_hook_glue.hpp`
- `outputs/models/ssmdvfs_weights.hpp` (generated after ML training)

into `<GPGPU_SIM_ROOT>/src/gpgpu-sim/ssmdvfs/` and add `-std=c++17 -I$(PWD)/src/gpgpu-sim/ssmdvfs` to `Makefile`.

---

## Step 2: Hook Site 1 — Initialization (`src/gpgpu-sim/gpu-sim.cc`)
In `gpgpu_sim::init()`:
```cpp
#include "ssmdvfs/dvfs_hook_glue.hpp"
#include "ssmdvfs/ssmdvfs_weights.hpp"

// Inside gpgpu_sim::init():
ssmdvfs::GPGPUSimHookManager::instance().init_from_env(
    ssmdvfs_weights::load_exported_weights()
);
```

---

## Step 3: Hook Site 2 — Per-Cluster Fractional Clock Stepping (`src/gpgpu-sim/gpu-sim.cc`)
Locate the core clock loop inside `gpgpu_sim::cycle()`:
```cpp
// Original GPGPU-Sim loop:
// for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++) {
//   m_cluster[i]->core_cycle();
// }

// Replace with per-cluster DVFS clock stepping:
auto& dvfs_mgr = ssmdvfs::GPGPUSimHookManager::instance();
for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++) {
    if (dvfs_mgr.should_step_cluster(static_cast<int>(i))) {
        m_cluster[i]->core_cycle();
    }
}

if (dvfs_mgr.on_base_tick()) {
    // 10 us epoch completed -> read delta counters & power per cluster
    for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++) {
        ssmdvfs::EpochCounters c = collect_and_reset_cluster_counters(i);
        float base_dyn_w = m_gpgpusim_wrapper->get_cluster_dyn_power(i);
        float base_leak_w = m_gpgpusim_wrapper->get_cluster_leak_power(i);
        dvfs_mgr.on_cluster_epoch_end(static_cast<int>(i), c, base_dyn_w, base_leak_w);
    }
}
```

---

## Step 4: Hook Site 3 — 5 Hardware Counters (`src/gpgpu-sim/shader.cc` & `l1cache`)
Add per-cluster epoch delta accumulators (reset every 10 us):
1. `IPC`: increment in `shader_core_ctx::warp_inst_complete()` (per-cluster retired instructions).
2. `MH`: increment in `scheduler_unit::cycle()` when a warp stalls due to any memory hazard (global/local/shared/atomic scoreboard or LDST queue).
3. `MH_NL`: increment in `scheduler_unit::cycle()` when a warp stalls on a memory hazard **other than Load** (Store, Atomic, Shared, Barrier/Membar).
4. `L1CRM`: increment in `data_cache::access()` on `cache_request_status::MISS` for read requests.
5. `PPC`: expose per-cluster dynamic and leakage power in `src/gpgpu-sim/gpgpu_sim_wrapper.cc` by dividing or attributing `proc->cores[i].rt_power.readOp.dynamic` and `proc->cores[i].power.readOp.leakage` per SM cluster.

---

## Step 5: Hook Site 4 — Exit Summary Dump (`src/gpgpu-sim/gpu-sim.cc`)
In `gpgpu_sim::print_stats()` (or on reaching `-gpgpu_max_cycle` / `dvfs_mgr.reached_time_cap()`):
```cpp
ssmdvfs::GPGPUSimHookManager::instance().write_runtime_summary_json();
```
