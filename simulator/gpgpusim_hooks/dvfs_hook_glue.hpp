// Minimal glue layer for integrating SSMDVFS into GPGPU-Sim + GPUWattch.
// See `simulator/gpgpusim_hooks/gpgpusim_integration_patch.md` and `ADAPTATION_GUIDE.md`
// for the exact 3 hook sites inside GPGPU-Sim (`gpu-sim.cc`, `shader.cc`, `gpgpu_sim_wrapper.cc`).
#pragma once

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "baselines_cpp.hpp"
#include "ssmdvfs_engine.hpp"

namespace ssmdvfs {

enum class RunMode {
    DISABLED,
    DATA_GEN_BASELINE,
    DATA_GEN_PROBE,
    RUNTIME
};

class GPGPUSimHookManager {
public:
    static GPGPUSimHookManager& instance() {
        static GPGPUSimHookManager mgr;
        return mgr;
    }

    void init_from_env(const ModelWeights& exported_weights) {
        const char* mode_env = std::getenv("SSMDVFS_MODE");
        if (!mode_env) {
            mode_ = RunMode::DISABLED;
            return;
        }
        std::string m(mode_env);
        if (m == "DATA_GEN_BASELINE") mode_ = RunMode::DATA_GEN_BASELINE;
        else if (m == "DATA_GEN_PROBE") mode_ = RunMode::DATA_GEN_PROBE;
        else if (m == "RUNTIME") mode_ = RunMode::RUNTIME;
        else mode_ = RunMode::DISABLED;

        if (const char* p = std::getenv("SSMDVFS_PRESET")) preset_ = std::stof(p);
        if (const char* c = std::getenv("SSMDVFS_CONTROLLER")) controller_name_ = c;
        if (const char* o = std::getenv("SSMDVFS_OUT_JSON")) out_json_path_ = o;
        if (const char* u = std::getenv("SSMDVFS_MAX_US")) max_duration_us_ = std::stod(u);

        vf_histogram_.assign(kTitanXVFTable.size(), 0);
        cluster_energy_uj_.assign(kNumTitanXClusters, 0.0);
        cluster_total_insts_.assign(kNumTitanXClusters, 0.0);

        if (controller_name_ == "SSMDVFS_no_cal") {
            ssmdvfs_ctrl_ = std::make_unique<SSMDVFSController>(exported_weights, preset_, false);
        } else if (controller_name_ == "SSMDVFS_with_cal" || controller_name_ == "SSMDVFS_compressed") {
            ssmdvfs_ctrl_ = std::make_unique<SSMDVFSController>(exported_weights, preset_, true);
        } else if (controller_name_ == "PCSTALL") {
            pcstall_ctrl_ = std::make_unique<PCSTALLController>(preset_);
        } else if (controller_name_ == "F-LEMMA") {
            flemma_ctrl_ = std::make_unique<FLEMMAController>(preset_);
        }
        initialized_ = true;
    }

    // Hook #1 (gpu-sim.cc): check whether cluster `cid` executes a core cycle on this base tick.
    bool should_step_cluster(int cid) {
        if (!initialized_ || mode_ == RunMode::DISABLED) return true;
        return clock_domain_.should_step_cluster(cid);
    }

    // Hook #2 (gpu-sim.cc): call once per base core tick; returns true when 10 us epoch ends.
    bool on_base_tick() {
        if (!initialized_ || mode_ == RunMode::DISABLED) return false;
        return clock_domain_.advance_base_tick(10.0);
    }

    // Hook #3 (gpu-sim.cc + gpgpu_sim_wrapper.cc): called at each 10 us epoch boundary for each cluster.
    int on_cluster_epoch_end(int cid, const EpochCounters& counters, float base_dyn_w, float base_leak_w) {
        const int cur_vf = clock_domain_.get_cluster_vf(cid);
        vf_histogram_[static_cast<size_t>(cur_vf)] += 1;

        const float scaled_pwr_w = PowerScaler::scale_cluster_power(base_dyn_w, base_leak_w, cur_vf);
        cluster_energy_uj_[static_cast<size_t>(cid)] += static_cast<double>(scaled_pwr_w) * 10.0;
        cluster_total_insts_[static_cast<size_t>(cid)] += static_cast<double>(counters.ipc);

        EpochCounters scaled_counters = counters;
        scaled_counters.ppc = scaled_pwr_w;

        int next_vf = kDefaultVFId;
        if (mode_ == RunMode::RUNTIME) {
            if (ssmdvfs_ctrl_) next_vf = ssmdvfs_ctrl_->on_epoch_end(cid, scaled_counters);
            else if (pcstall_ctrl_) next_vf = pcstall_ctrl_->on_epoch_end(cid, scaled_counters);
            else if (flemma_ctrl_) next_vf = flemma_ctrl_->on_epoch_end(cid, scaled_counters);
            clock_domain_.set_cluster_vf(cid, next_vf);
        }
        return next_vf;
    }

    bool reached_time_cap() const {
        return initialized_ && max_duration_us_ > 0.0 && clock_domain_.total_time_us() >= max_duration_us_;
    }

    // Dump summary JSON on simulation exit so Python evaluation scripts can parse directly.
    void write_runtime_summary_json() const {
        if (!initialized_ || out_json_path_.empty()) return;
        double total_e = 0.0;
        double total_i = 0.0;
        for (double e : cluster_energy_uj_) total_e += e;
        for (double i : cluster_total_insts_) total_i += i;

        std::ofstream ofs(out_json_path_);
        ofs << "{\n"
            << "  \"controller\": \"" << controller_name_ << "\",\n"
            << "  \"preset\": " << preset_ << ",\n"
            << "  \"total_time_us\": " << clock_domain_.total_time_us() << ",\n"
            << "  \"total_energy_uj\": " << total_e << ",\n"
            << "  \"total_insts\": " << total_i << ",\n"
            << "  \"vf_histogram\": [";
        for (size_t i = 0; i < vf_histogram_.size(); ++i) {
            ofs << vf_histogram_[i] << (i + 1 < vf_histogram_.size() ? ", " : "");
        }
        ofs << "]\n}\n";
    }

private:
    bool initialized_ = false;
    RunMode mode_ = RunMode::DISABLED;
    float preset_ = 0.10f;
    double max_duration_us_ = 300.0;
    std::string controller_name_ = "Baseline";
    std::string out_json_path_;

    ClusterClockDomain clock_domain_;
    std::unique_ptr<SSMDVFSController> ssmdvfs_ctrl_;
    std::unique_ptr<PCSTALLController> pcstall_ctrl_;
    std::unique_ptr<FLEMMAController> flemma_ctrl_;
    std::vector<int> vf_histogram_;
    std::vector<double> cluster_energy_uj_;
    std::vector<double> cluster_total_insts_;
};

}  // namespace ssmdvfs
