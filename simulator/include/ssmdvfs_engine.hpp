// Header-only C++17 runtime engine for SSMDVFS (DATE 2025)
// Zero external dependencies -- drop directly into GPGPU-Sim / Accel-Sim.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace ssmdvfs {

struct VFLevel {
    int id;
    float voltage_v;
    float freq_mhz;
};

// 6 V/f operating points for NVIDIA GeForce GTX Titan X (Ref [8], SSMDVFS Sec. III-A & V-A)
inline constexpr std::array<VFLevel, 6> kTitanXVFTable = {{
    {0, 1.000f,  683.0f},
    {1, 1.000f,  780.0f},
    {2, 1.000f,  878.0f},
    {3, 1.000f,  975.0f},
    {4, 1.100f, 1100.0f},
    {5, 1.155f, 1165.0f}  // Default V/f operating point
}};

inline constexpr int kDefaultVFId = 5;
inline constexpr int kNumTitanXClusters = 24;

// Table I 5 selected hardware performance counters collected per 10 us epoch per cluster
struct EpochCounters {
    float ipc = 0.0f;     // Instruction per Core (delta in 10 us)
    float ppc = 0.0f;     // Power per Core (Watts in 10 us)
    float mh = 0.0f;      // Memory Hazard stall cycles (delta in 10 us)
    float mh_nl = 0.0f;   // Memory Hazard other than Load (delta in 10 us)
    float l1crm = 0.0f;   // L1 Cache Read Miss count (delta in 10 us)
};

struct DenseLayer {
    int in_features = 0;
    int out_features = 0;
    std::vector<float> weights;  // Row-major [out_features * in_features]
    std::vector<float> bias;     // [out_features]

    std::vector<float> forward(const std::vector<float>& x, bool apply_relu) const {
        std::vector<float> out(static_cast<size_t>(out_features), 0.0f);
        for (int o = 0; o < out_features; ++o) {
            float acc = bias[static_cast<size_t>(o)];
            const size_t row_off = static_cast<size_t>(o) * static_cast<size_t>(in_features);
            for (int i = 0; i < in_features; ++i) {
                const float w = weights[row_off + static_cast<size_t>(i)];
                if (w != 0.0f) {  // Exploits fine-grained pruning zeros
                    acc += w * x[static_cast<size_t>(i)];
                }
            }
            out[static_cast<size_t>(o)] = (apply_relu && acc < 0.0f) ? 0.0f : acc;
        }
        return out;
    }

    int count_active_macs() const {
        int active = 0;
        for (float w : weights) {
            if (w != 0.0f) ++active;
        }
        return active;
    }
};

struct ModelWeights {
    int input_dim = 6;
    int num_classes = 6;
    bool shared_trunk = true;
    std::vector<float> x_mean;
    std::vector<float> x_std;
    float inst_mean = 0.0f;
    float inst_std = 1.0f;
    float loss_horizon_ratio = 0.1f;

    std::vector<DenseLayer> dm_hidden;
    DenseLayer dm_head;
    std::vector<DenseLayer> cal_hidden;
    DenseLayer cal_head;

    int active_flops() const {
        int macs = dm_head.count_active_macs() + cal_head.count_active_macs();
        for (const auto& l : dm_hidden) macs += l.count_active_macs();
        for (const auto& l : cal_hidden) macs += l.count_active_macs();
        return 2 * macs;
    }
};

struct InferenceOutput {
    int chosen_vf_id = kDefaultVFId;
    float predicted_inst_num = 0.0f;
    std::array<float, 6> logits{};
};

class SSMDVFSInferenceEngine {
public:
    explicit SSMDVFSInferenceEngine(ModelWeights weights) : w_(std::move(weights)) {}

    std::vector<float> standardize_input(const EpochCounters& c, float preset_runtime) const {
        const float scaled_preset = preset_runtime * w_.loss_horizon_ratio;
        std::vector<float> raw = {c.ipc, c.ppc, c.mh, c.mh_nl, c.l1crm, scaled_preset};
        std::vector<float> norm(raw.size(), 0.0f);
        for (size_t i = 0; i < raw.size() && i < w_.x_mean.size(); ++i) {
            const float denom = std::max(w_.x_std[i], 1e-6f);
            norm[i] = (raw[i] - w_.x_mean[i]) / denom;
        }
        return norm;
    }

    InferenceOutput infer(
        const EpochCounters& counters,
        float calibrated_preset_lt,
        float original_preset_l0,
        bool run_calibrator = true
    ) const {
        InferenceOutput out;
        std::vector<float> x_dm = standardize_input(counters, calibrated_preset_lt);
        std::vector<float> h_dm = run_dm_trunk(x_dm);
        std::vector<float> logits = w_.dm_head.forward(h_dm, false);

        int best_vf = 0;
        float best_val = logits[0];
        for (int i = 0; i < w_.num_classes && i < 6; ++i) {
            out.logits[static_cast<size_t>(i)] = logits[static_cast<size_t>(i)];
            if (logits[static_cast<size_t>(i)] > best_val) {
                best_val = logits[static_cast<size_t>(i)];
                best_vf = i;
            }
        }
        out.chosen_vf_id = best_vf;

        if (run_calibrator) {
            const float freq_norm =
                kTitanXVFTable[static_cast<size_t>(best_vf)].freq_mhz /
                kTitanXVFTable[kDefaultVFId].freq_mhz;

            std::vector<float> cal_in;
            if (w_.shared_trunk) {
                std::vector<float> h_cal =
                    (std::fabs(calibrated_preset_lt - original_preset_l0) < 1e-6f)
                        ? h_dm
                        : run_dm_trunk(standardize_input(counters, original_preset_l0));
                cal_in = std::move(h_cal);
            } else {
                cal_in = standardize_input(counters, original_preset_l0);
            }
            cal_in.push_back(freq_norm);

            std::vector<float> h_c = cal_in;
            for (const auto& layer : w_.cal_hidden) {
                h_c = layer.forward(h_c, true);
            }
            std::vector<float> pred_norm = w_.cal_head.forward(h_c, false);
            out.predicted_inst_num = std::max(0.0f, pred_norm[0] * w_.inst_std + w_.inst_mean);
        }

        return out;
    }

    int active_flops() const { return w_.active_flops(); }

private:
    std::vector<float> run_dm_trunk(const std::vector<float>& x) const {
        std::vector<float> h = x;
        for (const auto& layer : w_.dm_hidden) {
            h = layer.forward(h, true);
        }
        return h;
    }

    ModelWeights w_;
};

// Per-cluster Self-Calibrator state (SSMDVFS Sec. II & Sec. III-C)
struct CalibratorConfig {
    float k_down = 0.12f;
    float k_up = 0.008f;
    float min_preset = 0.0f;
    float deadband_ratio = 0.01f;
};

class PerClusterSelfCalibrator {
public:
    PerClusterSelfCalibrator(float initial_preset_l0, CalibratorConfig cfg = {})
        : l0_(initial_preset_l0), lt_(initial_preset_l0), cfg_(cfg) {}

    // Called at end of epoch n+1: compare true executed insts against predicted insts from epoch n.
    float update_preset(float actual_inst_num) {
        if (has_prediction_ && last_pred_inst_ > 1.0f) {
            const float rel_err = (last_pred_inst_ - actual_inst_num) / last_pred_inst_;
            if (rel_err > cfg_.deadband_ratio) {
                // Core ran slower than expected -> tighten preset to push frequency up
                lt_ = std::max(cfg_.min_preset, lt_ - cfg_.k_down * rel_err);
            } else if (rel_err < -cfg_.deadband_ratio) {
                // Core met or beat expectation -> gently relax back toward L0
                lt_ = std::min(l0_, lt_ + cfg_.k_up);
            }
        }
        return lt_;
    }

    void record_prediction(float predicted_inst_num) {
        last_pred_inst_ = predicted_inst_num;
        has_prediction_ = true;
    }

    float current_preset() const { return lt_; }
    float initial_preset() const { return l0_; }

private:
    float l0_;
    float lt_;
    CalibratorConfig cfg_;
    float last_pred_inst_ = 0.0f;
    bool has_prediction_ = false;
};

// Multi-cluster fractional clock domain stepping for GPGPU-Sim (24 independent SM clusters)
class ClusterClockDomain {
public:
    explicit ClusterClockDomain(int num_clusters = kNumTitanXClusters, float base_freq_mhz = 1165.0f)
        : num_clusters_(num_clusters),
          base_freq_mhz_(base_freq_mhz),
          vf_ids_(static_cast<size_t>(num_clusters), kDefaultVFId),
          phase_acc_(static_cast<size_t>(num_clusters), 0.0) {}

    void set_cluster_vf(int cluster_id, int vf_id) {
        const int clamped = std::clamp(vf_id, 0, static_cast<int>(kTitanXVFTable.size()) - 1);
        vf_ids_[static_cast<size_t>(cluster_id)] = clamped;
    }

    int get_cluster_vf(int cluster_id) const {
        return vf_ids_[static_cast<size_t>(cluster_id)];
    }

    // Call once per base clock tick (at 1165 MHz -> dt = 1 / 1165 us ~= 0.858 ns).
    // Returns true if `cluster_id` should execute a `core_cycle()` on this base tick.
    bool should_step_cluster(int cluster_id) {
        const int vf_id = vf_ids_[static_cast<size_t>(cluster_id)];
        const double ratio =
            static_cast<double>(kTitanXVFTable[static_cast<size_t>(vf_id)].freq_mhz) /
            static_cast<double>(base_freq_mhz_);
        double& acc = phase_acc_[static_cast<size_t>(cluster_id)];
        acc += ratio;
        if (acc >= 1.0 - 1e-9) {
            acc -= 1.0;
            return true;
        }
        return false;
    }

    // Advance simulated wall-clock time by one base tick; returns true when a 10 us epoch completes.
    bool advance_base_tick(double epoch_us = 10.0) {
        const double dt_us = 1.0 / static_cast<double>(base_freq_mhz_);
        total_time_us_ += dt_us;
        epoch_elapsed_us_ += dt_us;
        if (epoch_elapsed_us_ >= epoch_us - 1e-9) {
            epoch_elapsed_us_ = std::max(0.0, epoch_elapsed_us_ - epoch_us);
            ++epoch_count_;
            return true;
        }
        return false;
    }

    double total_time_us() const { return total_time_us_; }
    uint64_t epoch_count() const { return epoch_count_; }

private:
    int num_clusters_;
    float base_freq_mhz_;
    std::vector<int> vf_ids_;
    std::vector<double> phase_acc_;
    double total_time_us_ = 0.0;
    double epoch_elapsed_us_ = 0.0;
    uint64_t epoch_count_ = 0;
};

// GPUWattch per-cluster dynamic/static power scaling helper
class PowerScaler {
public:
    static float scale_cluster_power(
        float base_dyn_power_w,
        float base_leak_power_w,
        int vf_id,
        float leakage_v_exp = 1.5f
    ) {
        const auto& vf = kTitanXVFTable[static_cast<size_t>(vf_id)];
        const auto& v0 = kTitanXVFTable[kDefaultVFId];
        const float v_ratio = vf.voltage_v / v0.voltage_v;
        const float f_ratio = vf.freq_mhz / v0.freq_mhz;
        const float scaled_dyn = base_dyn_power_w * (v_ratio * v_ratio) * f_ratio;
        const float scaled_leak = base_leak_power_w * std::pow(v_ratio, leakage_v_exp);
        return scaled_dyn + scaled_leak;
    }
};

// Full 24-cluster SSMDVFS Controller ready for GPGPU-Sim integration
class SSMDVFSController {
public:
    SSMDVFSController(
        ModelWeights weights,
        float perf_loss_preset_l0,
        bool enable_calibrator = true,
        int num_clusters = kNumTitanXClusters,
        CalibratorConfig cal_cfg = {}
    )
        : engine_(std::move(weights)),
          l0_(perf_loss_preset_l0),
          enable_calibrator_(enable_calibrator) {
        calibrators_.reserve(static_cast<size_t>(num_clusters));
        for (int i = 0; i < num_clusters; ++i) {
            calibrators_.emplace_back(perf_loss_preset_l0, cal_cfg);
        }
    }

    int on_epoch_end(int cluster_id, const EpochCounters& counters) {
        auto& cal = calibrators_[static_cast<size_t>(cluster_id)];
        const float preset_for_dm =
            enable_calibrator_ ? cal.update_preset(counters.ipc) : l0_;
        const InferenceOutput out =
            engine_.infer(counters, preset_for_dm, l0_, enable_calibrator_);
        if (enable_calibrator_) {
            cal.record_prediction(out.predicted_inst_num);
        }
        return out.chosen_vf_id;
    }

    int active_flops() const { return engine_.active_flops(); }

private:
    SSMDVFSInferenceEngine engine_;
    float l0_;
    bool enable_calibrator_;
    std::vector<PerClusterSelfCalibrator> calibrators_;
};

}  // namespace ssmdvfs
