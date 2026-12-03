// Standalone C++17 unit test for SSMDVFS inference engine, self-calibrator,
// per-cluster clock domain stepping, GPUWattch power scaling, and C++ baselines.
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

#include "baselines_cpp.hpp"
#include "ssmdvfs_engine.hpp"

using namespace ssmdvfs;

static ModelWeights make_dummy_compressed_weights() {
    // Table II compressed shape: 6 -> 12 -> 10 -> 6 (DM), (10+1) -> 11 -> 1 (Cal)
    ModelWeights m;
    m.input_dim = 6;
    m.num_classes = 6;
    m.shared_trunk = true;
    m.x_mean = {15000.0f, 6.0f, 4000.0f, 1200.0f, 1000.0f, 0.02f};
    m.x_std  = {5000.0f,  2.0f, 2000.0f,  800.0f,  800.0f, 0.02f};
    m.inst_mean = 14000.0f;
    m.inst_std = 4000.0f;
    m.loss_horizon_ratio = 0.1f;

    auto make_sparse_layer = [](int in_d, int out_d, float scale) {
        DenseLayer l;
        l.in_features = in_d;
        l.out_features = out_d;
        l.weights.assign(static_cast<size_t>(in_d * out_d), 0.0f);
        l.bias.assign(static_cast<size_t>(out_d), 0.05f);
        // Keep ~48% weights non-zero (similar to 60% pruned compressed model)
        for (int o = 0; o < out_d; ++o) {
            for (int i = 0; i < in_d; ++i) {
                if ((o + i) % 2 == 0) {
                    l.weights[static_cast<size_t>(o * in_d + i)] = scale * (((o * 3 + i) % 5) - 2);
                }
            }
        }
        return l;
    };

    m.dm_hidden.push_back(make_sparse_layer(6, 12, 0.15f));
    m.dm_hidden.push_back(make_sparse_layer(12, 10, 0.12f));
    m.dm_head = make_sparse_layer(10, 6, 0.20f);
    m.cal_hidden.push_back(make_sparse_layer(11, 11, 0.12f));
    m.cal_head = make_sparse_layer(11, 1, 0.25f);
    return m;
}

int main() {
    // 1. Test ModelWeights & InferenceEngine
    ModelWeights w = make_dummy_compressed_weights();
    SSMDVFSInferenceEngine eng(w);
    const int flops = eng.active_flops();
    std::cout << "[C++ Test] Compressed model active FLOPs = " << flops << "\n";
    assert(flops > 200 && flops < 500);

    EpochCounters c{16500.0f, 7.2f, 2500.0f, 800.0f, 600.0f};
    InferenceOutput out = eng.infer(c, 0.10f, 0.10f, true);
    assert(out.chosen_vf_id >= 0 && out.chosen_vf_id < 6);
    assert(out.predicted_inst_num >= 0.0f);

    // 2. Test Self-Calibrator directionality
    PerClusterSelfCalibrator cal(0.10f);
    cal.record_prediction(15000.0f);
    float tightened = cal.update_preset(12000.0f);  // actual < predicted -> tighten preset
    assert(tightened < 0.10f);
    cal.record_prediction(12000.0f);
    float relaxed = cal.update_preset(14000.0f);    // actual > predicted -> relax toward L0
    assert(relaxed > tightened && relaxed <= 0.10f);

    // 3. Test Per-Cluster Fractional Clock Domain Stepping (24 clusters)
    ClusterClockDomain clk(24, 1165.0f);
    clk.set_cluster_vf(0, 0);  // 683 MHz (~58.6% of 1165 MHz)
    clk.set_cluster_vf(1, 5);  // 1165 MHz (100%)
    int steps_c0 = 0, steps_c1 = 0, epochs = 0;
    for (int tick = 0; tick < 11650; ++tick) {
        if (clk.should_step_cluster(0)) ++steps_c0;
        if (clk.should_step_cluster(1)) ++steps_c1;
        if (clk.advance_base_tick(10.0)) ++epochs;
    }
    assert(epochs == 1);
    assert(steps_c1 == 11650);
    assert(std::abs(steps_c0 - 6830) <= 2);
    std::cout << "[C++ Test] 10us steps: cluster0@683MHz=" << steps_c0
              << ", cluster1@1165MHz=" << steps_c1 << "\n";

    // 4. Test PowerScaler monotonicity
    float p_min = PowerScaler::scale_cluster_power(6.0f, 2.0f, 0);
    float p_max = PowerScaler::scale_cluster_power(6.0f, 2.0f, 5);
    assert(p_min < p_max);

    // 5. Test Full Controller + Baselines
    SSMDVFSController ctrl(w, 0.10f, true);
    PCSTALLController pcstall(0.10f);
    FLEMMAController flemma(0.10f);
    for (int ep = 0; ep < 10; ++ep) {
        int v1 = ctrl.on_epoch_end(0, c);
        int v2 = pcstall.on_epoch_end(0, c);
        int v3 = flemma.on_epoch_end(0, c);
        assert(v1 >= 0 && v1 < 6);
        assert(v2 >= 0 && v2 < 6);
        assert(v3 >= 0 && v3 < 6);
    }

    std::cout << "[C++ Test] ALL TESTS PASSED!\n";
    return 0;
}
