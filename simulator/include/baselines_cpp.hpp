// Header-only C++17 implementations of adapted comparison baselines (SSMDVFS Sec. V-B):
//   1. PCSTALL (adapted analytical frequency-sensitivity predictor, ASPLOS'22 [1])
//   2. F-LEMMA (adapted hierarchical Actor-Critic RL + linear classifier, MLCAD'20 [2])
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <vector>

#include "ssmdvfs_engine.hpp"

namespace ssmdvfs {

// Adapted PCSTALL controller: estimates frequency sensitivity from stall/IPC ratio
// and picks the minimal V/f level whose predicted performance loss <= preset.
class PCSTALLController {
public:
    PCSTALLController(float perf_loss_preset, int num_clusters = kNumTitanXClusters)
        : preset_(perf_loss_preset),
          ema_sens_(static_cast<size_t>(num_clusters), 0.5f) {}

    int on_epoch_end(int cluster_id, const EpochCounters& c) {
        // Frequency sensitivity S ~= compute_share / (compute_share + mem_stall_share)
        const float compute_proxy = std::max(1.0f, c.ipc * 0.5f);
        const float stall_proxy = std::max(0.0f, c.mh + 0.5f * c.l1crm);
        const float inst_sens = std::clamp(compute_proxy / (compute_proxy + stall_proxy), 0.1f, 0.95f);

        float& s = ema_sens_[static_cast<size_t>(cluster_id)];
        s = 0.65f * s + 0.35f * inst_sens;

        const float f_max = kTitanXVFTable[kDefaultVFId].freq_mhz;
        for (int vf_id = 0; vf_id <= kDefaultVFId; ++vf_id) {
            const float f_ratio = kTitanXVFTable[static_cast<size_t>(vf_id)].freq_mhz / f_max;
            const float pred_loss = s * (1.0f - f_ratio);
            if (pred_loss <= preset_) {
                return vf_id;
            }
        }
        return kDefaultVFId;
    }

private:
    float preset_;
    std::vector<float> ema_sens_;
};

// Adapted faster F-LEMMA controller: hierarchical RL actor-critic + linear policy.
// Demonstrates the warm-up exploration overhead on short (~300 us / 30 epoch) GPU workloads.
class FLEMMAController {
public:
    FLEMMAController(
        float perf_loss_preset,
        int num_clusters = kNumTitanXClusters,
        int update_period = 3,
        uint32_t seed = 42
    )
        : preset_(perf_loss_preset),
          update_period_(std::max(1, update_period)),
          rng_(seed),
          step_count_(static_cast<size_t>(num_clusters), 0),
          last_action_(static_cast<size_t>(num_clusters), kDefaultVFId),
          base_ipc_(static_cast<size_t>(num_clusters), 0.0f),
          base_ppc_(static_cast<size_t>(num_clusters), 0.0f),
          actor_w_(static_cast<size_t>(num_clusters), std::array<float, 6>{0.0f}),
          critic_v_(static_cast<size_t>(num_clusters), 0.0f) {}

    int on_epoch_end(int cluster_id, const EpochCounters& c) {
        const size_t cid = static_cast<size_t>(cluster_id);
        int& step = step_count_[cid];
        ++step;

        if (step == 1) {
            base_ipc_[cid] = std::max(c.ipc, 1.0f);
            base_ppc_[cid] = std::max(c.ppc, 1.0f);
        }

        // Adapted reward (Sec. V-B): reduce instruction normalization baseline by preset
        const float target_ipc = std::max(1.0f, base_ipc_[cid] * (1.0f - preset_));
        const float norm_inst = std::min(1.2f, c.ipc / target_ipc);
        const float norm_pwr = c.ppc / std::max(base_ppc_[cid], 1.0f);
        const float penalty = (norm_inst < 1.0f) ? 2.5f * (1.0f - norm_inst) : 0.0f;
        const float reward = 0.6f * norm_inst - 0.4f * norm_pwr - penalty;

        // Actor-Critic update every `update_period_` epochs
        if (step % update_period_ == 0) {
            const float td_err = reward - critic_v_[cid];
            critic_v_[cid] += 0.15f * td_err;
            const int a = last_action_[cid];
            actor_w_[cid][static_cast<size_t>(a)] += 0.25f * td_err;
        }

        // Epsilon-greedy exploration decays slowly over microsecond epochs
        const float eps = std::max(0.10f, 0.75f * std::exp(-0.04f * static_cast<float>(step)));
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);
        int next_vf = kDefaultVFId;
        if (u01(rng_) < eps) {
            std::uniform_int_distribution<int> u_act(0, kDefaultVFId);
            next_vf = u_act(rng_);
        } else {
            float best = actor_w_[cid][0];
            next_vf = 0;
            for (int i = 1; i <= kDefaultVFId; ++i) {
                if (actor_w_[cid][static_cast<size_t>(i)] > best) {
                    best = actor_w_[cid][static_cast<size_t>(i)];
                    next_vf = i;
                }
            }
        }
        last_action_[cid] = next_vf;
        return next_vf;
    }

private:
    float preset_;
    int update_period_;
    std::mt19937 rng_;
    std::vector<int> step_count_;
    std::vector<int> last_action_;
    std::vector<float> base_ipc_;
    std::vector<float> base_ppc_;
    std::vector<std::array<float, 6>> actor_w_;
    std::vector<float> critic_v_;
};

}  // namespace ssmdvfs
