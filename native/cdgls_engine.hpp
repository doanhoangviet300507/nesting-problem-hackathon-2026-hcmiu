#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include "sdf_grid.hpp"

namespace nesting {

struct CDGLSResult {
    double final_phi = 0.0;
    double max_pair_pen = 0.0;
    int iterations_run = 0;
};

inline CDGLSResult run_cdgls_core(
    std::vector<InstanceState>& insts,
    const std::vector<PieceTypeData>& types,
    double L,
    double W,
    double target_gap,
    int max_iters,
    double time_budget_s,
    uint64_t seed
) {
    const int N = static_cast<int>(insts.size());
    CDGLSResult res;
    if (N <= 1) return res;

    auto t_start = std::chrono::steady_clock::now();
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    // Clamp all instances initially
    for (int i = 0; i < N; ++i) {
        clamp_instance_to_sheet(insts[i], types[insts[i].type_id], L, W);
    }

    // Symmetric GLS weights w[i*N + j] and cached penetrations pen[i*N + j]
    std::vector<double> w(N * N, 1.0);
    std::vector<double> pen(N * N, 0.0);
    std::vector<double> item_phi(N, 0.0);

    double total_phi = 0.0;
    auto recompute_all = [&]() {
        std::fill(item_phi.begin(), item_phi.end(), 0.0);
        total_phi = 0.0;
        for (int i = 0; i < N; ++i) {
            for (int j = i + 1; j < N; ++j) {
                double p = pair_penetration(
                    insts[i], types[insts[i].type_id],
                    insts[j], types[insts[j].type_id],
                    target_gap
                );
                pen[i * N + j] = p;
                pen[j * N + i] = p;
                if (p > 0.0) {
                    double e = w[i * N + j] * p * p;
                    item_phi[i] += e;
                    item_phi[j] += e;
                    total_phi += e;
                }
            }
        }
    };

    auto eval_candidate_energy = [&](int i, const InstanceState& cand) -> double {
        const PieceTypeData& ti = types[cand.type_id];
        double e = 0.0;
        for (int j = 0; j < N; ++j) {
            if (j == i) continue;
            double p = pair_penetration(cand, ti, insts[j], types[insts[j].type_id], target_gap);
            if (p > 0.0) {
                e += w[i * N + j] * p * p;
            }
        }
        return e;
    };

    auto commit_move = [&](int i, const InstanceState& cand) {
        const PieceTypeData& ti = types[cand.type_id];
        insts[i] = cand;
        double old_i = item_phi[i];
        double new_i = 0.0;
        for (int j = 0; j < N; ++j) {
            if (j == i) continue;
            double old_p = pen[i * N + j];
            double old_e = (old_p > 0.0) ? (w[i * N + j] * old_p * old_p) : 0.0;
            double new_p = pair_penetration(cand, ti, insts[j], types[insts[j].type_id], target_gap);
            pen[i * N + j] = new_p;
            pen[j * N + i] = new_p;
            double new_e = (new_p > 0.0) ? (w[i * N + j] * new_p * new_p) : 0.0;
            item_phi[j] += (new_e - old_e);
            new_i += new_e;
        }
        item_phi[i] = new_i;
        total_phi += (new_i - old_i);
        if (total_phi < 0.0) total_phi = 0.0;
    };

    recompute_all();

    static constexpr double kStepXY[6] = {45.0, 16.0, 5.5, 1.8, 0.5, 0.12};
    static constexpr double kStepTh[6] = {0.35, 0.14, 0.05, 0.018, 0.006, 0.002};
    static constexpr double kDirs[8][2] = {
        {1, 0}, {-1, 0}, {0, 1}, {0, -1},
        {0.7071, 0.7071}, {-0.7071, 0.7071}, {0.7071, -0.7071}, {-0.7071, -0.7071}
    };

    std::vector<int> colliding;
    colliding.reserve(N);

    for (int iter = 0; iter < max_iters; ++iter) {
        res.iterations_run = iter + 1;
        if (total_phi <= 1e-9) break;

        if ((iter & 31) == 0) {
            double elapsed = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t_start
            ).count();
            if (elapsed >= time_budget_s) break;
        }

        // Collect currently colliding pieces
        colliding.clear();
        for (int i = 0; i < N; ++i) {
            if (item_phi[i] > 1e-9) colliding.push_back(i);
        }
        if (colliding.empty()) break;

        // Pick a colliding piece biased toward highest energy
        int pick = colliding[rng() % colliding.size()];
        if (colliding.size() > 1 && u01(rng) < 0.55) {
            int pick2 = colliding[rng() % colliding.size()];
            if (item_phi[pick2] > item_phi[pick]) pick = pick2;
        }

        const PieceTypeData& tp = types[insts[pick].type_id];
        InstanceState best_cand = insts[pick];
        double best_e = item_phi[pick];

        // 1. Multi-scale continuous pattern search on (x, y, theta)
        for (int s = 0; s < 6; ++s) {
            double step_xy = kStepXY[s];
            double step_th = kStepTh[s];
            bool improved = false;
            for (int d = 0; d < 8; ++d) {
                InstanceState cand = best_cand;
                cand.x += kDirs[d][0] * step_xy;
                cand.y += kDirs[d][1] * step_xy;
                clamp_instance_to_sheet(cand, tp, L, W);
                double e = eval_candidate_energy(pick, cand);
                if (e + 1e-12 < best_e) {
                    best_e = e;
                    best_cand = cand;
                    improved = true;
                    if (best_e <= 1e-9) break;
                }
            }
            if (best_e <= 1e-9) break;

            if (!tp.is_circle) {
                for (int sgn : {-1, 1}) {
                    InstanceState cand = best_cand;
                    cand.theta = std::fmod(cand.theta + sgn * step_th + 6.283185307179586, 6.283185307179586);
                    clamp_instance_to_sheet(cand, tp, L, W);
                    double e = eval_candidate_energy(pick, cand);
                    if (e + 1e-12 < best_e) {
                        best_e = e;
                        best_cand = cand;
                        improved = true;
                        if (best_e <= 1e-9) break;
                    }
                }
            }
            if (best_e <= 1e-9) break;
            if (!improved && s >= 3) break;
        }

        // 2. Global Teleport & Concave Pocket Probe when still colliding
        if (best_e > 1e-9 && (iter % 3 == 0)) {
            int n_probes = 6;
            for (int pr = 0; pr < n_probes; ++pr) {
                InstanceState cand = best_cand;
                if (pr == 0) {
                    // Try a concave pocket of a random piece if available
                    int host = static_cast<int>(rng() % N);
                    const PieceTypeData& th = types[insts[host].type_id];
                    if (th.num_pockets > 0) {
                        int pk = static_cast<int>(rng() % th.num_pockets);
                        double px = th.pockets_xy[2 * pk];
                        double py = th.pockets_xy[2 * pk + 1];
                        cand.x = px * insts[host].cos_t - py * insts[host].sin_t + insts[host].x;
                        cand.y = px * insts[host].sin_t + py * insts[host].cos_t + insts[host].y;
                    } else {
                        cand.x = u01(rng) * L;
                        cand.y = u01(rng) * W;
                    }
                } else {
                    cand.x = u01(rng) * L;
                    cand.y = u01(rng) * W;
                }
                if (!tp.is_circle && tp.num_angles > 0) {
                    cand.theta = tp.angles[rng() % tp.num_angles];
                }
                clamp_instance_to_sheet(cand, tp, L, W);
                double e = eval_candidate_energy(pick, cand);
                if (e + 1e-12 < best_e) {
                    best_e = e;
                    best_cand = cand;
                    if (best_e <= 1e-9) break;
                }
            }
        }

        if (best_e + 1e-12 < item_phi[pick]) {
            commit_move(pick, best_cand);
        } else {
            // 3. Guided Local Search weight update on active colliding pairs of `pick`
            for (int j = 0; j < N; ++j) {
                if (j == pick) continue;
                double p = pen[pick * N + j];
                if (p > 1e-6) {
                    double inc = 0.25 * (1.0 + p);
                    w[pick * N + j] += inc;
                    w[j * N + pick] += inc;
                }
            }
            // Recompute energy with updated weights for `pick`
            recompute_all();
        }

        // Periodic GLS weight decay to avoid unbounded weights
        if ((iter + 1) % 200 == 0) {
            for (double& wt : w) {
                wt = std::max(1.0, wt * 0.985);
            }
            recompute_all();
        }
    }

    // Compute unweighted max penetration and raw sum of squared penetrations
    double raw_phi = 0.0;
    double max_p = 0.0;
    for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
            double p = pen[i * N + j];
            if (p > 0.0) {
                raw_phi += p * p;
                if (p > max_p) max_p = p;
            }
        }
    }
    res.final_phi = raw_phi;
    res.max_pair_pen = max_p;
    return res;
}

}  // namespace nesting
