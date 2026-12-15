#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <tuple>
#include <vector>

#include "exact_geom.hpp"
#include "raster_blf.hpp"

namespace nesting {

struct SubPiece {
    int type_id = 0;
    double theta = 0.0;
    double ldx = 0.0;  // local center tx relative to unit (0,0)
    double ldy = 0.0;  // local center ty relative to unit (0,0)
};

struct NestUnit {
    std::vector<int> type_indices;  // size 1 (single) or 2 (pair / cross-pair)
    std::vector<SubPiece> subs;
    std::vector<ExactPlaced> local_geoms;  // exact world geoms at unit origin (0,0)
    double width = 0.0;
    double height = 0.0;
    double pitch_x = 0.0;
    double pitch_y = 0.0;
    double pitch_y_stag = 0.0;
    double stag_dx = 0.0;
    double true_area = 0.0;
    double strip_eff = 0.0;
    double box_eff = 0.0;
};

// Distance between two shifted copies of a NestUnit (each has 1 or 2 ExactPlaced sub-geoms)
inline bool units_clear(
    const NestUnit& ua, double ax, double ay,
    const NestUnit& ub, double bx, double by,
    const std::vector<ExactPieceDef>& defs,
    double target_gap
) {
    if (ax + ua.width + target_gap <= bx || bx + ub.width + target_gap <= ax ||
        ay + ua.height + target_gap <= by || by + ub.height + target_gap <= ay) {
        return true;
    }
    for (const auto& ga : ua.local_geoms) {
        ExactPlaced ta = ga;
        ta.tx += ax; ta.ty += ay;
        ta.minx += ax; ta.maxx += ax; ta.miny += ay; ta.maxy += ay;
        for (size_t k = 0; k < ta.world_xy.size(); k += 2) {
            ta.world_xy[k] += ax;
            ta.world_xy[k + 1] += ay;
        }
        for (const auto& gb : ub.local_geoms) {
            if (ta.maxx + target_gap <= gb.minx + bx || gb.maxx + bx + target_gap <= ta.minx ||
                ta.maxy + target_gap <= gb.miny + by || gb.maxy + by + target_gap <= ta.miny) {
                continue;
            }
            ExactPlaced tb = gb;
            tb.tx += bx; tb.ty += by;
            tb.minx += bx; tb.maxx += bx; tb.miny += by; tb.maxy += by;
            for (size_t k = 0; k < tb.world_xy.size(); k += 2) {
                tb.world_xy[k] += bx;
                tb.world_xy[k + 1] += by;
            }
            if (exact_dist_placed(ta, defs[ta.type_id], tb, defs[tb.type_id]) < target_gap) {
                return false;
            }
        }
    }
    return true;
}

inline NestUnit finalize_nest_unit(
    const std::vector<int>& type_indices,
    std::vector<SubPiece> subs,
    const std::vector<ExactPieceDef>& defs,
    double target_gap
) {
    NestUnit u;
    u.type_indices = type_indices;
    u.true_area = 0.0;

    // Build local geoms and shift so unit bbox starts at (0, 0)
    double mnx = 1e18, mny = 1e18, mxx = -1e18, mxy = -1e18;
    u.local_geoms.resize(subs.size());
    for (size_t i = 0; i < subs.size(); ++i) {
        ExactPlaced ep;
        ep.type_id = subs[i].type_id;
        ep.tx = subs[i].ldx;
        ep.ty = subs[i].ldy;
        ep.theta = subs[i].theta;
        build_world_geom(ep, defs[ep.type_id]);
        mnx = std::min(mnx, ep.minx);
        mny = std::min(mny, ep.miny);
        mxx = std::max(mxx, ep.maxx);
        mxy = std::max(mxy, ep.maxy);
        u.true_area += defs[ep.type_id].area;
        u.local_geoms[i] = std::move(ep);
    }
    for (size_t i = 0; i < subs.size(); ++i) {
        subs[i].ldx -= mnx;
        subs[i].ldy -= mny;
        auto& ep = u.local_geoms[i];
        ep.tx -= mnx; ep.ty -= mny;
        ep.minx -= mnx; ep.maxx -= mnx; ep.miny -= mny; ep.maxy -= mny;
        for (size_t k = 0; k < ep.world_xy.size(); k += 2) {
            ep.world_xy[k] -= mnx;
            ep.world_xy[k + 1] -= mny;
        }
    }
    u.subs = std::move(subs);
    u.width = mxx - mnx;
    u.height = mxy - mny;

    // Exact horizontal pitch_x via binary search + multi-copy verification
    double lo = 0.1, hi = u.width + target_gap + 0.2;
    for (int k = 0; k < 17; ++k) {
        double mid = 0.5 * (lo + hi);
        if (units_clear(u, 0.0, 0.0, u, mid, 0.0, defs, target_gap)) hi = mid;
        else lo = mid;
    }
    double px = hi;
    while (px < u.width + target_gap) {
        int k_max = static_cast<int>(std::ceil((u.width + target_gap) / std::max(1.0, px)));
        bool ok = true;
        for (int k = 2; k <= k_max; ++k) {
            if (!units_clear(u, 0.0, 0.0, u, k * px, 0.0, defs, target_gap)) {
                ok = false; break;
            }
        }
        if (ok) break;
        px = std::min(u.width + target_gap, px + 0.5);
    }
    u.pitch_x = px;

    // Exact vertical lattice pitch (stagger = 0 and stagger = 0.5 * px)
    auto compute_py = [&](double stag_x) -> double {
        int k_max = std::min(10, static_cast<int>(std::ceil((u.width + std::abs(stag_x) + target_gap) / std::max(1.0, px))) + 1);
        auto row_clear = [&](double dy_val, double sx_val) -> bool {
            for (int k = -k_max; k <= k_max; ++k) {
                if (!units_clear(u, k * px, 0.0, u, sx_val, dy_val, defs, target_gap)) return false;
            }
            return true;
        };
        double ylo = 0.1, yhi = u.height + target_gap + 0.2;
        for (int iter = 0; iter < 17; ++iter) {
            double mid = 0.5 * (ylo + yhi);
            if (row_clear(mid, stag_x)) yhi = mid;
            else ylo = mid;
        }
        double py = yhi;
        while (py < u.height + target_gap) {
            int r_max = static_cast<int>(std::ceil((u.height + target_gap) / std::max(1.0, py)));
            bool ok = true;
            for (int r = 2; r <= r_max; ++r) {
                double sx_r = (r % 2 == 1) ? stag_x : 0.0;
                if (!row_clear(r * py, sx_r)) { ok = false; break; }
            }
            if (ok) break;
            py = std::min(u.height + target_gap, py + 0.5);
        }
        return py;
    };

    u.pitch_y = compute_py(0.0);
    u.stag_dx = 0.5 * px;
    u.pitch_y_stag = compute_py(u.stag_dx);
    u.strip_eff = u.true_area / std::max(1.0, u.pitch_x * std::min(u.pitch_y, u.pitch_y_stag));
    u.box_eff = u.true_area / std::max(1.0, u.width * u.height);
    return u;
}

inline NestUnit rotate_unit_90(const NestUnit& u, const std::vector<ExactPieceDef>& defs, double target_gap) {
    std::vector<SubPiece> subs_r;
    subs_r.reserve(u.subs.size());
    constexpr double HALF_PI = 1.5707963267948966;
    constexpr double TWO_PI = 6.283185307179586;
    for (const auto& s : u.subs) {
        SubPiece sr;
        sr.type_id = s.type_id;
        sr.theta = defs[s.type_id].is_circle ? 0.0 : std::fmod(s.theta + HALF_PI, TWO_PI);
        // Rotate (x, y) -> (-y, x) around origin (finalize_nest_unit re-normalizes bbox to (0,0))
        sr.ldx = -s.ldy;
        sr.ldy = s.ldx;
        subs_r.push_back(sr);
    }
    return finalize_nest_unit(u.type_indices, std::move(subs_r), defs, target_gap);
}

// Fast exact 2-piece pair interlock finder using packed 64-bit bitmask scan + exact Float64 refinement
inline bool find_best_pair_interlock(
    int t1, double ang1,
    int t2, double ang2,
    const std::vector<ExactPieceDef>& defs,
    double W,
    double target_gap,
    std::vector<std::tuple<double, double, double, double, double, std::vector<SubPiece>>>& out_cands
) {
    const double res = 2.0;
    PieceBitmask m1 = rasterize_piece(defs[t1], ang1, res, 0.5 * target_gap);
    PieceBitmask m2 = rasterize_piece(defs[t2], ang2, res, 0.5 * target_gap);

    // Canvas big enough to sweep m2 completely around m1
    int pad_x = m2.gw + 4;
    int pad_y = m2.gh + 4;
    int cw = m1.gw + 2 * pad_x;
    int ch = m1.gh + 2 * pad_y;
    SheetBitset canvas;
    canvas.res = res;
    canvas.gw = cw;
    canvas.gh = ch;
    canvas.n_words = (cw + 63) / 64 + 1;
    canvas.grid.assign(ch * canvas.n_words, 0ULL);
    canvas.stamp(m1, pad_x, pad_y);

    // Scan all boundary-touching positions of m2 around m1 (left/right & top/bottom)
    // Collect top candidate (dx, dy) minimizing bounding box area and W-quantized waste
    struct RawCand {
        double box_area;
        double neg_qw;
        double ph;
        double pw;
        int ox;
        int oy;
    };
    std::vector<RawCand> scored;
    scored.reserve(128);

    double area12 = defs[t1].area + defs[t2].area;
    int max_ox = cw - m2.gw;
    int max_oy = ch - m2.gh;

    // For each oy, find rightmost colliding ox on left side and leftmost free ox on right side,
    // AND for each ox, find bottommost free oy above m1 and topmost free oy below m1!
    for (int oy = 0; oy <= max_oy; oy += 2) {
        // Sweep from center outward left and right to find tight contact points
        int hit_left = -1, hit_right = -1;
        for (int ox = pad_x + m1.gw; ox >= 0; --ox) {
            if (canvas.collides(m2, ox, oy)) {
                hit_right = ox + 1;
                break;
            }
        }
        for (int ox = 0; ox <= pad_x + m1.gw; ++ox) {
            if (canvas.collides(m2, ox, oy)) {
                hit_left = ox - 1;
                break;
            }
        }
        auto eval_pt = [&](int ox, int py) {
            if (ox < 0 || ox > max_ox || py < 0 || py > max_oy) return;
            if (canvas.collides(m2, ox, py)) return;
            double ux0 = std::min(pad_x, ox) * res;
            double uy0 = std::min(pad_y, py) * res;
            double ux1 = std::max(pad_x + m1.gw, ox + m2.gw) * res;
            double uy1 = std::max(pad_y + m1.gh, py + m2.gh) * res;
            double pw = ux1 - ux0, ph = uy1 - uy0;
            int rw = (ph <= W) ? static_cast<int>(std::floor((W + target_gap) / (ph + target_gap))) : 0;
            int rwr = (pw <= W) ? static_cast<int>(std::floor((W + target_gap) / (pw + target_gap))) : 0;
            double qw = rw ? (rw * area12) / (W * (pw + target_gap)) : 0.0;
            double qwr = rwr ? (rwr * area12) / (W * (ph + target_gap)) : 0.0;
            scored.push_back({pw * ph, -std::max(qw, qwr), ph, pw, ox, py});
        };
        if (hit_right >= 0) eval_pt(hit_right, oy);
        if (hit_left >= 0) eval_pt(hit_left, oy);
    }
    for (int ox = 0; ox <= max_ox; ox += 2) {
        int hit_top = -1, hit_bot = -1;
        for (int oy = pad_y + m1.gh; oy >= 0; --oy) {
            if (canvas.collides(m2, ox, oy)) { hit_top = oy + 1; break; }
        }
        for (int oy = 0; oy <= pad_y + m1.gh; ++oy) {
            if (canvas.collides(m2, ox, oy)) { hit_bot = oy - 1; break; }
        }
        auto eval_pt = [&](int px, int oy) {
            if (px < 0 || px > max_ox || oy < 0 || oy > max_oy) return;
            if (canvas.collides(m2, px, oy)) return;
            double ux0 = std::min(pad_x, px) * res;
            double uy0 = std::min(pad_y, oy) * res;
            double ux1 = std::max(pad_x + m1.gw, px + m2.gw) * res;
            double uy1 = std::max(pad_y + m1.gh, oy + m2.gh) * res;
            double pw = ux1 - ux0, ph = uy1 - uy0;
            int rw = (ph <= W) ? static_cast<int>(std::floor((W + target_gap) / (ph + target_gap))) : 0;
            int rwr = (pw <= W) ? static_cast<int>(std::floor((W + target_gap) / (pw + target_gap))) : 0;
            double qw = rw ? (rw * area12) / (W * (pw + target_gap)) : 0.0;
            double qwr = rwr ? (rwr * area12) / (W * (ph + target_gap)) : 0.0;
            scored.push_back({pw * ph, -std::max(qw, qwr), ph, pw, px, oy});
        };
        if (hit_top >= 0) eval_pt(ox, hit_top);
        if (hit_bot >= 0) eval_pt(ox, hit_bot);
    }

    if (scored.empty()) return false;

    std::sort(scored.begin(), scored.end(), [](const RawCand& a, const RawCand& b) {
        return a.box_area < b.box_area;
    });
    std::vector<RawCand> picks;
    for (int k = 0; k < std::min(3, static_cast<int>(scored.size())); ++k) picks.push_back(scored[k]);
    std::sort(scored.begin(), scored.end(), [](const RawCand& a, const RawCand& b) {
        return a.neg_qw < b.neg_qw;
    });
    for (int k = 0; k < std::min(2, static_cast<int>(scored.size())); ++k) picks.push_back(scored[k]);

    // Exact Float64 binary-search tightening for each picked candidate
    ExactPlaced g1;
    g1.type_id = t1; g1.tx = 0.0; g1.ty = 0.0; g1.theta = ang1;
    build_world_geom(g1, defs[t1]);

    bool added = false;
    for (const auto& pk : picks) {
        // World offset of p2 center relative to p1 center
        double dx = (pk.ox - pad_x) * res + (m1.minx_r - m2.minx_r);
        double dy = (pk.oy - pad_y) * res + (m1.miny_r - m2.miny_r);

        // Push outward along center-to-center ray if slightly too close, or pull inward to exact target_gap!
        double vx = dx, vy = dy;
        double vn = std::hypot(vx, vy);
        if (vn < 1e-6) { vx = 1.0; vy = 0.0; }
        else { vx /= vn; vy /= vn; }

        auto test_shift = [&](double s_val) -> bool {
            ExactPlaced g2;
            g2.type_id = t2; g2.tx = dx + s_val * vx; g2.ty = dy + s_val * vy; g2.theta = ang2;
            build_world_geom(g2, defs[t2]);
            return exact_dist_placed(g1, defs[t1], g2, defs[t2]) >= target_gap;
        };

        double lo = -12.0, hi = 0.0;
        if (!test_shift(0.0)) {
            lo = 0.0; hi = 4.0;
            while (!test_shift(hi) && hi < 200.0) hi *= 2.0;
            if (hi >= 200.0) continue;
        } else {
            while (test_shift(lo) && lo > -100.0) lo -= 12.0;
        }
        for (int it = 0; it < 16; ++it) {
            double mid = 0.5 * (lo + hi);
            if (test_shift(mid)) hi = mid;
            else lo = mid;
        }
        double fx = dx + hi * vx;
        double fy = dy + hi * vy;

        ExactPlaced g2;
        g2.type_id = t2; g2.tx = fx; g2.ty = fy; g2.theta = ang2;
        build_world_geom(g2, defs[t2]);
        double pw = std::max(g1.maxx, g2.maxx) - std::min(g1.minx, g2.minx);
        double ph = std::max(g1.maxy, g2.maxy) - std::min(g1.miny, g2.miny);
        double be = area12 / std::max(1.0, (pw + target_gap) * (ph + target_gap));
        int rw = (ph <= W) ? static_cast<int>(std::floor((W + target_gap) / (ph + target_gap))) : 0;
        int rwr = (pw <= W) ? static_cast<int>(std::floor((W + target_gap) / (pw + target_gap))) : 0;
        double qw = rw ? (rw * area12) / (W * (pw + target_gap)) : 0.0;
        double qwr = rwr ? (rwr * area12) / (W * (ph + target_gap)) : 0.0;

        std::vector<SubPiece> subs = {
            {t1, ang1, 0.0, 0.0},
            {t2, ang2, fx, fy}
        };
        out_cands.push_back({be, qw, qwr, pw, ph, std::move(subs)});
        added = true;
    }
    return added;
}

// Build complete C++20 NFP Pair + Single + Cross-Type Unit Library
inline void build_cpp_unit_library(
    const std::vector<ExactPieceDef>& defs,
    const std::vector<int>& quantities,
    double L, double W, double target_gap,
    std::vector<std::vector<NestUnit>>& per_type,
    std::vector<NestUnit>& cross_units
) {
    const int num_types = static_cast<int>(defs.size());
    per_type.assign(num_types, {});
    cross_units.clear();

    constexpr double TWO_PI = 6.283185307179586;

    for (int t = 0; t < num_types; ++t) {
        if (defs[t].is_circle) {
            NestUnit u = finalize_nest_unit({t}, {{t, 0.0, 0.0, 0.0}}, defs, target_gap);
            per_type[t].push_back(std::move(u));
            continue;
        }

        // Candidate base angles (from prepared angles: OBB, edges, tilts)
        int na = std::min(defs[t].num_angles, 8);
        std::vector<double> uniq_ang;
        for (int a = 0; a < na; ++a) uniq_ang.push_back(defs[t].angles[a]);
        // Add fine tilts around OBB (angles[0]) for tapered garment panels
        if (na > 0) {
            double base = defs[t].angles[0];
            for (double deg : {-18.0, -9.0, 9.0, 18.0}) {
                double cand = std::fmod(base + deg * 0.017453292519943295 + TWO_PI, TWO_PI);
                bool dup = false;
                for (double b : uniq_ang) {
                    if (std::min(std::abs(cand - b), TWO_PI - std::abs(cand - b)) < 0.04) { dup = true; break; }
                }
                if (!dup) uniq_ang.push_back(cand);
            }
        }

        using CandTuple = std::tuple<double, double, double, double, double, std::vector<SubPiece>>;
        std::vector<CandTuple> single_cands;
        std::vector<CandTuple> pair_cands;

        for (size_t ai = 0; ai < uniq_ang.size(); ++ai) {
            double ang = uniq_ang[ai];
            ExactPlaced ep;
            ep.type_id = t; ep.theta = ang;
            build_world_geom(ep, defs[t]);
            double w1 = ep.maxx - ep.minx, h1 = ep.maxy - ep.miny;
            double be1 = defs[t].area / std::max(1.0, (w1 + target_gap) * (h1 + target_gap));
            int rw = (h1 <= W) ? static_cast<int>(std::floor((W + target_gap) / (h1 + target_gap))) : 0;
            int rwr = (w1 <= W) ? static_cast<int>(std::floor((W + target_gap) / (w1 + target_gap))) : 0;
            double qw = rw ? (rw * defs[t].area) / (W * (w1 + target_gap)) : 0.0;
            double qwr = rwr ? (rwr * defs[t].area) / (W * (h1 + target_gap)) : 0.0;
            single_cands.push_back({be1, qw, qwr, w1, h1, {{t, ang, 0.0, 0.0}}});

            // 180-deg Head-to-Toe pair (all angles) + 0-deg Spooning pair (top 4 angles)
            if (defs[t].area >= 1500.0) {
                double ang180 = std::fmod(ang + 3.141592653589793, TWO_PI);
                find_best_pair_interlock(t, ang, t, ang180, defs, W, target_gap, pair_cands);
                if (ai < 3) {
                    find_best_pair_interlock(t, ang, t, ang, defs, W, target_gap, pair_cands);
                }
            }
        }

        std::vector<CandTuple> chosen;
        if (!single_cands.empty()) {
            std::sort(single_cands.begin(), single_cands.end(), [](const auto& a, const auto& b) {
                return std::get<0>(a) > std::get<0>(b);
            });
            chosen.push_back(single_cands[0]);
            auto best_q = std::max_element(single_cands.begin(), single_cands.end(), [](const auto& a, const auto& b) {
                return std::max(std::get<1>(a), std::get<2>(a)) < std::max(std::get<1>(b), std::get<2>(b));
            });
            chosen.push_back(*best_q);
        }
        if (!pair_cands.empty()) {
            std::sort(pair_cands.begin(), pair_cands.end(), [](const auto& a, const auto& b) {
                return std::get<0>(a) > std::get<0>(b);
            });
            for (int k = 0; k < std::min(3, static_cast<int>(pair_cands.size())); ++k) chosen.push_back(pair_cands[k]);
            std::sort(pair_cands.begin(), pair_cands.end(), [](const auto& a, const auto& b) {
                return std::get<1>(a) > std::get<1>(b);
            });
            for (int k = 0; k < std::min(2, static_cast<int>(pair_cands.size())); ++k) chosen.push_back(pair_cands[k]);
            std::sort(pair_cands.begin(), pair_cands.end(), [](const auto& a, const auto& b) {
                return std::get<2>(a) > std::get<2>(b);
            });
            for (int k = 0; k < std::min(2, static_cast<int>(pair_cands.size())); ++k) chosen.push_back(pair_cands[k]);
        }

        // Deduplicate by (width, height, sub_count) and finalize top 6 + 90-deg rotations
        std::vector<CandTuple> dedup;
        for (const auto& c : chosen) {
            double cw = std::get<3>(c), ch = std::get<4>(c);
            size_t cn = std::get<5>(c).size();
            bool dup = false;
            for (const auto& d : dedup) {
                if (std::abs(cw - std::get<3>(d)) <= 3.0 && std::abs(ch - std::get<4>(d)) <= 3.0 && cn == std::get<5>(d).size()) {
                    dup = true; break;
                }
            }
            if (!dup) dedup.push_back(c);
            if (dedup.size() >= 6) break;
        }

        for (const auto& c : dedup) {
            const auto& subs = std::get<5>(c);
            std::vector<int> tids;
            for (const auto& s : subs) tids.push_back(s.type_id);
            NestUnit u = finalize_nest_unit(tids, subs, defs, target_gap);
            NestUnit ur = rotate_unit_90(u, defs, target_gap);
            bool dup_r = (std::abs(ur.width - u.width) <= 2.5 && std::abs(ur.height - u.height) <= 2.5);
            per_type[t].push_back(std::move(u));
            if (!dup_r) per_type[t].push_back(std::move(ur));
        }
    }

    // Cross-Type Pairs among top-6 largest polygon types with equal quantity
    std::vector<int> poly_types;
    for (int t = 0; t < num_types; ++t) {
        if (!defs[t].is_circle && defs[t].area >= 5000.0) poly_types.push_back(t);
    }
    std::sort(poly_types.begin(), poly_types.end(), [&](int a, int b) { return defs[a].area > defs[b].area; });
    if (poly_types.size() > 6) poly_types.resize(6);

    for (size_t ii = 0; ii < poly_types.size(); ++ii) {
        for (size_t jj = ii + 1; jj < poly_types.size(); ++jj) {
            int i = poly_types[ii], j = poly_types[jj];
            double a1 = defs[i].num_angles > 0 ? defs[i].angles[0] : 0.0;
            double a2 = defs[j].num_angles > 0 ? defs[j].angles[0] : 0.0;
            using CandTuple = std::tuple<double, double, double, double, double, std::vector<SubPiece>>;
            std::vector<CandTuple> cands;
            find_best_pair_interlock(i, a1, j, a2, defs, W, target_gap, cands);
            find_best_pair_interlock(i, a1, j, std::fmod(a2 + 3.141592653589793, TWO_PI), defs, W, target_gap, cands);
            if (cands.empty()) continue;
            auto best = std::max_element(cands.begin(), cands.end(), [](const auto& a, const auto& b) {
                return std::get<0>(a) < std::get<0>(b);
            });
            NestUnit cu = finalize_nest_unit({i, j}, std::get<5>(*best), defs, target_gap);
            double best_i = 0.0, best_j = 0.0;
            for (const auto& u : per_type[i]) best_i = std::max(best_i, u.strip_eff);
            for (const auto& u : per_type[j]) best_j = std::max(best_j, u.strip_eff);
            if (cu.strip_eff > 0.5 * (best_i + best_j) + 0.005) {
                NestUnit cur = rotate_unit_90(cu, defs, target_gap);
                cross_units.push_back(std::move(cu));
                cross_units.push_back(std::move(cur));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Ultra-Fast C++20 Multi-Start 2D MaxRects + Staggered Lattice Screener
// ---------------------------------------------------------------------------

struct FreeRect {
    double x, y, w, h;
};

inline void split_and_prune_rects(
    std::vector<FreeRect>& rects, double px, double py, double pw, double ph, double gap
) {
    double gx0 = px - gap, gy0 = py - gap;
    double gx1 = px + pw + gap, gy1 = py + ph + gap;
    std::vector<FreeRect> out;
    out.reserve(rects.size() + 8);
    for (const auto& r : rects) {
        double rx2 = r.x + r.w, ry2 = r.y + r.h;
        if (rx2 <= gx0 + 1e-9 || r.x >= gx1 - 1e-9 || ry2 <= gy0 + 1e-9 || r.y >= gy1 - 1e-9) {
            out.push_back(r);
            continue;
        }
        if (gx0 > r.x + 1e-6) out.push_back({r.x, r.y, gx0 - r.x, r.h});
        if (rx2 > gx1 + 1e-6) out.push_back({gx1, r.y, rx2 - gx1, r.h});
        if (gy0 > r.y + 1e-6) out.push_back({r.x, r.y, r.w, gy0 - r.y});
        if (ry2 > gy1 + 1e-6) out.push_back({r.x, gy1, r.w, ry2 - gy1});
    }
    const int n = static_cast<int>(out.size());
    std::vector<uint8_t> keep(n, 1);
    for (int i = 0; i < n; ++i) {
        if (!keep[i]) continue;
        double ax = out[i].x, ay = out[i].y, ax2 = ax + out[i].w, ay2 = ay + out[i].h;
        for (int j = i + 1; j < n; ++j) {
            if (!keep[j]) continue;
            double bx = out[j].x, by = out[j].y, bx2 = bx + out[j].w, by2 = by + out[j].h;
            if (ax >= bx - 1e-7 && ay >= by - 1e-7 && ax2 <= bx2 + 1e-7 && ay2 <= by2 + 1e-7) {
                keep[i] = 0; break;
            }
            if (bx >= ax - 1e-7 && by >= ay - 1e-7 && bx2 <= ax2 + 1e-7 && by2 <= ay2 + 1e-7) {
                keep[j] = 0;
            }
        }
    }
    rects.clear();
    for (int i = 0; i < n; ++i) {
        if (keep[i]) rects.push_back(out[i]);
    }
}

struct PlacedUnitOp {
    const NestUnit* unit = nullptr;
    double ux = 0.0;
    double uy = 0.0;
};

struct MaxRectsTrialOut {
    bool full_fit = false;
    double rem_area = 1e18;
    bool vertical_sheet = false;
    std::vector<PlacedUnitOp> ops;
    std::vector<int> rem_pieces;
};

inline MaxRectsTrialOut run_maxrects_trial_cpp(
    double L, double W,
    const std::vector<ExactPieceDef>& defs,
    const std::vector<int>& quantities,
    const std::vector<std::vector<NestUnit>>& per_type,
    const std::vector<NestUnit>& cross_units,
    int n_target,
    bool vertical_sheet,
    int heuristic,
    const std::vector<int>& order,
    bool use_cross,
    double target_gap,
    std::mt19937_64* rng
) {
    MaxRectsTrialOut res;
    res.vertical_sheet = vertical_sheet;
    double span = vertical_sheet ? W : L;
    double limit = vertical_sheet ? L : W;
    std::vector<FreeRect> free_rects = {{0.0, 0.0, span, limit}};

    const int num_types = static_cast<int>(defs.size());
    res.rem_pieces.resize(num_types);
    for (int t = 0; t < num_types; ++t) res.rem_pieces[t] = n_target * quantities[t];

    // Build work groups
    struct WorkGroup {
        int t0 = -1, t1 = -1;
        std::vector<const NestUnit*> units;
    };
    std::vector<WorkGroup> groups;
    std::vector<uint8_t> used_cross(num_types, 0);

    if (use_cross && !cross_units.empty()) {
        // Group cross units by (min, max)
        std::vector<std::pair<int, int>> pairs;
        for (const auto& cu : cross_units) {
            int a = std::min(cu.type_indices[0], cu.type_indices[1]);
            int b = std::max(cu.type_indices[0], cu.type_indices[1]);
            if (std::find(pairs.begin(), pairs.end(), std::make_pair(a, b)) == pairs.end()) {
                pairs.push_back({a, b});
            }
        }
        for (auto [a, b] : pairs) {
            if (used_cross[a] || used_cross[b]) continue;
            used_cross[a] = used_cross[b] = 1;
            WorkGroup wg;
            wg.t0 = a; wg.t1 = b;
            for (const auto& cu : cross_units) {
                int ca = std::min(cu.type_indices[0], cu.type_indices[1]);
                int cb = std::max(cu.type_indices[0], cu.type_indices[1]);
                if (ca == a && cb == b) wg.units.push_back(&cu);
            }
            groups.push_back(std::move(wg));
        }
    }
    for (int t : order) {
        if (used_cross[t]) continue;
        WorkGroup wg;
        wg.t0 = t; wg.t1 = -1;
        for (const auto& u : per_type[t]) wg.units.push_back(&u);
        groups.push_back(std::move(wg));
    }

    std::uniform_real_distribution<double> uj(-0.012, 0.012);

    for (const auto& wg : groups) {
        bool is_cross = (wg.t1 >= 0);
        while (true) {
            int avail = is_cross ? std::min(res.rem_pieces[wg.t0], res.rem_pieces[wg.t1]) : res.rem_pieces[wg.t0];
            if (avail <= 0) break;

            bool has_best = false;
            std::tuple<double, double, double, double> best_sc;
            double b_rx = 0, b_ry = 0, b_py = 0, b_sx_odd = 0, b_bw = 0, b_bh = 0;
            bool b_stag = false;
            const NestUnit* b_u = nullptr;
            std::vector<int> b_rows;

            for (const auto& r : free_rects) {
                if (r.w < 4.0 || r.h < 4.0) continue;
                for (const NestUnit* u : wg.units) {
                    int c_u = is_cross ? 1 : static_cast<int>(u->type_indices.size());
                    if (c_u > avail || u->width > r.w + 1e-9 || u->height > r.h + 1e-9) continue;
                    int per_row = 1 + static_cast<int>(std::floor((r.w - u->width + 1e-9) / u->pitch_x));
                    if (per_row < 1) continue;
                    int total_u = avail / c_u;

                    for (int stag_i = 0; stag_i < 2; ++stag_i) {
                        bool stag = (stag_i == 1);
                        double py = stag ? u->pitch_y_stag : u->pitch_y;
                        double sx_odd = stag ? u->stag_dx : 0.0;
                        int per_row_odd = (sx_odd + u->width <= r.w + 1e-9)
                            ? (1 + static_cast<int>(std::floor((r.w - sx_odd - u->width + 1e-9) / u->pitch_x)))
                            : 0;
                        if (stag && per_row_odd < 1) continue;
                        int max_rows = 1 + static_cast<int>(std::floor((r.h - u->height + 1e-9) / py));
                        if (max_rows < 1) continue;

                        int caps[4] = {1, max_rows, std::max(1, max_rows - 1), std::max(1, max_rows / 2)};
                        int n_caps = (max_rows >= 3) ? 4 : (max_rows == 2 ? 2 : 1);
                        for (int ci = 0; ci < n_caps; ++ci) {
                            int cap_rows = caps[ci];
                            std::vector<int> rows;
                            rows.reserve(cap_rows);
                            int left = total_u;
                            int sum_r = 0;
                            double max_end_x = 0.0;
                            for (int ri = 0; ri < cap_rows && left > 0; ++ri) {
                                int cap_r = (stag && (ri & 1)) ? per_row_odd : per_row;
                                int tr = std::min(left, cap_r);
                                if (tr <= 0) break;
                                rows.push_back(tr);
                                left -= tr;
                                sum_r += tr;
                                double roff = (stag && (ri & 1)) ? sx_odd : 0.0;
                                max_end_x = std::max(max_end_x, roff + u->width + (tr - 1) * u->pitch_x);
                            }
                            if (rows.empty()) continue;
                            double bw = max_end_x;
                            double bh = u->height + (static_cast<int>(rows.size()) - 1) * py;
                            if (bw > r.w + 1e-9 || bh > r.h + 1e-9) continue;

                            double eff = (sum_r * u->true_area) / std::max(1.0, bw * bh);
                            double short_rem = std::min(r.w - bw, r.h - bh);
                            double long_rem = std::max(r.w - bw, r.h - bh);
                            double area_rem = r.w * r.h - bw * bh;
                            double jit = rng ? uj(*rng) : 0.0;
                            double reff = -std::round((eff + jit) * 1000.0) / 1000.0;

                            std::tuple<double, double, double, double> sc;
                            if (heuristic == 0) sc = {reff, short_rem, r.x + r.y, -static_cast<double>(sum_r * c_u)};
                            else if (heuristic == 1) sc = {short_rem, reff, r.x, r.y};
                            else if (heuristic == 2) sc = {r.x, r.y, reff, short_rem};
                            else if (heuristic == 3) sc = {area_rem, reff, r.x + r.y, 0.0};
                            else sc = {std::round((r.h - bh) / 12.0), reff, long_rem, r.x};

                            if (!has_best || sc < best_sc) {
                                has_best = true;
                                best_sc = sc;
                                b_rx = r.x; b_ry = r.y; b_u = u; b_rows = std::move(rows);
                                b_stag = stag; b_py = py; b_sx_odd = sx_odd; b_bw = bw; b_bh = bh;
                            }
                        }
                    }
                }
            }
            if (!has_best) break;

            int sum_u = 0;
            for (int ri = 0; ri < static_cast<int>(b_rows.size()); ++ri) {
                double roff = (b_stag && (ri & 1)) ? b_sx_odd : 0.0;
                for (int m = 0; m < b_rows[ri]; ++m) {
                    res.ops.push_back({b_u, b_rx + roff + m * b_u->pitch_x, b_ry + ri * b_py});
                }
                sum_u += b_rows[ri];
            }
            split_and_prune_rects(free_rects, b_rx, b_ry, b_bw, b_bh, target_gap);
            if (is_cross) {
                res.rem_pieces[wg.t0] -= sum_u;
                res.rem_pieces[wg.t1] -= sum_u;
            } else {
                res.rem_pieces[wg.t0] -= sum_u * static_cast<int>(b_u->type_indices.size());
            }
        }
    }

    double rem_a = 0.0;
    for (int t = 0; t < num_types; ++t) rem_a += res.rem_pieces[t] * defs[t].area;
    res.rem_area = rem_a;
    res.full_fit = (rem_a <= 1e-6);
    return res;
}

inline std::vector<ExactPlaced> emit_maxrects_to_exact(
    const MaxRectsTrialOut& trial,
    const std::vector<ExactPieceDef>& defs,
    int n_target,
    double L
) {
    const int num_types = static_cast<int>(defs.size());
    std::vector<int> counters(num_types, 0);
    std::vector<ExactPlaced> out;
    out.reserve(trial.ops.size() * 2);
    constexpr double HALF_PI = 1.5707963267948966;
    constexpr double TWO_PI = 6.283185307179586;

    for (const auto& op : trial.ops) {
        for (const auto& s : op.unit->subs) {
            int tid = s.type_id;
            int sid = (counters[tid] % n_target) + 1;
            counters[tid]++;
            double px = op.ux + s.ldx;
            double py = op.uy + s.ldy;
            ExactPlaced ep;
            ep.set_id = sid;
            ep.type_id = tid;
            if (!trial.vertical_sheet) {
                ep.tx = px;
                ep.ty = py;
                ep.theta = s.theta;
            } else {
                // Rotate sheet 90 deg CCW: (x, y) -> (L - y, x), theta += pi/2
                ep.tx = L - py;
                ep.ty = px;
                ep.theta = defs[tid].is_circle ? 0.0 : std::fmod(s.theta + HALF_PI, TWO_PI);
            }
            build_world_geom(ep, defs[tid]);
            out.push_back(std::move(ep));
        }
    }
    return out;
}

// Drop leftover pieces into compacted exact layout using packed 64-bit bitset hole-filler!
inline bool hole_fill_remaining_cpp(
    std::vector<ExactPlaced>& placed,
    const std::vector<int>& rem_pieces,
    const std::vector<ExactPieceDef>& defs,
    const std::vector<int>& quantities,
    int n_target,
    double L, double W, double target_gap,
    double res,
    double deadline_s,
    std::chrono::steady_clock::time_point t0
) {
    const int num_types = static_cast<int>(defs.size());
    // Compute current per-type counts to assign valid set_ids
    std::vector<int> counters(num_types, 0);
    for (const auto& p : placed) counters[p.type_id]++;

    std::vector<std::pair<int, int>> rem_queue;
    std::vector<int> rem_types;
    for (int t = 0; t < num_types; ++t) {
        if (rem_pieces[t] > 0) rem_types.push_back(t);
    }
    std::sort(rem_types.begin(), rem_types.end(), [&](int a, int b) {
        return defs[a].area > defs[b].area;
    });
    for (int t : rem_types) {
        for (int k = 0; k < rem_pieces[t]; ++k) {
            int sid = (counters[t] % n_target) + 1;
            counters[t]++;
            rem_queue.push_back({sid, t});
        }
    }
    if (rem_queue.empty()) return true;

    // Build sheet bitset from existing placed pieces with (type_id, quantized_theta) cache!
    SheetBitset sheet;
    sheet.init(L, W, res);
    std::vector<std::tuple<int, int, PieceBitmask>> stamp_cache;
    stamp_cache.reserve(64);
    for (const auto& p : placed) {
        int qth = static_cast<int>(std::llround(p.theta * 1000.0));
        const PieceBitmask* found_bm = nullptr;
        for (const auto& entry : stamp_cache) {
            if (std::get<0>(entry) == p.type_id && std::get<1>(entry) == qth) {
                found_bm = &std::get<2>(entry);
                break;
            }
        }
        if (!found_bm) {
            stamp_cache.emplace_back(p.type_id, qth, rasterize_piece(defs[p.type_id], p.theta, res, 0.5 * target_gap));
            found_bm = &std::get<2>(stamp_cache.back());
        }
        sheet.stamp_exact(p, *found_bm);
    }

    // Pre-rasterize remaining piece types at candidate + 15-deg angles for diagonal pockets
    std::vector<std::vector<PieceBitmask>> s_masks(num_types);
    std::vector<std::vector<PieceBitmask>> q_masks(num_types);
    constexpr double TWO_PI_HF = 6.283185307179586;
    for (int t : rem_types) {
        if (defs[t].is_circle) {
            s_masks[t].push_back(rasterize_piece(defs[t], 0.0, res, 0.5 * target_gap));
            q_masks[t].push_back(rasterize_piece(defs[t], 0.0, res, 0.5 * target_gap + 0.5 * res));
            continue;
        }
        std::vector<double> angs;
        int na = std::min(defs[t].num_angles, 8);
        for (int a = 0; a < na; ++a) angs.push_back(defs[t].angles[a]);
        for (int k = 0; k < 16; ++k) {
            double a = TWO_PI_HF * k / 16.0;
            bool dup = false;
            for (double b : angs) {
                if (std::min(std::abs(a - b), TWO_PI_HF - std::abs(a - b)) < 0.08) { dup = true; break; }
            }
            if (!dup) angs.push_back(a);
        }
        for (double ang : angs) {
            s_masks[t].push_back(rasterize_piece(defs[t], ang, res, 0.5 * target_gap));
            q_masks[t].push_back(rasterize_piece(defs[t], ang, res, 0.5 * target_gap + 0.45 * res));
        }
    }

    int y_step = (res >= 2.0) ? 2 : 1;
    int x_step = 1;
    std::vector<int> type_start_x(num_types, 0);

    for (size_t qi = 0; qi < rem_queue.size(); ++qi) {
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (el >= deadline_s) return false;

        int sid = rem_queue[qi].first;
        int tid = rem_queue[qi].second;
        const auto& qms = q_masks[tid];
        const auto& sms = s_masks[tid];

        double best_sc = 1e18;
        int best_ang = -1;
        ExactPlaced best_ep;
        int best_minx_gx = sheet.gw + 100;
        int sx0 = std::max(0, type_start_x[tid] - 6);

        for (size_t ai = 0; ai < qms.size(); ++ai) {
            const PieceBitmask& qbm = qms[ai];
            const PieceBitmask& sbm = sms[ai];
            if (qbm.gw > sheet.gw || qbm.gh > sheet.gh) continue;
            int max_ox = std::min(sheet.gw - qbm.gw, best_minx_gx + 20);
            int max_oy = sheet.gh - qbm.gh;
            bool found = false;
            for (int ox = sx0; ox <= max_ox && !found; ox += x_step) {
                for (int oy = 0; oy <= max_oy; oy += y_step) {
                    if (!sheet.collides(qbm, ox, oy)) {
                        ExactPlaced ep;
                        if (snap_raster_to_exact(
                                sid, tid, sbm, ox, oy, res,
                                placed, defs, L, W, target_gap, false, ep)) {
                            double sc = ep.minx + 0.12 * ep.maxx;
                            if (sc < best_sc) {
                                best_sc = sc;
                                best_minx_gx = static_cast<int>(std::floor(ep.minx / res));
                                best_ang = static_cast<int>(ai);
                                best_ep = std::move(ep);
                            }
                            found = true;
                            break;
                        }
                    }
                }
            }
        }
        // Retry prefix [0..sx0) if needed
        if (best_ang < 0 && sx0 > 0) {
            for (size_t ai = 0; ai < qms.size() && best_ang < 0; ++ai) {
                const PieceBitmask& qbm = qms[ai];
                const PieceBitmask& sbm = sms[ai];
                if (qbm.gw > sheet.gw || qbm.gh > sheet.gh) continue;
                int max_oy = sheet.gh - qbm.gh;
                for (int ox = 0; ox < sx0 && best_ang < 0; ox += x_step) {
                    for (int oy = 0; oy <= max_oy; oy += y_step) {
                        if (!sheet.collides(qbm, ox, oy)) {
                            ExactPlaced ep;
                            if (snap_raster_to_exact(
                                    sid, tid, sbm, ox, oy, res,
                                    placed, defs, L, W, target_gap, false, ep)) {
                                best_ang = static_cast<int>(ai);
                                best_ep = std::move(ep);
                                break;
                            }
                        }
                    }
                }
            }
        }
        if (best_ang < 0) return false;
        type_start_x[tid] = std::max(0, static_cast<int>(std::floor(best_ep.minx / res)));
        sheet.stamp_exact(best_ep, sms[best_ang]);
        placed.push_back(std::move(best_ep));
    }
    return true;
}

// ===========================================================================
// Master C++20 Pair-Lattice + MaxRects + Exact Compaction + Bitset Hole-Fill
// ===========================================================================
inline RasterPackResult lattice_pack_n_sets_cpp(
    const std::vector<ExactPieceDef>& defs,
    const std::vector<int>& quantities,
    int n_target,
    double L, double W, double target_gap,
    int max_maxrects_trials,
    int top_k_nearmiss,
    double time_budget_s,
    uint64_t seed
) {
    RasterPackResult out_res;
    auto t0 = std::chrono::steady_clock::now();
    const int num_types = static_cast<int>(defs.size());
    if (num_types == 0 || n_target <= 0) return out_res;

    // 1. Build (or reuse cached) C++20 Pair-Interlocking + Cross-Type Unit Library
    uint64_t sig = 1469598103934665603ULL;
    auto mix = [&](uint64_t v) { sig ^= v; sig *= 1099511628211ULL; };
    mix(static_cast<uint64_t>(num_types));
    mix(static_cast<uint64_t>(L * 100.0));
    mix(static_cast<uint64_t>(W * 100.0));
    for (int t = 0; t < num_types; ++t) {
        mix(static_cast<uint64_t>(defs[t].area * 100.0));
        mix(static_cast<uint64_t>(defs[t].num_verts));
        mix(static_cast<uint64_t>(quantities[t]));
    }

    static uint64_t cached_sig = 0;
    static std::vector<std::vector<NestUnit>> cached_per_type;
    static std::vector<NestUnit> cached_cross_units;

    if (cached_sig != sig) {
        build_cpp_unit_library(defs, quantities, L, W, target_gap, cached_per_type, cached_cross_units);
        cached_sig = sig;
    }
    const auto& per_type = cached_per_type;
    const auto& cross_units = cached_cross_units;

    // Reset search timer after library build so MaxRects + Hole-Filler ALWAYS get full search time!
    auto t_search = std::chrono::steady_clock::now();
    double search_budget = std::max(1.5, time_budget_s - std::chrono::duration<double>(t_search - t0).count());

    // 2. Build diverse piece orders (Area desc, Total-Area desc, MaxDim desc)
    std::vector<std::vector<int>> orders;
    std::vector<int> base_ord(num_types);
    std::iota(base_ord.begin(), base_ord.end(), 0);

    {
        auto o = base_ord;
        std::sort(o.begin(), o.end(), [&](int a, int b) { return defs[a].area > defs[b].area; });
        orders.push_back(o);
    }
    {
        auto o = base_ord;
        std::sort(o.begin(), o.end(), [&](int a, int b) {
            return defs[a].area * quantities[a] > defs[b].area * quantities[b];
        });
        orders.push_back(o);
    }
    {
        auto o = base_ord;
        std::sort(o.begin(), o.end(), [&](int a, int b) {
            double wa = per_type[a].empty() ? 0.0 : std::max(per_type[a][0].width, per_type[a][0].height);
            double wb = per_type[b].empty() ? 0.0 : std::max(per_type[b][0].width, per_type[b][0].height);
            return wa > wb;
        });
        orders.push_back(o);
    }

    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u_pert(0.75, 1.30);

    // 3. Run fast C++20 Multi-Start 2D MaxRects + Staggered Lattice Screener
    std::vector<MaxRectsTrialOut> near_misses;
    int trial_count = 0;

    auto record_trial = [&](MaxRectsTrialOut&& tr) -> bool {
        if (tr.full_fit) {
            out_res.placements = emit_maxrects_to_exact(tr, defs, n_target, L);
            out_res.n_sets_packed = n_target;
            out_res.total_placed = static_cast<int>(out_res.placements.size());
            return true;
        }
        near_misses.push_back(std::move(tr));
        return false;
    };

    for (int vs = 0; vs < 2; ++vs) {
        for (int h = 0; h < 5; ++h) {
            for (int uc = 0; uc < 2; ++uc) {
                if (uc == 1 && cross_units.empty()) continue;
                for (const auto& ord : orders) {
                    if (trial_count++ >= max_maxrects_trials) break;
                    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_search).count();
                    if (el >= search_budget * 0.25) break;
                    auto tr = run_maxrects_trial_cpp(
                        L, W, defs, quantities, per_type, cross_units,
                        n_target, vs == 1, h, ord, uc == 1, target_gap, nullptr
                    );
                    if (record_trial(std::move(tr))) return out_res;
                }
            }
        }
    }

    while (trial_count < max_maxrects_trials) {
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_search).count();
        if (el >= search_budget * 0.30) break;
        auto ord = base_ord;
        std::vector<double> keys(num_types);
        for (int t = 0; t < num_types; ++t) {
            keys[t] = defs[t].area * (trial_count % 2 == 0 ? 1.0 : quantities[t]) * u_pert(rng);
        }
        std::sort(ord.begin(), ord.end(), [&](int a, int b) { return keys[a] > keys[b]; });
        auto tr = run_maxrects_trial_cpp(
            L, W, defs, quantities, per_type, cross_units,
            n_target, (trial_count & 1) == 1, trial_count % 5, ord,
            (!cross_units.empty() && ((trial_count % 3) != 0)), target_gap, &rng
        );
        trial_count++;
        if (record_trial(std::move(tr))) return out_res;
    }

    // 4. Sort near-misses by smallest unplaced area and run 2-Direction Compaction + 2-Tier Bitset Hole-Fill!
    std::sort(near_misses.begin(), near_misses.end(), [](const MaxRectsTrialOut& a, const MaxRectsTrialOut& b) {
        return a.rem_area < b.rem_area;
    });

    int tested = 0;
    for (size_t i = 0; i < near_misses.size() && tested < top_k_nearmiss; ++i) {
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_search).count();
        if (el >= search_budget) break;
        if (i > 0 && std::abs(near_misses[i].rem_area - near_misses[i - 1].rem_area) < 1.0) continue;
        tested++;

        auto base_placed = emit_maxrects_to_exact(near_misses[i], defs, n_target, L);

        // Try both Left-Down compaction (opens right strip) and Down-Left compaction (opens top strip)
        for (int cdir = 0; cdir < 2; ++cdir) {
            double el_c = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_search).count();
            if (el_c >= search_budget) break;
            auto placed = base_placed;
            if (cdir == 0) compact_exact_layout(placed, defs, L, W, target_gap, 3);
            else compact_exact_down_left(placed, defs, L, W, target_gap, 3);

            for (double hole_res : {2.5, 1.5}) {
                double el2 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_search).count();
                if (el2 >= search_budget) break;
                auto trial_placed = placed;
                if (hole_fill_remaining_cpp(
                        trial_placed, near_misses[i].rem_pieces, defs, quantities,
                        n_target, L, W, target_gap, hole_res, search_budget, t_search)) {
                    out_res.placements = std::move(trial_placed);
                    out_res.n_sets_packed = n_target;
                    out_res.total_placed = static_cast<int>(out_res.placements.size());
                    return out_res;
                }
            }
        }
    }

    // Return best partial for diagnostics
    if (!near_misses.empty()) {
        out_res.placements = emit_maxrects_to_exact(near_misses[0], defs, n_target, L);
        out_res.total_placed = static_cast<int>(out_res.placements.size());
    }
    return out_res;
}

}  // namespace nesting
