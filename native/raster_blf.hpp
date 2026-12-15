#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#include "exact_geom.hpp"

namespace nesting {

struct ExactPieceDef {
    int is_circle = 0;
    double radius = 0.0;
    double area = 0.0;
    const double* local_xy = nullptr;  // centered vertices [x0,y0,...]
    int num_verts = 0;
    const double* angles = nullptr;
    int num_angles = 0;
};

struct ExactPlaced {
    int set_id = 0;
    int type_id = 0;
    double tx = 0.0;
    double ty = 0.0;
    double theta = 0.0;
    double minx = 0.0, miny = 0.0, maxx = 0.0, maxy = 0.0;
    std::vector<double> world_xy;  // empty for circle
};

inline void build_world_geom(ExactPlaced& p, const ExactPieceDef& def) {
    if (def.is_circle) {
        p.world_xy.clear();
        p.minx = p.tx - def.radius;
        p.maxx = p.tx + def.radius;
        p.miny = p.ty - def.radius;
        p.maxy = p.ty + def.radius;
        return;
    }
    double c = std::cos(p.theta);
    double s = std::sin(p.theta);
    p.world_xy.resize(2 * def.num_verts);
    double mnx = 1e18, mny = 1e18, mxx = -1e18, mxy = -1e18;
    for (int i = 0; i < def.num_verts; ++i) {
        double lx = def.local_xy[2 * i];
        double ly = def.local_xy[2 * i + 1];
        double wx = lx * c - ly * s + p.tx;
        double wy = lx * s + ly * c + p.ty;
        p.world_xy[2 * i] = wx;
        p.world_xy[2 * i + 1] = wy;
        if (wx < mnx) mnx = wx;
        if (wx > mxx) mxx = wx;
        if (wy < mny) mny = wy;
        if (wy > mxy) mxy = wy;
    }
    p.minx = mnx;
    p.maxx = mxx;
    p.miny = mny;
    p.maxy = mxy;
}

inline double exact_dist_placed(
    const ExactPlaced& a, const ExactPieceDef& da,
    const ExactPlaced& b, const ExactPieceDef& db
) {
    if (da.is_circle && db.is_circle) {
        double d = std::hypot(a.tx - b.tx, a.ty - b.ty) - da.radius - db.radius;
        return d > 0.0 ? d : 0.0;
    }
    if (da.is_circle) {
        if (point_in_poly_exact(a.tx, a.ty, b.world_xy.data(), db.num_verts)) return 0.0;
        double best2 = 1e30;
        for (int i = 0; i < db.num_verts; ++i) {
            int j = (i + 1) % db.num_verts;
            double d2 = point_segment_dist_sq(
                a.tx, a.ty,
                b.world_xy[2 * i], b.world_xy[2 * i + 1],
                b.world_xy[2 * j], b.world_xy[2 * j + 1]
            );
            if (d2 < best2) best2 = d2;
        }
        double d = std::sqrt(best2) - da.radius;
        return d > 0.0 ? d : 0.0;
    }
    if (db.is_circle) {
        if (point_in_poly_exact(b.tx, b.ty, a.world_xy.data(), da.num_verts)) return 0.0;
        double best2 = 1e30;
        for (int i = 0; i < da.num_verts; ++i) {
            int j = (i + 1) % da.num_verts;
            double d2 = point_segment_dist_sq(
                b.tx, b.ty,
                a.world_xy[2 * i], a.world_xy[2 * i + 1],
                a.world_xy[2 * j], a.world_xy[2 * j + 1]
            );
            if (d2 < best2) best2 = d2;
        }
        double d = std::sqrt(best2) - db.radius;
        return d > 0.0 ? d : 0.0;
    }
    return poly_poly_exact_dist(a.world_xy.data(), da.num_verts, b.world_xy.data(), db.num_verts);
}

inline bool exact_feasible(
    const ExactPlaced& cand,
    const std::vector<ExactPlaced>& placed,
    const std::vector<ExactPieceDef>& defs,
    double L,
    double W,
    double target_gap,
    int skip_idx = -1
) {
    if (cand.minx < -1e-9 || cand.miny < -1e-9 || cand.maxx > L + 1e-9 || cand.maxy > W + 1e-9) {
        return false;
    }
    const ExactPieceDef& dc = defs[cand.type_id];
    const int n = static_cast<int>(placed.size());
    for (int i = 0; i < n; ++i) {
        if (i == skip_idx) continue;
        const ExactPlaced& o = placed[i];
        if (cand.maxx + target_gap <= o.minx || o.maxx + target_gap <= cand.minx ||
            cand.maxy + target_gap <= o.miny || o.maxy + target_gap <= cand.miny) {
            continue;
        }
        if (exact_dist_placed(cand, dc, o, defs[o.type_id]) < target_gap) {
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Packed 64-bit Bitmask for Ultra-Fast True-Shape Interlocking Raster-BLF
// ---------------------------------------------------------------------------

struct PieceBitmask {
    double theta = 0.0;
    double minx_r = 0.0, miny_r = 0.0, maxx_r = 0.0, maxy_r = 0.0;
    int gw = 0;
    int gh = 0;
    int n_words = 0;
    std::vector<uint64_t> rows;      // gh * n_words (for collision query)
    std::vector<int> active_rows;    // densest rows first for fast early-exit
};

inline PieceBitmask rasterize_piece(
    const ExactPieceDef& def,
    double theta,
    double res,
    double dilate_mm
) {
    PieceBitmask bm;
    bm.theta = theta;
    std::vector<double> rxy;
    if (def.is_circle) {
        bm.minx_r = -def.radius;
        bm.maxx_r = def.radius;
        bm.miny_r = -def.radius;
        bm.maxy_r = def.radius;
    } else {
        double c = std::cos(theta);
        double s = std::sin(theta);
        rxy.resize(2 * def.num_verts);
        double mnx = 1e18, mny = 1e18, mxx = -1e18, mxy = -1e18;
        for (int i = 0; i < def.num_verts; ++i) {
            double lx = def.local_xy[2 * i];
            double ly = def.local_xy[2 * i + 1];
            double wx = lx * c - ly * s;
            double wy = lx * s + ly * c;
            rxy[2 * i] = wx;
            rxy[2 * i + 1] = wy;
            if (wx < mnx) mnx = wx;
            if (wx > mxx) mxx = wx;
            if (wy < mny) mny = wy;
            if (wy > mxy) mxy = wy;
        }
        bm.minx_r = mnx;
        bm.maxx_r = mxx;
        bm.miny_r = mny;
        bm.maxy_r = mxy;
    }

    bm.gw = std::max(1, static_cast<int>(std::ceil((bm.maxx_r - bm.minx_r) / res)));
    bm.gh = std::max(1, static_cast<int>(std::ceil((bm.maxy_r - bm.miny_r) / res)));
    bm.n_words = (bm.gw + 63) / 64;
    bm.rows.assign(bm.gh * bm.n_words, 0ULL);

    // Scanline interior rasterization (O(gh * num_verts) instead of O(gh * gw * num_verts)!)
    std::vector<std::pair<int, int>> row_pop;
    row_pop.reserve(bm.gh);

    if (def.is_circle) {
        double r_eff = def.radius + dilate_mm;
        double r2 = r_eff * r_eff;
        for (int gy = 0; gy < bm.gh; ++gy) {
            double py = bm.miny_r + (gy + 0.5) * res;
            double dy2 = py * py;
            if (dy2 > r2) continue;
            double dx = std::sqrt(r2 - dy2);
            int gx0 = std::max(0, static_cast<int>(std::floor((-dx - bm.minx_r) / res)));
            int gx1 = std::min(bm.gw - 1, static_cast<int>(std::ceil((dx - bm.minx_r) / res)));
            int pop = 0;
            for (int gx = gx0; gx <= gx1; ++gx) {
                bm.rows[gy * bm.n_words + (gx >> 6)] |= (1ULL << (gx & 63));
                ++pop;
            }
            if (pop > 0) row_pop.push_back({pop, gy});
        }
    } else {
        // Fast scanline fill + 1-cell morphological dilation if dilate_mm > 0
        std::vector<double> xs;
        xs.reserve(def.num_verts);
        for (int gy = 0; gy < bm.gh; ++gy) {
            double py = bm.miny_r + (gy + 0.5) * res;
            xs.clear();
            for (int i = 0; i < def.num_verts; ++i) {
                int j = (i + 1) % def.num_verts;
                double y0 = rxy[2 * i + 1], y1 = rxy[2 * j + 1];
                if ((y0 <= py && y1 > py) || (y1 <= py && y0 > py)) {
                    double x0 = rxy[2 * i], x1 = rxy[2 * j];
                    xs.push_back(x0 + (py - y0) * (x1 - x0) / (y1 - y0));
                }
            }
            std::sort(xs.begin(), xs.end());
            for (size_t k = 0; k + 1 < xs.size(); k += 2) {
                int gx0 = std::max(0, static_cast<int>(std::floor((xs[k] - dilate_mm - bm.minx_r) / res)));
                int gx1 = std::min(bm.gw - 1, static_cast<int>(std::floor((xs[k + 1] + dilate_mm - bm.minx_r) / res)));
                for (int gx = gx0; gx <= gx1; ++gx) {
                    bm.rows[gy * bm.n_words + (gx >> 6)] |= (1ULL << (gx & 63));
                }
            }
        }
        // Vertical dilation by ceil(dilate_mm / res)
        int v_pad = (dilate_mm > 1e-6) ? std::max(1, static_cast<int>(std::ceil(dilate_mm / res))) : 0;
        if (v_pad > 0) {
            std::vector<uint64_t> orig = bm.rows;
            for (int gy = 0; gy < bm.gh; ++gy) {
                for (int dy = -v_pad; dy <= v_pad; ++dy) {
                    int sy = gy + dy;
                    if (sy < 0 || sy >= bm.gh) continue;
                    for (int w = 0; w < bm.n_words; ++w) {
                        bm.rows[gy * bm.n_words + w] |= orig[sy * bm.n_words + w];
                    }
                }
            }
        }
        for (int gy = 0; gy < bm.gh; ++gy) {
            int pop = 0;
            for (int w = 0; w < bm.n_words; ++w) {
                pop += __builtin_popcountll(bm.rows[gy * bm.n_words + w]);
            }
            if (pop > 0) row_pop.push_back({pop, gy});
        }
    }

    std::sort(row_pop.begin(), row_pop.end(), [](auto& a, auto& b) { return a.first > b.first; });
    bm.active_rows.reserve(row_pop.size());
    for (auto& rp : row_pop) bm.active_rows.push_back(rp.second);
    return bm;
}

struct SheetBitset {
    int gw = 0;
    int gh = 0;
    int n_words = 0;
    double res = 2.0;
    std::vector<uint64_t> grid;

    void init(double L, double W, double resolution) {
        res = resolution;
        gw = static_cast<int>(std::floor(L / res)) + 1;
        gh = static_cast<int>(std::floor(W / res)) + 1;
        n_words = (gw + 63) / 64 + 1;
        grid.assign(gh * n_words, 0ULL);
    }

    inline bool collides(const PieceBitmask& bm, int ox, int oy) const {
        if (ox < 0 || oy < 0 || ox + bm.gw > gw || oy + bm.gh > gh) return true;
        const int word_off = ox >> 6;
        const int bit_off = ox & 63;
        const int nw = bm.n_words;
        if (bit_off == 0) {
            for (int r : bm.active_rows) {
                const uint64_t* prow = &bm.rows[r * nw];
                const uint64_t* srow = &grid[(oy + r) * n_words + word_off];
                for (int w = 0; w < nw; ++w) {
                    if (prow[w] & srow[w]) return true;
                }
            }
        } else {
            const int rshift = 64 - bit_off;
            for (int r : bm.active_rows) {
                const uint64_t* prow = &bm.rows[r * nw];
                const uint64_t* srow = &grid[(oy + r) * n_words + word_off];
                for (int w = 0; w < nw; ++w) {
                    uint64_t val = prow[w];
                    if (val) {
                        if ((val << bit_off) & srow[w]) return true;
                        if ((val >> rshift) & srow[w + 1]) return true;
                    }
                }
            }
        }
        return false;
    }

    inline void stamp(const PieceBitmask& bm, int ox, int oy) {
        if (ox < 0 || oy < 0 || ox + bm.gw > gw || oy + bm.gh > gh) return;
        const int word_off = ox >> 6;
        const int bit_off = ox & 63;
        const int nw = bm.n_words;
        if (bit_off == 0) {
            for (int r = 0; r < bm.gh; ++r) {
                const uint64_t* prow = &bm.rows[r * nw];
                uint64_t* srow = &grid[(oy + r) * n_words + word_off];
                for (int w = 0; w < nw; ++w) srow[w] |= prow[w];
            }
        } else {
            const int rshift = 64 - bit_off;
            for (int r = 0; r < bm.gh; ++r) {
                const uint64_t* prow = &bm.rows[r * nw];
                uint64_t* srow = &grid[(oy + r) * n_words + word_off];
                for (int w = 0; w < nw; ++w) {
                    uint64_t val = prow[w];
                    if (val) {
                        srow[w] |= (val << bit_off);
                        srow[w + 1] |= (val >> rshift);
                    }
                }
            }
        }
    }

    inline void stamp_exact(const ExactPlaced& p, const PieceBitmask& bm) {
        int ox = static_cast<int>(std::floor((p.tx + bm.minx_r) / res));
        int oy = static_cast<int>(std::floor((p.ty + bm.miny_r) / res));
        ox = std::clamp(ox, 0, std::max(0, gw - bm.gw));
        oy = std::clamp(oy, 0, std::max(0, gh - bm.gh));
        stamp(bm, ox, oy);
    }
};

// Exact continuous binary-search slide along -X and -Y (or +Y)
inline void exact_slide_piece(
    ExactPlaced& cur,
    const std::vector<ExactPlaced>& placed,
    const std::vector<ExactPieceDef>& defs,
    double L,
    double W,
    double target_gap,
    bool slide_up = false,
    int skip_idx = -1,
    double max_slide = 40.0
) {
    const ExactPieceDef& def = defs[cur.type_id];
    double minx_r = cur.minx - cur.tx;
    double miny_r = cur.miny - cur.ty;
    double maxy_r = cur.maxy - cur.ty;

    // 1. Slide Left (-X)
    {
        double lo = std::max(-minx_r, cur.tx - max_slide);
        double hi = cur.tx;
        if (lo < hi - 0.05) {
            int iters = (max_slide > 100.0) ? 13 : 9;
            for (int k = 0; k < iters; ++k) {
                double mid = 0.5 * (lo + hi);
                ExactPlaced cand = cur;
                cand.tx = mid;
                build_world_geom(cand, def);
                if (exact_feasible(cand, placed, defs, L, W, target_gap, skip_idx)) {
                    cur = std::move(cand);
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
        }
    }

    // 2. Slide Down (-Y) or Up (+Y)
    if (!slide_up) {
        double lo = std::max(-miny_r, cur.ty - max_slide);
        double hi = cur.ty;
        if (lo < hi - 0.05) {
            int iters = (max_slide > 100.0) ? 12 : 8;
            for (int k = 0; k < iters; ++k) {
                double mid = 0.5 * (lo + hi);
                ExactPlaced cand = cur;
                cand.ty = mid;
                build_world_geom(cand, def);
                if (exact_feasible(cand, placed, defs, L, W, target_gap, skip_idx)) {
                    cur = std::move(cand);
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
        }
    } else {
        double lo = cur.ty;
        double hi = std::min(W - maxy_r, cur.ty + max_slide);
        if (lo < hi - 0.05) {
            int iters = (max_slide > 100.0) ? 12 : 8;
            for (int k = 0; k < iters; ++k) {
                double mid = 0.5 * (lo + hi);
                ExactPlaced cand = cur;
                cand.ty = mid;
                build_world_geom(cand, def);
                if (exact_feasible(cand, placed, defs, L, W, target_gap, skip_idx)) {
                    cur = std::move(cand);
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
        }
    }
}

inline bool snap_raster_to_exact(
    int set_id,
    int type_id,
    const PieceBitmask& bm,
    int ox,
    int oy,
    double res,
    const std::vector<ExactPlaced>& placed,
    const std::vector<ExactPieceDef>& defs,
    double L,
    double W,
    double target_gap,
    bool prefer_top,
    ExactPlaced& out
) {
    const ExactPieceDef& def = defs[type_id];
    double base_tx = std::clamp(ox * res - bm.minx_r, -bm.minx_r, L - bm.maxx_r);
    double base_ty = std::clamp(oy * res - bm.miny_r, -bm.miny_r, W - bm.maxy_r);

    static constexpr double kOff[9][2] = {
        {0.0, 0.0},
        {0.6, 0.0}, {0.0, 0.6}, {0.0, -0.6},
        {1.2, 0.0}, {1.2, 0.8}, {1.2, -0.8},
        {2.0, 0.0}, {2.0, 1.0}
    };
    for (int k = 0; k < 9; ++k) {
        ExactPlaced cand;
        cand.set_id = set_id;
        cand.type_id = type_id;
        cand.theta = bm.theta;
        cand.tx = std::clamp(base_tx + kOff[k][0] * res, -bm.minx_r, L - bm.maxx_r);
        cand.ty = std::clamp(base_ty + kOff[k][1] * res, -bm.miny_r, W - bm.maxy_r);
        build_world_geom(cand, def);
        if (exact_feasible(cand, placed, defs, L, W, target_gap)) {
            exact_slide_piece(cand, placed, defs, L, W, target_gap, prefer_top);
            out = std::move(cand);
            return true;
        }
    }
    return false;
}

inline void compact_exact_layout(
    std::vector<ExactPlaced>& placed,
    const std::vector<ExactPieceDef>& defs,
    double L,
    double W,
    double target_gap,
    int passes = 2
) {
    const int n = static_cast<int>(placed.size());
    if (n == 0) return;
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    for (int pass = 0; pass < passes; ++pass) {
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return placed[a].minx < placed[b].minx;
        });
        for (int idx : order) {
            exact_slide_piece(placed[idx], placed, defs, L, W, target_gap, false, idx, L);
        }
    }
}

inline void compact_exact_down_left(
    std::vector<ExactPlaced>& placed,
    const std::vector<ExactPieceDef>& defs,
    double L,
    double W,
    double target_gap,
    int passes = 2
) {
    const int n = static_cast<int>(placed.size());
    if (n == 0) return;
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    for (int pass = 0; pass < passes; ++pass) {
        // Sort by miny ascending so lower rows collapse down first, opening a full-length top strip!
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return placed[a].miny < placed[b].miny;
        });
        for (int idx : order) {
            const ExactPieceDef& def = defs[placed[idx].type_id];
            double miny_r = placed[idx].miny - placed[idx].ty;
            double lo = -miny_r, hi = placed[idx].ty;
            if (lo < hi - 0.05) {
                for (int k = 0; k < 12; ++k) {
                    double mid = 0.5 * (lo + hi);
                    ExactPlaced cand = placed[idx];
                    cand.ty = mid;
                    build_world_geom(cand, def);
                    if (exact_feasible(cand, placed, defs, L, W, target_gap, idx)) {
                        placed[idx] = std::move(cand);
                        hi = mid;
                    } else lo = mid;
                }
            }
            exact_slide_piece(placed[idx], placed, defs, L, W, target_gap, false, idx, L);
        }
    }
}

struct RasterPackResult {
    int n_sets_packed = 0;
    int total_placed = 0;
    double best_max_x = 1e18;
    std::vector<ExactPlaced> placements;
};

inline RasterPackResult pack_n_sets_multistart(
    const std::vector<ExactPieceDef>& defs,
    const std::vector<int>& quantities,
    int n_target,
    double L,
    double W,
    double target_gap,
    double res,
    int max_trials,
    double time_budget_s,
    uint64_t seed
) {
    RasterPackResult best_res;
    auto t0 = std::chrono::steady_clock::now();
    const int num_types = static_cast<int>(defs.size());
    if (num_types == 0 || n_target <= 0) return best_res;

    // Two masks per (type, angle):
    // 1. stamp_masks: exact interior + 0.5*gap (tight, preserves real concave pockets!)
    // 2. query_masks: exact interior + 0.5*gap + 0.35*res (ensures raster-free spots snap cleanly to exact!)
    std::vector<std::vector<PieceBitmask>> stamp_masks(num_types);
    std::vector<std::vector<PieceBitmask>> query_masks(num_types);
    for (int t = 0; t < num_types; ++t) {
        int na = std::max(1, defs[t].num_angles);
        stamp_masks[t].reserve(na);
        query_masks[t].reserve(na);
        for (int a = 0; a < na; ++a) {
            double ang = defs[t].is_circle ? 0.0 : defs[t].angles[a];
            stamp_masks[t].push_back(rasterize_piece(defs[t], ang, res, 0.5 * target_gap));
            query_masks[t].push_back(rasterize_piece(defs[t], ang, res, 0.5 * target_gap + 0.55 * res));
        }
    }

    int per_set_count = 0;
    for (int q : quantities) per_set_count += q;
    const int total_needed = n_target * per_set_count;

    std::mt19937_64 rng(seed);
    SheetBitset sheet;

    for (int trial = 0; trial < max_trials; ++trial) {
        double elapsed = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t0
        ).count();
        if (elapsed >= time_budget_s) break;

        std::vector<std::pair<int, int>> queue;
        queue.reserve(total_needed);
        std::vector<int> type_order(num_types);
        std::iota(type_order.begin(), type_order.end(), 0);

        if (trial == 0 || trial == 1) {
            std::sort(type_order.begin(), type_order.end(), [&](int a, int b) {
                return defs[a].area > defs[b].area;
            });
            for (int t : type_order) {
                for (int s = 1; s <= n_target; ++s)
                    for (int q = 0; q < quantities[t]; ++q) queue.push_back({s, t});
            }
        } else if (trial == 2) {
            std::sort(type_order.begin(), type_order.end(), [&](int a, int b) {
                double wa = stamp_masks[a][0].maxx_r - stamp_masks[a][0].minx_r;
                double ha = stamp_masks[a][0].maxy_r - stamp_masks[a][0].miny_r;
                double wb = stamp_masks[b][0].maxx_r - stamp_masks[b][0].minx_r;
                double hb = stamp_masks[b][0].maxy_r - stamp_masks[b][0].miny_r;
                return std::max(wa, ha) > std::max(wb, hb);
            });
            for (int t : type_order) {
                for (int s = 1; s <= n_target; ++s)
                    for (int q = 0; q < quantities[t]; ++q) queue.push_back({s, t});
            }
        } else if (trial == 3 && num_types >= 2) {
            // Alternating Top-2 largest piece types (ideal for Left/Right mirror garment pairs!)
            std::sort(type_order.begin(), type_order.end(), [&](int a, int b) {
                return defs[a].area > defs[b].area;
            });
            int t0 = type_order[0], t1 = type_order[1];
            int q0 = quantities[t0], q1 = quantities[t1];
            for (int s = 1; s <= n_target; ++s) {
                int mq = std::max(q0, q1);
                for (int q = 0; q < mq; ++q) {
                    if (q < q0) queue.push_back({s, t0});
                    if (q < q1) queue.push_back({s, t1});
                }
            }
            for (size_t idx = 2; idx < type_order.size(); ++idx) {
                int t = type_order[idx];
                for (int s = 1; s <= n_target; ++s)
                    for (int q = 0; q < quantities[t]; ++q) queue.push_back({s, t});
            }
        } else {
            std::uniform_real_distribution<double> u(0.80, 1.25);
            std::vector<double> keys(num_types);
            for (int t = 0; t < num_types; ++t) keys[t] = defs[t].area * u(rng);
            std::sort(type_order.begin(), type_order.end(), [&](int a, int b) {
                return keys[a] > keys[b];
            });
            for (int t : type_order) {
                for (int s = 1; s <= n_target; ++s)
                    for (int q = 0; q < quantities[t]; ++q) queue.push_back({s, t});
            }
        }

        const bool alt_wall = (trial % 2 == 1);
        const int x_step = 1;
        const int y_step = (res <= 1.6) ? 1 : 2;
        // Scoring & angle mode per trial:
        // mode 0 (trials 0,1): Horizontal-locked (height <= width) + min(minx) -> eliminates W-quantization waste!
        // mode 1 (trials 2,3): W-quantized best row-fit angles + min(minx)
        // mode 2 (trials 4,5): All angles + min(minx + 0.12*maxx) (unbiased true-shape interlocking)
        // mode 3 (trials 6+):  Alternating horizontal-locked & unbiased with randomized order
        const int mode = (trial < 6) ? (trial / 2) : (trial % 3);

        sheet.init(L, W, res);
        std::vector<ExactPlaced> placed;
        placed.reserve(total_needed);
        std::vector<std::pair<int, int>> unplaced;

        std::vector<int> type_start_x(num_types, 0);

        for (size_t qi = 0; qi < queue.size(); ++qi) {
            if ((qi & 15) == 0) {
                double el = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - t0
                ).count();
                if (el >= time_budget_s) break;
            }
            int sid = queue[qi].first;
            int tid = queue[qi].second;
            const auto& q_masks = query_masks[tid];
            const auto& s_masks = stamp_masks[tid];
            const int n_ang = static_cast<int>(q_masks.size());

            double best_score = 1e18;
            int best_minx_gx = sheet.gw + 100;
            int best_ang = -1;
            ExactPlaced best_ep;
            bool prefer_top = alt_wall && ((qi & 1) == 1);

            // Select angle indices for this trial's mode
            std::vector<int> ang_indices;
            ang_indices.reserve(8);
            if (defs[tid].is_circle || n_ang <= 1) {
                ang_indices.push_back(0);
            } else if (mode == 0) {
                // Horizontal-locked: prefer orientations where gh <= gw (or smallest gh)
                for (int a = 0; a < n_ang && static_cast<int>(ang_indices.size()) < 6; ++a) {
                    if (s_masks[a].gh <= s_masks[a].gw + 2) ang_indices.push_back(a);
                }
                if (ang_indices.empty()) {
                    for (int a = 0; a < std::min(n_ang, 4); ++a) ang_indices.push_back(a);
                }
            } else if (mode == 1) {
                // W-quantized: rank angles by minimum vertical waste (W - floor(W / (h+g)) * (h+g))
                std::vector<std::pair<double, int>> scored_a;
                for (int a = 0; a < n_ang; ++a) {
                    double h = (s_masks[a].maxy_r - s_masks[a].miny_r) + target_gap;
                    int rows_fit = std::max(1, static_cast<int>(std::floor((W + target_gap) / h)));
                    double waste = (W + target_gap) - rows_fit * h;
                    scored_a.push_back({waste, a});
                }
                std::sort(scored_a.begin(), scored_a.end());
                for (int k = 0; k < std::min(6, static_cast<int>(scored_a.size())); ++k) {
                    ang_indices.push_back(scored_a[k].second);
                }
            } else {
                int lim = std::min(n_ang, 8);
                for (int k = 0; k < lim; ++k) {
                    ang_indices.push_back((k + (trial % n_ang)) % n_ang);
                }
            }

            int start_x = std::max(0, type_start_x[tid] - 10);

            for (int ai : ang_indices) {
                const PieceBitmask& qbm = q_masks[ai];
                const PieceBitmask& sbm = s_masks[ai];
                if (qbm.gw > sheet.gw || qbm.gh > sheet.gh) continue;

                // Prune ox using best_minx_gx (+ small slack for maxx tiebreak)
                int max_ox = std::min(sheet.gw - qbm.gw, best_minx_gx + 24);
                if (max_ox < start_x) continue;
                int max_oy = sheet.gh - qbm.gh;

                bool found_for_ang = false;
                for (int ox = start_x; ox <= max_ox && !found_for_ang; ox += x_step) {
                    if (!prefer_top) {
                        for (int oy = 0; oy <= max_oy; oy += y_step) {
                            if (!sheet.collides(qbm, ox, oy)) {
                                ExactPlaced ep;
                                if (snap_raster_to_exact(
                                        sid, tid, sbm, ox, oy, res,
                                        placed, defs, L, W, target_gap, prefer_top, ep)) {
                                    // Unbiased score: primarily leftmost minx, mild maxx tiebreak
                                    double sc = ep.minx + 0.12 * ep.maxx;
                                    if (sc < best_score) {
                                        best_score = sc;
                                        best_minx_gx = static_cast<int>(std::floor(ep.minx / res));
                                        best_ang = ai;
                                        best_ep = std::move(ep);
                                    }
                                    found_for_ang = true;
                                    break;
                                }
                            }
                        }
                    } else {
                        for (int oy = max_oy; oy >= 0; oy -= y_step) {
                            if (!sheet.collides(qbm, ox, oy)) {
                                ExactPlaced ep;
                                if (snap_raster_to_exact(
                                        sid, tid, sbm, ox, oy, res,
                                        placed, defs, L, W, target_gap, prefer_top, ep)) {
                                    double sc = ep.minx + 0.12 * ep.maxx;
                                    if (sc < best_score) {
                                        best_score = sc;
                                        best_minx_gx = static_cast<int>(std::floor(ep.minx / res));
                                        best_ang = ai;
                                        best_ep = std::move(ep);
                                    }
                                    found_for_ang = true;
                                    break;
                                }
                            }
                        }
                    }
                }
            }

            if (best_ang >= 0) {
                int gx_min = std::max(0, static_cast<int>(std::floor(best_ep.minx / res)));
                if (qi + 1 < queue.size() && queue[qi + 1].second == tid) {
                    type_start_x[tid] = std::max(0, gx_min - 4);
                }
                sheet.stamp_exact(best_ep, s_masks[best_ang]);
                placed.push_back(std::move(best_ep));
            } else {
                bool rescued = false;
                if (start_x > 0) {
                    for (int ai : ang_indices) {
                        if (rescued) break;
                        const PieceBitmask& qbm = q_masks[ai];
                        const PieceBitmask& sbm = s_masks[ai];
                        if (qbm.gw > sheet.gw || qbm.gh > sheet.gh) continue;
                        int max_oy = sheet.gh - qbm.gh;
                        for (int ox = 0; ox < start_x && !rescued; ox += x_step) {
                            for (int oy = 0; oy <= max_oy; oy += y_step) {
                                if (!sheet.collides(qbm, ox, oy)) {
                                    ExactPlaced ep;
                                    if (snap_raster_to_exact(
                                            sid, tid, sbm, ox, oy, res,
                                            placed, defs, L, W, target_gap, false, ep)) {
                                        sheet.stamp_exact(ep, sbm);
                                        placed.push_back(std::move(ep));
                                        rescued = true;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
                if (!rescued) {
                    unplaced.push_back({sid, tid});
                    if (static_cast<int>(unplaced.size()) > per_set_count) break;
                }
            }
        }

        // Exact gravity compaction + fine hole-fill if almost all pieces fit
        if (!unplaced.empty() && static_cast<int>(unplaced.size()) <= per_set_count) {
            compact_exact_layout(placed, defs, L, W, target_gap, 2);
            sheet.init(L, W, res);
            for (const auto& p : placed) {
                int best_a = 0;
                double best_da = 1e9;
                for (int a = 0; a < static_cast<int>(stamp_masks[p.type_id].size()); ++a) {
                    double da = std::abs(stamp_masks[p.type_id][a].theta - p.theta);
                    if (da < best_da) { best_da = da; best_a = a; }
                }
                sheet.stamp_exact(p, stamp_masks[p.type_id][best_a]);
            }
            std::vector<std::pair<int, int>> still_unplaced;
            for (auto& u_item : unplaced) {
                int sid = u_item.first, tid = u_item.second;
                const auto& s_masks = stamp_masks[tid];
                bool ok = false;
                for (int ai = 0; ai < static_cast<int>(s_masks.size()) && !ok; ++ai) {
                    const PieceBitmask& sbm = s_masks[ai];
                    if (sbm.gw > sheet.gw || sbm.gh > sheet.gh) continue;
                    int max_ox = sheet.gw - sbm.gw;
                    int max_oy = sheet.gh - sbm.gh;
                    for (int ox = 0; ox <= max_ox && !ok; ox += 1) {
                        for (int oy = 0; oy <= max_oy; oy += 1) {
                            if (!sheet.collides(sbm, ox, oy)) {
                                ExactPlaced ep;
                                if (snap_raster_to_exact(
                                        sid, tid, sbm, ox, oy, res,
                                        placed, defs, L, W, target_gap, false, ep)) {
                                    sheet.stamp_exact(ep, sbm);
                                    placed.push_back(std::move(ep));
                                    ok = true;
                                    break;
                                }
                            }
                        }
                    }
                }
                if (!ok) still_unplaced.push_back(u_item);
            }
            unplaced.swap(still_unplaced);
        }

        if (unplaced.empty() && static_cast<int>(placed.size()) == total_needed) {
            double max_x = 0.0;
            for (const auto& p : placed) {
                if (p.maxx > max_x) max_x = p.maxx;
            }
            best_res.n_sets_packed = n_target;
            best_res.total_placed = static_cast<int>(placed.size());
            best_res.best_max_x = max_x;
            best_res.placements = std::move(placed);
            return best_res;
        }

        if (static_cast<int>(placed.size()) > best_res.total_placed) {
            best_res.total_placed = static_cast<int>(placed.size());
            best_res.placements = std::move(placed);
        }
    }

    return best_res;
}

}  // namespace nesting
