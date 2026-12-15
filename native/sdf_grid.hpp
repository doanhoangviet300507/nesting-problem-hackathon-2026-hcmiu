#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace nesting {

struct LocalSDFView {
    const float* grid = nullptr;
    int width = 0;
    int height = 0;
    double origin_x = 0.0;
    double origin_y = 0.0;
    double res = 1.0;

    inline double query(double lx, double ly) const {
        if (!grid || width < 2 || height < 2) return 1e6;
        double fx = (lx - origin_x) / res;
        double fy = (ly - origin_y) / res;
        if (fx < 0.0 || fy < 0.0 || fx >= width - 1 || fy >= height - 1) {
            return 1e6;
        }
        int x0 = static_cast<int>(fx);
        int y0 = static_cast<int>(fy);
        double dx = fx - x0;
        double dy = fy - y0;
        int idx00 = y0 * width + x0;
        double g00 = grid[idx00];
        double g10 = grid[idx00 + 1];
        double g01 = grid[idx00 + width];
        double g11 = grid[idx00 + width + 1];
        return (1.0 - dx) * (1.0 - dy) * g00 +
               dx * (1.0 - dy) * g10 +
               (1.0 - dx) * dy * g01 +
               dx * dy * g11;
    }
};

struct PieceTypeData {
    int is_circle = 0;
    double radius = 0.0;
    double bounding_radius = 0.0;
    LocalSDFView sdf;
    const double* samples_xy = nullptr;  // interleaved [x0, y0, x1, y1, ...]
    int num_samples = 0;
    const double* hull_xy = nullptr;     // interleaved convex hull for fast bbox
    int num_hull = 0;
    const double* angles = nullptr;
    int num_angles = 0;
    const double* pockets_xy = nullptr;
    int num_pockets = 0;
};

struct InstanceState {
    int type_id = 0;
    double x = 0.0;
    double y = 0.0;
    double theta = 0.0;
    double cos_t = 1.0;
    double sin_t = 0.0;
    double minx = 0.0, miny = 0.0, maxx = 0.0, maxy = 0.0;
};

inline void update_instance_cache(InstanceState& inst, const PieceTypeData& td) {
    if (td.is_circle) {
        inst.cos_t = 1.0;
        inst.sin_t = 0.0;
        inst.minx = inst.x - td.radius;
        inst.maxx = inst.x + td.radius;
        inst.miny = inst.y - td.radius;
        inst.maxy = inst.y + td.radius;
        return;
    }
    inst.cos_t = std::cos(inst.theta);
    inst.sin_t = std::sin(inst.theta);
    double mnx = 1e18, mny = 1e18, mxx = -1e18, mxy = -1e18;
    for (int i = 0; i < td.num_hull; ++i) {
        double vx = td.hull_xy[2 * i];
        double vy = td.hull_xy[2 * i + 1];
        double wx = vx * inst.cos_t - vy * inst.sin_t + inst.x;
        double wy = vx * inst.sin_t + vy * inst.cos_t + inst.y;
        if (wx < mnx) mnx = wx;
        if (wx > mxx) mxx = wx;
        if (wy < mny) mny = wy;
        if (wy > mxy) mxy = wy;
    }
    inst.minx = mnx;
    inst.maxx = mxx;
    inst.miny = mny;
    inst.maxy = mxy;
}

inline void clamp_instance_to_sheet(
    InstanceState& inst, const PieceTypeData& td, double L, double W
) {
    update_instance_cache(inst, td);
    if (inst.minx < 0.0) inst.x -= inst.minx;
    else if (inst.maxx > L) inst.x -= (inst.maxx - L);
    if (inst.miny < 0.0) inst.y -= inst.miny;
    else if (inst.maxy > W) inst.y -= (inst.maxy - W);
    update_instance_cache(inst, td);
}

// Fast symmetric penetration depth (> 0 means overlapping or violating gap)
inline double pair_penetration(
    const InstanceState& a,
    const PieceTypeData& ta,
    const InstanceState& b,
    const PieceTypeData& tb,
    double target_gap
) {
    // Fast AABB rejection
    if (a.maxx + target_gap <= b.minx || b.maxx + target_gap <= a.minx ||
        a.maxy + target_gap <= b.miny || b.maxy + target_gap <= a.miny) {
        return 0.0;
    }

    // Circle - Circle (exact O(1))
    if (ta.is_circle && tb.is_circle) {
        double dx = b.x - a.x;
        double dy = b.y - a.y;
        double d = std::hypot(dx, dy);
        double req = ta.radius + tb.radius + target_gap;
        return (d < req) ? (req - d) : 0.0;
    }

    // Circle - Polygon (query circle center in polygon's SDF, which already includes half_gap)
    if (ta.is_circle && !tb.is_circle) {
        double dx = a.x - b.x;
        double dy = a.y - b.y;
        double lx = dx * b.cos_t + dy * b.sin_t;
        double ly = -dx * b.sin_t + dy * b.cos_t;
        double sd = tb.sdf.query(lx, ly);  // dist_to_poly - 0.5*gap
        double pen = (ta.radius + 0.5 * target_gap) - sd;
        return (pen > 0.0) ? pen : 0.0;
    }
    if (!ta.is_circle && tb.is_circle) {
        double dx = b.x - a.x;
        double dy = b.y - a.y;
        double lx = dx * a.cos_t + dy * a.sin_t;
        double ly = -dx * a.sin_t + dy * a.cos_t;
        double sd = ta.sdf.query(lx, ly);
        double pen = (tb.radius + 0.5 * target_gap) - sd;
        return (pen > 0.0) ? pen : 0.0;
    }

    // Polygon - Polygon: sample boundary of A into SDF of B, and B into SDF of A
    // SDF already shifts boundary outward by 0.5*gap, so threshold is +0.5*gap (total = target_gap)
    double half_g = 0.5 * target_gap;
    double max_pen = 0.0;

    // A samples -> B local
    for (int i = 0; i < ta.num_samples; ++i) {
        double sx = ta.samples_xy[2 * i];
        double sy = ta.samples_xy[2 * i + 1];
        double wx = sx * a.cos_t - sy * a.sin_t + a.x;
        double wy = sx * a.sin_t + sy * a.cos_t + a.y;
        double dx = wx - b.x;
        double dy = wy - b.y;
        double lx = dx * b.cos_t + dy * b.sin_t;
        double ly = -dx * b.sin_t + dy * b.cos_t;
        double sd = tb.sdf.query(lx, ly);
        double pen = half_g - sd;
        if (pen > max_pen) max_pen = pen;
    }
    // B samples -> A local
    for (int i = 0; i < tb.num_samples; ++i) {
        double sx = tb.samples_xy[2 * i];
        double sy = tb.samples_xy[2 * i + 1];
        double wx = sx * b.cos_t - sy * b.sin_t + b.x;
        double wy = sx * b.sin_t + sy * b.cos_t + b.y;
        double dx = wx - a.x;
        double dy = wy - a.y;
        double lx = dx * a.cos_t + dy * a.sin_t;
        double ly = -dx * a.sin_t + dy * a.cos_t;
        double sd = ta.sdf.query(lx, ly);
        double pen = half_g - sd;
        if (pen > max_pen) max_pen = pen;
    }
    return max_pen;
}

}  // namespace nesting
