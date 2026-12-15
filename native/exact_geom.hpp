#pragma once

#include <algorithm>
#include <cmath>

namespace nesting {

inline double point_segment_dist_sq(
    double px, double py, double ax, double ay, double bx, double by
) {
    double abx = bx - ax;
    double aby = by - ay;
    double len_sq = abx * abx + aby * aby;
    if (len_sq <= 1e-24) {
        double dx = px - ax;
        double dy = py - ay;
        return dx * dx + dy * dy;
    }
    double t = ((px - ax) * abx + (py - ay) * aby) / len_sq;
    if (t < 0.0) t = 0.0;
    else if (t > 1.0) t = 1.0;
    double cx = ax + t * abx;
    double cy = ay + t * aby;
    double dx = px - cx;
    double dy = py - cy;
    return dx * dx + dy * dy;
}

inline bool segments_intersect_exact(
    double ax, double ay, double bx, double by,
    double cx, double cy, double dx, double dy
) {
    if (std::max(ax, bx) < std::min(cx, dx) || std::max(cx, dx) < std::min(ax, bx)) return false;
    if (std::max(ay, by) < std::min(cy, dy) || std::max(cy, dy) < std::min(ay, by)) return false;
    auto cross = [](double ux, double uy, double vx, double vy) { return ux * vy - uy * vx; };
    double o1 = cross(bx - ax, by - ay, cx - ax, cy - ay);
    double o2 = cross(bx - ax, by - ay, dx - ax, dy - ay);
    double o3 = cross(dx - cx, dy - cy, ax - cx, ay - cy);
    double o4 = cross(dx - cx, dy - cy, bx - cx, by - cy);
    if (((o1 > 0.0 && o2 < 0.0) || (o1 < 0.0 && o2 > 0.0)) &&
        ((o3 > 0.0 && o4 < 0.0) || (o3 < 0.0 && o4 > 0.0))) {
        return true;
    }
    constexpr double eps = 1e-12;
    auto on_seg = [](double px, double py, double sx, double sy, double ex, double ey) {
        return px >= std::min(sx, ex) - eps && px <= std::max(sx, ex) + eps &&
               py >= std::min(sy, ey) - eps && py <= std::max(sy, ey) + eps;
    };
    if (std::abs(o1) <= eps && on_seg(cx, cy, ax, ay, bx, by)) return true;
    if (std::abs(o2) <= eps && on_seg(dx, dy, ax, ay, bx, by)) return true;
    if (std::abs(o3) <= eps && on_seg(ax, ay, cx, cy, dx, dy)) return true;
    if (std::abs(o4) <= eps && on_seg(bx, by, cx, cy, dx, dy)) return true;
    return false;
}

inline bool point_in_poly_exact(double px, double py, const double* xy, int n) {
    bool inside = false;
    int j = n - 1;
    for (int i = 0; i < n; ++i) {
        double xi = xy[2 * i], yi = xy[2 * i + 1];
        double xj = xy[2 * j], yj = xy[2 * j + 1];
        if (((yi > py) != (yj > py)) &&
            (px < (xj - xi) * (py - yi) / (yj - yi) + xi)) {
            inside = !inside;
        }
        j = i;
    }
    return inside;
}

inline double poly_poly_exact_dist(const double* a_xy, int na, const double* b_xy, int nb) {
    for (int i = 0; i < na; ++i) {
        int i2 = (i + 1) % na;
        double ax0 = a_xy[2 * i], ay0 = a_xy[2 * i + 1];
        double ax1 = a_xy[2 * i2], ay1 = a_xy[2 * i2 + 1];
        for (int j = 0; j < nb; ++j) {
            int j2 = (j + 1) % nb;
            if (segments_intersect_exact(
                    ax0, ay0, ax1, ay1,
                    b_xy[2 * j], b_xy[2 * j + 1], b_xy[2 * j2], b_xy[2 * j2 + 1])) {
                return 0.0;
            }
        }
    }
    if (point_in_poly_exact(a_xy[0], a_xy[1], b_xy, nb)) return 0.0;
    if (point_in_poly_exact(b_xy[0], b_xy[1], a_xy, na)) return 0.0;

    double best_d2 = 1e30;
    for (int i = 0; i < na; ++i) {
        double px = a_xy[2 * i], py = a_xy[2 * i + 1];
        for (int j = 0; j < nb; ++j) {
            int j2 = (j + 1) % nb;
            double d2 = point_segment_dist_sq(
                px, py, b_xy[2 * j], b_xy[2 * j + 1], b_xy[2 * j2], b_xy[2 * j2 + 1]);
            if (d2 < best_d2) best_d2 = d2;
        }
    }
    for (int j = 0; j < nb; ++j) {
        double px = b_xy[2 * j], py = b_xy[2 * j + 1];
        for (int i = 0; i < na; ++i) {
            int i2 = (i + 1) % na;
            double d2 = point_segment_dist_sq(
                px, py, a_xy[2 * i], a_xy[2 * i + 1], a_xy[2 * i2], a_xy[2 * i2 + 1]);
            if (d2 < best_d2) best_d2 = d2;
        }
    }
    return std::sqrt(best_d2);
}

}  // namespace nesting
