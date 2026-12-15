#include <cstdint>
#include <vector>

#include "cdgls_engine.hpp"
#include "exact_geom.hpp"
#include "lattice_engine.hpp"
#include "raster_blf.hpp"
#include "sdf_grid.hpp"

extern "C" {

struct CTypeDesc {
    int is_circle;
    double radius;
    double bounding_radius;
    const float* sdf_grid;
    int sdf_w;
    int sdf_h;
    double sdf_ox;
    double sdf_oy;
    double sdf_res;
    const double* samples_xy;
    int num_samples;
    const double* hull_xy;
    int num_hull;
    const double* angles;
    int num_angles;
    const double* pockets_xy;
    int num_pockets;
};

struct CExactPieceDesc {
    int is_circle;
    double radius;
    double area;
    int quantity;
    const double* local_xy;
    int num_verts;
    const double* angles;
    int num_angles;
};

double cdgls_run(
    int num_types,
    const CTypeDesc* c_types,
    int num_insts,
    const int* inst_type_ids,
    double* inst_x,
    double* inst_y,
    double* inst_theta,
    double L,
    double W,
    double target_gap,
    int max_iters,
    double time_budget_s,
    uint64_t seed,
    double* out_max_pen,
    int* out_iters
) {
    std::vector<nesting::PieceTypeData> types(num_types);
    for (int t = 0; t < num_types; ++t) {
        types[t].is_circle = c_types[t].is_circle;
        types[t].radius = c_types[t].radius;
        types[t].bounding_radius = c_types[t].bounding_radius;
        types[t].sdf.grid = c_types[t].sdf_grid;
        types[t].sdf.width = c_types[t].sdf_w;
        types[t].sdf.height = c_types[t].sdf_h;
        types[t].sdf.origin_x = c_types[t].sdf_ox;
        types[t].sdf.origin_y = c_types[t].sdf_oy;
        types[t].sdf.res = c_types[t].sdf_res;
        types[t].samples_xy = c_types[t].samples_xy;
        types[t].num_samples = c_types[t].num_samples;
        types[t].hull_xy = c_types[t].hull_xy;
        types[t].num_hull = c_types[t].num_hull;
        types[t].angles = c_types[t].angles;
        types[t].num_angles = c_types[t].num_angles;
        types[t].pockets_xy = c_types[t].pockets_xy;
        types[t].num_pockets = c_types[t].num_pockets;
    }

    std::vector<nesting::InstanceState> insts(num_insts);
    for (int i = 0; i < num_insts; ++i) {
        insts[i].type_id = inst_type_ids[i];
        insts[i].x = inst_x[i];
        insts[i].y = inst_y[i];
        insts[i].theta = inst_theta[i];
    }

    auto res = nesting::run_cdgls_core(
        insts, types, L, W, target_gap, max_iters, time_budget_s, seed
    );

    for (int i = 0; i < num_insts; ++i) {
        inst_x[i] = insts[i].x;
        inst_y[i] = insts[i].y;
        inst_theta[i] = insts[i].theta;
    }
    if (out_max_pen) *out_max_pen = res.max_pair_pen;
    if (out_iters) *out_iters = res.iterations_run;
    return res.final_phi;
}

// Returns n_sets_packed (either n_target on full success, or 0 on partial).
// Writes up to max_out placed items into out_set_ids/out_type_ids/out_x/out_y/out_theta.
int raster_pack_n_sets(
    int num_types,
    const CExactPieceDesc* c_pieces,
    int n_target,
    double L,
    double W,
    double target_gap,
    double res,
    int max_trials,
    double time_budget_s,
    uint64_t seed,
    int max_out,
    int* out_set_ids,
    int* out_type_ids,
    double* out_x,
    double* out_y,
    double* out_theta,
    int* out_count
) {
    std::vector<nesting::ExactPieceDef> defs(num_types);
    std::vector<int> quantities(num_types);
    for (int t = 0; t < num_types; ++t) {
        defs[t].is_circle = c_pieces[t].is_circle;
        defs[t].radius = c_pieces[t].radius;
        defs[t].area = c_pieces[t].area;
        defs[t].local_xy = c_pieces[t].local_xy;
        defs[t].num_verts = c_pieces[t].num_verts;
        defs[t].angles = c_pieces[t].angles;
        defs[t].num_angles = c_pieces[t].num_angles;
        quantities[t] = c_pieces[t].quantity;
    }

    auto r = nesting::pack_n_sets_multistart(
        defs, quantities, n_target, L, W, target_gap, res, max_trials, time_budget_s, seed
    );

    int count = std::min(max_out, static_cast<int>(r.placements.size()));
    for (int i = 0; i < count; ++i) {
        out_set_ids[i] = r.placements[i].set_id;
        out_type_ids[i] = r.placements[i].type_id;
        out_x[i] = r.placements[i].tx;
        out_y[i] = r.placements[i].ty;
        out_theta[i] = r.placements[i].theta;
    }
    if (out_count) *out_count = count;
    return r.n_sets_packed;
}

int lattice_pack_n_sets(
    int num_types,
    const CExactPieceDesc* c_pieces,
    int n_target,
    double L,
    double W,
    double target_gap,
    int max_maxrects_trials,
    int top_k_nearmiss,
    double time_budget_s,
    uint64_t seed,
    int max_out,
    int* out_set_ids,
    int* out_type_ids,
    double* out_x,
    double* out_y,
    double* out_theta,
    int* out_count
) {
    std::vector<nesting::ExactPieceDef> defs(num_types);
    std::vector<int> quantities(num_types);
    for (int t = 0; t < num_types; ++t) {
        defs[t].is_circle = c_pieces[t].is_circle;
        defs[t].radius = c_pieces[t].radius;
        defs[t].area = c_pieces[t].area;
        defs[t].local_xy = c_pieces[t].local_xy;
        defs[t].num_verts = c_pieces[t].num_verts;
        defs[t].angles = c_pieces[t].angles;
        defs[t].num_angles = c_pieces[t].num_angles;
        quantities[t] = c_pieces[t].quantity;
    }

    auto r = nesting::lattice_pack_n_sets_cpp(
        defs, quantities, n_target, L, W, target_gap,
        max_maxrects_trials, top_k_nearmiss, time_budget_s, seed
    );

    int count = std::min(max_out, static_cast<int>(r.placements.size()));
    for (int i = 0; i < count; ++i) {
        out_set_ids[i] = r.placements[i].set_id;
        out_type_ids[i] = r.placements[i].type_id;
        out_x[i] = r.placements[i].tx;
        out_y[i] = r.placements[i].ty;
        out_theta[i] = r.placements[i].theta;
    }
    if (out_count) *out_count = count;
    return r.n_sets_packed;
}

double exact_poly_poly_dist(const double* a_xy, int na, const double* b_xy, int nb) {
    return nesting::poly_poly_exact_dist(a_xy, na, b_xy, nb);
}

}  // extern "C"
