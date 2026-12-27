// C++20 native closed-loop simulation engine for interPlanX.
#include "sim_engine.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <deque>
#include <limits>
#include <unordered_map>
#include <unordered_set>

#include "py_mt19937.hpp"
#include "route_utils.hpp"

namespace interplan_fast {

namespace {

// InterpolatedPath matching nuPlan's InterpolatedPath & create_path_from_se2 exactly.
struct InterpPath {
    static constexpr uint32_t kChunkSz = 16;
    struct Chunk {
        uint32_t b{0}, e{0};
        AABB aabb{};
    };

    uint64_t path_id{0};
    std::vector<Vec2> pts;
    std::vector<double> progress;
    std::vector<double> unwrapped_h;
    std::vector<Chunk> chunks;
    AABB aabb{};

    bool empty() const noexcept { return pts.empty(); }
    double start_p() const noexcept { return progress.empty() ? 0.0 : progress.front(); }
    double end_p() const noexcept { return progress.empty() ? 0.0 : progress.back(); }

    void finalize_from_progress_poses(const std::vector<Pose2D>& raw_poses, const std::vector<double>& raw_prog) {
        pts.resize(raw_poses.size());
        progress = raw_prog;
        unwrapped_h.resize(raw_poses.size());
        chunks.clear();
        aabb = AABB{};
        for (size_t i = 0; i < raw_poses.size(); ++i) {
            pts[i] = {raw_poses[i].x, raw_poses[i].y};
            aabb.expand(pts[i].x, pts[i].y);
            if (i == 0) {
                unwrapped_h[0] = raw_poses[0].heading;
            } else {
                double dh = raw_poses[i].heading - raw_poses[i - 1].heading;
                while (dh > kPi) dh -= kTwoPi;
                while (dh < -kPi) dh += kTwoPi;
                unwrapped_h[i] = unwrapped_h[i - 1] + dh;
            }
        }
        if (pts.size() > 32) {
            const uint32_t nseg = static_cast<uint32_t>(pts.size() - 1);
            chunks.reserve((nseg + kChunkSz - 1) / kChunkSz);
            for (uint32_t b = 0; b < nseg; b += kChunkSz) {
                const uint32_t e = std::min<uint32_t>(b + kChunkSz, nseg);
                Chunk ch{b, e, AABB{}};
                for (uint32_t i = b; i <= e; ++i) ch.aabb.expand(pts[i].x, pts[i].y);
                chunks.push_back(ch);
            }
        }
    }

    // Exact match to nuplan.planning.simulation.observation.idm.utils.create_path_from_se2
    static InterpPath from_se2_dedup(const std::vector<Pose2D>& states) {
        InterpPath out;
        const size_t n = states.size();
        if (n == 0) return out;
        if (n == 1) {
            out.finalize_from_progress_poses(states, {0.0});
            return out;
        }
        std::vector<double> prog(n, 0.0);
        for (size_t i = 1; i < n; ++i) {
            prog[i] = prog[i - 1] + std::hypot(states[i].x - states[i - 1].x, states[i].y - states[i - 1].y);
        }
        std::vector<Pose2D> kept_poses;
        std::vector<double> kept_prog;
        kept_poses.reserve(n);
        kept_prog.reserve(n);
        // Match zip(states, progress_list, np.isclose(np.diff(progress_list), 0.0))
        for (size_t i = 0; i + 1 < n; ++i) {
            const double diff = prog[i + 1] - prog[i];
            if (std::abs(diff) > 1e-8) {
                kept_poses.push_back(states[i]);
                kept_prog.push_back(prog[i]);
            }
        }
        if (kept_poses.empty()) {
            kept_poses.push_back(states[0]);
            kept_prog.push_back(0.0);
        }
        out.finalize_from_progress_poses(kept_poses, kept_prog);
        return out;
    }

    // Exact match to convert_se2_path_to_progress_path (keeps all points including last)
    static InterpPath from_se2_all(const std::vector<Pose2D>& states) {
        InterpPath out;
        const size_t n = states.size();
        if (n == 0) return out;
        std::vector<double> prog(n, 0.0);
        for (size_t i = 1; i < n; ++i) {
            prog[i] = prog[i - 1] + std::hypot(states[i].x - states[i - 1].x, states[i].y - states[i - 1].y);
        }
        out.finalize_from_progress_poses(states, prog);
        return out;
    }

    Pose2D interp_pose(double s) const noexcept {
        const size_t n = pts.size();
        if (n == 0) return {0.0, 0.0, 0.0};
        if (n == 1 || s <= progress.front()) return {pts[0].x, pts[0].y, principal_value(unwrapped_h[0])};
        if (s >= progress.back()) return {pts.back().x, pts.back().y, principal_value(unwrapped_h.back())};
        auto it = std::upper_bound(progress.begin(), progress.end(), s);
        size_t i = (it == progress.begin()) ? 0 : static_cast<size_t>((it - progress.begin()) - 1);
        if (i + 1 >= n) i = n - 2;
        const double seg = progress[i + 1] - progress[i];
        const double t = (seg > 0.0) ? std::clamp((s - progress[i]) / seg, 0.0, 1.0) : 0.0;
        const double x = pts[i].x + t * (pts[i + 1].x - pts[i].x);
        const double y = pts[i].y + t * (pts[i + 1].y - pts[i].y);
        const double h = unwrapped_h[i] + t * (unwrapped_h[i + 1] - unwrapped_h[i]);
        return {x, y, principal_value(h)};
    }

    double project(double px, double py) const noexcept {
        const size_t n = pts.size();
        if (n < 2) return progress.empty() ? 0.0 : progress[0];
        double best_d2 = std::numeric_limits<double>::infinity();
        double best_s = progress[0];
        size_t best_seg = n;
        auto scan_range = [&](size_t b, size_t e) noexcept {
            for (size_t i = b; i < e; ++i) {
                const double ax = pts[i].x, ay = pts[i].y;
                const double dx = pts[i + 1].x - ax;
                const double dy = pts[i + 1].y - ay;
                const double l2 = dx * dx + dy * dy;
                double t = 0.0;
                if (l2 > 0.0) {
                    t = ((px - ax) * dx + (py - ay) * dy) / l2;
                    if (t < 0.0) t = 0.0;
                    else if (t > 1.0) t = 1.0;
                }
                const double ex = px - (ax + t * dx);
                const double ey = py - (ay + t * dy);
                const double d2 = ex * ex + ey * ey;
                if (d2 < best_d2 || (d2 == best_d2 && i < best_seg)) {
                    best_d2 = d2;
                    best_s = progress[i] + t * (progress[i + 1] - progress[i]);
                    best_seg = i;
                }
            }
        };
        if (chunks.empty()) {
            scan_range(0, n - 1);
            return best_s;
        }
        size_t seed_ci = 0;
        double seed_d2 = chunks[0].aabb.min_dist_sq(px, py);
        for (size_t ci = 1; ci < chunks.size(); ++ci) {
            const double cd2 = chunks[ci].aabb.min_dist_sq(px, py);
            if (cd2 < seed_d2) { seed_d2 = cd2; seed_ci = ci; }
        }
        scan_range(chunks[seed_ci].b, chunks[seed_ci].e);
        for (size_t ci = 0; ci < chunks.size(); ++ci) {
            if (ci == seed_ci) continue;
            if (chunks[ci].aabb.min_dist_sq(px, py) > best_d2) continue;
            scan_range(chunks[ci].b, chunks[ci].e);
        }
        return best_s;
    }

    void trim_xy(double s0, double s1, std::vector<Vec2>& out) const {
        out.clear();
        const size_t n = pts.size();
        if (n == 0) return;
        if (n == 1) {
            out.push_back(pts[0]);
            out.push_back(pts[0]);
            return;
        }
        const double lo = progress.front();
        const double hi = progress.back();
        s0 = std::clamp(s0, lo, hi);
        s1 = std::clamp(s1, lo, hi);
        auto it_front = std::upper_bound(progress.begin(), progress.end(), s0);
        if (it_front == progress.end()) {
            out.push_back(pts[n - 2]);
            out.push_back(pts[n - 1]);
            return;
        }
        auto it_tail = std::lower_bound(progress.begin(), progress.end(), s1);
        if (it_tail == progress.begin()) {
            out.push_back(pts[0]);
            out.push_back(pts[1]);
            return;
        }
        const Pose2D p0 = interp_pose(s0);
        out.push_back({p0.x, p0.y});
        for (auto it = it_front; it < it_tail; ++it) {
            out.push_back(pts[static_cast<size_t>(it - progress.begin())]);
        }
        const Pose2D p1 = interp_pose(s1);
        out.push_back({p1.x, p1.y});
    }

    void trim_poses_from(double s0, std::vector<Pose2D>& out) const {
        out.clear();
        const size_t n = pts.size();
        if (n == 0) return;
        if (n == 1) {
            out.push_back({pts[0].x, pts[0].y, principal_value(unwrapped_h[0])});
            return;
        }
        const double lo = progress.front();
        const double hi = progress.back();
        s0 = std::clamp(s0, lo, hi);
        auto it = std::upper_bound(progress.begin(), progress.end(), s0);
        if (it == progress.end()) {
            out.push_back({pts[n - 2].x, pts[n - 2].y, principal_value(unwrapped_h[n - 2])});
            out.push_back({pts[n - 1].x, pts[n - 1].y, principal_value(unwrapped_h[n - 1])});
            return;
        }
        out.push_back(interp_pose(s0));
        for (; it != progress.end(); ++it) {
            const size_t idx = static_cast<size_t>(it - progress.begin());
            out.push_back({pts[idx].x, pts[idx].y, principal_value(unwrapped_h[idx])});
        }
    }
};

inline void append_edge_discrete_path(const NativeEdge& edge, std::vector<Pose2D>& out) {
    const size_t n = edge.baseline.pts.size();
    out.reserve(out.size() + n);
    for (size_t i = 0; i < n; ++i) {
        out.push_back({edge.baseline.pts[i].x, edge.baseline.pts[i].y, edge.baseline.headings[i]});
    }
}

inline SimEgoState make_ego_from_rear_axle(
    int64_t ts_us, double ra_x, double ra_y, double heading,
    double vx, double vy, double ax, double ay,
    double ang_v, double ang_a, double steer, double steer_rate,
    const ControllerParams& cp) noexcept {
    SimEgoState s{};
    s.timestamp_us = ts_us;
    s.ra_x = ra_x;
    s.ra_y = ra_y;
    s.heading = heading;
    const double ch = std::cos(heading);
    const double sh = std::sin(heading);
    s.cx = ra_x + cp.rear_axle_to_center * ch;
    s.cy = ra_y + cp.rear_axle_to_center * sh;
    s.vx = vx;
    s.vy = vy;
    s.ax = ax;
    s.ay = ay;
    s.angular_vel = ang_v;
    s.angular_accel = ang_a;
    s.steer_angle = steer;
    s.steer_rate = steer_rate;
    s.rear_axle_to_center = cp.rear_axle_to_center;
    s.box = OBB::make(s.cx, s.cy, heading, cp.veh_width, cp.veh_length);
    return s;
}

inline double idm_step_velocity(
    double v, double lead_progress, double lead_vel, double lead_len_rear,
    double tv, double min_gap, double headway, double amax, double dmax, double dt) noexcept {
    const double s_star = min_gap + v * headway + (v * (v - lead_vel)) / (2.0 * std::sqrt(amax * dmax));
    const double s_alpha = std::max(lead_progress - lead_len_rear, min_gap);
    const double r_v = v / tv;
    const double r_v4 = (r_v * r_v) * (r_v * r_v);
    const double r_s = s_star / s_alpha;
    const double v_dot = amax * (1.0 - r_v4 - r_s * r_s);
    const double clamped_a = std::min(std::max(-dmax, v_dot), amax);
    return v + dt * clamped_a;
}

// ============================================================================
// AgentsModifier (exact frame-0 spawning + special scenarios + pedestrians + cones)
// ============================================================================
struct InitialObj {
    ObjType type{ObjType::VEHICLE};
    bool is_modified{false};
    AgentBehavior behavior{AgentBehavior::DEFAULT};
    OBB box{};
    double height{1.777};
    double vx{0.0};
    double vy{0.0};
    int32_t track_id{0};
    int32_t tok_idx{-1};
    uint64_t track_key{0};  // unique numeric token id (replaces hex strings!)
    std::string track_token;
};

struct ActivePedestrian {
    Vec2 start_pt{};
    Vec2 end_pt{};
    double heading{0.0};
    double total_len{0.0};
    int32_t track_id{0};
    int32_t tok_idx{-1};
    uint64_t track_key{0};
    int iter_to_activate{0};  // 0 = not yet active
};

struct ActiveCone {
    OBB box{};
    int32_t track_id{0};
    int32_t tok_idx{-1};
    uint64_t track_key{0};
};

inline std::string format_hex16(uint64_t v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%16llx", static_cast<unsigned long long>(v));
    return std::string(buf);
}

// Build exact 2s constant-velocity flat-buffer corridor (matching agent_utils.get_agent_constant_velocity_flat_buffer)
inline FlatCorridor make_flat_buffer_corridor(const OBB& box, double vx, double vy, double seconds = 2.0) {
    FlatCorridor fc;
    if (vy == 0.0 && vx >= 0.0 && box.width > 0.0 && box.length > 0.0) {
        const double s_max = box.hl + seconds * vx;
        const double rect_l = s_max + box.hl;
        const double mid = 0.5 * (s_max - box.hl);
        const OBB ob = OBB::make(box.cx + mid * box.cos_h, box.cy + mid * box.sin_h, box.heading, box.width, rect_l);
        fc.build({}, box.hw, false, &ob);
        return fc;
    }
    const double bx = box.cx - box.hl * box.cos_h;
    const double by = box.cy - box.hl * box.sin_h;
    const double fx0 = box.cx + box.hl * box.cos_h;
    const double fy0 = box.cy + box.hl * box.sin_h;
    // Exact rotate_angle(StateSE2(vx, vy, heading), -heading)
    const double rvx = box.cos_h * vx - box.sin_h * vy;
    const double rvy = box.sin_h * vx + box.cos_h * vy;
    const double fx1 = fx0 + seconds * rvx;
    const double fy1 = fy0 + seconds * rvy;
    if (fx1 == fx0 && fy1 == fy0) {
        fc.build({{bx, by}, {fx0, fy0}}, box.hw, false, nullptr);
    } else {
        fc.build({{bx, by}, {fx0, fy0}, {fx1, fy1}}, box.hw, false, nullptr);
    }
    return fc;
}

inline std::vector<int32_t> extend_lane_dir(
    const NativeMap& map, int32_t lane_idx, double ego_progress, bool forward, double distance = 50.0) {
    const auto& l0 = map.edges[static_cast<size_t>(lane_idx)];
    double len_ext = forward ? (l0.baseline.total_length - ego_progress) : ego_progress;
    std::vector<int32_t> ext = {lane_idx};
    while (len_ext < distance) {
        const auto& cands = forward ? map.edges[static_cast<size_t>(ext.back())].outgoing
                                    : map.edges[static_cast<size_t>(ext.front())].incoming;
        std::vector<int32_t> sel;
        for (int32_t e : cands) {
            if (map.edges[static_cast<size_t>(e)].has_traffic_lights) break;
            sel.push_back(e);
        }
        if (sel.empty()) break;
        int32_t best_seg = sel[0];
        if (sel.size() > 1) {
            double best_c = std::abs(map.edges[static_cast<size_t>(best_seg)].baseline.curvature_at_0);
            for (size_t k = 1; k < sel.size(); ++k) {
                const double c = std::abs(map.edges[static_cast<size_t>(sel[k])].baseline.curvature_at_0);
                if (c < best_c) {
                    best_c = c;
                    best_seg = sel[k];
                }
            }
        }
        len_ext += map.edges[static_cast<size_t>(best_seg)].baseline.total_length;
        if (forward) ext.push_back(best_seg);
        else ext.insert(ext.begin(), best_seg);
    }
    return ext;
}

inline Polyline2D merge_lane_baselines(const NativeMap& map, const std::vector<int32_t>& lane_seq) {
    Polyline2D merged;
    for (int32_t eidx : lane_seq) {
        const auto& pts = map.edges[static_cast<size_t>(eidx)].baseline.pts;
        for (size_t i = 0; i < pts.size(); ++i) {
            if (!merged.pts.empty() && i == 0 &&
                merged.pts.back().x == pts[0].x && merged.pts.back().y == pts[0].y) {
                continue;
            }
            merged.pts.push_back(pts[i]);
        }
    }
    merged.finalize();
    return merged;
}

// ============================================================================
// LQR Tracker + Kinematic Bicycle Model (zero-allocation stack O(M) solver)
// ============================================================================
inline double interp_1d_sorted_vec(const double* xs, const double* ys, size_t n, double q) noexcept {
    if (n <= 1 || q <= xs[0]) return ys[0];
    if (q >= xs[n - 1]) return ys[n - 1];
    const double* it = std::upper_bound(xs, xs + n, q);
    const size_t hi = static_cast<size_t>(it - xs);
    const size_t lo = hi - 1;
    const double dx = xs[hi] - xs[lo];
    if (dx == 0.0) return ys[lo];
    const double t = (q - xs[lo]) / dx;
    return ys[lo] + t * (ys[hi] - ys[lo]);
}

// O(M) pentadiagonal LDLT for velocity fit: (dt^2 I + (jerk_penalty/dt^2) D2^T D2) v = dt * d
inline void solve_vel_pentadiag(
    const double* dxy_x, const double* dxy_y, const double* hdg, size_t m,
    double dt, double jerk_penalty, double* out_v) noexcept {
    if (m == 0) return;
    if (m == 1) {
        out_v[0] = (dxy_x[0] * std::cos(hdg[0]) + dxy_y[0] * std::sin(hdg[0])) / dt;
        return;
    }
    if (m == 2) {
        for (size_t i = 0; i < 2; ++i) {
            out_v[i] = (dxy_x[i] * std::cos(hdg[i]) + dxy_y[i] * std::sin(hdg[i])) / dt;
        }
        return;
    }
    double p_diag[256], l1[256], l2[256], y_fwd[256];
    std::vector<double> heap_buf;
    double *pd = p_diag, *pl1 = l1, *pl2 = l2, *py = y_fwd;
    if (m > 256) {
        heap_buf.resize(4 * m);
        pd = heap_buf.data();
        pl1 = pd + m;
        pl2 = pl1 + m;
        py = pl2 + m;
    }
    const double dt2 = dt * dt;
    const double w = jerk_penalty / dt2;
    const double w_neg2 = -2.0 * w;
    const double w_neg4 = -4.0 * w;
    const double w4 = 4.0 * w;
    const double w5 = 5.0 * w;
    const double w6 = 6.0 * w;

    for (size_t i = 0; i < m; ++i) {
        double diag = dt2;
        if (m == 3) diag += (i == 1 ? w4 : w);
        else if (m == 4) diag += ((i == 0 || i == 3) ? w : w5);
        else {
            if (i == 0 || i == m - 1) diag += w;
            else if (i == 1 || i == m - 2) diag += w5;
            else diag += w6;
        }
        double pi = diag;
        if (i >= 1) pi -= pl1[i - 1] * pl1[i - 1] * pd[i - 1];
        if (i >= 2) pi -= pl2[i - 2] * pl2[i - 2] * pd[i - 2];
        pd[i] = pi;
        const double inv_pi = 1.0 / pi;
        if (i + 1 < m) {
            double t1 = (i == 0 || i == m - 2) ? w_neg2 : w_neg4;
            if (i >= 1) t1 -= pl1[i - 1] * pl2[i - 1] * pd[i - 1];
            pl1[i] = t1 * inv_pi;
        }
        if (i + 2 < m) pl2[i] = w * inv_pi;

        const double di = dxy_x[i] * std::cos(hdg[i]) + dxy_y[i] * std::sin(hdg[i]);
        double yi = dt * di;
        if (i >= 1) yi -= pl1[i - 1] * py[i - 1];
        if (i >= 2) yi -= pl2[i - 2] * py[i - 2];
        py[i] = yi;
    }
    for (size_t i = m; i-- > 0;) {
        double vi = py[i] / pd[i];
        if (i + 1 < m) vi -= pl1[i] * out_v[i + 1];
        if (i + 2 < m) vi -= pl2[i] * out_v[i + 2];
        out_v[i] = vi;
    }
}

// O(M) tridiagonal LDLT for curvature fit: (diag((v*dt)^2) + icp e0 e0^T + (crp/dt^2) D1^T D1) k = v*dt*dhdg
inline void solve_curv_tridiag(
    const double* dhdg, const double* vel, size_t m,
    double dt, double crp, double icp, double* out_k) noexcept {
    if (m == 0) return;
    if (m == 1) {
        const double vdt = vel[0] * dt;
        out_k[0] = (vdt * dhdg[0]) / (vdt * vdt + icp);
        return;
    }
    double p_diag[256], l1[256], y_fwd[256];
    std::vector<double> heap_buf;
    double *pd = p_diag, *pl1 = l1, *py = y_fwd;
    if (m > 256) {
        heap_buf.resize(3 * m);
        pd = heap_buf.data();
        pl1 = pd + m;
        py = pl1 + m;
    }
    const double w = crp / (dt * dt);
    const double neg_w = -w;
    for (size_t i = 0; i < m; ++i) {
        const double vdt = vel[i] * dt;
        double diag = vdt * vdt + ((i == 0 || i == m - 1) ? w : 2.0 * w);
        if (i == 0) diag += icp;
        double pi = diag;
        if (i >= 1) pi -= pl1[i - 1] * pl1[i - 1] * pd[i - 1];
        pd[i] = pi;
        if (i + 1 < m) pl1[i] = neg_w / pi;
        double yi = vdt * dhdg[i];
        if (i >= 1) yi -= pl1[i - 1] * py[i - 1];
        py[i] = yi;
    }
    for (size_t i = m; i-- > 0;) {
        double ki = py[i] / pd[i];
        if (i + 1 < m) ki -= pl1[i] * out_k[i + 1];
        out_k[i] = ki;
    }
}

inline std::pair<double, double> lqr_track_step(
    const SimEgoState& cur_ego,
    const std::vector<PlannedTrajSample>& traj,
    const ControllerParams& cp) noexcept {
    // Unwrap trajectory headings once
    const size_t nt = traj.size();
    if (nt < 2 || !(cp.lqr_dt > 0.0) || !std::isfinite(cp.lqr_dt) || cp.lqr_dt > 9e12) return {0.0, 0.0};
    const int64_t dt_us_chk = static_cast<int64_t>(cp.lqr_dt * 1e6);
    if (dt_us_chk <= 0) return {0.0, 0.0};
    double t_traj[64], h_unw[64];
    std::vector<double> t_heap, h_heap;
    double *tt = t_traj, *hu = h_unw;
    if (nt > 64) {
        t_heap.resize(nt); h_heap.resize(nt);
        tt = t_heap.data(); hu = h_heap.data();
    }
    for (size_t i = 0; i < nt; ++i) {
        tt[i] = static_cast<double>(traj[i].t_us);
        if (i == 0) hu[0] = traj[0].heading;
        else {
            double dh = traj[i].heading - traj[i - 1].heading;
            while (dh > kPi) dh -= kTwoPi;
            while (dh < -kPi) dh += kTwoPi;
            hu[i] = hu[i - 1] + dh;
        }
    }

    auto sample_traj_pose = [&](int64_t t_us) noexcept -> Pose2D {
        const double td = static_cast<double>(t_us);
        if (nt == 1 || td <= tt[0]) return {traj[0].ra_x, traj[0].ra_y, principal_value(hu[0])};
        if (td >= tt[nt - 1]) return {traj.back().ra_x, traj.back().ra_y, principal_value(hu[nt - 1])};
        const double* it = std::upper_bound(tt, tt + nt, td);
        const size_t hi = static_cast<size_t>(it - tt);
        const size_t lo = hi - 1;
        const double s = (td - tt[lo]) / (tt[hi] - tt[lo]);
        return {
            traj[lo].ra_x + s * (traj[hi].ra_x - traj[lo].ra_x),
            traj[lo].ra_y + s * (traj[hi].ra_y - traj[lo].ra_y),
            principal_value(hu[lo] + s * (hu[hi] - hu[lo])),
        };
    };

    // Initial lateral error at cur_ego.timestamp_us
    const Pose2D ref0 = sample_traj_pose(cur_ego.timestamp_us);
    const double x_err = cur_ego.ra_x - ref0.x;
    const double y_err = cur_ego.ra_y - ref0.y;
    const double lat_err = -x_err * std::sin(ref0.heading) + y_err * std::cos(ref0.heading);
    const double hdg_err = angle_diff(cur_ego.heading, ref0.heading);
    const double init_v = cur_ego.vx;

    // Resample reference trajectory at lqr_dt
    const int64_t t0_us = traj.front().t_us;
    const int64_t t1_us = traj.back().t_us;
    const int64_t dt_us = static_cast<int64_t>(cp.lqr_dt * 1e6);
    double times_s[256], px[256], py[256], ph[256];
    double dxy_x[256], dxy_y[256], dhdg[256], vel[256], curv[256];
    std::vector<double> r_heap;
    size_t n_pts = 0;
    for (int64_t t = t0_us; t < t1_us; t += dt_us) ++n_pts;
    if (n_pts > 0 && t0_us + static_cast<int64_t>(n_pts) * dt_us <= t1_us) ++n_pts;
    if (n_pts < 2) return {0.0, 0.0};

    double *rts = times_s, *rpx = px, *rpy = py, *rph = ph;
    double *rdx = dxy_x, *rdy = dxy_y, *rdh = dhdg, *rv = vel, *rk = curv;
    if (n_pts > 256) {
        r_heap.resize(9 * n_pts);
        rts = r_heap.data();
        rpx = rts + n_pts; rpy = rpx + n_pts; rph = rpy + n_pts;
        rdx = rph + n_pts; rdy = rdx + n_pts; rdh = rdy + n_pts;
        rv = rdh + n_pts; rk = rv + n_pts;
    }
    for (size_t i = 0; i < n_pts; ++i) {
        const int64_t t = t0_us + static_cast<int64_t>(i) * dt_us;
        rts[i] = static_cast<double>(t - t0_us) * 1e-6;
        const Pose2D p = sample_traj_pose(t);
        rpx[i] = p.x; rpy[i] = p.y; rph[i] = p.heading;
    }
    const size_t m = n_pts - 1;
    for (size_t i = 0; i < m; ++i) {
        rdx[i] = rpx[i + 1] - rpx[i];
        rdy[i] = rpy[i + 1] - rpy[i];
        rdh[i] = angle_diff(rph[i + 1], rph[i]);
    }
    solve_vel_pentadiag(rdx, rdy, rph, m, cp.lqr_dt, cp.jerk_penalty, rv);
    solve_curv_tridiag(rdh, rv, m, cp.lqr_dt, cp.curvature_rate_penalty, cp.init_curvature_penalty, rk);

    const double cur_t_s = static_cast<double>(cur_ego.timestamp_us - t0_us) * 1e-6;
    const double ref_t = cur_t_s + static_cast<double>(cp.tracking_horizon) * cp.lqr_dt;
    const double ref_v = interp_1d_sorted_vec(rts, rv, m, ref_t);

    if (ref_v <= cp.stopping_velocity && init_v <= cp.stopping_velocity) {
        return {-cp.stopping_kp * (init_v - ref_v), 0.0};
    }

    // Longitudinal 1-step LQR
    const double b_lon = static_cast<double>(cp.tracking_horizon) * cp.lqr_dt;
    const double accel_cmd = -(b_lon * cp.q_lon * (init_v - ref_v)) / (b_lon * b_lon * cp.q_lon + cp.r_lon);

    // Lateral 1-step LTV LQR
    double A[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    double B[3] = {0.0, 0.0, 0.0};
    double g[3] = {0.0, 0.0, 0.0};
    const double dt = cp.lqr_dt;
    const double inv_wb = 1.0 / cp.wheel_base;
    for (int k = 0; k < cp.tracking_horizon; ++k) {
        const double vk = init_v + static_cast<double>(k) * dt * accel_cmd;
        const double kk = interp_1d_sorted_vec(rts, rk, m, cur_t_s + static_cast<double>(k) * dt);
        const double vdt = vk * dt;
        const double vdt_wb = vdt * inv_wb;
        // Row 0 of A += vdt * Row 1 of A; Row 1 of A += vdt_wb * Row 2 of A
        for (int c = 0; c < 3; ++c) {
            A[0][c] += vdt * A[1][c];
            A[1][c] += vdt_wb * A[2][c];
        }
        B[0] += vdt * B[1];
        B[1] += vdt_wb * B[2];
        B[2] += dt;
        g[0] += vdt * g[1];
        g[1] += vdt_wb * g[2] - vdt * kk;
    }
    const double x0[3] = {lat_err, hdg_err, cur_ego.steer_angle};
    double err[3];
    for (int r = 0; r < 3; ++r) {
        err[r] = A[r][0] * x0[0] + A[r][1] * x0[1] + A[r][2] * x0[2] + g[r];
    }
    err[1] = principal_value(err[1]);
    err[2] = principal_value(err[2]);
    const double num = B[0] * cp.q_lat[0] * err[0] + B[1] * cp.q_lat[1] * err[1] + B[2] * cp.q_lat[2] * err[2];
    const double den = B[0] * B[0] * cp.q_lat[0] + B[1] * B[1] * cp.q_lat[1] + B[2] * B[2] * cp.q_lat[2] + cp.r_lat;
    const double steer_rate_cmd = -num / den;
    return {accel_cmd, steer_rate_cmd};
}

// Exact KinematicBicycleModel.propagate_state (matching nuplan-devkitX algo_exact_sim.cpp:2693-2754)
inline SimEgoState bicycle_step(
    const SimEgoState& cur, double ideal_ax, double ideal_sr,
    int64_t next_t_us, double dt, const ControllerParams& cp) noexcept {
    const double sa = cur.steer_angle;
    const double accel = cur.ax;
    const double vx = cur.vx;
    const double h = cur.heading;
    const double r = cp.rear_axle_to_center;
    const double wb = cp.wheel_base;

    const double ideal_sa = dt * ideal_sr + sa;
    const double upd_ax = dt / (dt + cp.accel_time_constant) * (ideal_ax - accel) + accel;
    const double upd_sa = dt / (dt + cp.steering_angle_time_constant) * (ideal_sa - sa) + sa;
    const double upd_sr = (upd_sa - sa) / dt;

    double x_dot = vx * std::cos(h);
    double y_dot = vx * std::sin(h);
    const double tan_sa = (sa == 0.0 && wb != 0.0) ? sa : std::tan(sa);
    const double yaw_dot = vx * tan_sa / wb;
    if (yaw_dot == 0.0) {
        x_dot = (x_dot + r) + (-r);
        y_dot = (y_dot + 0.0) + (-0.0);
    } else {
        const double yd_c = std::cos(yaw_dot);
        const double yd_s = std::sin(yaw_dot);
        x_dot = (x_dot + r * yd_c) + (-r) * yd_c;
        y_dot = (y_dot + r * yd_s) + (-r) * yd_s;
    }

    const double next_x = cur.ra_x + x_dot * dt;
    const double next_y = cur.ra_y + y_dot * dt;
    const double next_h = principal_value(h + yaw_dot * dt);
    const double next_vx = vx + upd_ax * dt;
    double nsa = sa + upd_sr * dt;
    if (nsa < -cp.max_steering_angle) nsa = -cp.max_steering_angle;
    if (nsa > cp.max_steering_angle) nsa = cp.max_steering_angle;
    const double tan_nsa = (nsa == 0.0 && wb != 0.0) ? nsa : std::tan(nsa);
    const double next_ang_v = next_vx * tan_nsa / wb;
    const double ang_a = (next_ang_v - cur.angular_vel) / dt;

    return make_ego_from_rear_axle(
        next_t_us, next_x, next_y, next_h,
        next_vx, 0.0, upd_ax, 0.0,
        next_ang_v, ang_a, nsa, upd_sr, cp);
}

// ============================================================================
// IDM Agent state inside IDMAgentManager
// ============================================================================
struct NativeIdmAgent {
    int32_t track_id{0};
    int32_t tok_idx{-1};
    uint64_t track_key{0};
    AgentBehavior behavior{AgentBehavior::DEFAULT};
    bool is_stopped{false};
    bool active{true};
    double width{0.0};
    double length{0.0};
    double height{0.0};
    double half_w{0.0};
    double half_l{0.0};

    double progress{0.0};
    double velocity{0.0};
    double target_velocity{10.0};
    double min_gap{1.0};
    double headway{1.5};
    double accel_max{1.0};
    double decel_max{2.0};
    double min_path_len{20.0};

    std::deque<int32_t> route;  // max_route_len = 5
    InterpPath path;
    IndexedPathCorridor path_corr;  // precomputed ONCE per path update!
    int32_t last_lane{-1};

    OBB cur_box{};
    FlatCorridor proj_fp;  // current occupancy geometry!

    void rebuild_path_corr() {
        path_corr.build(path.pts, path.progress, half_w);
    }

    Pose2D current_pose() const noexcept {
        if (is_stopped) return {cur_box.cx, cur_box.cy, cur_box.heading};
        const double bp = std::clamp(progress, path.start_p(), path.end_p());
        return path.interp_pose(bp);
    }

    void update_box_and_fp(std::vector<Vec2>& /*tmp_pts*/) {
        if (is_stopped) {
            proj_fp.build({}, half_w, false, &cur_box);
            return;
        }
        const double bp = std::clamp(progress, path.start_p(), path.end_p());
        const Pose2D p = path.interp_pose(bp);
        cur_box = OBB::make(p.x, p.y, p.heading, width, length);
        const double sp = std::clamp(progress - half_l, path.start_p(), path.end_p());
        const double ep = std::clamp(progress + half_l + velocity * headway, path.start_p(), path.end_p());
        path_corr.build_flat_slice_into(sp, ep, path.pts, path.progress, &cur_box, proj_fp);
    }

    void plan_route(
        const NativeMap& map,
        const std::unordered_set<int64_t>& green_lcs,
        const std::unordered_set<int64_t>& red_lcs) {
        while ((path.end_p() - progress) < min_path_len + target_velocity * headway) {
            const int32_t end_seg = route.back();
            const auto& out_edges = map.edges[static_cast<size_t>(end_seg)].outgoing;
            if (out_edges.empty()) break;
            int32_t selected[32];
            int n_sel = 0;
            for (int32_t eidx : out_edges) {
                const auto& edge = map.edges[static_cast<size_t>(eidx)];
                if (edge.has_traffic_lights) {
                    if (green_lcs.count(edge.fid) && n_sel < 32) selected[n_sel++] = eidx;
                } else {
                    if (!red_lcs.count(edge.fid) && n_sel < 32) selected[n_sel++] = eidx;
                }
            }
            if (n_sel == 0) break;
            int32_t new_seg = selected[0];
            if (n_sel > 1) {
                double best_c = std::abs(map.edges[static_cast<size_t>(new_seg)].baseline.curvature_at_0);
                for (int k = 1; k < n_sel; ++k) {
                    const double c = std::abs(map.edges[static_cast<size_t>(selected[k])].baseline.curvature_at_0);
                    if (c < best_c) {
                        best_c = c;
                        new_seg = selected[k];
                    }
                }
            }
            if (route.size() >= 5) route.pop_front();
            route.push_back(new_seg);

            std::vector<Pose2D> combined;
            path.trim_poses_from(progress, combined);
            append_edge_discrete_path(map.edges[static_cast<size_t>(new_seg)], combined);
            path = InterpPath::from_se2_dedup(combined);
            rebuild_path_corr();
            progress = 0.0;
        }
    }
};

// ============================================================================
// IDMMobilPlanner native state
// ============================================================================
struct PlannerOccItem {
    int32_t obs_idx{-1};  // index into filtered_obs; -1 = red light, -2 = false_vehicle
    int32_t lc_eidx{-1};  // NativeMap edge index when is_red_light == true
    bool is_poly{false};
    OBB box{};
    const Polygon2D* poly{nullptr};
    double vel_mag{0.0};
    double heading{0.0};
    bool is_agent{true};
    bool is_red_light{false};
    int32_t track_id{-1};
};

struct LeadRes {
    double progress{0.0};
    double velocity{0.0};
    double length_rear{0.0};
};

struct NativeMobilPlanner {
    const NativeMap& map;
    const PlannerParams& pp;
    const ControllerParams& cp;

    double target_velocity{10.0};
    double planned_horizon{8.0};
    bool initialized{false};
    bool false_vehicle{false};

    Pose2D mission_goal{};
    bool has_mission_goal{false};

    std::vector<int32_t> route_rbs;
    std::unordered_set<int32_t> route_rb_set;
    std::vector<int32_t> route_edges;
    std::unordered_set<int32_t> candidate_edge_set;
    std::unordered_map<int32_t, std::vector<int>> dist_to_route_by_rb;

    InterpPath ego_path;
    IndexedPathCorridor ego_path_corr;
    int32_t objective_lane{-1};
    int32_t last_starting_edge{-1};
    uint64_t next_path_id{1};

    // Cached adjacent lane paths: lane_idx -> (InterpPath, incoming_len, IndexedPathCorridor)
    struct AdjPathEntry {
        InterpPath path;
        double inc_len{0.0};
        IndexedPathCorridor corr;
    };
    std::unordered_map<int32_t, AdjPathEntry> adj_path_cache;

    // Exact static-polygon vs immutable-path intersection cache: (path_id, lc_eidx) -> hit/near segment intervals!
    struct PathPolyCacheEntry {
        bool any_near{false};
        double near_s_min{0.0};
        double near_s_max{0.0};
        std::vector<uint32_t> hit_segs;   // segment i where flat seg_obb[i] or join_disk[i+1] hits poly!
        std::vector<uint32_t> near_segs;  // segment i where padded seg AABB overlaps poly.aabb!
    };
    mutable std::unordered_map<uint64_t, PathPolyCacheEntry> path_poly_cache;

    // Hoisted per-step scratch buffers (zero per-step malloc/free across threads)
    std::vector<SimObsObject> scratch_filtered_obs;
    std::vector<int32_t> scratch_red_lc_edges;
    std::unordered_set<int32_t> scratch_red_lc_set;
    std::vector<int32_t> scratch_non_route_red;
    std::unordered_set<int32_t> scratch_rem_set;
    std::vector<PlannerOccItem> scratch_occ_items;

    NativeMobilPlanner(const NativeMap& m, const PlannerParams& p, const ControllerParams& c)
        : map(m), pp(p), cp(c),
          target_velocity(p.target_velocity),
          planned_horizon(static_cast<double>(p.planned_trajectory_samples) * p.planned_trajectory_sample_interval) {}

    void initialize_route_plan(const std::vector<int32_t>& rb_indices, bool has_goal, Pose2D goal_pose) {
        has_mission_goal = has_goal;
        mission_goal = goal_pose;
        route_rbs = rb_indices;
        route_rb_set.clear();
        for (int32_t r : route_rbs) route_rb_set.insert(r);
        candidate_edge_set.clear();
        dist_to_route_by_rb.clear();
        route_edges.clear();

        for (int32_t rb_idx : route_rbs) {
            if (rb_idx < 0) continue;
            const auto& rb = map.roadblocks[static_cast<size_t>(rb_idx)];
            const auto& block_edges = rb.is_connector ? rb.interior_edges : rb.interior_edges_sorted;
            std::vector<int> lanes_on_route;
            lanes_on_route.reserve(block_edges.size());
            for (int32_t eidx : block_edges) {
                candidate_edge_set.insert(eidx);
                route_edges.push_back(eidx);
                bool leads = false;
                for (int32_t out : map.edges[static_cast<size_t>(eidx)].outgoing) {
                    if (route_rb_set.count(map.edges[static_cast<size_t>(out)].parent_rb)) {
                        leads = true;
                        break;
                    }
                }
                if (leads) {
                    lanes_on_route.push_back(1);
                } else if (rb_idx == route_rbs.back() &&
                           (!has_mission_goal || map.edges[static_cast<size_t>(eidx)].polygon.contains(mission_goal.x, mission_goal.y))) {
                    lanes_on_route.push_back(1);
                } else {
                    lanes_on_route.push_back(0);
                }
            }
            if (rb.is_connector) continue;
            int min_on = -1, max_on = -1;
            for (int i = 0; i < static_cast<int>(lanes_on_route.size()); ++i) {
                if (lanes_on_route[static_cast<size_t>(i)] != 0) {
                    if (min_on < 0) min_on = i;
                    max_on = i;
                }
            }
            if (min_on >= 0) {
                std::vector<int> dists(lanes_on_route.size(), 0);
                for (int i = 0; i < static_cast<int>(lanes_on_route.size()); ++i) {
                    if (i < min_on) dists[static_cast<size_t>(i)] = min_on - i;
                    else if (i > max_on) dists[static_cast<size_t>(i)] = i - max_on;
                    else dists[static_cast<size_t>(i)] = 0;
                }
                dist_to_route_by_rb[rb_idx] = std::move(dists);
            } else {
                dist_to_route_by_rb[rb_idx] = std::move(lanes_on_route);
            }
        }

        // Backward propagate route info for roadblocks where all distances are 0
        for (size_t k = route_rbs.size(); k-- > 1;) {
            const int32_t rb_idx = route_rbs[k - 1];
            auto it = dist_to_route_by_rb.find(rb_idx);
            if (it == dist_to_route_by_rb.end()) continue;
            bool all_zero = true;
            for (int v : it->second) if (v != 0) { all_zero = false; break; }
            if (!all_zero) continue;
            const auto& rb = map.roadblocks[static_cast<size_t>(rb_idx)];
            const auto& block_edges = rb.is_connector ? rb.interior_edges : rb.interior_edges_sorted;
            for (int32_t eidx : block_edges) {
                const auto& lane = map.edges[static_cast<size_t>(eidx)];
                int best_d = -1;
                for (int32_t out_lc : lane.outgoing) {
                    const auto& lc = map.edges[static_cast<size_t>(out_lc)];
                    if (lc.outgoing.empty()) continue;
                    const int32_t nxt_lane_idx = lc.outgoing[0];
                    const auto& nxt_lane = map.edges[static_cast<size_t>(nxt_lane_idx)];
                    int d_val = 0;
                    auto it_n = dist_to_route_by_rb.find(nxt_lane.parent_rb);
                    if (it_n != dist_to_route_by_rb.end() && nxt_lane.lane_index >= 1 &&
                        static_cast<size_t>(nxt_lane.lane_index - 1) < it_n->second.size()) {
                        d_val = it_n->second[static_cast<size_t>(nxt_lane.lane_index - 1)];
                    }
                    if (best_d < 0 || d_val < best_d) best_d = d_val;
                }
                if (best_d >= 0 && lane.lane_index >= 1 &&
                    static_cast<size_t>(lane.lane_index - 1) < it->second.size()) {
                    it->second[static_cast<size_t>(lane.lane_index - 1)] = best_d;
                }
            }
        }
    }

    int32_t get_starting_edge(const OBB& ego_box) {
        if (last_starting_edge >= 0 &&
            map.edges[static_cast<size_t>(last_starting_edge)].polygon.contains(ego_box.cx, ego_box.cy)) {
            return last_starting_edge;
        }
        for (int32_t eidx : route_edges) {
            if (map.edges[static_cast<size_t>(eidx)].polygon.contains(ego_box.cx, ego_box.cy)) {
                last_starting_edge = eidx;
                return eidx;
            }
        }
        int32_t best = -1;
        double best_d = std::numeric_limits<double>::infinity();
        for (int32_t eidx : route_edges) {
            const double d = map.edges[static_cast<size_t>(eidx)].polygon.distance_to_obb(ego_box);
            if (d < best_d) {
                best_d = d;
                best = eidx;
            }
        }
        last_starting_edge = best;
        return best;
    }

    std::vector<int32_t> plan_bfs(const OBB& ego_box) {
        const int32_t start_e = get_starting_edge(ego_box);
        if (start_e < 0 || route_rbs.empty()) return {};
        const int offset = (route_rbs.size() > 1 && map.edges[static_cast<size_t>(start_e)].parent_rb == route_rbs[1]) ? 1 : 0;
        const int target_depth = static_cast<int>(route_rbs.size()) - offset;
        return bfs_to_roadblock(map, start_e, candidate_edge_set, route_rbs.back(), target_depth).first;
    }

    void initialize_ego_path(const SimEgoState& ego) {
        auto rp = plan_bfs(ego.box);
        if (rp.empty()) {
            initialized = true;
            return;
        }
        const double ego_spd = ego.speed();
        const auto& e0 = map.edges[static_cast<size_t>(rp[0])];
        const double sl = (e0.has_speed_limit && e0.speed_limit_mps > 0.0) ? e0.speed_limit_mps : target_velocity;
        target_velocity = (sl > ego_spd) ? sl : ego_spd;
        std::vector<Pose2D> dpath;
        for (int32_t eidx : rp) append_edge_discrete_path(map.edges[static_cast<size_t>(eidx)], dpath);
        ego_path = InterpPath::from_se2_dedup(dpath);
        ego_path.path_id = next_path_id++;
        ego_path_corr.build(ego_path.pts, ego_path.progress, 0.5 * cp.veh_width);
        objective_lane = rp[0];
        initialized = true;
    }

    const AdjPathEntry& get_adj_lane_path(int32_t adj_lane_idx) {
        auto it = adj_path_cache.find(adj_lane_idx);
        if (it != adj_path_cache.end()) return it->second;
        const auto& lane = map.edges[static_cast<size_t>(adj_lane_idx)];
        const int32_t inc_idx = lane.incoming.empty() ? adj_lane_idx : lane.incoming[0];
        const int offset = (route_rbs.size() > 1 && lane.parent_rb == route_rbs[1]) ? 1 : 0;
        const int target_depth = static_cast<int>(route_rbs.size()) - offset;
        auto rp = bfs_to_roadblock(map, inc_idx, candidate_edge_set, route_rbs.back(), target_depth).first;
        std::vector<Pose2D> dpath;
        for (int32_t eidx : rp) append_edge_discrete_path(map.edges[static_cast<size_t>(eidx)], dpath);
        const double inc_len = lane.incoming.empty() ? 0.0 : map.edges[static_cast<size_t>(inc_idx)].baseline.total_length;
        AdjPathEntry entry{};
        entry.path = InterpPath::from_se2_all(dpath);
        entry.path.path_id = next_path_id++;
        entry.inc_len = inc_len;
        entry.corr.build(entry.path.pts, entry.path.progress, 0.5 * cp.veh_width);
        auto [ins_it, _] = adj_path_cache.emplace(adj_lane_idx, std::move(entry));
        return ins_it->second;
    }

    // Exact cached corridor-vs-static-polygon hit test on immutable InterpPath (zero approximation!).
    bool cached_path_corridor_hits_poly(
        const InterpPath& path,
        double start_p,
        double end_p,
        double hw,
        int32_t lc_eidx,
        const Polygon2D& poly,
        std::vector<Vec2>& sub_pts) const {
        if (path.path_id == 0 || lc_eidx < 0 || path.pts.size() < 2) {
            path.trim_xy(start_p, end_p, sub_pts);
            return corridor_pts_intersects_poly(sub_pts, hw, true, poly);
        }
        const uint64_t key = (path.path_id << 24) ^ static_cast<uint64_t>(static_cast<uint32_t>(lc_eidx));
        auto it = path_poly_cache.find(key);
        if (it == path_poly_cache.end()) {
            PathPolyCacheEntry entry{};
            const double pad = hw * 1.4142135623730951 + 1e-6;
            const double tx0 = poly.aabb.x0 - pad;
            const double tx1 = poly.aabb.x1 + pad;
            const double ty0 = poly.aabb.y0 - pad;
            const double ty1 = poly.aabb.y1 + pad;
            const size_t n = path.pts.size();
            double s_min = std::numeric_limits<double>::infinity();
            double s_max = -std::numeric_limits<double>::infinity();
            for (size_t i = 0; i + 1 < n; ++i) {
                const double x0 = path.pts[i].x, y0 = path.pts[i].y;
                const double x1 = path.pts[i + 1].x, y1 = path.pts[i + 1].y;
                if ((x0 < tx0 && x1 < tx0) || (x0 > tx1 && x1 > tx1) ||
                    (y0 < ty0 && y1 < ty0) || (y0 > ty1 && y1 > ty1)) {
                    continue;
                }
                const double dx = x1 - x0;
                const double dy = y1 - y0;
                const double seg_len = std::hypot(dx, dy);
                if (seg_len <= 1e-12) continue;
                const double inv_l = 1.0 / seg_len;
                const double ux = dx * inv_l;
                const double uy = dy * inv_l;
                const double mx = 0.5 * (x0 + x1);
                const double my = 0.5 * (y0 + y1);
                // Conservative square-capped segment OBB (extends hw on BOTH ends) + join disk:
                // if even THIS does not intersect poly, this segment can NEVER hit poly for any [start_p, end_p]!
                const OBB sq_obb = OBB::make_dir(mx, my, ux, uy, 2.0 * hw, seg_len + 2.0 * hw);
                const bool near_hit = poly.intersects_obb(sq_obb) || poly.disk_intersects(x1, y1, hw);
                if (!near_hit) continue;
                entry.any_near = true;
                entry.near_segs.push_back(static_cast<uint32_t>(i));
                if (path.progress[i] < s_min) s_min = path.progress[i];
                if (path.progress[i + 1] > s_max) s_max = path.progress[i + 1];
                const OBB flat_obb = OBB::make_dir(mx, my, ux, uy, 2.0 * hw, seg_len);
                if (poly.intersects_obb(flat_obb)) {
                    entry.hit_segs.push_back(static_cast<uint32_t>(i));
                }
            }
            if (entry.any_near) {
                entry.near_s_min = s_min;
                entry.near_s_max = s_max;
            }
            it = path_poly_cache.emplace(key, std::move(entry)).first;
        }
        const auto& ce = it->second;
        if (!ce.any_near) return false;
        // Quick outer progress reject (generous square-cap margin)
        const double cap_margin = hw * 1.42 + 1e-6;
        if (end_p + cap_margin < ce.near_s_min || start_p - cap_margin > ce.near_s_max) return false;
        // Fast guaranteed hit: any precomputed hitting segment strictly enclosed in [start_p, end_p]
        if (!ce.hit_segs.empty()) {
            // Binary search first hit_seg whose progress[seg] >= start_p
            auto hit_it = std::lower_bound(
                ce.hit_segs.begin(), ce.hit_segs.end(), start_p,
                [&](uint32_t seg_i, double sp) { return path.progress[seg_i] < sp; });
            if (hit_it != ce.hit_segs.end() && path.progress[*hit_it + 1] <= end_p) {
                return true;
            }
        }
        // Exact boundary evaluation ONLY on the tiny window overlapping [near_s_min - cap_margin, near_s_max + cap_margin]!
        // Wait: preserve exact square end-caps at start_p and end_p by calling corridor_pts_intersects_poly on full trimmed sub_pts
        // ONLY when start_p or end_p is within cap_margin of a near segment (otherwise interior segments already checked!).
        const double lo = std::max(start_p, ce.near_s_min - cap_margin);
        const double hi = std::min(end_p, ce.near_s_max + cap_margin);
        if (hi < lo) return false;
        // Exact square_caps flags only apply at actual start_p / end_p!
        const bool cap_s = (lo == start_p);
        const bool cap_e = (hi == end_p);
        path.trim_xy(lo, hi, sub_pts);
        if (cap_s && cap_e) return corridor_pts_intersects_poly(sub_pts, hw, true, poly);
        // Handle asymmetric cap cleanly on the tiny sub_pts (typically 5-20 pts)
        const size_t sn = sub_pts.size();
        if (sn < 2) return false;
        size_t last_valid_i = sn;
        for (size_t k = sn - 1; k-- > 0;) {
            if (std::hypot(sub_pts[k + 1].x - sub_pts[k].x, sub_pts[k + 1].y - sub_pts[k].y) > 1e-12) {
                last_valid_i = k;
                break;
            }
        }
        const double pad = hw * 1.4142135623730951 + 1e-9;
        const double tx0 = poly.aabb.x0 - pad, tx1 = poly.aabb.x1 + pad;
        const double ty0 = poly.aabb.y0 - pad, ty1 = poly.aabb.y1 + pad;
        bool has_prev = false;
        double prev_ux = 0.0, prev_uy = 0.0;
        for (size_t i = 0; i + 1 < sn; ++i) {
            const double x0 = sub_pts[i].x, y0 = sub_pts[i].y;
            const double x1 = sub_pts[i + 1].x, y1 = sub_pts[i + 1].y;
            const double dx = x1 - x0, dy = y1 - y0;
            const double sl = std::hypot(dx, dy);
            if (sl <= 1e-12) continue;
            const double il = 1.0 / sl;
            const double ux = dx * il, uy = dy * il;
            if (!((x0 < tx0 && x1 < tx0) || (x0 > tx1 && x1 > tx1) ||
                  (y0 < ty0 && y1 < ty0) || (y0 > ty1 && y1 > ty1))) {
                const double es = (cap_s && !has_prev) ? hw : 0.0;
                const double ee = (cap_e && i == last_valid_i) ? hw : 0.0;
                const double fl = sl + es + ee;
                const double sh = 0.5 * (ee - es);
                if (poly.intersects_obb(OBB::make_dir(0.5 * (x0 + x1) + sh * ux, 0.5 * (y0 + y1) + sh * uy, ux, uy, 2.0 * hw, fl))) {
                    return true;
                }
                if (has_prev) {
                    const double cr = prev_ux * uy - prev_uy * ux;
                    const double dp = prev_ux * ux + prev_uy * uy;
                    if (std::abs(cr) > 1e-6 || dp < 0.0) {
                        const JoinWedge w{x0, y0, prev_ux, prev_uy, ux, uy};
                        if (poly.wedge_intersects(w, hw)) return true;
                    }
                }
            }
            prev_ux = ux;
            prev_uy = uy;
            has_prev = true;
        }
        return false;
    }

    LeadRes query_leading_object(
        const InterpPath& path,
        const IndexedPathCorridor& path_corr,
        double ego_prog,
        const OBB& ego_box,
        const std::vector<PlannerOccItem>& occ_items,
        std::vector<Vec2>& tmp_pts) const {
        if (occ_items.empty()) {
            return {path.end_p() - ego_prog, 0.0, ego_box.hl};
        }
        const double start_p = std::clamp(ego_prog, path.start_p(), path.end_p());
        const double end_p = std::clamp(ego_prog + std::abs(target_velocity) * planned_horizon, path.start_p(), path.end_p());
        const double hw = ego_box.hw;

        // Zero-alloc O(log M) square-capped slice view on precomputed IndexedPathCorridor!
        const auto sv = path_corr.make_square_slice_view(start_p, end_p, path.pts, path.progress);
        AABB ca = ego_box.aabb;
        ca.expand(sv.aabb);

        double best_d = std::numeric_limits<double>::infinity();
        const PlannerOccItem* best_item = nullptr;
        struct OccCand {
            size_t idx;
            double d2;
        };
        OccCand stack_cands[128];
        std::vector<OccCand> heap_cands;
        OccCand* cands = stack_cands;
        size_t n_cands = 0;
        if (occ_items.size() > 128) {
            heap_cands.resize(occ_items.size());
            cands = heap_cands.data();
        }
        for (size_t i = 0; i < occ_items.size(); ++i) {
            const auto& item = occ_items[i];
            const AABB& ia = item.is_poly ? item.poly->aabb : item.box.aabb;
            if (!ca.overlaps(ia)) continue;
            cands[n_cands++] = {i, ego_box.aabb.min_dist_sq(ia)};
        }
        if (n_cands > 1) {
            std::stable_sort(cands, cands + n_cands, [](const OccCand& a, const OccCand& b) {
                const bool an = std::isnan(a.d2), bn = std::isnan(b.d2);
                if (an != bn) return !an;
                return a.d2 < b.d2;
            });
        }
        for (size_t ci = 0; ci < n_cands; ++ci) {
            if (cands[ci].d2 >= best_d * best_d) break;
            const auto& item = occ_items[cands[ci].idx];
            bool hit = false;
            if (item.is_poly) {
                hit = item.poly->intersects_obb(ego_box) ||
                      cached_path_corridor_hits_poly(path, start_p, end_p, hw, item.lc_eidx, *item.poly, tmp_pts);
            } else {
                hit = obb_intersects(ego_box, item.box) || sv.intersects_obb(item.box);
            }
            if (!hit) continue;
            const double d = item.is_poly
                ? item.poly->distance_to_obb_bounded(ego_box, best_d * best_d)
                : obb_distance(ego_box, item.box);
            if (d < best_d) {
                best_d = d;
                best_item = &item;
                if (best_d == 0.0) break;
            }
        }
        if (!best_item) {
            return {path.end_p() - ego_prog, 0.0, ego_box.hl};
        }
        if (best_item->is_red_light || !best_item->is_agent) {
            return {best_d, 0.0, 0.0};
        }
        const double rel_h = angle_diff(best_item->heading, ego_box.heading);
        return {best_d, best_item->vel_mag * std::cos(rel_h), 0.0};
    }

    // Exact _get_follower_agent_raw
    bool query_follower_agent(
        const OBB& ego_box,
        const std::vector<SimObsObject>& filtered_obs,
        double& out_dist,
        double& out_proj_vel,
        uint64_t& out_track_key,
        double& out_raw_vel) const {
        double best_d = std::numeric_limits<double>::infinity();
        const SimObsObject* best_obs = nullptr;
        for (const auto& obs : filtered_obs) {
            if (!obs.is_agent) continue;
            // Forward 3s square-capped constant velocity OBB
            const EgoExpandedGeom cv = EgoExpandedGeom::build(
                obs.box.cx, obs.box.cy, obs.box.heading, obs.box.width, obs.box.length, obs.vx, obs.vy, 3.0);
            if (!cv.intersects_obb(ego_box)) continue;
            const double d = obb_distance(obs.box, ego_box);
            if (d < best_d) {
                best_d = d;
                best_obs = &obs;
            }
        }
        if (!best_obs) return false;
        out_dist = best_d;
        const double rel_h = angle_diff(best_obs->box.heading, ego_box.heading);
        out_proj_vel = best_obs->speed * std::cos(rel_h);
        out_track_key = best_obs->track_key;
        out_raw_vel = best_obs->speed;
        return true;
    }

    bool initialize_lane_change(
        const Pose2D& desired_center,
        const SimEgoState& cur_ego,
        double cur_idm_prog,
        const std::vector<PlannerOccItem>& occ_items,
        std::vector<Vec2>& tmp_pts) {
        const OBB des_box = OBB::make(desired_center.x, desired_center.y, desired_center.heading, cp.veh_width, cp.veh_length);
        auto rp = plan_bfs(des_box);
        if (rp.empty()) return false;
        const double ego_spd = cur_ego.speed();
        const auto& e0 = map.edges[static_cast<size_t>(rp[0])];
        const double sl = (e0.has_speed_limit && e0.speed_limit_mps > 0.0) ? e0.speed_limit_mps : target_velocity;
        target_velocity = (sl > ego_spd) ? sl : ego_spd;

        const double sgn = (cur_ego.cx > desired_center.x) ? 1.0 : ((cur_ego.cx < desired_center.x) ? -1.0 : 0.0);
        const double des_px = desired_center.x - 0.5 * sgn;
        const double des_py = desired_center.y;

        const double thresh_t = 0.5;
        const double sm_prog = std::min(ego_path.end_p(), cur_idm_prog + cur_ego.vx * thresh_t);
        const Pose2D sm_pt = ego_path.interp_pose(sm_prog);
        const double sm_angle = principal_value(std::atan2(des_py - sm_pt.y, des_px - sm_pt.x));
        const double sm_p = cur_ego.vx * thresh_t;
        const double des_p = std::hypot(desired_center.x - sm_pt.x, desired_center.y - sm_pt.y) + sm_p;

        InterpPath lc_path;
        lc_path.finalize_from_progress_poses(
            {{cur_ego.cx, cur_ego.cy, cur_ego.heading}, {sm_pt.x, sm_pt.y, sm_angle}, {des_px, des_py, desired_center.heading}},
            {0.0, sm_p, des_p});

        // Check stopped vehicles intersecting expanded lane-change path
        const double sp = std::clamp(cur_idm_prog, lc_path.start_p(), lc_path.end_p());
        const double ep = std::clamp(cur_idm_prog + std::abs(target_velocity) * planned_horizon, lc_path.start_p(), lc_path.end_p());
        lc_path.trim_xy(sp, ep, tmp_pts);
        for (const auto& item : occ_items) {
            if (item.is_red_light || item.is_poly) continue;
            if (item.vel_mag >= 1.0) continue;
            if (obb_intersects(cur_ego.box, item.box) ||
                corridor_pts_intersects_obb(tmp_pts, cur_ego.box.hw, true, item.box)) {
                return false;
            }
        }

        std::vector<Pose2D> dpath;
        for (double p = 0.5; p < des_p; p += 0.5) {
            dpath.push_back(lc_path.interp_pose(p));
        }
        const double prog_on_e0 = e0.baseline.project(desired_center.x, desired_center.y);
        for (size_t i = 0; i < e0.baseline.pts.size(); ++i) {
            if (e0.baseline.cum_s[i] >= prog_on_e0) {
                dpath.push_back({e0.baseline.pts[i].x, e0.baseline.pts[i].y, e0.baseline.headings[i]});
            }
        }
        for (size_t k = 1; k < rp.size(); ++k) {
            append_edge_discrete_path(map.edges[static_cast<size_t>(rp[k])], dpath);
        }
        ego_path = InterpPath::from_se2_dedup(dpath);
        ego_path.path_id = next_path_id++;
        ego_path_corr.build(ego_path.pts, ego_path.progress, 0.5 * cp.veh_width);
        return true;
    }

    void compute_trajectory(
        const SimEgoState& ego,
        const std::vector<SimObsObject>& all_obs,
        const std::unordered_map<uint64_t, double>& prev_vel_by_tkey,
        double prev_ego_time_s,
        const std::vector<DbTrafficLight>& tl_data,
        std::vector<PlannedTrajSample>& out_traj,
        std::vector<Vec2>& tmp_pts) {
        if (!initialized) initialize_ego_path(ego);

        // 1. Radius-filter tracked objects (d < occupancy_map_radius)
        auto& filtered_obs = scratch_filtered_obs;
        filtered_obs.clear();
        if (filtered_obs.capacity() < all_obs.size()) filtered_obs.reserve(all_obs.size());
        const double rad = pp.occupancy_map_radius;
        const double rad2 = rad * rad;
        for (const auto& o : all_obs) {
            const double dx = ego.cx - o.box.cx;
            const double dy = ego.cy - o.box.cy;
            if (dx * dx + dy * dy < rad2) {
                filtered_obs.push_back(o);
            }
        }

        // 2. Collect relevant red-light lane connector polygons (matching _fast_collect_red_entries)
        auto& red_lc_edges = scratch_red_lc_edges;
        auto& red_lc_set = scratch_red_lc_set;
        auto& non_route_red = scratch_non_route_red;
        red_lc_edges.clear();
        red_lc_set.clear();
        non_route_red.clear();
        for (const auto& tl : tl_data) {
            if (tl.status != 2) continue;  // RED
            auto it = map.lc_fid_to_idx.find(tl.lane_connector_fid);
            if (it == map.lc_fid_to_idx.end()) continue;
            const int32_t eidx = it->second;
            const auto& lc = map.edges[static_cast<size_t>(eidx)];
            const bool parent_in_route = route_rb_set.count(lc.parent_rb) > 0;
            const bool inc_in_route = (!lc.incoming.empty() && route_rb_set.count(map.edges[static_cast<size_t>(lc.incoming[0])].parent_rb) > 0);
            if (!parent_in_route && !inc_in_route) continue;
            if (red_lc_set.insert(eidx).second) {
                red_lc_edges.push_back(eidx);
                if (!parent_in_route) non_route_red.push_back(eidx);
            }
        }
        if (!non_route_red.empty()) {
            auto& rem_set = scratch_rem_set;
            rem_set.clear();
            for (int32_t eidx : non_route_red) {
                const auto& lc = map.edges[static_cast<size_t>(eidx)];
                if (lc.incoming.empty()) continue;
                const auto& par_outs = map.edges[static_cast<size_t>(lc.incoming[0])].outgoing;
                for (int32_t pe : par_outs) {
                    if (!red_lc_set.count(pe)) {
                        rem_set.insert(eidx);
                        break;
                    }
                }
            }
            if (!rem_set.empty()) {
                red_lc_edges.erase(
                    std::remove_if(red_lc_edges.begin(), red_lc_edges.end(), [&](int32_t e) { return rem_set.count(e) > 0; }),
                    red_lc_edges.end());
            }
        }

        // Build PlannerOccItem list
        auto& occ_items = scratch_occ_items;
        occ_items.clear();
        if (occ_items.capacity() < filtered_obs.size() + red_lc_edges.size() + 1) {
            occ_items.reserve(filtered_obs.size() + red_lc_edges.size() + 1);
        }
        for (size_t i = 0; i < filtered_obs.size(); ++i) {
            const auto& o = filtered_obs[i];
            PlannerOccItem it{};
            it.obs_idx = static_cast<int32_t>(i);
            it.is_poly = false;
            it.box = o.box;
            it.vel_mag = o.speed;
            it.heading = o.box.heading;
            it.is_agent = o.is_agent;
            it.is_red_light = false;
            it.track_id = o.track_id;
            occ_items.push_back(it);
        }
        for (int32_t eidx : red_lc_edges) {
            PlannerOccItem it{};
            it.obs_idx = -1;
            it.lc_eidx = eidx;
            it.is_poly = true;
            it.poly = &map.edges[static_cast<size_t>(eidx)].polygon;
            it.is_agent = false;
            it.is_red_light = true;
            occ_items.push_back(it);
        }

        // 3. Project ego onto ego_path
        double ego_prog = ego_path.project(ego.cx, ego.cy);
        double ego_vel = ego.vx;
        const Pose2D proj_pose = ego_path.interp_pose(std::clamp(ego_prog, ego_path.start_p(), ego_path.end_p()));
        bool lane_change_initialized = false;

        const int32_t cur_lane_idx = get_starting_edge(ego.box);
        if (cur_lane_idx < 0 || ego_path.empty()) {
            out_traj.clear();
            const int n_samp = pp.planned_trajectory_samples;
            const int64_t step_dt_us = static_cast<int64_t>(pp.planned_trajectory_sample_interval * 1e6);
            for (int s = 0; s <= n_samp; ++s) {
                out_traj.push_back({ego.timestamp_us + static_cast<int64_t>(s) * step_dt_us, ego.ra_x, ego.ra_y, ego.heading});
            }
            return;
        }
        const auto& cur_lane = map.edges[static_cast<size_t>(cur_lane_idx)];
        if (cur_lane.parent_rb >= 0 && static_cast<size_t>(cur_lane.parent_rb) < map.roadblocks.size()) {
            const auto& cur_rb = map.roadblocks[static_cast<size_t>(cur_lane.parent_rb)];
            if (std::find(cur_rb.interior_edges.begin(), cur_rb.interior_edges.end(), objective_lane) == cur_rb.interior_edges.end()) {
                objective_lane = cur_lane_idx;
            }
        } else {
            objective_lane = cur_lane_idx;
        }

        // 4. False vehicle insertion if active
        if (false_vehicle) {
            const double fv_prog = std::min(ego_prog + 10.0, ego_path.end_p());
            const Pose2D fv_pose = ego_path.interp_pose(fv_prog);
            const double fv_lane_prog = cur_lane.baseline.project(fv_pose.x, fv_pose.y);
            const double m_until_inter = cur_lane.baseline.total_length - fv_lane_prog;
            const double fv_vel = (cur_lane.baseline.total_length > 0.0)
                                      ? ((m_until_inter / cur_lane.baseline.total_length) * target_velocity)
                                      : 0.0;
            PlannerOccItem fvi{};
            fvi.obs_idx = -2;
            fvi.is_poly = false;
            fvi.box = OBB::make(fv_pose.x, fv_pose.y, fv_pose.heading, cp.veh_width, cp.veh_length);
            fvi.vel_mag = std::abs(fv_vel);
            fvi.heading = fv_pose.heading;
            fvi.is_agent = true;
            fvi.is_red_light = false;
            occ_items.push_back(fvi);
        }

        // 5. MOBIL lane change evaluation
        const int32_t adj_lanes[2] = {cur_lane.adj_left, cur_lane.adj_right};
        int nav_benefit[2] = {-1, -1};
        bool has_inc = false;
        double incentive[2] = {-1000.0, -1000.0};
        Pose2D adj_pose[2]{};
        double adj_prog[2] = {0.0, 0.0};
        bool lc_happening_computed = false;
        bool is_lc_happening = false;
        double ac = 0.0, ao = 0.0, ao_tilde = 0.0;
        const double dt_s = pp.planned_trajectory_sample_interval;

        for (int rb_dir = 0; rb_dir < 2; ++rb_dir) {
            const int32_t adj_idx = adj_lanes[rb_dir];
            if (adj_idx < 0) continue;
            if (!lc_happening_computed) {
                const Pose2D obj_p = map.edges[static_cast<size_t>(objective_lane)].baseline.nearest_pose(ego.cx, ego.cy);
                const double dist_obj = std::hypot(obj_p.x - ego.cx, obj_p.y - ego.cy);
                const double hdg_d = principal_value(std::abs(obj_p.heading - ego.heading));
                is_lc_happening = (dist_obj > 0.5 || hdg_d > 0.1);
                lc_happening_computed = true;
            }
            const auto it_d = dist_to_route_by_rb.find(cur_lane.parent_rb);
            if (it_d != dist_to_route_by_rb.end()) {
                const int ci = cur_lane.lane_index - 1;
                const int ai = map.edges[static_cast<size_t>(adj_idx)].lane_index - 1;
                if (ci >= 0 && ai >= 0 &&
                    static_cast<size_t>(ci) < it_d->second.size() &&
                    static_cast<size_t>(ai) < it_d->second.size()) {
                    nav_benefit[rb_dir] = it_d->second[static_cast<size_t>(ci)] - it_d->second[static_cast<size_t>(ai)];
                }
            }
            const bool leads_to_route = !(nav_benefit[rb_dir] < 0);
            if (cur_lane.is_lane && !is_lc_happening && leads_to_route) {
                if (!has_inc) {
                    has_inc = true;
                    const LeadRes lead_cur = query_leading_object(ego_path, ego_path_corr, ego_prog, ego.box, occ_items, tmp_pts);
                    const double nv_ac = idm_step_velocity(
                        ego_vel, lead_cur.progress, lead_cur.velocity, lead_cur.length_rear,
                        target_velocity, pp.min_gap_to_lead_agent, pp.headway_time, pp.accel_max, pp.decel_max, dt_s);
                    ac = (nv_ac - ego_vel) / dt_s;

                    double f_dist = 0.0, f_pvel = 0.0, f_rvel = 0.0;
                    uint64_t f_tkey = 0;
                    if (query_follower_agent(ego.box, filtered_obs, f_dist, f_pvel, f_tkey, f_rvel)) {
                        const double nv_fo = idm_step_velocity(
                            f_rvel, lead_cur.progress + f_dist, lead_cur.velocity, lead_cur.length_rear,
                            target_velocity, pp.min_gap_to_lead_agent, pp.headway_time, pp.accel_max, pp.decel_max, dt_s);
                        ao_tilde = (nv_fo - f_pvel) / dt_s;
                        auto it_pv = prev_vel_by_tkey.find(f_tkey);
                        const double prev_v = (it_pv != prev_vel_by_tkey.end()) ? it_pv->second : f_rvel;
                        // Match exact upstream idm_mobil_planner.py: ego_state.time_us - prev_t_s!
                        ao = (f_pvel - prev_v) / (static_cast<double>(ego.timestamp_us) - prev_ego_time_s);
                    } else {
                        ao = 0.0; ao_tilde = 0.0;
                    }
                }

                const auto& adj_edge = map.edges[static_cast<size_t>(adj_idx)];
                adj_pose[rb_dir] = adj_edge.baseline.nearest_pose(proj_pose.x, proj_pose.y);
                adj_prog[rb_dir] = adj_edge.baseline.project(adj_pose[rb_dir].x, adj_pose[rb_dir].y);
                const OBB adj_box = OBB::make(adj_pose[rb_dir].x, adj_pose[rb_dir].y, adj_pose[rb_dir].heading, cp.veh_width, cp.veh_length);
                const auto& adj_entry = get_adj_lane_path(adj_idx);
                const LeadRes lead_adj = query_leading_object(
                    adj_entry.path, adj_entry.corr, adj_prog[rb_dir] + adj_entry.inc_len, adj_box, occ_items, tmp_pts);

                if (lead_adj.progress == 0.0) {
                    incentive[rb_dir] = 0.0;
                    continue;
                }
                double nv_adj = 0.0;
                if (lead_adj.progress < 1.0) {
                    nv_adj = ego_vel + dt_s * (-pp.decel_max);
                } else {
                    nv_adj = idm_step_velocity(
                        ego_vel, lead_adj.progress, lead_adj.velocity, lead_adj.length_rear,
                        target_velocity, pp.min_gap_to_lead_agent, pp.headway_time, pp.accel_max, pp.decel_max, dt_s);
                }
                const double ac_tilde_d = (nv_adj - ego_vel) / dt_s;
                incentive[rb_dir] = ac_tilde_d - ac;

                double fn_dist = 0.0, fn_pvel = 0.0, fn_rvel = 0.0;
                uint64_t fn_tkey = 0;
                double an_d = 0.0, an_tilde_d = 0.0;
                if (query_follower_agent(adj_box, filtered_obs, fn_dist, fn_pvel, fn_tkey, fn_rvel)) {
                    const double nv_fn = idm_step_velocity(
                        fn_pvel, fn_dist, ego_vel, 0.0,
                        target_velocity, pp.min_gap_to_lead_agent, pp.headway_time, pp.accel_max, pp.decel_max, dt_s);
                    an_tilde_d = (nv_fn - fn_pvel) / dt_s;
                    auto it_pv = prev_vel_by_tkey.find(fn_tkey);
                    const double prev_v = (it_pv != prev_vel_by_tkey.end()) ? it_pv->second : fn_rvel;
                    an_d = (fn_pvel - prev_v) / (static_cast<double>(ego.timestamp_us) - prev_ego_time_s);
                }
                incentive[rb_dir] += pp.politeness_factor * (an_tilde_d - an_d + ao_tilde - ao);
            } else if (leads_to_route) {
                false_vehicle = false;
            }
        }

        if (has_inc) {
            const int best_dir = (incentive[1] > incentive[0]) ? 1 : 0;
            if (incentive[best_dir] >= pp.changing_threshold) {
                objective_lane = adj_lanes[best_dir];
                // _get_ego_state_after_lane_change
                const auto& adj_edge = map.edges[static_cast<size_t>(adj_lanes[best_dir])];
                const double dist_lc = std::max(ego_vel * 1.0, 1.0);
                const double des_prog = std::min(adj_prog[best_dir] + dist_lc, adj_edge.baseline.total_length);
                const Pose2D des_center = adj_edge.baseline.interp_pose(des_prog);
                if (initialize_lane_change(des_center, ego, ego_prog, occ_items, tmp_pts)) {
                    ego_prog = 0.0;
                    lane_change_initialized = true;
                    false_vehicle = false;
                }
            } else if (nav_benefit[best_dir] > 0 && !is_lc_happening && pp.push_lane_change) {
                false_vehicle = true;
            }
        }

        // 6. 16-step IDM rollout
        const int n_samp = pp.planned_trajectory_samples;
        out_traj.clear();
        out_traj.reserve(static_cast<size_t>(n_samp + 1));
        const int64_t step_dt_us = static_cast<int64_t>(dt_s * 1e6);
        int64_t cur_t = ego.timestamp_us;

        OBB roll_box = ego.box;
        if (lane_change_initialized) {
            out_traj.push_back({cur_t, ego.ra_x, ego.ra_y, ego.heading});
        } else {
            const Pose2D p0 = ego_path.interp_pose(std::clamp(ego_prog, ego_path.start_p(), ego_path.end_p()));
            out_traj.push_back({cur_t, p0.x - cp.rear_axle_to_center * std::cos(p0.heading),
                                p0.y - cp.rear_axle_to_center * std::sin(p0.heading), p0.heading});
        }

        double cur_p = ego_prog;
        double cur_v = ego_vel;
        for (int s = 0; s < n_samp; ++s) {
            const LeadRes lead = query_leading_object(ego_path, ego_path_corr, cur_p, roll_box, occ_items, tmp_pts);
            const double nv = idm_step_velocity(
                cur_v, lead.progress, lead.velocity, lead.length_rear,
                target_velocity, pp.min_gap_to_lead_agent, pp.headway_time, pp.accel_max, pp.decel_max, dt_s);
            cur_p += dt_s * cur_v;
            cur_v = std::max(nv, 0.0);
            cur_t += step_dt_us;
            const Pose2D ps = ego_path.interp_pose(std::clamp(cur_p, ego_path.start_p(), ego_path.end_p()));
            roll_box = OBB::make(ps.x, ps.y, ps.heading, cp.veh_width, cp.veh_length);
            out_traj.push_back({cur_t, ps.x - cp.rear_axle_to_center * std::cos(ps.heading),
                                ps.y - cp.rear_axle_to_center * std::sin(ps.heading), ps.heading});
        }
    }
};

}  // namespace

struct NativeSimSession::Impl {
    std::shared_ptr<const NativeMap> owned_map;
    std::shared_ptr<const BaseScenarioDbData> owned_db;
    const NativeMap* map_ptr{nullptr};
    const BaseScenarioDbData* db_ptr{nullptr};
    ScenarioSpec spec;
    SimResult res;

    std::vector<std::string> track_tokens;
    std::unordered_map<std::string, int32_t> str_tok_to_idx;
    uint64_t next_tok_key_global{1000000ULL};
    std::unordered_map<std::string, uint64_t> str_tok_to_key_global;
    bool compute_past_history_flag{false};
    std::vector<int64_t> route_roadblock_fids;
    std::vector<int32_t> expert_rb_indices;
    bool has_mission_goal{false};
    Pose2D mission_goal{};

    Polyline2D mod_expert_poly;
    double goal_prog_on_expert{0.0};

    PyRandom rng;
    std::vector<NativeIdmAgent> idm_agents;
    std::vector<ActivePedestrian> pedestrians;
    std::vector<ActiveCone> cones;
    bool want_cones{false};

    std::vector<SimEgoState> past_ego;
    std::vector<std::vector<SimObsObject>> past_obs;

    SimEgoState cur_ego{};
    std::vector<SimObsObject> cur_ol;
    std::vector<SimObsObject> cur_obs;
    size_t cur_iter{0};
    size_t n_frames{0};
    bool running{false};

    std::unordered_set<int64_t> green_lcs;
    std::unordered_set<int64_t> red_lcs;
    int32_t last_ego_lane_mgr{-1};
    std::vector<Vec2> tmp_pts;

    int32_t intern_tok_idx(const std::string& s) {
        auto [it, ins] = str_tok_to_idx.emplace(s, static_cast<int32_t>(track_tokens.size()));
        if (ins) track_tokens.push_back(s);
        return it->second;
    }

    uint64_t intern_tok_key(const std::string& s) {
        auto [it, ins] = str_tok_to_key_global.emplace(s, next_tok_key_global);
        if (ins) ++next_tok_key_global;
        return it->second;
    }

    void get_open_loop(int iter, const SimEgoState& ego_st, std::vector<SimObsObject>& out_ol) {
        const NativeMap& map = *map_ptr;
        out_ol.clear();
        if (!spec.augment_agents && db_ptr && iter >= 0 &&
            static_cast<size_t>(iter) < db_ptr->frame_open_loop_objects.size()) {
            const uint32_t mask = spec.obs.open_loop_mask | (1u << static_cast<uint32_t>(ObjType::PEDESTRIAN));
            for (const auto& db_o : db_ptr->frame_open_loop_objects[static_cast<size_t>(iter)]) {
                if ((mask & (1u << static_cast<uint32_t>(db_o.type))) == 0) continue;
                SimObsObject o{};
                o.track_id = db_o.track_id;
                o.tok_idx = compute_past_history_flag ? intern_tok_idx(db_o.track_token_hex) : -1;
                o.track_key = intern_tok_key(db_o.track_token_hex);
                o.timestamp_us = db_o.timestamp_us;
                o.type = db_o.type;
                o.is_agent = (db_o.type == ObjType::PEDESTRIAN || db_o.type == ObjType::BICYCLE);
                o.box = OBB::make(db_o.x, db_o.y, db_o.yaw, db_o.width, db_o.length);
                o.height = db_o.height;
                o.vx = db_o.vx;
                o.vy = db_o.vy;
                o.speed = o.is_agent ? std::hypot(db_o.vx, db_o.vy) : 0.0;
                out_ol.push_back(o);
            }
            return;
        }
        if (want_cones) {
            for (const auto& c : cones) {
                SimObsObject o{};
                o.track_id = c.track_id;
                o.tok_idx = c.tok_idx;
                o.track_key = c.track_key;
                o.timestamp_us = 1624917811949521LL;
                o.type = ObjType::TRAFFIC_CONE;
                o.is_agent = false;
                o.box = c.box;
                o.height = 0.5;
                o.speed = 0.0;
                out_ol.push_back(o);
            }
        }
        if (!pedestrians.empty()) {
            int32_t cur_ego_lane = -1;
            double cur_ego_prog = 0.0;
            for (auto& ped : pedestrians) {
                if (ped.iter_to_activate == 0) {
                    if (cur_ego_lane < 0) {
                        auto [el, ep] = map.get_starting_segment(ego_st.cx, ego_st.cy, ego_st.heading);
                        cur_ego_lane = el;
                        cur_ego_prog = ep;
                    }
                    if (cur_ego_lane < 0) continue;
                    const auto& bl = map.edges[static_cast<size_t>(cur_ego_lane)].baseline;
                    double ped_p = bl.project(ped.start_pt.x, ped.start_pt.y);
                    if (std::abs(ped_p - bl.total_length) < 0.1 && !bl.pts.empty()) {
                        ped_p += std::hypot(ped.start_pt.x - bl.pts.back().x, ped.start_pt.y - bl.pts.back().y);
                    }
                    if (std::abs(ped_p - cur_ego_prog) <= 50.0) {
                        ped.iter_to_activate = iter;
                    } else {
                        continue;
                    }
                }
                const double denom = static_cast<double>(std::min<int>(ped.iter_to_activate + 150, static_cast<int>(n_frames)));
                const double frac = std::min(std::max(0.0, static_cast<double>(iter - ped.iter_to_activate)) / denom, 1.0);
                const double px = ped.start_pt.x + frac * (ped.end_pt.x - ped.start_pt.x);
                const double py = ped.start_pt.y + frac * (ped.end_pt.y - ped.start_pt.y);
                SimObsObject o{};
                o.track_id = ped.track_id;
                o.tok_idx = ped.tok_idx;
                o.track_key = ped.track_key;
                o.timestamp_us = 1624917811949521LL;
                o.type = ObjType::PEDESTRIAN;
                o.is_agent = true;
                o.box = OBB::make(px, py, ped.heading, 0.7913900336773054, 0.9000033778444835);
                o.height = 1.789137980584556;
                o.speed = 0.0;
                out_ol.push_back(o);
            }
        }
    }

    void build_obs_snapshot(const std::vector<SimObsObject>& ol, std::vector<SimObsObject>& out_obs) const {
        out_obs.clear();
        const bool include_ol = (spec.obs.open_loop_mask != 0);
        out_obs.reserve(idm_agents.size() + (include_ol ? ol.size() : 0));
        const int64_t t0_us = (db_ptr && !db_ptr->timestamps_us.empty()) ? db_ptr->timestamps_us[0] : 0;
        for (const auto& ag : idm_agents) {
            if (!ag.active) continue;
            SimObsObject o{};
            o.track_id = ag.track_id;
            o.tok_idx = ag.tok_idx;
            o.track_key = ag.track_key;
            o.timestamp_us = t0_us;
            o.type = ObjType::VEHICLE;
            o.is_agent = true;
            o.box = ag.cur_box;
            o.height = ag.height;
            // Match exact nuPlan IDMAgent.to_se2: Agent.velocity is stored in GLOBAL frame (v*cos(h), v*sin(h))!
            // Then upstream interPlanX get_agent_constant_velocity_geometry rotates obs._velocity by heading!
            o.vx = ag.velocity * ag.cur_box.cos_h;
            o.vy = ag.velocity * ag.cur_box.sin_h;
            o.speed = ag.velocity;
            o.behavior = ag.behavior;
            out_obs.push_back(o);
        }
        if (include_ol) {
            out_obs.insert(out_obs.end(), ol.begin(), ol.end());
        }
    }

    bool init_core(
        const ScenarioSpec& in_spec,
        const NativeMap& map,
        const BaseScenarioDbData& db,
        bool compute_past_history) {
        spec = in_spec;
        map_ptr = &map;
        db_ptr = &db;
        res = SimResult{};
        track_tokens.clear();
        str_tok_to_idx.clear();
        next_tok_key_global = 1000000ULL;
        str_tok_to_key_global.clear();
        compute_past_history_flag = compute_past_history;
        route_roadblock_fids.clear();
        expert_rb_indices.clear();
        has_mission_goal = false;
        mission_goal = Pose2D{};
        mod_expert_poly = Polyline2D{};
        goal_prog_on_expert = 0.0;
        idm_agents.clear();
        pedestrians.clear();
        cones.clear();
        past_ego.clear();
        past_obs.clear();
        cur_ol.clear();
        cur_obs.clear();
        cur_iter = 0;
        running = false;
        last_ego_lane_mgr = -1;
        tmp_pts.reserve(64);

        n_frames = db.lidar_tokens.size();
        if (n_frames == 0 || db.expert_ego.empty()) {
            res.error = "empty base scenario DB data";
            return false;
        }

        const ControllerParams& cp = spec.controller;
        const auto& ep0 = db.expert_ego[0];
        SimEgoState ego0 = make_ego_from_rear_axle(
            ep0.timestamp_us, ep0.x, ep0.y, ep0.heading,
            ep0.vx, ep0.vy, ep0.ax, ep0.ay,
            0.0, 0.0, 0.0, 0.0, cp);

        // --------------------------------------------------------------------
        // 1. AgentsModifier (exact frame-0 setup & RNG sequence!)
        // --------------------------------------------------------------------
        std::vector<InitialObj> initial_objs;
        double modified_ego_speed = ego0.speed();
        bool has_modified_ego_speed = false;

        int32_t ego_lane_idx = -1;
        {
            auto r0 = native_get_route(map, {{ego0.cx, ego0.cy}});
            if (!r0.empty() && !r0[0].empty()) ego_lane_idx = r0[0][0];
            if (ego_lane_idx < 0) ego_lane_idx = map.get_starting_segment(ego0.cx, ego0.cy, ego0.heading).first;
        }

        int32_t max_track_id = 1;
        auto intern_tok = [&](const std::string& s) -> uint64_t {
            return intern_tok_key(s);
        };

        if (spec.augment_agents) {
            rng.seed_str(db.lidar_tokens[0]);

            // Load frame-0 DB objects, keep max_track_id across ALL frame-0 DB objects
            for (const auto& o : db.frame0_objects) {
                if (o.track_id > max_track_id) max_track_id = o.track_id;
            }
            // delete_objects(delete_pedestrians=True): keep ONLY VEHICLE
            for (const auto& o : db.frame0_objects) {
                if (o.type != ObjType::VEHICLE) continue;
                InitialObj io{};
                io.type = ObjType::VEHICLE;
                io.is_modified = false;
                io.behavior = AgentBehavior::DEFAULT;
                io.box = OBB::make(o.x, o.y, o.yaw, o.width, o.length);
                io.height = o.height;
                io.vx = o.vx;
                io.vy = o.vy;
                io.track_id = o.track_id;
                io.track_token = o.track_token_hex;
                io.tok_idx = compute_past_history ? intern_tok_idx(o.track_token_hex) : -1;
                io.track_key = intern_tok(o.track_token_hex);
                initial_objs.push_back(std::move(io));
            }

            std::deque<InitialObj> deleted_agents;
            bool delete_pct_err = false;
            auto delete_pct = [&](double pct) {
                std::vector<size_t> veh_indices;
                for (size_t i = 0; i < initial_objs.size(); ++i) {
                    if (initial_objs[i].type == ObjType::VEHICLE) veh_indices.push_back(i);
                }
                const double raw_f = (1.0 - pct) * static_cast<double>(veh_indices.size());
                if (!std::isfinite(raw_f) || raw_f < 0.0 || raw_f > static_cast<double>(veh_indices.size()) + 1.0) {
                    delete_pct_err = true;
                    return;
                }
                const int raw_del = static_cast<int>(raw_f);
                if (raw_del < 0 || static_cast<size_t>(raw_del) > veh_indices.size()) {
                    delete_pct_err = true;
                    return;
                }
                const size_t n_del = static_cast<size_t>(raw_del);
                auto sampled = rng.sample_indices(veh_indices.size(), n_del);
                std::vector<bool> is_del(initial_objs.size(), false);
                deleted_agents.clear();
                for (size_t si : sampled) {
                    const size_t idx = veh_indices[si];
                    is_del[idx] = true;
                    deleted_agents.push_back(initial_objs[idx]);
                }
                std::vector<InitialObj> kept;
                kept.reserve(initial_objs.size() - n_del);
                for (size_t i = 0; i < initial_objs.size(); ++i) {
                    if (!is_del[i]) kept.push_back(std::move(initial_objs[i]));
                }
                initial_objs.swap(kept);
            };

            // Maintain ext_occ flat buffers lazily just like AgentsModifier
            struct ExtOccEntry {
                uint64_t track_key{0};
                FlatCorridor flat_corr{};
            };
            std::vector<ExtOccEntry> ext_occ;
            bool ext_occ_built = false;
            auto ensure_ext_occ = [&]() {
                if (ext_occ_built) return;
                ext_occ_built = true;
                ext_occ.clear();
                for (const auto& io : initial_objs) {
                    OBB b = io.box;
                    if (!io.is_modified) {
                        auto [eidx, _p] = map.get_starting_segment(b.cx, b.cy, b.heading);
                        if (eidx < 0) continue;
                        const Pose2D sp = map.edges[static_cast<size_t>(eidx)].baseline.nearest_pose(b.cx, b.cy);
                        b = OBB::make(sp.x, sp.y, sp.heading, b.width, b.length);
                    }
                    ext_occ.push_back({io.track_key, make_flat_buffer_corridor(b, io.vx, io.vy, 2.0)});
                }
            };

            auto add_agent_in_location = [&](const Pose2D& loc, double speed, AgentBehavior beh, bool is_bus) {
                // Exact agents_modifier.py:760: if speed (truthy!) -> use original ego rear_axle_velocity_2d!
                const double avx = (speed != 0.0) ? ep0.vx : 0.0;
                const double avy = (speed != 0.0) ? ep0.vy : 0.0;
                InitialObj ag{};
                ag.type = ObjType::VEHICLE;
                ag.is_modified = true;
                ag.behavior = beh;
                ag.vx = avx;
                ag.vy = avy;
                if (!deleted_agents.empty()) {
                    InitialObj src = std::move(deleted_agents.front());
                    deleted_agents.pop_front();
                    const double l = is_bus ? 7.455735206604004 : src.box.length;
                    const double w = is_bus ? 2.0785977840423584 : src.box.width;
                    const double h = is_bus ? 1.951879620552063 : src.height;
                    ag.box = OBB::make(loc.x, loc.y, loc.heading, w, l);
                    ag.height = h;
                    ag.track_id = src.track_id;
                    ag.tok_idx = src.tok_idx;
                    ag.track_key = src.track_key;
                    ag.track_token = std::move(src.track_token);
                } else {
                    const double l = is_bus ? 7.455735206604004 : cp.veh_length;
                    const double w = is_bus ? 2.0785977840423584 : cp.veh_width;
                    const double h = is_bus ? 1.951879620552063 : cp.veh_height;
                    ag.box = OBB::make(loc.x, loc.y, loc.heading, w, l);
                    ag.height = h;
                    ++max_track_id;
                    ag.track_id = max_track_id;
                    (void)rng.randrange_hex64();  // token
                    const uint64_t ttok = rng.randrange_hex64();  // track_token
                    ag.track_key = 0x8000000000000000ULL | (ttok & 0x7FFFFFFFFFFFFFFFULL);
                    if (compute_past_history) {
                        ag.track_token = format_hex16(ttok);
                        ag.tok_idx = intern_tok_idx(ag.track_token);
                    }
                }

                ensure_ext_occ();
                FlatCorridor cand_flat = make_flat_buffer_corridor(ag.box, ag.vx, ag.vy, 2.0);
                std::unordered_set<uint64_t> hit_keys;
                for (const auto& e : ext_occ) {
                    if (cand_flat.intersects_corridor(e.flat_corr)) {
                        hit_keys.insert(e.track_key);
                    }
                }
                if (!hit_keys.empty()) {
                    const int32_t loc_rb = map.get_one_roadblock_at(loc.x, loc.y);
                    const int32_t ego_rb = (ego_lane_idx >= 0) ? map.edges[static_cast<size_t>(ego_lane_idx)].parent_rb : -1;
                    if (beh != AgentBehavior::STOPPED && loc_rb != ego_rb) {
                        return;
                    } else if (beh == AgentBehavior::STOPPED) {
                        std::unordered_set<uint64_t> removed;
                        std::vector<InitialObj> kept;
                        kept.reserve(initial_objs.size());
                        for (auto& io : initial_objs) {
                            if (hit_keys.count(io.track_key) && !(io.is_modified && io.behavior == AgentBehavior::STOPPED)) {
                                removed.insert(io.track_key);
                            } else {
                                kept.push_back(std::move(io));
                            }
                        }
                        initial_objs.swap(kept);
                        if (!removed.empty()) {
                            ext_occ.erase(
                                std::remove_if(ext_occ.begin(), ext_occ.end(),
                                               [&](const ExtOccEntry& e) { return removed.count(e.track_key) > 0; }),
                                ext_occ.end());
                        }
                    }
                }
                ext_occ.push_back({ag.track_key, std::move(cand_flat)});
                initial_objs.push_back(std::move(ag));
            };

            if (spec.has_amount_of_agents) {
                delete_pct(spec.amount_of_agents);
                if (delete_pct_err) {
                    res.error = "invalid amount_of_agents sample count";
                    return false;
                }
                ext_occ_built = false;
            } else if (spec.has_density) {
                delete_pct(0.0);
                ext_occ_built = false;

                const int max_dist = (spec.density_char == 'h') ? 33 : (spec.density_char == 'm') ? 50 : 100;
                std::vector<int32_t> lanes_to_spawn;
                if (ego_lane_idx < 0 || map.edges[static_cast<size_t>(ego_lane_idx)].parent_rb < 0) {
                    res.error = "ego starting lane not found for density spawning";
                    return false;
                }
                const int32_t ego_rb_idx = map.edges[static_cast<size_t>(ego_lane_idx)].parent_rb;
                const auto& ego_rb = map.roadblocks[static_cast<size_t>(ego_rb_idx)];
                lanes_to_spawn = ego_rb.interior_edges;
                for (const auto& pt : spec.roadblock_spawn_pts) {
                    const int32_t rbi = map.get_one_roadblock_at(pt.x, pt.y);
                    if (rbi >= 0) {
                        const auto& ie = map.roadblocks[static_cast<size_t>(rbi)].interior_edges;
                        lanes_to_spawn.insert(lanes_to_spawn.end(), ie.begin(), ie.end());
                    }
                }
                const size_t ego_outgoing_len = ego_rb.outgoing.size();
                std::vector<std::pair<Pose2D, double>> to_spawn;
                for (int32_t lidx : lanes_to_spawn) {
                    const auto& lane = map.edges[static_cast<size_t>(lidx)];
                    const double ego_p_lane = lane.baseline.project(ego0.cx, ego0.cy);
                    auto back_seq = extend_lane_dir(map, lidx, ego_p_lane, false, 50.0);
                    auto fwd_seq = extend_lane_dir(map, lidx, ego_p_lane, true, 50.0);
                    back_seq.insert(back_seq.end(), fwd_seq.begin() + 1, fwd_seq.end());
                    Polyline2D merged = merge_lane_baselines(map, back_seq);
                    const double ego_progress = merged.project(ego0.cx, ego0.cy);
                    const double poly_len = merged.total_length;
                    double progress_along_line = poly_len;
                    const bool is_ego_lane = (lidx == ego_lane_idx);
                    const double lane_sl = (lane.has_speed_limit && lane.speed_limit_mps > 0.0) ? lane.speed_limit_mps : 0.0;
                    int position = 0;
                    double speed = 0.0;

                    while (progress_along_line > 0.0) {
                        double dist_lead = static_cast<double>(rng.randrange(10, max_dist));
                        progress_along_line -= dist_lead;
                        if (progress_along_line < 0.0) continue;
                        if (is_ego_lane && std::abs(progress_along_line - ego_progress) < 10.0) {
                            dist_lead += progress_along_line - ego_progress;
                            progress_along_line = ego_progress;
                        }
                        if (position == 0) {
                            if (ego_outgoing_len == 1) {
                                speed = (lane_sl > 0.0) ? lane_sl : 10.0;
                            } else {
                                speed = std::sqrt((2.0 / 3.0) * std::abs(poly_len - progress_along_line) * spec.am_acomf);
                            }
                        } else {
                            const double rt = std::max(rng.gauss(0.25, 0.05), 0.1);
                            const double alfa = 3.0 / (2.0 * spec.am_dmax);
                            const double v_lead = speed;
                            speed = (-rt + std::sqrt(rt * rt + 4.0 * alfa * (alfa * v_lead * v_lead + dist_lead))) / (2.0 * alfa);
                            speed = std::min(dist_lead / 2.0, speed);
                        }
                        speed = speed + rng.gauss(0.0, 1.0);
                        if (lane_sl > 0.0) speed = std::min(speed, lane_sl);
                        speed = std::max(speed, 0.0);

                        if (progress_along_line - ego_progress == 0.0) {
                            modified_ego_speed = speed;
                            has_modified_ego_speed = true;
                        } else {
                            const Vec2 ipt = merged.interpolate_xy(progress_along_line);
                            const Pose2D st_p = merged.nearest_pose(ipt.x, ipt.y);
                            to_spawn.emplace_back(st_p, speed);
                        }
                        ++position;
                    }
                }
                for (const auto& [loc, spd] : to_spawn) {
                    add_agent_in_location(loc, spd, AgentBehavior::DEFAULT, false);
                }
                for (const auto& ex : spec.extra_agents) {
                    Pose2D loc{ex.x, ex.y, 0.0};
                    if (ex.snap) {
                        std::vector<int32_t> objs;
                        native_get_current_route_objects(map, ex.x, ex.y, objs);
                        if (!objs.empty()) loc = map.edges[static_cast<size_t>(objs[0])].baseline.nearest_pose(ex.x, ex.y);
                    }
                    add_agent_in_location(loc, ex.speed, ex.behavior, false);
                }
            }

            if (spec.has_special_scenario) {
                if (!spec.has_density) {
                    delete_pct(0.0);
                    ext_occ_built = false;
                }
                for (const auto& sv : spec.stopped_vehicles) {
                    add_agent_in_location(sv, 0.0, AgentBehavior::STOPPED, false);
                }
                for (const auto& sb : spec.stopped_buses) {
                    add_agent_in_location(sb, 0.0, AgentBehavior::STOPPED, true);
                }
                for (const auto& ps : spec.pedestrians) {
                    ActivePedestrian ap{};
                    ap.start_pt = {ps.x0, ps.y0};
                    ap.end_pt = {ps.x1, ps.y1};
                    ap.heading = principal_value(std::atan2(ps.y1 - ps.y0, ps.x1 - ps.x0));
                    ap.total_len = std::hypot(ps.x1 - ps.x0, ps.y1 - ps.y0);
                    (void)rng.randrange_hex64();
                    ap.track_id = static_cast<int32_t>(rng.randint(100, 1000));
                    const uint64_t ptok = rng.randrange_hex64();
                    const std::string ptok_str = format_hex16(ptok);
                    ap.track_key = intern_tok(ptok_str);
                    ap.tok_idx = compute_past_history ? intern_tok_idx(ptok_str) : -1;
                    ap.iter_to_activate = ps.iter_to_activate;
                    pedestrians.push_back(ap);
                    res.obstacle_pedestrians.push_back(ap.end_pt);
                }
                for (const auto& cs : spec.cones) {
                    ActiveCone ac{};
                    ac.box = OBB::make(cs.x, cs.y, cs.yaw, 0.5, 0.5);
                    (void)rng.randrange_hex64();
                    ac.track_id = static_cast<int32_t>(rng.randint(100, 1000));
                    const uint64_t ctok = rng.randrange_hex64();
                    const std::string ctok_str = format_hex16(ctok);
                    ac.track_key = intern_tok(ctok_str);
                    ac.tok_idx = compute_past_history ? intern_tok_idx(ctok_str) : -1;
                    cones.push_back(ac);
                    res.obstacle_cones.push_back({cs.x, cs.y});
                }
            }

            // ModifiedNuPlanScenario.initial_ego_state sets rear_axle_velocity_2d.x = modified_ego_speed
            // where default modified_ego_speed = ego_state.dynamic_car_state.speed (= hypot(vx, vy))!
            const double eff_ego_speed = has_modified_ego_speed ? modified_ego_speed : ego0.speed();
            if (eff_ego_speed != 0.0) {
                ego0.vx = eff_ego_speed;
            }
            for (const auto& io : initial_objs) {
                if (io.is_modified && io.behavior == AgentBehavior::STOPPED) {
                    res.obstacle_stopped_vehicles.push_back({io.box.cx, io.box.cy});
                }
            }
        } else {
            for (const auto& o : db.frame0_objects) {
                InitialObj io{};
                io.type = o.type;
                io.is_modified = false;
                io.box = OBB::make(o.x, o.y, o.yaw, o.width, o.length);
                io.height = o.height;
                io.vx = o.vx;
                io.vy = o.vy;
                io.track_id = o.track_id;
                io.track_token = o.track_token_hex;
                io.tok_idx = compute_past_history ? intern_tok_idx(o.track_token_hex) : -1;
                io.track_key = intern_tok(o.track_token_hex);
                initial_objs.push_back(std::move(io));
            }
        }

        // --------------------------------------------------------------------
        // 2. ModifiedNuPlanScenario: expert route plan, modified_expert_trajectory, mission_goal
        // --------------------------------------------------------------------
        std::vector<int32_t> expert_lane_seq;
        if (spec.has_goal) {
            const int32_t start_seg = map.get_starting_segment_with_corners(ego0.box).first;
            const int32_t start_rb = (start_seg >= 0) ? map.edges[static_cast<size_t>(start_seg)].parent_rb
                                                      : ((ego_lane_idx >= 0) ? map.edges[static_cast<size_t>(ego_lane_idx)].parent_rb : -1);
            if (start_rb < 0) {
                res.error = "starting roadblock not found for goal modification";
                return false;
            }
            auto search_route_to_goal = [&](int32_t srbi, int32_t goal_lane, const std::unordered_set<int32_t>& cand_edges, int search_len) {
                std::vector<int32_t> best_plan;
                bool any_found = false;
                for (int32_t se : map.roadblocks[static_cast<size_t>(srbi)].interior_edges) {
                    auto r = bfs_to_lane_goal(map, se, cand_edges, goal_lane, search_len);
                    if (r.path_found && !r.lane_change) {
                        best_plan = std::move(r.path);
                        any_found = true;
                        break;
                    } else if (r.path_found) {
                        best_plan = std::move(r.path);
                        any_found = true;
                    } else if (!any_found) {
                        best_plan = std::move(r.path);
                    }
                }
                return best_plan;
            };

            if (spec.has_goal_location) {
                std::vector<int32_t> gl_objs;
                native_get_current_route_objects(map, spec.goal_x, spec.goal_y, gl_objs);
                int32_t goal_lane = gl_objs.empty() ? map.get_nearest_lane(spec.goal_x, spec.goal_y) : gl_objs[0];
                std::vector<int32_t> prox_rbs;
                map.get_proximal_roadblocks(ego0.cx, ego0.cy, 300.0, prox_rbs);
                std::unordered_set<int32_t> cand_edges;
                for (int32_t rbi : prox_rbs) {
                    for (int32_t e : map.roadblocks[static_cast<size_t>(rbi)].interior_edges) cand_edges.insert(e);
                }
                expert_lane_seq = search_route_to_goal(start_rb, goal_lane, cand_edges, static_cast<int>(prox_rbs.size()));
                std::unordered_set<int32_t> seen_rb;
                for (int32_t e : expert_lane_seq) {
                    const int32_t p = map.edges[static_cast<size_t>(e)].parent_rb;
                    if (seen_rb.insert(p).second) expert_rb_indices.push_back(p);
                }
            } else {
                const double cmd_angle = (spec.goal_char == 'l') ? (0.5 * kPi) : (spec.goal_char == 'r') ? (-0.5 * kPi) : 0.0;
                const size_t orig_len = db.scene_roadblock_fids.size();
                int32_t cur_rb = start_rb;
                expert_rb_indices.push_back(cur_rb);
                while (expert_rb_indices.size() < orig_len && !map.roadblocks[static_cast<size_t>(cur_rb)].outgoing.empty()) {
                    const int32_t ce0 = map.roadblocks[static_cast<size_t>(cur_rb)].interior_edges[0];
                    const double cur_ang = map.edges[static_cast<size_t>(ce0)].baseline.headings.back();
                    int32_t best_next = map.roadblocks[static_cast<size_t>(cur_rb)].outgoing[0];
                    double best_err = std::numeric_limits<double>::infinity();
                    for (int32_t nrb : map.roadblocks[static_cast<size_t>(cur_rb)].outgoing) {
                        const int32_t ne0 = map.roadblocks[static_cast<size_t>(nrb)].interior_edges[0];
                        const double nang = map.edges[static_cast<size_t>(ne0)].baseline.headings.back();
                        const double err = std::abs(cmd_angle - angle_diff(nang, cur_ang));
                        if (err < best_err) { best_err = err; best_next = nrb; }
                    }
                    cur_rb = best_next;
                    expert_rb_indices.push_back(cur_rb);
                }
                std::unordered_set<int32_t> cand_edges;
                for (int32_t rbi : expert_rb_indices) {
                    for (int32_t e : map.roadblocks[static_cast<size_t>(rbi)].interior_edges) cand_edges.insert(e);
                }
                const int32_t goal_lane = map.roadblocks[static_cast<size_t>(cur_rb)].interior_edges.back();
                expert_lane_seq = search_route_to_goal(start_rb, goal_lane, cand_edges, static_cast<int>(expert_rb_indices.size()));
                const double dur_s = static_cast<double>(db.timestamps_us.back() - db.timestamps_us.front()) * 1e-6;
                double t_acc = 0.0;
                for (size_t i = 0; i < expert_lane_seq.size(); ++i) {
                    const auto& le = map.edges[static_cast<size_t>(expert_lane_seq[i])];
                    const double sl = (le.has_speed_limit && le.speed_limit_mps > 0.0) ? le.speed_limit_mps : 15.0;
                    t_acc += le.baseline.total_length / sl;
                    if (t_acc > dur_s) {
                        if (i + 1 < expert_lane_seq.size()) expert_lane_seq.resize(i + 1);
                        break;
                    }
                }
            }
            route_roadblock_fids.reserve(expert_rb_indices.size());
            for (int32_t rbi : expert_rb_indices) {
                route_roadblock_fids.push_back(map.roadblocks[static_cast<size_t>(rbi)].fid);
            }
        } else {
            std::vector<Vec2> exp_centers;
            exp_centers.reserve(n_frames);
            for (const auto& ep : db.expert_ego) {
                exp_centers.push_back({ep.x + cp.rear_axle_to_center * std::cos(ep.heading),
                                       ep.y + cp.rear_axle_to_center * std::sin(ep.heading)});
            }
            auto er = native_get_route(map, exp_centers);
            auto es = native_get_route_simplified(er);
            for (const auto& el : es) {
                if (!el.empty()) expert_lane_seq.push_back(el[0]);
            }
            route_roadblock_fids = db.scene_roadblock_fids;
            for (int64_t rbfid : db.scene_roadblock_fids) {
                auto it = map.any_rb_fid_to_idx.find(rbfid);
                if (it != map.any_rb_fid_to_idx.end()) expert_rb_indices.push_back(it->second);
            }
        }

        // Build modified_expert_trajectory polyline (for goal_reached AND modified expert centers!)
        for (size_t k = 0; k < expert_lane_seq.size(); ++k) {
            const auto& bl = map.edges[static_cast<size_t>(expert_lane_seq[k])].baseline;
            if (k == 0 && !bl.pts.empty()) {
                const double s0 = bl.project(ego0.cx, ego0.cy);
                const double s_cut = std::min(s0 + 0.0001, bl.total_length);
                mod_expert_poly.pts.push_back(bl.interpolate_xy(s_cut));
                for (size_t i = 0; i < bl.pts.size(); ++i) {
                    if (bl.cum_s[i] > s_cut) mod_expert_poly.pts.push_back(bl.pts[i]);
                }
            } else {
                mod_expert_poly.pts.insert(mod_expert_poly.pts.end(), bl.pts.begin(), bl.pts.end());
            }
        }
        mod_expert_poly.finalize();

        // Populate expert_ego_centers for metrics!
        res.expert_ego_centers.resize(n_frames);
        if (!spec.has_goal) {
            for (size_t i = 0; i < n_frames; ++i) {
                const auto& ep = db.expert_ego[i];
                res.expert_ego_centers[i] = {ep.x + cp.rear_axle_to_center * std::cos(ep.heading),
                                             ep.y + cp.rear_axle_to_center * std::sin(ep.heading)};
            }
        } else {
            res.expert_ego_centers[0] = {ego0.cx, ego0.cy};
            const double scale = static_cast<double>(mod_expert_poly.pts.size()) / static_cast<double>(n_frames);
            for (size_t i = 1; i < n_frames; ++i) {
                const size_t idx = std::min<size_t>(
                    static_cast<size_t>(scale * static_cast<double>(i)),
                    mod_expert_poly.pts.empty() ? 0 : mod_expert_poly.pts.size() - 1);
                res.expert_ego_centers[i] = mod_expert_poly.pts.empty() ? Vec2{ego0.cx, ego0.cy} : mod_expert_poly.pts[idx];
            }
        }

        // Compute mission_goal (ModifiedNuPlanScenario.get_mission_goal returns super().get_expert_goal_state() when !has_goal!)
        if (!spec.has_goal) {
            has_mission_goal = !db.expert_ego.empty();
            if (has_mission_goal) {
                const auto& last_ep = db.expert_ego.back();
                mission_goal = {last_ep.x, last_ep.y, last_ep.heading};
            }
        } else if (!expert_lane_seq.empty()) {
            has_mission_goal = true;
            const auto& last_bl = map.edges[static_cast<size_t>(expert_lane_seq.back())].baseline;
            if (spec.has_goal_location) {
                mission_goal = last_bl.nearest_pose(spec.goal_x, spec.goal_y);
            } else if (!last_bl.pts.empty()) {
                mission_goal = {last_bl.pts.back().x, last_bl.pts.back().y, last_bl.headings.back()};
            }
        }
        goal_prog_on_expert = mod_expert_poly.project(mission_goal.x, mission_goal.y);

        // --------------------------------------------------------------------
        // 3. Exact get_past_tracked_objects (RNG advancement + optional past frames!)
        // --------------------------------------------------------------------
        if (compute_past_history) {
            past_ego.reserve(db.past_ego.size());
            for (const auto& pep : db.past_ego) {
                past_ego.push_back(make_ego_from_rear_axle(
                    pep.timestamp_us, pep.x, pep.y, pep.heading,
                    pep.vx, pep.vy, pep.ax, pep.ay,
                    0.0, 0.0, 0.0, 0.0, cp));
            }
        }

        if (spec.augment_agents || compute_past_history) {
            struct PastVeh {
                size_t io_idx;
                int32_t lane_idx;
                double base_prog;
            };
            std::vector<PastVeh> past_vehs;
            past_vehs.reserve(initial_objs.size());
            for (size_t i = 0; i < initial_objs.size(); ++i) {
                if (initial_objs[i].type != ObjType::VEHICLE) continue;
                auto [lidx, prog] = map.get_starting_segment_with_corners(initial_objs[i].box);
                past_vehs.push_back({i, lidx, prog});
            }
            const int n_past_frames = spec.history_buffer_size + 1;
            if (compute_past_history && spec.history_buffer_size > 0) {
                past_obs.resize(static_cast<size_t>(spec.history_buffer_size));
            }
            for (int sample_number = 0; sample_number < n_past_frames; ++sample_number) {
                const bool emit = compute_past_history && sample_number >= 1 &&
                                  static_cast<size_t>(sample_number - 1) < past_obs.size();
                std::vector<SimObsObject>* dst = emit ? &past_obs[static_cast<size_t>(sample_number - 1)] : nullptr;
                if (dst) dst->reserve(past_vehs.size());
                const double step_mult = db.database_interval * static_cast<double>(23 - sample_number);
                for (const auto& pv : past_vehs) {
                    const auto& io = initial_objs[pv.io_idx];
                    if (pv.lane_idx >= 0) {
                        const double noise = rng.gauss(0.0, 0.1);
                        if (dst) {
                            double p = pv.base_prog - (io.vx * step_mult + noise);
                            int32_t use_lane = pv.lane_idx;
                            if (p < 0.0) {
                                const auto& inc = map.edges[static_cast<size_t>(use_lane)].incoming;
                                if (inc.empty()) {
                                    p = 0.0;
                                } else {
                                    use_lane = inc[0];
                                    p = map.edges[static_cast<size_t>(use_lane)].baseline.total_length + p;
                                }
                            }
                            const auto& bl = map.edges[static_cast<size_t>(use_lane)].baseline;
                            // Match Shapely LineString.interpolate(p) negative-distance wrap from end
                            double pc = p;
                            if (pc < 0.0) {
                                pc = (pc > -bl.total_length) ? (bl.total_length + pc) : 0.0;
                            } else if (pc > bl.total_length) {
                                pc = bl.total_length;
                            }
                            const Vec2 pos = bl.interpolate_xy(pc);
                            const Pose2D pose = bl.nearest_pose(pos.x, pos.y);
                            SimObsObject o{};
                            o.track_id = io.track_id;
                            o.tok_idx = io.tok_idx;
                            o.timestamp_us = db.timestamps_us[0];
                            o.type = ObjType::VEHICLE;
                            o.is_agent = true;
                            o.box = OBB::make(pose.x, pose.y, pose.heading, io.box.width, io.box.length);
                            o.height = io.height;
                            o.vx = io.vx;
                            o.vy = io.vy;
                            o.speed = std::hypot(io.vx, io.vy);
                            o.behavior = io.behavior;
                            dst->push_back(o);
                        }
                    } else if (dst) {
                        SimObsObject o{};
                        o.track_id = io.track_id;
                        o.tok_idx = io.tok_idx;
                        o.timestamp_us = db.timestamps_us[0];
                        o.type = ObjType::VEHICLE;
                        o.is_agent = true;
                        o.box = io.box;
                        o.height = io.height;
                        o.vx = io.vx;
                        o.vy = io.vy;
                        o.speed = std::hypot(io.vx, io.vy);
                        o.behavior = io.behavior;
                        dst->push_back(o);
                    }
                }
            }
        }

        // --------------------------------------------------------------------
        // 4. build_idm_agents (exact match to idm_modified_agents_builder.py)
        // --------------------------------------------------------------------
        want_cones = (spec.obs.open_loop_mask & (1u << static_cast<uint32_t>(ObjType::TRAFFIC_CONE))) != 0;
        {
            std::vector<OBB> init_non_stopped_obbs;
            for (const auto& c : cones) {
                if (want_cones) {
                    init_non_stopped_obbs.push_back(c.box);
                }
            }
            if (!spec.augment_agents && spec.obs.open_loop_mask != 0) {
                for (const auto& io : initial_objs) {
                    if (io.type != ObjType::VEHICLE &&
                        (spec.obs.open_loop_mask & (1u << static_cast<uint32_t>(io.type))) != 0) {
                        init_non_stopped_obbs.push_back(io.box);
                    }
                }
            }
            init_non_stopped_obbs.push_back(ego0.box);

            std::unordered_set<uint64_t> seen_keys;
            double running_tv = spec.obs.target_velocity;
            for (const auto& io : initial_objs) {
                if (io.type != ObjType::VEHICLE) continue;
                if (!io.is_modified) continue;
                if (seen_keys.count(io.track_key)) continue;

                const bool is_stopped = (io.behavior == AgentBehavior::STOPPED);
                auto [route_idx, prog] = map.get_starting_segment(io.box.cx, io.box.cy, io.box.heading);
                if (route_idx < 0 && is_stopped) {
                    std::vector<int32_t> objs;
                    native_get_current_route_objects(map, ego0.cx, ego0.cy, objs);
                    if (!objs.empty()) {
                        route_idx = objs[0];
                        prog = 0.0;
                    }
                }
                if (route_idx < 0) continue;

                OBB box_on_bl = io.box;
                if (!is_stopped) {
                    const Pose2D sp = map.edges[static_cast<size_t>(route_idx)].baseline.nearest_pose(io.box.cx, io.box.cy);
                    box_on_bl = OBB::make(sp.x, sp.y, sp.heading, io.box.width, io.box.length);
                    bool collided = false;
                    for (const auto& ob : init_non_stopped_obbs) {
                        if (obb_intersects(box_on_bl, ob)) { collided = true; break; }
                    }
                    if (collided) continue;
                    init_non_stopped_obbs.push_back(box_on_bl);
                }

                seen_keys.insert(io.track_key);
                const auto& seg = map.edges[static_cast<size_t>(route_idx)];
                if (seg.has_speed_limit && seg.speed_limit_mps > 0.0) running_tv = seg.speed_limit_mps;

                NativeIdmAgent ag{};
                ag.track_id = io.track_id;
                ag.tok_idx = io.tok_idx;
                ag.track_key = io.track_key;
                ag.behavior = io.behavior;
                ag.is_stopped = is_stopped;
                ag.active = true;
                ag.width = box_on_bl.width;
                ag.length = box_on_bl.length;
                ag.height = io.height;
                ag.half_w = 0.5 * ag.width;
                ag.half_l = 0.5 * ag.length;
                ag.progress = prog;
                ag.velocity = (std::isnan(io.vx) || std::isnan(io.vy)) ? ego0.speed() : std::hypot(io.vx, io.vy);
                ag.target_velocity = running_tv;
                ag.min_gap = spec.obs.min_gap_to_lead_agent;
                ag.headway = spec.obs.headway_time;
                ag.accel_max = spec.obs.accel_max;
                ag.decel_max = spec.obs.decel_max;
                ag.min_path_len = spec.obs.minimum_path_length;
                ag.route.push_back(route_idx);
                ag.last_lane = route_idx;
                std::vector<Pose2D> dpath;
                append_edge_discrete_path(seg, dpath);
                ag.path = InterpPath::from_se2_dedup(dpath);
                ag.rebuild_path_corr();
                if (!is_stopped && !ag.path.empty()) {
                    const double bp0 = std::clamp(ag.progress, ag.path.start_p(), ag.path.end_p());
                    const Pose2D p0 = ag.path.interp_pose(bp0);
                    ag.cur_box = OBB::make(p0.x, p0.y, p0.heading, ag.width, ag.length);
                } else {
                    ag.cur_box = box_on_bl;
                }
                ag.proj_fp.build({}, ag.half_w, false, &box_on_bl);  // initial occupancy = box_on_baseline!
                idm_agents.push_back(std::move(ag));
            }
        }

        cur_ego = ego0;
        get_open_loop(0, cur_ego, cur_ol);
        build_obs_snapshot(cur_ol, cur_obs);
        res.ego_history.reserve(n_frames);
        res.obs_history.reserve(n_frames);
        cur_iter = 0;
        running = true;
        return true;
    }

    bool step_core(const std::vector<PlannedTrajSample>& planned_traj) {
        if (!running || cur_iter >= n_frames) {
            running = false;
            return false;
        }
        const NativeMap& map = *map_ptr;
        const BaseScenarioDbData& db = *db_ptr;
        const ControllerParams& cp = spec.controller;
        const size_t iter = cur_iter;

        // 5b. Record history sample BEFORE stepping
        res.ego_history.push_back(cur_ego);
        res.obs_history.push_back(cur_obs);

        // 5c. Termination check: StepSimulationTimeController.next_iteration stops at index >= n_frames - 1!
        const bool reached_goal =
            !mod_expert_poly.pts.empty() &&
            (mod_expert_poly.project(cur_ego.cx, cur_ego.cy) > goal_prog_on_expert - 0.1);
        if (iter + 2 >= n_frames || reached_goal) {
            running = false;
            res.n_iters = static_cast<int>(res.ego_history.size());
            res.ok = true;
            return false;
        }

        // 5d. Validate trajectory & controller preconditions before stepping (exact Python parity)
        const int64_t next_t_us = db.timestamps_us[iter + 1];
        const double tspan = static_cast<double>(next_t_us - cur_ego.timestamp_us) * 1e-6;
        if (planned_traj.size() < 2) {
            res.error = "planned_traj must contain at least 2 samples";
            res.ok = false;
            running = false;
            return false;
        }
        for (size_t k = 1; k < planned_traj.size(); ++k) {
            if (planned_traj[k].t_us <= planned_traj[k - 1].t_us) {
                res.error = "planned_traj timestamps must be strictly increasing";
                res.ok = false;
                running = false;
                return false;
            }
        }
        if (cur_ego.timestamp_us < planned_traj.front().t_us ||
            cur_ego.timestamp_us > planned_traj.back().t_us) {
            res.error = "current ego timestamp out of planned_traj bounds";
            res.ok = false;
            running = false;
            return false;
        }
        if (!(cp.lqr_dt > 0.0) || !std::isfinite(cp.lqr_dt) || cp.lqr_dt > 9e12 ||
            static_cast<int64_t>(cp.lqr_dt * 1e6) <= 0) {
            res.error = "lqr_dt must be positive and finite";
            res.ok = false;
            running = false;
            return false;
        }
        if (!(tspan > 0.0) || !std::isfinite(tspan)) {
            res.error = "simulation step tspan must be positive and finite";
            res.ok = false;
            running = false;
            return false;
        }

        // Ego controller step (LQR + KinematicBicycle)
        const auto [accel_cmd, steer_rate_cmd] = lqr_track_step(cur_ego, planned_traj, cp);
        const SimEgoState next_ego = bicycle_step(cur_ego, accel_cmd, steer_rate_cmd, next_t_us, tspan, cp);

        // 5e. IDMAgentManager.propagate_agents (uses cur_ego BEFORE buffer append!)
        const SimEgoState& mgr_ego = cur_ego;
        get_open_loop(static_cast<int>(iter + 1), mgr_ego, cur_ol);

        // Filter out-of-range agents (d > radius = 100.0)
        const double r_f = spec.obs.radius;
        const double r_sq = r_f * r_f;
        for (auto& ag : idm_agents) {
            if (!ag.active) continue;
            const double dx = ag.cur_box.cx - mgr_ego.cx;
            const double dy = ag.cur_box.cy - mgr_ego.cy;
            if (dx * dx + dy * dy > r_sq) {
                ag.active = false;
            }
        }

        // Build traffic light status sets for iter + 1
        green_lcs.clear();
        red_lcs.clear();
        for (const auto& tl : db.traffic_lights[iter + 1]) {
            if (tl.status == 0) green_lcs.insert(tl.lane_connector_fid);
            else if (tl.status == 2) red_lcs.insert(tl.lane_connector_fid);
        }

        // Ego kinematics & ego_expanded geometry for iter + 1
        const double ego_spd = mgr_ego.speed();
        const double cvx = mgr_ego.vx;
        const double cvy = mgr_ego.vy + mgr_ego.rear_axle_to_center * mgr_ego.angular_vel;
        const EgoExpandedGeom ego_exp = EgoExpandedGeom::build(
            mgr_ego.cx, mgr_ego.cy, mgr_ego.heading, cp.veh_width, cp.veh_length, cvx, cvy, 3.0);

        bool ego_rb_resolved = false;
        int32_t ego_rb_id = -1;
        auto resolve_ego_rb = [&]() -> int32_t {
            if (ego_rb_resolved) return ego_rb_id;
            ego_rb_resolved = true;
            if (last_ego_lane_mgr >= 0 && map.edges[static_cast<size_t>(last_ego_lane_mgr)].is_lane &&
                map.edges[static_cast<size_t>(last_ego_lane_mgr)].polygon.contains(mgr_ego.cx, mgr_ego.cy)) {
                ego_rb_id = map.edges[static_cast<size_t>(last_ego_lane_mgr)].parent_rb;
                return ego_rb_id;
            }
            const int32_t el = map.get_starting_segment(mgr_ego.cx, mgr_ego.cy, mgr_ego.heading).first;
            last_ego_lane_mgr = el;
            ego_rb_id = (el >= 0) ? map.edges[static_cast<size_t>(el)].parent_rb : -1;
            return ego_rb_id;
        };

        // Propagate each active non-stopped IDM agent in insertion order (exact online update!)
        for (size_t ai = 0; ai < idm_agents.size(); ++ai) {
            auto& ag = idm_agents[ai];
            if (!ag.active || ag.is_stopped || ag.path.empty()) continue;

            ag.plan_route(map, green_lcs, red_lcs);
            const auto& end_edge = map.edges[static_cast<size_t>(ag.route.back())];
            if (end_edge.has_speed_limit && end_edge.speed_limit_mps > 0.0) {
                ag.target_velocity = end_edge.speed_limit_mps;
            }

            // O(log M) zero-alloc suffix corridor view on precomputed ag.path_corr!
            const double bp = std::clamp(ag.progress, ag.path.start_p(), ag.path.end_p());
            const auto agent_corr = ag.path_corr.make_suffix_view(bp, ag.path.pts, ag.path.progress);

            // Evaluate ego_expanded rule (exact interPlanX behavior + MIXED RNG!)
            bool keep_ego_exp = false;
            if (agent_corr.aabb.overlaps(ego_exp.aabb)) {
                const Pose2D ap = ag.current_pose();
                int32_t ag_lane = -1;
                if (ag.last_lane >= 0 &&
                    std::find(ag.route.begin(), ag.route.end(), ag.last_lane) != ag.route.end() &&
                    map.edges[static_cast<size_t>(ag.last_lane)].polygon.contains(ap.x, ap.y)) {
                    ag_lane = ag.last_lane;
                } else {
                    for (int32_t lidx : ag.route) {
                        if (map.edges[static_cast<size_t>(lidx)].polygon.contains(ap.x, ap.y)) {
                            ag.last_lane = lidx;
                            ag_lane = lidx;
                            break;
                        }
                    }
                }
                if (ag_lane >= 0 && !map.edges[static_cast<size_t>(ag_lane)].polygon.contains(mgr_ego.cx, mgr_ego.cy)) {
                    const int32_t erb = resolve_ego_rb();
                    const int32_t arb = map.edges[static_cast<size_t>(ag_lane)].parent_rb;
                    bool early_skip = false;
                    if (erb == arb) {
                        const double rel_x = (mgr_ego.cx - ap.x) * std::cos(ap.heading) + (mgr_ego.cy - ap.y) * std::sin(ap.heading);
                        if (rel_x < 0.0 || spec.obs.idm_behavior == IdmAgentsBehavior::ASSERTIVE) early_skip = true;
                    } else if (spec.obs.idm_behavior == IdmAgentsBehavior::DEFAULT) {
                        early_skip = true;
                    }
                    if (!early_skip && agent_corr.intersects_ego_exp(ego_exp)) {
                        if (erb == arb) {
                            if (spec.obs.idm_behavior == IdmAgentsBehavior::MIXED && rng.randint(0, 1)) {
                                keep_ego_exp = false;
                            } else {
                                keep_ego_exp = true;
                            }
                        } else {
                            keep_ego_exp = !ego_exp.intersects_obb(ag.cur_box);
                        }
                    }
                }
            }

            // Query nearest intersecting occupancy object to ag.proj_fp
            enum class NearKind : uint8_t { NONE, EGO, EGO_EXP, AGENT, OPEN_LOOP, STOP_LINE };
            NearKind near_kind = NearKind::NONE;
            size_t near_idx = 0;
            double best_d = std::numeric_limits<double>::infinity();

            // 1. Check ego box
            if (agent_corr.intersects_obb(mgr_ego.box)) {
                const double d = ag.proj_fp.distance_to_obb(mgr_ego.box);
                if (d < best_d) { best_d = d; near_kind = NearKind::EGO; }
            }
            // 2. Check ego_expanded if kept
            if (keep_ego_exp) {
                const double d = ag.proj_fp.distance_to_ego_exp(ego_exp);
                if (d < best_d) { best_d = d; near_kind = NearKind::EGO_EXP; }
            }
            // 3. Check all other active IDM agents (exact 2-pass AABB d2-sorted early-break!)
            if (best_d > 0.0) {
                struct AgCand {
                    size_t oj;
                    double d2;
                };
                AgCand stack_ac[256];
                std::vector<AgCand> heap_ac;
                AgCand* ac = stack_ac;
                size_t n_ac = 0;
                const size_t n_idm = idm_agents.size();
                if (n_idm > 256) {
                    heap_ac.resize(n_idm);
                    ac = heap_ac.data();
                }
                const double best_d2_init = best_d * best_d;
                for (size_t oj = 0; oj < n_idm; ++oj) {
                    if (oj == ai || !idm_agents[oj].active) continue;
                    const auto& oag = idm_agents[oj];
                    if (!agent_corr.aabb.overlaps(oag.proj_fp.aabb)) continue;
                    const double d2 = ag.proj_fp.aabb.min_dist_sq(oag.proj_fp.aabb);
                    if (d2 >= best_d2_init) continue;
                    ac[n_ac++] = {oj, d2};
                }
                if (n_ac > 1) {
                    std::stable_sort(ac, ac + n_ac, [](const AgCand& a, const AgCand& b) {
                        const bool an = std::isnan(a.d2), bn = std::isnan(b.d2);
                        if (an != bn) return !an;
                        return a.d2 < b.d2;
                    });
                }
                for (size_t ci = 0; ci < n_ac; ++ci) {
                    if (ac[ci].d2 >= best_d * best_d) break;
                    const size_t oj = ac[ci].oj;
                    const auto& oag = idm_agents[oj];
                    if (!agent_corr.intersects_corridor(oag.proj_fp)) continue;
                    const double d = ag.proj_fp.distance_to_corridor(oag.proj_fp);
                    if (d < best_d) {
                        best_d = d;
                        near_kind = NearKind::AGENT;
                        near_idx = oj;
                        if (best_d == 0.0) break;
                    }
                }
            }
            // 4. Check open-loop detections (cones & pedestrians)
            if (best_d > 0.0) {
                for (size_t k = 0; k < cur_ol.size(); ++k) {
                    if (!agent_corr.intersects_obb(cur_ol[k].box)) continue;
                    const double d = ag.proj_fp.distance_to_obb(cur_ol[k].box);
                    if (d < best_d) {
                        best_d = d;
                        near_kind = NearKind::OPEN_LOOP;
                        near_idx = k;
                        if (best_d == 0.0) break;
                    }
                }
            }
            // 5. Check relevant red-light stop lines along ag.route
            if (best_d > 0.0 && !red_lcs.empty()) {
                for (int32_t seg_idx : ag.route) {
                    const auto& seg = map.edges[static_cast<size_t>(seg_idx)];
                    if (seg.is_lane || !red_lcs.count(seg.fid)) continue;
                    for (int32_t sl_idx : seg.stop_lines) {
                        const auto& sl_poly = map.stop_lines[static_cast<size_t>(sl_idx)].polygon;
                        if (!agent_corr.intersects_poly(sl_poly)) continue;
                        const double d = ag.proj_fp.distance_to_poly(sl_poly);
                        if (d < best_d) {
                            best_d = d;
                            near_kind = NearKind::STOP_LINE;
                            if (best_d == 0.0) break;
                        }
                    }
                    if (best_d == 0.0) break;
                }
            }

            // Compute lead velocity & propagate IDM agent
            double lead_prog = 0.0, lead_vel = 0.0, lead_lr = 0.0;
            if (near_kind != NearKind::NONE) {
                lead_prog = best_d;
                lead_lr = 0.0;
                const double ag_h = ag.cur_box.heading;
                if ((near_kind == NearKind::EGO || near_kind == NearKind::EGO_EXP) && ag.behavior != AgentBehavior::CAUTIOUS) {
                    lead_vel = ego_spd * std::cos(angle_diff(mgr_ego.heading, ag_h));
                } else if (near_kind == NearKind::AGENT) {
                    const auto& nag = idm_agents[near_idx];
                    lead_vel = nag.velocity * std::cos(angle_diff(nag.cur_box.heading, ag_h));
                } else {
                    lead_vel = 0.0;
                }
            } else {
                lead_prog = ag.path.end_p() - ag.progress;
                lead_vel = 0.0;
                lead_lr = ag.half_l;
            }

            const double nv = idm_step_velocity(
                ag.velocity, lead_prog, lead_vel, lead_lr,
                ag.target_velocity, ag.min_gap, ag.headway, ag.accel_max, ag.decel_max, tspan);
            ag.progress += tspan * ag.velocity;
            ag.velocity = std::max(nv, 0.0);
            ag.update_box_and_fp(tmp_pts);
        }

        cur_ego = next_ego;
        build_obs_snapshot(cur_ol, cur_obs);
        cur_iter = iter + 1;
        return true;
    }
};

NativeSimSession::NativeSimSession() : impl_(std::make_unique<Impl>()) {}
NativeSimSession::~NativeSimSession() = default;
NativeSimSession::NativeSimSession(NativeSimSession&&) noexcept = default;
NativeSimSession& NativeSimSession::operator=(NativeSimSession&&) noexcept = default;

bool NativeSimSession::initialize(
    const ScenarioSpec& spec,
    std::shared_ptr<const NativeMap> map,
    std::shared_ptr<const BaseScenarioDbData> db,
    bool compute_past_history) {
    if (!map || !db) {
        impl_->res.error = "null map or db";
        return false;
    }
    impl_->owned_map = std::move(map);
    impl_->owned_db = std::move(db);
    return impl_->init_core(spec, *impl_->owned_map, *impl_->owned_db, compute_past_history);
}

bool NativeSimSession::step(const std::vector<PlannedTrajSample>& planned_traj) {
    return impl_->step_core(planned_traj);
}

bool NativeSimSession::is_running() const noexcept { return impl_->running; }
size_t NativeSimSession::current_iter() const noexcept { return impl_->cur_iter; }
size_t NativeSimSession::num_frames() const noexcept { return impl_->n_frames; }
double NativeSimSession::database_interval() const noexcept {
    return impl_->db_ptr ? impl_->db_ptr->database_interval : 0.1;
}
int NativeSimSession::history_buffer_size() const noexcept { return impl_->spec.history_buffer_size; }
const std::string& NativeSimSession::error() const noexcept { return impl_->res.error; }
const ScenarioSpec& NativeSimSession::spec() const noexcept { return impl_->spec; }
const NativeMap& NativeSimSession::map() const noexcept { return *impl_->map_ptr; }
const BaseScenarioDbData& NativeSimSession::db() const noexcept { return *impl_->db_ptr; }
const SimResult& NativeSimSession::result() const noexcept { return impl_->res; }
const SimEgoState& NativeSimSession::current_ego() const noexcept { return impl_->cur_ego; }
const std::vector<SimObsObject>& NativeSimSession::current_obs() const noexcept { return impl_->cur_obs; }
const std::vector<int64_t>& NativeSimSession::route_roadblock_fids() const noexcept { return impl_->route_roadblock_fids; }
bool NativeSimSession::has_mission_goal() const noexcept { return impl_->has_mission_goal; }
Pose2D NativeSimSession::mission_goal() const noexcept { return impl_->mission_goal; }
const std::vector<SimEgoState>& NativeSimSession::past_ego() const noexcept { return impl_->past_ego; }
const std::vector<std::vector<SimObsObject>>& NativeSimSession::past_obs() const noexcept { return impl_->past_obs; }
const std::vector<std::string>& NativeSimSession::track_tokens() const noexcept { return impl_->track_tokens; }

const std::vector<SimObsObject>& NativeSimSession::get_obs_frame(int frame_kind, size_t frame_idx) const {
    static const std::vector<SimObsObject> kEmpty;
    if (frame_kind == 0) {
        return (frame_idx < impl_->past_obs.size()) ? impl_->past_obs[frame_idx] : kEmpty;
    }
    if (frame_idx < impl_->res.obs_history.size()) {
        return impl_->res.obs_history[frame_idx];
    }
    if (frame_idx == impl_->cur_iter) {
        return impl_->cur_obs;
    }
    return kEmpty;
}

int64_t NativeSimSession::get_obs_frame_timestamp(int /*frame_kind*/, size_t /*frame_idx*/) const noexcept {
    return impl_->db_ptr && !impl_->db_ptr->timestamps_us.empty() ? impl_->db_ptr->timestamps_us[0] : 0;
}

SimResult simulate_scenario(
    const ScenarioSpec& spec,
    const NativeMap& map,
    const BaseScenarioDbData& db) {
    NativeSimSession::Impl sess;
    if (!sess.init_core(spec, map, db, /*compute_past_history=*/false)) {
        return std::move(sess.res);
    }

    NativeMobilPlanner planner(map, spec.planner, spec.controller);
    planner.initialize_route_plan(sess.expert_rb_indices, sess.has_mission_goal, sess.mission_goal);

    // Track previous-step velocities for MOBIL follower acceleration (keyed by unique track_key, never track_id)
    std::unordered_map<uint64_t, double> prev_vel_by_tkey;
    for (const auto& o : sess.cur_obs) prev_vel_by_tkey[o.track_key] = o.speed;
    double prev_ego_time_s = static_cast<double>(sess.cur_ego.timestamp_us) * 1e-6 - db.database_interval;

    std::vector<PlannedTrajSample> planned_traj;
    planned_traj.reserve(32);

    while (sess.running && sess.cur_iter < sess.n_frames) {
        const size_t iter = sess.cur_iter;
        planner.compute_trajectory(
            sess.cur_ego, sess.cur_obs, prev_vel_by_tkey, prev_ego_time_s,
            db.traffic_lights[iter], planned_traj, sess.tmp_pts);

        // Save current obs velocities & timestamp as prev for next step BEFORE step_core mutates cur_obs/cur_ego
        prev_vel_by_tkey.clear();
        for (const auto& o : sess.cur_obs) prev_vel_by_tkey[o.track_key] = o.speed;
        prev_ego_time_s = static_cast<double>(sess.cur_ego.timestamp_us) * 1e-6;

        if (!sess.step_core(planned_traj)) {
            break;
        }
    }
    return std::move(sess.res);
}

}  // namespace interplan_fast
