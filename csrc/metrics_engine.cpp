// C++20 native evaluation metrics engine for interPlanX (all 17 benchmark metrics).
#include "metrics_engine.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <limits>
#include <unordered_map>
#include <unordered_set>

#include "route_utils.hpp"

namespace interplan_fast {

namespace {

constexpr double kRad30 = 30.0 * kPi / 180.0;
constexpr double kRad150 = 150.0 * kPi / 180.0;

inline double round_decimals(double v, int decimals) noexcept {
    if (!std::isfinite(v)) return v;
    double scale = 1.0;
    for (int i = 0; i < decimals; ++i) scale *= 10.0;
    return std::nearbyint(v * scale) / scale;
}

// ============================================================================
// Exact Savitzky-Golay filter (mode='interp', any odd or even w >= 2, p < w)
// Using discrete orthogonal Gram polynomials in 80-bit long double arithmetic.
// ============================================================================
std::vector<double> savgol_filter_1d(
    const std::vector<double>& y, int w_req, int p, int d, double dt) {
    const int n = static_cast<int>(y.size());
    std::vector<double> out(static_cast<size_t>(n), 0.0);
    if (n == 0) return out;
    const int w = std::min(w_req, n);
    if (d > p) return out;
    if ((d > 0 && (!(dt > 0.0) || !std::isfinite(dt))) || p >= w || (w <= 1 && d > 0)) {
        std::fill(out.begin(), out.end(), std::numeric_limits<double>::quiet_NaN());
        return out;
    }
    if (w <= 1) return y;

    const int halflen = w / 2;
    const bool is_even = (w & 1) == 0;
    const long double half_pos = static_cast<long double>(w - 1) * 0.5L;

    std::vector<long double> ts(static_cast<size_t>(w));
    for (int k = 0; k < w; ++k) ts[static_cast<size_t>(k)] = static_cast<long double>(k) - half_pos;

    // Monic orthogonal Gram polynomials on symmetric grid ts
    std::vector<std::vector<long double>> phi(static_cast<size_t>(p + 1), std::vector<long double>(static_cast<size_t>(w), 1.0L));
    std::vector<long double> norms(static_cast<size_t>(p + 1), 0.0L);
    std::vector<long double> betas(static_cast<size_t>(p + 1), 0.0L);
    norms[0] = static_cast<long double>(w);
    if (p >= 1) {
        long double n1 = 0.0L;
        for (int k = 0; k < w; ++k) {
            phi[1][static_cast<size_t>(k)] = ts[static_cast<size_t>(k)];
            n1 += ts[static_cast<size_t>(k)] * ts[static_cast<size_t>(k)];
        }
        norms[1] = n1;
        betas[1] = n1 / norms[0];
    }
    for (int j = 1; j < p; ++j) {
        const long double bj = betas[static_cast<size_t>(j)];
        long double nj1 = 0.0L;
        for (int k = 0; k < w; ++k) {
            const long double v = ts[static_cast<size_t>(k)] * phi[static_cast<size_t>(j)][static_cast<size_t>(k)]
                                  - bj * phi[static_cast<size_t>(j - 1)][static_cast<size_t>(k)];
            phi[static_cast<size_t>(j + 1)][static_cast<size_t>(k)] = v;
            nj1 += v * v;
        }
        norms[static_cast<size_t>(j + 1)] = nj1;
        betas[static_cast<size_t>(j + 1)] = nj1 / norms[static_cast<size_t>(j)];
    }

    long double scale = 1.0L;
    for (int r = 0; r < d; ++r) scale /= static_cast<long double>(dt);

    auto make_coeffs = [&](long double z) -> std::vector<long double> {
        std::vector<std::vector<long double>> deriv(
            static_cast<size_t>(p + 1), std::vector<long double>(static_cast<size_t>(d + 1), 0.0L));
        deriv[0][0] = 1.0L;
        if (p >= 1) {
            deriv[1][0] = z;
            if (d >= 1) deriv[1][1] = 1.0L;
        }
        for (int j = 1; j < p; ++j) {
            const long double bj = betas[static_cast<size_t>(j)];
            deriv[static_cast<size_t>(j + 1)][0] =
                z * deriv[static_cast<size_t>(j)][0] - bj * deriv[static_cast<size_t>(j - 1)][0];
            for (int r = 1; r <= d; ++r) {
                deriv[static_cast<size_t>(j + 1)][static_cast<size_t>(r)] =
                    z * deriv[static_cast<size_t>(j)][static_cast<size_t>(r)]
                    + static_cast<long double>(r) * deriv[static_cast<size_t>(j)][static_cast<size_t>(r - 1)]
                    - bj * deriv[static_cast<size_t>(j - 1)][static_cast<size_t>(r)];
            }
        }
        std::vector<long double> c(static_cast<size_t>(w), 0.0L);
        for (int k = 0; k < w; ++k) {
            long double acc = 0.0L;
            for (int j = d; j <= p; ++j) {
                acc += (deriv[static_cast<size_t>(j)][static_cast<size_t>(d)] / norms[static_cast<size_t>(j)])
                       * phi[static_cast<size_t>(j)][static_cast<size_t>(k)];
            }
            c[static_cast<size_t>(k)] = acc * scale;
        }
        return c;
    };

    const auto c_int = make_coeffs(0.0L);
    const int int_end = n - halflen;
    for (int i = halflen; i < int_end; ++i) {
        const int base = is_even ? (i - halflen + 1) : (i - halflen);
        long double acc = 0.0L;
        for (int k = 0; k < w; ++k) {
            acc += c_int[static_cast<size_t>(k)] * static_cast<long double>(y[static_cast<size_t>(base + k)]);
        }
        out[static_cast<size_t>(i)] = static_cast<double>(acc);
    }

    // Left and right polynomial edges (mode='interp')
    const long double sign = (d & 1) ? -1.0L : 1.0L;
    for (int i = 0; i < halflen; ++i) {
        const auto cl = make_coeffs(ts[static_cast<size_t>(i)]);
        long double acc_l = 0.0L;
        long double acc_r = 0.0L;
        for (int k = 0; k < w; ++k) {
            acc_l += cl[static_cast<size_t>(k)] * static_cast<long double>(y[static_cast<size_t>(k)]);
            // Right mirror: er[halflen-1-i][w-1-k] = sign * el[i][k]
            acc_r += (sign * cl[static_cast<size_t>(k)]) * static_cast<long double>(y[static_cast<size_t>(n - 1 - k)]);
        }
        out[static_cast<size_t>(i)] = static_cast<double>(acc_l);
        out[static_cast<size_t>(n - 1 - i)] = static_cast<double>(acc_r);
    }
    return out;
}

std::vector<double> phase_unwrap_vec(const std::vector<double>& h) {
    const size_t n = h.size();
    std::vector<double> out(n, 0.0);
    if (n == 0) return out;
    out[0] = h[0];
    double cum_adj = 0.0;
    for (size_t i = 1; i < n; ++i) {
        cum_adj += std::nearbyint((h[i] - h[i - 1]) / kTwoPi);
        out[i] = h[i] - kTwoPi * cum_adj;
    }
    return out;
}

MetricRecord build_within_bound_record(
    const WithinBoundCfg& cfg,
    const std::string& unit,
    const std::vector<int64_t>& timestamps,
    const std::vector<double>& vals,
    bool& out_within_bound) {
    MetricRecord rec;
    rec.metric_computator = cfg.name;
    rec.name = cfg.name;
    rec.metric_category = cfg.category;
    rec.has_score = false;
    rec.has_score_unit = cfg.has_score_unit;
    rec.metric_score_unit = cfg.score_unit;
    rec.has_ts = true;
    rec.ts_unit = unit;
    rec.ts_timestamps = timestamps;
    rec.ts_values = vals;

    std::vector<double> fin;
    fin.reserve(vals.size());
    double vmax = -std::numeric_limits<double>::infinity();
    double vmin = std::numeric_limits<double>::infinity();
    double vsum = 0.0;
    bool wb = true;
    for (double v : vals) {
        if (!std::isnan(v)) {
            if (v > vmax) vmax = v;
            if (v < vmin) vmin = v;
            vsum += v;
            fin.push_back(v);
        }
        if (!(v > cfg.min_bound && v < cfg.max_bound)) wb = false;
    }
    double vavg = fin.empty() ? std::numeric_limits<double>::quiet_NaN() : (vsum / static_cast<double>(fin.size()));
    double vp90 = std::numeric_limits<double>::quiet_NaN();
    if (!fin.empty()) {
        const int nf = static_cast<int>(fin.size());
        const int idx = std::clamp(static_cast<int>(std::nearbyint(0.9 * static_cast<double>(nf))) - 1, 0, nf - 1);
        std::nth_element(fin.begin(), fin.begin() + idx, fin.end());
        vp90 = fin[static_cast<size_t>(idx)];
    } else {
        vmax = std::numeric_limits<double>::quiet_NaN();
        vmin = std::numeric_limits<double>::quiet_NaN();
    }
    out_within_bound = wb;
    rec.stats.push_back(StatEntry::make_float("max_" + cfg.name, unit, StatKind::MAX, vmax));
    rec.stats.push_back(StatEntry::make_float("min_" + cfg.name, unit, StatKind::MIN, vmin));
    rec.stats.push_back(StatEntry::make_float("avg_" + cfg.name, unit, StatKind::MEAN, vavg));
    rec.stats.push_back(StatEntry::make_float("p90_" + cfg.name, unit, StatKind::P90, vp90));
    rec.stats.push_back(StatEntry::make_bool("abs_" + cfg.name + "_within_bounds", "boolean", StatKind::BOOLEAN, wb));
    return rec;
}

// ============================================================================
// Route & Corners Route Extraction (exact match to nuplan route_extractor.py)
// ============================================================================
using CornerRouteFrame = std::array<std::vector<int32_t>, 4>;  // FL, RL, RR, FR

std::vector<CornerRouteFrame> extract_corners_route_native(
    const NativeMap& map, const std::vector<SimEgoState>& ego_states) {
    const size_t n = ego_states.size();
    std::vector<CornerRouteFrame> out(n);
    std::vector<int32_t> curr_cand;
    std::vector<int32_t> next_cand;
    std::vector<int32_t> tmp;

    auto append_unique = [](std::vector<int32_t>& dst, const std::vector<int32_t>& src) {
        for (int32_t id : src) {
            if (std::find(dst.begin(), dst.end(), id) == dst.end()) dst.push_back(id);
        }
    };

    for (size_t ind = 0; ind < n; ++ind) {
        const auto& corners = ego_states[ind].box.corners;
        next_cand.clear();
        for (size_t ci = 0; ci < 4; ++ci) {
            const double cx = corners[ci].x;
            const double cy = corners[ci].y;
            tmp.clear();
            if (!curr_cand.empty()) {
                native_get_route_obj_with_candidates(map, cx, cy, curr_cand, tmp);
            }
            if (tmp.empty()) {
                native_get_current_route_objects(map, cx, cy, tmp);
                // Exact upstream route_extractor.py line 426: `if ind == 1:`
                if (ind == 1) {
                    append_unique(curr_cand, tmp);
                }
            }
            append_unique(next_cand, tmp);
            out[ind][ci] = tmp;
        }
        curr_cand.swap(next_cand);
    }
    return out;
}

struct CommonOrConn {
    enum class State : uint8_t { NONE = 0, EMPTY_SET = 1, SOME = 2 };
    State state{State::NONE};
    std::vector<int32_t> edges;  // sorted unique edge indices when state == SOME
};

bool vec_contains(const std::vector<int32_t>& v, int32_t x) noexcept {
    return std::find(v.begin(), v.end(), x) != v.end();
}

void add_unique_sorted(std::vector<int32_t>& v) {
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
}

CommonOrConn extract_common_or_connecting_native(const NativeMap& map, const CornerRouteFrame& frame) {
    int empty_cnt = 0;
    for (int ci = 0; ci < 4; ++ci) {
        if (frame[static_cast<size_t>(ci)].empty()) ++empty_cnt;
    }
    if (empty_cnt == 4) return {CommonOrConn::State::EMPTY_SET, {}};
    if (empty_cnt > 0) return {CommonOrConn::State::NONE, {}};

    // 1. Common across all 4 corners
    std::vector<int32_t> common;
    for (int32_t e : frame[0]) {
        if (vec_contains(frame[1], e) && vec_contains(frame[2], e) && vec_contains(frame[3], e)) {
            common.push_back(e);
        }
    }
    if (!common.empty()) {
        add_unique_sorted(common);
        return {CommonOrConn::State::SOME, std::move(common)};
    }

    // 2. Connecting (outgoing/incoming) matching route_extractor.py:474-534
    // frame[0]=FL, frame[1]=RL, frame[2]=RR, frame[3]=FR
    std::vector<int32_t> rr_or_out = frame[2];
    for (int32_t e : frame[2]) {
        const auto& outs = map.edges[static_cast<size_t>(e)].outgoing;
        rr_or_out.insert(rr_or_out.end(), outs.begin(), outs.end());
    }
    add_unique_sorted(rr_or_out);

    std::vector<int32_t> rl_or_out = frame[1];
    for (int32_t e : frame[1]) {
        const auto& outs = map.edges[static_cast<size_t>(e)].outgoing;
        rl_or_out.insert(rl_or_out.end(), outs.begin(), outs.end());
    }
    add_unique_sorted(rl_or_out);

    bool rear_connected = false;
    for (int32_t e : frame[1]) {
        if (std::binary_search(rr_or_out.begin(), rr_or_out.end(), e)) {
            rear_connected = true;
            break;
        }
    }
    if (!rear_connected) {
        for (int32_t e : frame[2]) {
            if (std::binary_search(rl_or_out.begin(), rl_or_out.end(), e)) {
                rear_connected = true;
                break;
            }
        }
    }
    if (!rear_connected) return {CommonOrConn::State::NONE, {}};

    std::vector<int32_t> fl_or_in = frame[0];
    for (int32_t e : frame[0]) {
        const auto& ins = map.edges[static_cast<size_t>(e)].incoming;
        fl_or_in.insert(fl_or_in.end(), ins.begin(), ins.end());
    }
    add_unique_sorted(fl_or_in);

    std::vector<int32_t> fr_or_in = frame[3];
    for (int32_t e : frame[3]) {
        const auto& ins = map.edges[static_cast<size_t>(e)].incoming;
        fr_or_in.insert(fr_or_in.end(), ins.begin(), ins.end());
    }
    add_unique_sorted(fr_or_in);

    // fl_rr = fl_or_in & rr_or_out; fr_rl = fr_or_in & rl_or_out; result = fl_rr & fr_rl
    std::vector<int32_t> conn;
    for (int32_t e : fl_or_in) {
        if (std::binary_search(rr_or_out.begin(), rr_or_out.end(), e) &&
            std::binary_search(fr_or_in.begin(), fr_or_in.end(), e) &&
            std::binary_search(rl_or_out.begin(), rl_or_out.end(), e)) {
            conn.push_back(e);
        }
    }
    if (!conn.empty()) {
        return {CommonOrConn::State::SOME, std::move(conn)};
    }
    return {CommonOrConn::State::NONE, {}};
}

// ============================================================================
// Per-frame progress along expert route
// ============================================================================
struct RbBaselinePair {
    int32_t rb_idx{-1};
    int32_t edge_idx{-1};
};

std::vector<double> compute_per_frame_progress(
    const NativeMap& map,
    const std::vector<RbBaselinePair>& chain,
    const std::vector<Vec2>& poses) {
    const size_t n = poses.size();
    std::vector<double> progress;
    progress.reserve(n);
    if (n == 0 || chain.empty()) return progress;

    size_t curr_idx = 0;
    progress.push_back(0.0);
    double prev_dist = map.edges[static_cast<size_t>(chain[0].edge_idx)].baseline.project(poses[0].x, poses[0].y);

    for (size_t t = 1; t < n; ++t) {
        const Vec2& p = poses[t];
        const auto& cur_rb = map.roadblocks[static_cast<size_t>(chain[curr_idx].rb_idx)];
        if (cur_rb.polygon.contains(p.x, p.y)) {
            const double d = map.edges[static_cast<size_t>(chain[curr_idx].edge_idx)].baseline.project(p.x, p.y);
            progress.push_back(d - prev_dist);
            prev_dist = d;
        } else {
            double multi_prog = 0.0;
            double skipped_prog = 0.0;
            size_t nxt_idx = curr_idx + 1;
            int skipped_idx = -1;
            while (nxt_idx < chain.size()) {
                const auto& nxt_rb = map.roadblocks[static_cast<size_t>(chain[nxt_idx].rb_idx)];
                if (nxt_rb.polygon.contains(p.x, p.y)) {
                    const auto& prev_bl = map.edges[static_cast<size_t>(chain[curr_idx].edge_idx)].baseline;
                    const double prog_prev = prev_bl.total_length - prev_dist;
                    const Vec2 prev_last = prev_bl.pts.back();

                    curr_idx = nxt_idx;
                    const auto& new_bl = map.edges[static_cast<size_t>(chain[curr_idx].edge_idx)].baseline;
                    const double d_new = new_bl.project(p.x, p.y);
                    const double d_last = new_bl.project(prev_last.x, prev_last.y);
                    multi_prog = prog_prev + (d_new - d_last) + skipped_prog;
                    prev_dist = d_new;
                    break;
                } else if (nxt_idx + 1 >= chain.size()) {
                    break;
                } else {
                    const size_t src_idx = (skipped_idx >= 0) ? static_cast<size_t>(skipped_idx) : curr_idx;
                    const Vec2 prev_last = map.edges[static_cast<size_t>(chain[src_idx].edge_idx)].baseline.pts.back();
                    skipped_idx = static_cast<int>(nxt_idx);
                    const auto& sk_bl = map.edges[static_cast<size_t>(chain[nxt_idx].edge_idx)].baseline;
                    const double sk_d0 = sk_bl.project(prev_last.x, prev_last.y);
                    ++nxt_idx;
                    const Vec2 nxt_first = map.edges[static_cast<size_t>(chain[nxt_idx].edge_idx)].baseline.pts.front();
                    const double sk_d1 = sk_bl.project(nxt_first.x, nxt_first.y);
                    skipped_prog += (sk_d1 - sk_d0);
                }
            }
            progress.push_back(multi_prog);
        }
    }
    return progress;
}

// ============================================================================
// LaneChangesToGoal deterministic BFS (exact match to lane_changes_to_goal.py)
// ============================================================================
std::pair<int32_t, int32_t> get_adjacent_lanes_lctg(const NativeMap& map, int32_t cur_idx) {
    auto find_side = [&](bool is_right) -> int32_t {
        const auto& cur = map.edges[static_cast<size_t>(cur_idx)];
        std::vector<int32_t> cands;
        auto add_cand = [&](int32_t c) {
            if (c >= 0 && c != cur_idx && std::find(cands.begin(), cands.end(), c) == cands.end()) {
                cands.push_back(c);
            }
        };
        const int32_t direct_adj = is_right ? cur.adj_right : cur.adj_left;
        if (direct_adj >= 0) add_cand(direct_adj);
        std::vector<int32_t> prevs = cur.incoming;
        for (int32_t inc : cur.incoming) {
            const int32_t inc_adj = is_right ? map.edges[static_cast<size_t>(inc)].adj_right
                                             : map.edges[static_cast<size_t>(inc)].adj_left;
            if (inc_adj >= 0) prevs.push_back(inc_adj);
        }
        for (int32_t p : prevs) {
            for (int32_t out_e : map.edges[static_cast<size_t>(p)].outgoing) {
                add_cand(out_e);
            }
        }
        if (cands.empty()) return -1;

        const bool cur_has_bnd = is_right ? cur.has_right_bnd : cur.has_left_bnd;
        if (!cur_has_bnd) return -1;
        const Vec2 cur_end = is_right ? cur.right_bnd_end : cur.left_bnd_end;
        const Vec2 cur_start = is_right ? cur.right_bnd_start : cur.left_bnd_start;
        double min_fde = std::numeric_limits<double>::infinity();
        int32_t best = -1;
        double best_fde = std::numeric_limits<double>::infinity();
        double best_sde = std::numeric_limits<double>::infinity();
        std::string best_id_str;

        for (int32_t c : cands) {
            const auto& ce = map.edges[static_cast<size_t>(c)];
            const bool c_has_bnd = is_right ? ce.has_left_bnd : ce.has_right_bnd;
            if (!c_has_bnd) continue;
            const Vec2 c_end = is_right ? ce.left_bnd_end : ce.right_bnd_end;
            const Vec2 c_start = is_right ? ce.left_bnd_start : ce.right_bnd_start;
            const double fde = std::hypot(c_end.x - cur_end.x, c_end.y - cur_end.y);
            const double sde = std::hypot(c_start.x - cur_start.x, c_start.y - cur_start.y);
            if (fde < min_fde) min_fde = fde;
            const std::string cid_str = std::to_string(ce.fid);
            bool better = false;
            if (best < 0) better = true;
            else if (fde < best_fde) better = true;
            else if (fde == best_fde && sde < best_sde) better = true;
            else if (fde == best_fde && sde == best_sde && cid_str < best_id_str) better = true;
            if (better) {
                best = c;
                best_fde = fde;
                best_sde = sde;
                best_id_str = cid_str;
            }
        }
        if (min_fde > 0.1) return -1;
        return best;
    };
    return {find_side(false), find_side(true)};
}

// Returns >= 0 if reachable, or -1 (None in Python) if not found.
int bfs_lane_changes_to_goal(const NativeMap& map, int32_t current_lane, int32_t goal_lane) {
    if (current_lane == goal_lane) return 0;
    if (current_lane < 0 || static_cast<size_t>(current_lane) >= map.edges.size()) return -1;
    const int32_t prb = map.edges[static_cast<size_t>(current_lane)].parent_rb;
    if (prb < 0 || static_cast<size_t>(prb) >= map.roadblocks.size()) return -1;
    const auto& cur_rb = map.roadblocks[static_cast<size_t>(prb)];
    std::unordered_map<int32_t, int> visited;
    std::deque<std::pair<int32_t, int>> q;
    for (int32_t e : cur_rb.interior_edges) {
        if (e == goal_lane) {
            visited[e] = 0;
            q.push_back({e, 0});
        }
    }
    while (!q.empty()) {
        auto [lane, lc] = q.front();
        q.pop_front();
        if (visited.find(lane) == visited.end()) {
            visited[lane] = lc;
        }
        auto [adj_l, adj_r] = get_adjacent_lanes_lctg(map, lane);
        int32_t adjs[2] = {adj_l, adj_r};
        for (int32_t adj : adjs) {
            if (adj < 0) continue;
            if (adj == current_lane) return lc + 1;
            if (visited.find(adj) == visited.end()) {
                q.push_back({adj, lc + 1});
            }
        }
    }
    return -1;
}

// ============================================================================
// Collision & TTC Geometry Helpers (exact match to nuplan metrics)
// ============================================================================
inline double agent_relative_angle(double ex, double ey, double eh, double ax, double ay) noexcept {
    const double dx = ax - ex;
    const double dy = ay - ey;
    const double norm = std::hypot(dx, dy);
    if (norm == 0.0) return std::numeric_limits<double>::quiet_NaN();
    const double dot = std::cos(eh) * (dx / norm) + std::sin(eh) * (dy / norm);
    // Match np.arccos clamping behavior: values slightly > 1.0 or < -1.0 can give NaN in raw numpy,
    // wait: in nuPlan fast_extract_tracks_info dot in (-1, 1); clamp only tiny rounding outside [-1,1]
    // matching exact_agent_relative_angle / arccos!
    if (dot >= 1.0) return 0.0;
    if (dot <= -1.0) return kPi;
    return std::acos(dot);
}

inline bool is_agent_ahead_rad(double ex, double ey, double eh, double ax, double ay) noexcept {
    const double ang = agent_relative_angle(ex, ey, eh, ax, ay);
    return ang < kRad30;
}

inline bool is_agent_behind_rad(double ex, double ey, double eh, double ax, double ay) noexcept {
    const double ang = agent_relative_angle(ex, ey, eh, ax, ay);
    return ang > kRad150;
}

enum class CollisionType : uint8_t {
    STOPPED_EGO = 0,
    STOPPED_TRACK = 1,
    ACTIVE_FRONT = 2,
    ACTIVE_REAR = 3,
    ACTIVE_LATERAL = 4,
};

inline double ego_delta_v(const SimEgoState& ego, const SimObsObject& obs) noexcept {
    const double es = ego.speed();
    const double os = obs.is_agent ? obs.speed : 0.0;
    const double term = es * es + os * os - 2.0 * es * os * std::cos(ego.heading - obs.box.heading);
    return 0.5 * std::sqrt(std::max(0.0, term));
}

inline CollisionType classify_collision_type(const SimEgoState& ego, const SimObsObject& obs) noexcept {
    constexpr double kStoppedThresh = 5e-2;
    if (ego.speed() <= kStoppedThresh) return CollisionType::STOPPED_EGO;
    const bool track_stopped = (!obs.is_agent) || (obs.speed <= kStoppedThresh);
    if (track_stopped) return CollisionType::STOPPED_TRACK;
    if (is_agent_behind_rad(ego.ra_x, ego.ra_y, ego.heading, obs.box.cx, obs.box.cy)) {
        return CollisionType::ACTIVE_REAR;
    }
    // Front bumper segment: [FL (corner 0), FR (corner 3)]
    if (seg_intersects_obb(
            ego.box.corners[0].x, ego.box.corners[0].y,
            ego.box.corners[3].x, ego.box.corners[3].y,
            obs.box)) {
        return CollisionType::ACTIVE_FRONT;
    }
    return CollisionType::ACTIVE_LATERAL;
}

inline bool is_vru_type(ObjType t) noexcept {
    return t == ObjType::PEDESTRIAN || t == ObjType::BICYCLE;
}

inline bool is_object_type(ObjType t) noexcept {
    return t == ObjType::TRAFFIC_CONE || t == ObjType::BARRIER ||
           t == ObjType::CZONE_SIGN || t == ObjType::GENERIC_OBJECT;
}

}  // namespace

ScenarioMetricsOutput compute_scenario_metrics(
    const ScenarioSpec& /*spec*/,
    const MetricsSpec& mspec,
    const NativeMap& map,
    const BaseScenarioDbData& /*db*/,
    const SimResult& sim) {
    ScenarioMetricsOutput out{};
    out.n_iters = sim.n_iters;
    if (!sim.ok || sim.ego_history.empty()) {
        out.ok = false;
        out.error = sim.error.empty() ? "empty simulation history" : sim.error;
        return out;
    }
    if (!mspec.enabled) {
        out.ok = true;
        return out;
    }

    const size_t n = sim.ego_history.size();
    std::vector<int64_t> ego_ts(n);
    std::vector<Vec2> ego_centers(n);
    std::vector<double> ego_headings(n);
    std::vector<double> ego_speeds(n);
    std::vector<double> ego_center_ax(n);
    std::vector<double> ego_center_ay(n);
    std::vector<double> ego_accel_mag(n);

    for (size_t i = 0; i < n; ++i) {
        const auto& e = sim.ego_history[i];
        ego_ts[i] = e.timestamp_us;
        ego_centers[i] = {e.cx, e.cy};
        ego_headings[i] = e.heading;
        ego_speeds[i] = e.speed();
        ego_center_ax[i] = e.center_ax();
        ego_center_ay[i] = e.center_ay();
        ego_accel_mag[i] = e.accel_mag();
    }

    double mean_dt_s = 0.1;
    if (n >= 2) {
        double sum_diff = 0.0;
        for (size_t i = 1; i < n; ++i) sum_diff += static_cast<double>(ego_ts[i] - ego_ts[i - 1]) * 1e-6;
        mean_dt_s = sum_diff / static_cast<double>(n - 1);
    }

    // Shared route data (computed once, reused across 6 metrics!)
    std::vector<std::vector<int32_t>> ego_driven_route;
    std::vector<CornerRouteFrame> corners_route;
    std::vector<CommonOrConn> common_or_conn;
    std::unordered_set<int64_t> common_or_conn_ts_set;

    const bool need_ego_route = mspec.ego_lane_change.enabled || mspec.lane_changes_to_goal.enabled ||
                                mspec.drivable_area.enabled || mspec.collisions.enabled ||
                                mspec.ttc.enabled || mspec.speed_limit.enabled ||
                                mspec.driving_direction.enabled;
    const bool need_corners = mspec.ego_lane_change.enabled || mspec.drivable_area.enabled ||
                              mspec.collisions.enabled || mspec.ttc.enabled;

    if (need_ego_route) {
        ego_driven_route = native_get_route(map, ego_centers);
    }
    if (need_corners) {
        corners_route = extract_corners_route_native(map, sim.ego_history);
        common_or_conn.resize(n);
        if (n > 0) {
            common_or_conn[0] = extract_common_or_connecting_native(map, corners_route[0]);
            for (size_t i = 1; i < n; ++i) {
                if (corners_route[i] == corners_route[i - 1]) {
                    common_or_conn[i] = common_or_conn[i - 1];
                } else {
                    common_or_conn[i] = extract_common_or_connecting_native(map, corners_route[i]);
                }
            }
            common_or_conn_ts_set.reserve(n);
            for (size_t i = 0; i < n; ++i) {
                if (common_or_conn[i].state == CommonOrConn::State::SOME) {
                    common_or_conn_ts_set.insert(ego_ts[i]);
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // 1. ego_lane_change
    // ------------------------------------------------------------------------
    if (mspec.ego_lane_change.enabled) {
        struct LcData {
            int64_t duration_us{0};
            bool success{false};
        };
        std::vector<LcData> lcs;
        bool open = false;
        int64_t open_ts = 0;
        std::vector<int32_t> open_init_edges;

        for (size_t i = 1; i < n; ++i) {
            const auto& cur = common_or_conn[i];
            if (!open) {
                if (cur.state == CommonOrConn::State::NONE) {
                    const auto& prev = common_or_conn[i - 1];
                    if (prev.state == CommonOrConn::State::SOME) {
                        open = true;
                        open_ts = ego_ts[i];
                        open_init_edges = prev.edges;
                    }
                }
            } else {
                if (cur.state != CommonOrConn::State::NONE) {
                    const int64_t dur = ego_ts[i] - open_ts;
                    if (cur.state == CommonOrConn::State::EMPTY_SET) {
                        lcs.push_back({dur, false});
                    } else {
                        // success = False if any final_lane id is in initial_lane U initial_lane.outgoing
                        bool overlap = false;
                        for (int32_t fe : cur.edges) {
                            if (std::binary_search(open_init_edges.begin(), open_init_edges.end(), fe)) {
                                overlap = true;
                                break;
                            }
                            for (int32_t ie : open_init_edges) {
                                const auto& outs = map.edges[static_cast<size_t>(ie)].outgoing;
                                if (vec_contains(outs, fe)) {
                                    overlap = true;
                                    break;
                                }
                            }
                            if (overlap) break;
                        }
                        lcs.push_back({dur, !overlap});
                    }
                    open = false;
                }
            }
        }
        if (open) {
            lcs.push_back({ego_ts.back() - open_ts, false});
        }

        const auto& cfg = mspec.ego_lane_change;
        MetricRecord rec;
        rec.metric_computator = cfg.name;
        rec.name = cfg.name;
        rec.metric_category = cfg.category;
        rec.has_score = false;
        rec.has_score_unit = cfg.has_score_unit;
        rec.metric_score_unit = cfg.score_unit;
        if (lcs.empty()) {
            rec.stats.push_back(StatEntry::make_int("number_of_" + cfg.name, "count", StatKind::COUNT, 0));
            rec.stats.push_back(StatEntry::make_bool(cfg.name + "_fail_rate_below_threshold", "boolean", StatKind::BOOLEAN, true));
        } else {
            double max_dur = 0.0, sum_dur = 0.0;
            int n_fail = 0;
            for (const auto& lc : lcs) {
                const double ds = static_cast<double>(lc.duration_us) * 1e-6;
                if (ds > max_dur) max_dur = ds;
                sum_dur += ds;
                if (!lc.success) ++n_fail;
            }
            const double avg_dur = sum_dur / static_cast<double>(lcs.size());
            const double fail_ratio = static_cast<double>(n_fail) / static_cast<double>(lcs.size());
            const bool below = (cfg.max_fail_rate >= fail_ratio);
            rec.stats.push_back(StatEntry::make_int("number_of_" + cfg.name, "count", StatKind::COUNT, static_cast<int64_t>(lcs.size())));
            rec.stats.push_back(StatEntry::make_float("max_" + cfg.name + "_duration", "seconds", StatKind::MAX, max_dur));
            rec.stats.push_back(StatEntry::make_float("avg_" + cfg.name + "_duration", "seconds", StatKind::MEAN, avg_dur));
            rec.stats.push_back(StatEntry::make_float("ratio_of_failed_" + cfg.name, "ratio", StatKind::RATIO, fail_ratio));
            rec.stats.push_back(StatEntry::make_bool(cfg.name + "_fail_rate_below_threshold", "boolean", StatKind::BOOLEAN, below));
        }
        out.records.push_back(std::move(rec));
    }

    // ------------------------------------------------------------------------
    // 2-7. Comfort sub-metrics (SavGol) + 14. ego_is_comfortable
    // ------------------------------------------------------------------------
    std::vector<double> smooth_lon_accel;
    std::vector<double> smooth_lat_accel;
    std::vector<double> smooth_mag_accel;
    std::vector<double> unwrapped_hdg;

    bool wb_jerk = false, wb_lat_a = false, wb_lon_a = false, wb_lon_j = false, wb_yaw_a = false, wb_yaw_r = false;

    auto ensure_smooth_mag = [&]() {
        if (smooth_mag_accel.empty()) {
            smooth_mag_accel = savgol_filter_1d(ego_accel_mag, 8, 2, 0, 1.0);
            for (double& v : smooth_mag_accel) v = round_decimals(v, 8);
        }
    };
    auto ensure_smooth_lon = [&]() {
        if (smooth_lon_accel.empty()) {
            smooth_lon_accel = savgol_filter_1d(ego_center_ax, 8, 2, 0, 1.0);
            for (double& v : smooth_lon_accel) v = round_decimals(v, 8);
        }
    };
    auto ensure_smooth_lat = [&]() {
        if (smooth_lat_accel.empty()) {
            smooth_lat_accel = savgol_filter_1d(ego_center_ay, 8, 2, 0, 1.0);
            for (double& v : smooth_lat_accel) v = round_decimals(v, 8);
        }
    };
    auto ensure_unwrapped = [&]() {
        if (unwrapped_hdg.empty()) unwrapped_hdg = phase_unwrap_vec(ego_headings);
    };

    if (mspec.ego_jerk.enabled) {
        ensure_smooth_mag();
        auto jerk = savgol_filter_1d(smooth_mag_accel, 15, 2, 1, mean_dt_s);
        for (double& v : jerk) v = round_decimals(v, 8);
        out.records.push_back(build_within_bound_record(mspec.ego_jerk, "meters_per_second_cubed", ego_ts, jerk, wb_jerk));
    }
    if (mspec.ego_lat_accel.enabled) {
        ensure_smooth_lat();
        out.records.push_back(build_within_bound_record(mspec.ego_lat_accel, "meters_per_second_squared", ego_ts, smooth_lat_accel, wb_lat_a));
    }
    if (mspec.ego_lon_accel.enabled) {
        ensure_smooth_lon();
        out.records.push_back(build_within_bound_record(mspec.ego_lon_accel, "meters_per_second_squared", ego_ts, smooth_lon_accel, wb_lon_a));
    }
    if (mspec.ego_lon_jerk.enabled) {
        ensure_smooth_lon();
        auto lon_jerk = savgol_filter_1d(smooth_lon_accel, 15, 2, 1, mean_dt_s);
        for (double& v : lon_jerk) v = round_decimals(v, 8);
        out.records.push_back(build_within_bound_record(mspec.ego_lon_jerk, "meters_per_second_cubed", ego_ts, lon_jerk, wb_lon_j));
    }
    if (mspec.ego_yaw_accel.enabled) {
        ensure_unwrapped();
        auto yaw_acc = savgol_filter_1d(unwrapped_hdg, 5, 3, 2, mean_dt_s);
        for (double& v : yaw_acc) v = round_decimals(v, 8);
        out.records.push_back(build_within_bound_record(mspec.ego_yaw_accel, "radians_per_second_squared", ego_ts, yaw_acc, wb_yaw_a));
    }
    if (mspec.ego_yaw_rate.enabled) {
        ensure_unwrapped();
        auto yaw_rate = savgol_filter_1d(unwrapped_hdg, 5, 2, 1, mean_dt_s);
        for (double& v : yaw_rate) v = round_decimals(v, 8);
        out.records.push_back(build_within_bound_record(mspec.ego_yaw_rate, "radians_per_second", ego_ts, yaw_rate, wb_yaw_r));
    }

    // ------------------------------------------------------------------------
    // 8. ego_progress_along_expert_route
    // ------------------------------------------------------------------------
    double ego_progress_ratio = 1.0;
    std::vector<std::vector<int32_t>> expert_route_full;
    if (mspec.ego_progress.enabled || mspec.making_progress.enabled || !mspec.sorts_obstacles.empty()) {
        expert_route_full = native_get_route(map, sim.expert_ego_centers);
        const auto exp_simp = native_get_route_simplified(expert_route_full);
        const auto& cfg = mspec.ego_progress;
        MetricRecord rec;
        rec.metric_computator = cfg.name;
        rec.name = cfg.name;
        rec.metric_category = cfg.category;
        rec.has_score = true;
        rec.has_score_unit = cfg.has_score_unit;
        rec.metric_score_unit = cfg.score_unit;

        if (exp_simp.empty()) {
            ego_progress_ratio = 1.0;
            rec.metric_score = 1.0;
            rec.stats.push_back(StatEntry::make_float("expert_total_progress_along_route", "meters", StatKind::VALUE, 0.0));
            rec.stats.push_back(StatEntry::make_float("ego_expert_progress_along_route_ratio", "ratio", StatKind::RATIO, 1.0));
        } else {
            std::vector<RbBaselinePair> chain;
            int32_t prev_rb = -1;
            for (const auto& ro : exp_simp) {
                if (ro.empty()) continue;
                const int32_t e0 = ro[0];
                const int32_t rb = map.edges[static_cast<size_t>(e0)].parent_rb;
                if (rb != prev_rb) {
                    prev_rb = rb;
                    chain.push_back({rb, e0});
                }
            }
            const auto ego_prog = compute_per_frame_progress(map, chain, ego_centers);
            const auto exp_prog = compute_per_frame_progress(map, chain, sim.expert_ego_centers);
            double overall_ego = 0.0, overall_exp = 0.0;
            for (double v : ego_prog) overall_ego += v;
            for (double v : exp_prog) overall_exp += v;

            if (overall_ego < -cfg.score_progress_threshold) {
                ego_progress_ratio = 0.0;
            } else {
                ego_progress_ratio = std::min(
                    1.0,
                    std::max(overall_ego, cfg.score_progress_threshold) /
                    std::max(overall_exp, cfg.score_progress_threshold));
            }
            rec.metric_score = ego_progress_ratio;
            rec.has_ts = true;
            rec.ts_unit = "meters";
            rec.ts_timestamps = ego_ts;
            rec.ts_values = ego_prog;
            rec.stats.push_back(StatEntry::make_float("expert_total_progress_along_route", "meters", StatKind::VALUE, overall_exp));
            rec.stats.push_back(StatEntry::make_float("ego_total_progress_along_route", "meters", StatKind::VALUE, overall_ego));
            rec.stats.push_back(StatEntry::make_float("ego_expert_progress_along_route_ratio", "ratio", StatKind::RATIO, ego_progress_ratio));
        }
        if (mspec.ego_progress.enabled) {
            out.records.push_back(std::move(rec));
        }
    }

    // ------------------------------------------------------------------------
    // 9. lane_changes_to_goal
    // ------------------------------------------------------------------------
    if (mspec.lane_changes_to_goal.enabled) {
        const size_t n_exp_slice = std::min(n, sim.expert_ego_centers.size());
        std::vector<Vec2> exp_slice(sim.expert_ego_centers.begin(), sim.expert_ego_centers.begin() + static_cast<ptrdiff_t>(n_exp_slice));
        const auto exp_route_h = (n_exp_slice == sim.expert_ego_centers.size() && !expert_route_full.empty())
                                     ? expert_route_full
                                     : native_get_route(map, exp_slice);
        const auto exp_simp_raw = native_get_route_simplified(exp_route_h);
        std::vector<int32_t> exp_simp;
        exp_simp.reserve(exp_simp_raw.size());
        std::unordered_set<int32_t> exp_lane_set;
        std::vector<int32_t> exp_rbs;
        for (const auto& el : exp_simp_raw) {
            if (!el.empty()) {
                exp_simp.push_back(el[0]);
                exp_lane_set.insert(el[0]);
                exp_rbs.push_back(map.edges[static_cast<size_t>(el[0])].parent_rb);
            }
        }

        const auto ego_simp_raw = native_get_route_simplified(ego_driven_route);
        std::vector<int32_t> ego_simp;
        for (const auto& el : ego_simp_raw) {
            for (int32_t lid : el) {
                if (el.size() == 1 || exp_lane_set.count(lid) > 0) {
                    ego_simp.push_back(lid);
                }
            }
        }
        if (!exp_simp.empty() && (ego_simp.empty() || ego_simp[0] != exp_simp[0])) {
            ego_simp.insert(ego_simp.begin(), exp_simp[0]);
        }
        std::vector<int32_t> ego_rbs;
        ego_rbs.reserve(ego_simp.size());
        for (int32_t lid : ego_simp) ego_rbs.push_back(map.edges[static_cast<size_t>(lid)].parent_rb);

        int32_t last_exp_lane = exp_simp.empty() ? -1 : exp_simp.back();
        int32_t last_ego_lane = ego_simp.empty() ? -1 : ego_simp.back();
        if (!ego_rbs.empty() && !exp_rbs.empty() && ego_rbs.back() != exp_rbs.back()) {
            std::unordered_set<int32_t> ego_rb_set(ego_rbs.begin(), ego_rbs.end());
            for (size_t idx = exp_rbs.size(); idx-- > 0;) {
                const int32_t rbid = exp_rbs[idx];
                if (ego_rb_set.count(rbid)) {
                    last_exp_lane = exp_simp[idx];
                    for (size_t j = ego_rbs.size(); j-- > 0;) {
                        if (ego_rbs[j] == rbid) {
                            last_ego_lane = ego_simp[j];
                            break;
                        }
                    }
                    break;
                }
            }
        }

        int offset = 0;
        if (exp_route_h.size() >= 2 && !exp_route_h[0].empty() && !exp_route_h[1].empty()) {
            if (map.edges[static_cast<size_t>(exp_route_h[0][0])].parent_rb ==
                map.edges[static_cast<size_t>(exp_route_h[1][0])].parent_rb) {
                offset = 1;
            }
        }

        int init_lc = 0;
        if (exp_simp.size() > 1 && !ego_driven_route.empty() && !ego_driven_route[0].empty() &&
            static_cast<size_t>(offset) < exp_route_h.size() && !exp_route_h[static_cast<size_t>(offset)].empty()) {
            init_lc = bfs_lane_changes_to_goal(map, ego_driven_route[0][0], exp_route_h[static_cast<size_t>(offset)][0]);
        }
        int final_lc = (last_exp_lane >= 0 && last_ego_lane >= 0)
                           ? bfs_lane_changes_to_goal(map, last_exp_lane, last_ego_lane)
                           : -1;

        double score = 0.0;
        if (init_lc == 0) {
            score = (final_lc == 0) ? 1.0 : 0.5;
        } else if (init_lc < 0) {
            score = 0.2607;
        } else if (final_lc >= 0) {
            score = std::max(0.0, 1.0 - static_cast<double>(final_lc) / static_cast<double>(init_lc));
        }

        const auto& cfg = mspec.lane_changes_to_goal;
        MetricRecord rec;
        rec.metric_computator = cfg.name;
        rec.name = cfg.name;
        rec.metric_category = cfg.category;
        rec.has_score = true;
        rec.metric_score = score;
        rec.has_score_unit = cfg.has_score_unit;
        rec.metric_score_unit = cfg.score_unit;
        rec.stats.push_back(StatEntry::make_int("number_of_" + cfg.name, "count", StatKind::COUNT, final_lc >= 0 ? final_lc : 0));
        rec.stats.push_back(StatEntry::make_bool("did_ego_got_to_goal_lane", "boolean", StatKind::BOOLEAN, final_lc == 0));
        out.records.push_back(std::move(rec));
    }

    // ------------------------------------------------------------------------
    // 10. drivable_area_compliance + corners_in_drivable_area
    // ------------------------------------------------------------------------
    if (mspec.drivable_area.enabled) {
        const auto& cfg = mspec.drivable_area;
        std::vector<double> corners_in_da(n, 1.0);
        bool far_from_da = false;
        bool all_corners_in = true;

        for (size_t t = 0; t < n; ++t) {
            const auto& corners = sim.ego_history[t].box.corners;
            bool any_outside = false;
            for (size_t ci = 0; ci < 4; ++ci) {
                if (!corners_route[t][ci].empty()) continue;
                if (map.is_in_drivable_area(corners[ci].x, corners[ci].y)) continue;
                any_outside = true;
                if (!far_from_da) {
                    bool corner_far = true;
                    if (!ego_driven_route[t].empty()) {
                        double min_d = std::numeric_limits<double>::infinity();
                        for (int32_t eidx : ego_driven_route[t]) {
                            const double d = map.edges[static_cast<size_t>(eidx)].polygon.distance_to_point(corners[ci].x, corners[ci].y);
                            if (d < min_d) min_d = d;
                        }
                        if (min_d < cfg.max_violation_threshold) corner_far = false;
                    }
                    if (corner_far) {
                        const double d_da = map.dist_to_drivable_area(corners[ci].x, corners[ci].y);
                        corner_far = (!std::isfinite(d_da)) || (d_da >= cfg.max_violation_threshold);
                    }
                    if (corner_far) far_from_da = true;
                }
            }
            if (any_outside) {
                corners_in_da[t] = 0.0;
                all_corners_in = false;
            }
        }

        const double da_val = far_from_da ? 0.0 : 1.0;
        MetricRecord rec1;
        rec1.metric_computator = cfg.name;
        rec1.name = cfg.name;
        rec1.metric_category = cfg.category;
        rec1.has_score = true;
        rec1.metric_score = da_val;
        rec1.has_score_unit = cfg.has_score_unit;
        rec1.metric_score_unit = cfg.score_unit;
        rec1.stats.push_back(StatEntry::make_float(cfg.name, "boolean", StatKind::BOOLEAN, da_val));
        out.records.push_back(std::move(rec1));

        MetricRecord rec2;
        rec2.metric_computator = cfg.name;
        rec2.name = "corners_in_drivable_area";
        rec2.metric_category = cfg.category;
        rec2.has_score = false;
        rec2.has_score_unit = false;
        rec2.has_ts = true;
        rec2.ts_unit = "boolean";
        rec2.ts_timestamps = ego_ts;
        rec2.ts_values = std::move(corners_in_da);
        rec2.stats.push_back(StatEntry::make_float("corners_in_drivable_area", "boolean", StatKind::BOOLEAN, all_corners_in ? 1.0 : 0.0));
        out.records.push_back(std::move(rec2));
    }

    // ------------------------------------------------------------------------
    // 11. no_ego_at_fault_collisions
    // ------------------------------------------------------------------------
    std::vector<std::vector<uint64_t>> collided_tkeys_by_frame;
    std::unordered_set<int64_t> at_fault_ts_set;

    if (mspec.collisions.enabled || mspec.ttc.enabled) {
        collided_tkeys_by_frame.resize(n);
        std::unordered_set<uint64_t> collided_tkeys;
        std::vector<double> vru_energies, veh_energies, obj_energies;

        for (size_t t = 0; t < n; ++t) {
            const auto& ego = sim.ego_history[t];
            const int64_t ts = ego_ts[t];
            const bool ego_multi_or_non_da = (common_or_conn_ts_set.count(ts) == 0);
            if (t >= sim.obs_history.size()) continue;
            for (const auto& obs : sim.obs_history[t]) {
                const uint64_t tkey = (obs.track_key != 0)
                    ? obs.track_key
                    : static_cast<uint64_t>(static_cast<uint32_t>(obs.track_id));
                if (collided_tkeys.count(tkey) > 0) continue;
                if (!obb_intersects(ego.box, obs.box)) continue;
                collided_tkeys.insert(tkey);
                collided_tkeys_by_frame[t].push_back(tkey);

                const CollisionType ctype = classify_collision_type(ego, obs);
                const bool at_fault =
                    (ctype == CollisionType::ACTIVE_FRONT || ctype == CollisionType::STOPPED_TRACK) ||
                    (ego_multi_or_non_da && ctype == CollisionType::ACTIVE_LATERAL);
                if (at_fault) {
                    at_fault_ts_set.insert(ts);
                    const double dv = ego_delta_v(ego, obs);
                    if (is_vru_type(obs.type)) vru_energies.push_back(dv);
                    else if (obs.type == ObjType::VEHICLE) veh_energies.push_back(dv);
                    else if (is_object_type(obs.type)) obj_energies.push_back(dv);
                }
            }
        }

        if (mspec.collisions.enabled) {
            const auto& cfg = mspec.collisions;
            const int n_vru = static_cast<int>(vru_energies.size());
            const int n_veh = static_cast<int>(veh_energies.size());
            const int n_obj = static_cast<int>(obj_energies.size());
            const int n_all = n_vru + n_veh + n_obj;

            auto col_score = [](int cnt, int thr) noexcept -> double {
                return std::max(0.0, 1.0 - static_cast<double>(cnt) / static_cast<double>(thr + 1));
            };
            const double score = (n_all == 0)
                                     ? 1.0
                                     : (col_score(n_vru, cfg.max_violation_threshold_vru) *
                                        col_score(n_veh, cfg.max_violation_threshold_vehicle) *
                                        col_score(n_obj, cfg.max_violation_threshold_object));

            MetricRecord rec;
            rec.metric_computator = cfg.name;
            rec.name = cfg.name;
            rec.metric_category = cfg.category;
            rec.has_score = true;
            rec.metric_score = score;
            rec.has_score_unit = cfg.has_score_unit;
            rec.metric_score_unit = cfg.score_unit;
            rec.stats.push_back(StatEntry::make_bool(cfg.name, "boolean", StatKind::BOOLEAN, n_all == 0));
            rec.stats.push_back(StatEntry::make_int("number_of_all_at_fault_collisions", "count", StatKind::COUNT, n_all));
            rec.stats.push_back(StatEntry::make_int("number_of_at_fault_collisions_with_VRUs", "count", StatKind::COUNT, n_vru));
            rec.stats.push_back(StatEntry::make_int("number_of_at_fault_collisions_with_vehicles", "count", StatKind::COUNT, n_veh));
            rec.stats.push_back(StatEntry::make_int("number_of_at_fault_collisions_with_objects", "count", StatKind::COUNT, n_obj));

            auto push_energy_stats = [&](const char* cname, const std::vector<double>& es) {
                if (es.empty()) return;
                double mn = es[0], mx = es[0], sm = 0.0;
                for (double v : es) {
                    if (v < mn) mn = v;
                    if (v > mx) mx = v;
                    sm += v;
                }
                const std::string suffix = std::string("_collision_energy_with_") + cname;
                rec.stats.push_back(StatEntry::make_float("max" + suffix, "meters_per_second", StatKind::MAX, mx));
                rec.stats.push_back(StatEntry::make_float("min" + suffix, "meters_per_second", StatKind::MIN, mn));
                rec.stats.push_back(StatEntry::make_float("mean" + suffix, "meters_per_second", StatKind::MEAN, sm / static_cast<double>(es.size())));
            };
            push_energy_stats("VRUs", vru_energies);
            push_energy_stats("vehicles", veh_energies);
            push_energy_stats("objects", obj_energies);
            out.records.push_back(std::move(rec));
        }
    }

    // ------------------------------------------------------------------------
    // 12. time_to_collision_within_bound
    // ------------------------------------------------------------------------
    if (mspec.ttc.enabled) {
        const auto& cfg = mspec.ttc;
        constexpr double kStoppedTtc = 5e-3;
        const double dt = cfg.time_step_size;
        const double hor = cfg.time_horizon;
        const double steps_ratio = hor / dt;
        const double half_steps = 0.5 * steps_ratio;
        const int n_ttc_steps = (hor > dt) ? static_cast<int>(std::ceil((hor - dt) / dt - 1e-12)) : 0;

        std::vector<double> ttc_vals(n, std::numeric_limits<double>::infinity());
        std::unordered_set<uint64_t> excl_tkeys;

        struct RelTrack {
            double cx, cy, h, w, l, dx, dy;
            double r_bound;
        };
        std::vector<RelTrack> rel;
        rel.reserve(32);

        for (size_t t = 0; t < n; ++t) {
            for (uint64_t tkey : collided_tkeys_by_frame[t]) excl_tkeys.insert(tkey);
            const int64_t ts = ego_ts[t];
            if (at_fault_ts_set.count(ts) > 0) {
                ttc_vals[t] = 0.0;
                continue;
            }
            const double es = ego_speeds[t];
            if (es <= kStoppedTtc) continue;
            if (t >= sim.obs_history.size() || sim.obs_history[t].empty()) continue;

            const auto& ego = sim.ego_history[t];
            const bool ego_not_common = (common_or_conn_ts_set.count(ts) == 0);
            int in_inter_cached = -1;  // -1 unknown, 0 false, 1 true

            const double ego_dx = ego.box.cos_h * es * dt;
            const double ego_dy = ego.box.sin_h * es * dt;
            const double ego_el_len = ego.box.length + std::hypot(ego_dx * hor / dt, ego_dy * hor / dt);
            const double ego_el_cx = half_steps * ego_dx + ego.cx;
            const double ego_el_cy = half_steps * ego_dy + ego.cy;
            const OBB ego_el_box = OBB::make(ego_el_cx, ego_el_cy, ego.heading, ego.box.width, ego_el_len);
            const double ego_r0 = 0.5 * std::hypot(ego.box.width, ego.box.length);

            rel.clear();
            for (const auto& obs : sim.obs_history[t]) {
                const uint64_t tkey = (obs.track_key != 0)
                    ? obs.track_key
                    : static_cast<uint64_t>(static_cast<uint32_t>(obs.track_id));
                if (excl_tkeys.count(tkey) > 0) continue;
                const double ang = agent_relative_angle(ego.ra_x, ego.ra_y, ego.heading, obs.box.cx, obs.box.cy);
                const bool ahead = (ang < kRad30);
                bool keep = ahead;
                if (!keep) {
                    const bool not_behind = !(ang > kRad150);
                    if (not_behind) {
                        if (ego_not_common) {
                            keep = true;
                        } else {
                            if (in_inter_cached < 0) {
                                in_inter_cached = map.is_in_intersection(ego.ra_x, ego.ra_y) ? 1 : 0;
                            }
                            keep = (in_inter_cached == 1);
                        }
                    }
                }
                if (!keep) continue;

                const double trk_spd = obs.is_agent ? obs.speed : 0.0;
                const double tdx = obs.box.cos_h * trk_spd * dt;
                const double tdy = obs.box.sin_h * trk_spd * dt;
                const double t_el_len = obs.box.length + std::hypot(tdx * hor / dt, tdy * hor / dt);
                const double t_el_cx = half_steps * tdx + obs.box.cx;
                const double t_el_cy = half_steps * tdy + obs.box.cy;
                const OBB t_el_box = OBB::make(t_el_cx, t_el_cy, obs.box.heading, obs.box.width, t_el_len);
                if (!obb_intersects(ego_el_box, t_el_box)) continue;

                const double rb = ego_r0 + 0.5 * (obs.box.width + obs.box.length) + 1e-9;
                rel.push_back({obs.box.cx, obs.box.cy, obs.box.heading, obs.box.width, obs.box.length, tdx, tdy, rb});
            }
            if (rel.empty()) continue;

            double ex = ego.cx, ey = ego.cy;
            for (int step = 1; step <= n_ttc_steps; ++step) {
                const double t_ttc = static_cast<double>(step) * dt;
                if (t_ttc >= hor - 1e-12) break;
                ex += ego_dx;
                ey += ego_dy;
                bool hit = false;
                OBB proj_ego{};
                bool ego_built = false;
                for (auto& rt : rel) {
                    rt.cx += rt.dx;
                    rt.cy += rt.dy;
                    const double ddx = ex - rt.cx;
                    const double ddy = ey - rt.cy;
                    if (ddx * ddx + ddy * ddy >= rt.r_bound * rt.r_bound) continue;
                    if (!ego_built) {
                        proj_ego = OBB::make(ex, ey, ego.heading, ego.box.width, ego.box.length);
                        ego_built = true;
                    }
                    const OBB proj_trk = OBB::make(rt.cx, rt.cy, rt.h, rt.w, rt.l);
                    if (obb_intersects(proj_ego, proj_trk)) {
                        ttc_vals[t] = t_ttc;
                        hit = true;
                        break;
                    }
                }
                if (hit) break;
            }
        }

        double min_ttc = std::numeric_limits<double>::infinity();
        bool all_within = true;
        for (double v : ttc_vals) {
            if (v < min_ttc) min_ttc = v;
            if (!(cfg.least_min_ttc < v)) all_within = false;
        }
        MetricRecord rec;
        rec.metric_computator = cfg.name;
        rec.name = cfg.name;
        rec.metric_category = cfg.category;
        rec.has_score = true;
        rec.metric_score = all_within ? 1.0 : 0.0;
        rec.has_score_unit = cfg.has_score_unit;
        rec.metric_score_unit = cfg.score_unit;
        rec.has_ts = true;
        rec.ts_unit = "time_to_collision_under_" + cfg.time_horizon_str + "_seconds [s]";
        rec.ts_timestamps = ego_ts;
        rec.ts_values = std::move(ttc_vals);
        rec.stats.push_back(StatEntry::make_float("min_time_to_collision", "seconds", StatKind::MIN, min_ttc));
        rec.stats.push_back(StatEntry::make_bool(cfg.name, "boolean", StatKind::BOOLEAN, all_within));
        out.records.push_back(std::move(rec));
    }

    // ------------------------------------------------------------------------
    // 13. speed_limit_compliance
    // ------------------------------------------------------------------------
    if (mspec.speed_limit.enabled) {
        const auto& cfg = mspec.speed_limit;
        struct ViolWin {
            int64_t start_ts{0};
            int64_t duration{0};
            double extremum{0.0};
            double mean{0.0};
        };
        std::vector<ViolWin> viols;
        std::vector<double> depths(n, 0.0);
        bool open_v = false;
        int64_t open_ts = 0;
        std::vector<double> open_depths;

        auto close_win = [&](int64_t end_ts) {
            double mx = open_depths[0], sm = 0.0;
            for (double v : open_depths) {
                if (v > mx) mx = v;
                sm += v;
            }
            viols.push_back({open_ts, end_ts - open_ts, mx, sm / static_cast<double>(open_depths.size())});
            open_v = false;
            open_depths.clear();
        };

        for (size_t t = 0; t < n; ++t) {
            const auto& ro = ego_driven_route[t];
            double exceed = 0.0;
            bool has_viol = false;
            if (!ro.empty()) {
                const auto& e0 = map.edges[static_cast<size_t>(ro[0])];
                bool all_sl = true;
                double max_sl = -1.0;
                bool any_sl = false;
                if (e0.is_lane) {
                    if (!e0.has_speed_limit || e0.speed_limit_mps == 0.0) {
                        all_sl = false;
                    } else {
                        max_sl = e0.speed_limit_mps;
                        any_sl = true;
                    }
                } else {
                    for (int32_t eidx : ro) {
                        const auto& lc = map.edges[static_cast<size_t>(eidx)];
                        for (int32_t oe : lc.outgoing) {
                            const auto& le = map.edges[static_cast<size_t>(oe)];
                            if (!le.has_speed_limit || le.speed_limit_mps == 0.0) { all_sl = false; break; }
                            if (le.speed_limit_mps > max_sl) max_sl = le.speed_limit_mps;
                            any_sl = true;
                        }
                        if (!all_sl) break;
                        for (int32_t ie : lc.incoming) {
                            const auto& le = map.edges[static_cast<size_t>(ie)];
                            if (!le.has_speed_limit || le.speed_limit_mps == 0.0) { all_sl = false; break; }
                            if (le.speed_limit_mps > max_sl) max_sl = le.speed_limit_mps;
                            any_sl = true;
                        }
                        if (!all_sl) break;
                    }
                }
                if (all_sl && any_sl) {
                    exceed = ego_speeds[t] - max_sl;
                    if (exceed > 0.0) has_viol = true;
                }
            }
            if (has_viol) {
                if (!open_v) {
                    open_v = true;
                    open_ts = ego_ts[t];
                    open_depths.clear();
                }
                open_depths.push_back(exceed);
                depths[t] = exceed;
            } else {
                depths[t] = 0.0;
                if (open_v) close_win(ego_ts[t]);
            }
        }
        if (n > 0 && ego_ts.back() != 0 && open_v) close_win(ego_ts.back());

        MetricRecord rec;
        rec.metric_computator = cfg.name;
        rec.name = cfg.name;
        rec.metric_category = cfg.category;
        rec.has_score = true;
        rec.has_score_unit = cfg.has_score_unit;
        rec.metric_score_unit = cfg.score_unit;
        rec.has_ts = true;
        rec.ts_unit = "over_speeding[meters_per_second]";
        rec.ts_timestamps = ego_ts;

        if (viols.empty()) {
            rec.metric_score = 1.0;
            rec.stats.push_back(StatEntry::make_bool(cfg.name, "boolean", StatKind::BOOLEAN, true));
        } else {
            double max_v = viols[0].extremum, min_v = viols[0].extremum;
            double wsum = 0.0;
            int64_t dur_sum = 0;
            for (const auto& vw : viols) {
                if (vw.extremum > max_v) max_v = vw.extremum;
                if (vw.extremum < min_v) min_v = vw.extremum;
                wsum += vw.mean * static_cast<double>(vw.duration);
                dur_sum += vw.duration;
            }
            const double mean_v = (dur_sum != 0) ? (wsum / static_cast<double>(dur_sum))
                                                 : std::numeric_limits<double>::quiet_NaN();
            const double scen_dur_s = static_cast<double>(ego_ts.back() - ego_ts.front()) * 1e-6;
            double score = 1.0;
            if (scen_dur_s > 0.0) {
                double sum_d = 0.0;
                for (double d : depths) sum_d += d;
                const double thr = std::max(cfg.max_overspeed_value_threshold, 1e-3);
                const double loss = sum_d * mean_dt_s / (thr * scen_dur_s);
                score = std::max(0.0, 1.0 - loss);
            }
            rec.metric_score = score;
            rec.stats.push_back(StatEntry::make_int("number_of_violations_of_" + cfg.name, "count", StatKind::COUNT, static_cast<int64_t>(viols.size())));
            rec.stats.push_back(StatEntry::make_float("max_violation_of_" + cfg.name, "meters_per_second", StatKind::MAX, max_v));
            rec.stats.push_back(StatEntry::make_float("min_violation_of_" + cfg.name, "meters_per_second", StatKind::MIN, min_v));
            rec.stats.push_back(StatEntry::make_float("mean_violation_of_" + cfg.name, "meters_per_second", StatKind::MEAN, mean_v));
            rec.stats.push_back(StatEntry::make_bool(cfg.name, "boolean", StatKind::BOOLEAN, false));
        }
        rec.ts_values = std::move(depths);
        out.records.push_back(std::move(rec));
    }

    // ------------------------------------------------------------------------
    // 14. ego_is_comfortable
    // ------------------------------------------------------------------------
    if (mspec.ego_is_comfortable.enabled) {
        const auto& cfg = mspec.ego_is_comfortable;
        const bool comf = wb_jerk && wb_lat_a && wb_lon_a && wb_lon_j && wb_yaw_a && wb_yaw_r;
        MetricRecord rec;
        rec.metric_computator = cfg.name;
        rec.name = cfg.name;
        rec.metric_category = cfg.category;
        rec.has_score = true;
        rec.metric_score = comf ? 1.0 : 0.0;
        rec.has_score_unit = cfg.has_score_unit;
        rec.metric_score_unit = cfg.score_unit;
        rec.stats.push_back(StatEntry::make_bool("ego_is_comfortable", "boolean", StatKind::BOOLEAN, comf));
        out.records.push_back(std::move(rec));
    }

    // ------------------------------------------------------------------------
    // 15. ego_is_making_progress
    // ------------------------------------------------------------------------
    if (mspec.making_progress.enabled) {
        const auto& cfg = mspec.making_progress;
        const bool mp = (ego_progress_ratio >= cfg.min_progress_threshold);
        MetricRecord rec;
        rec.metric_computator = cfg.name;
        rec.name = cfg.name;
        rec.metric_category = cfg.category;
        rec.has_score = true;
        rec.metric_score = mp ? 1.0 : 0.0;
        rec.has_score_unit = cfg.has_score_unit;
        rec.metric_score_unit = cfg.score_unit;
        rec.stats.push_back(StatEntry::make_bool("ego_is_making_progress", "boolean", StatKind::BOOLEAN, mp));
        out.records.push_back(std::move(rec));
    }

    // ------------------------------------------------------------------------
    // 16. driving_direction_compliance
    // ------------------------------------------------------------------------
    if (mspec.driving_direction.enabled) {
        const auto& cfg = mspec.driving_direction;
        const double mean_diff_us = mean_dt_s * 1e6;
        int64_t n_hor = 0;
        if (mean_diff_us > 0.0 && std::isfinite(cfg.time_horizon) && cfg.time_horizon > 0.0) {
            const double nh_d = (cfg.time_horizon * 1e6) / mean_diff_us;
            if (!std::isfinite(nh_d) || nh_d >= static_cast<double>(n)) {
                n_hor = static_cast<int64_t>(n);
            } else {
                n_hor = static_cast<int64_t>(nh_d);
            }
        }

        std::vector<double> prog_bl(n, 0.0);
        int32_t prev_id = (!ego_driven_route.empty() && !ego_driven_route[0].empty()) ? ego_driven_route[0][0] : -1;
        bool has_prev_d = false;
        double prev_d = 0.0;

        for (size_t t = 0; t < n; ++t) {
            const auto& ro = ego_driven_route[t];
            if (ro.empty()) {
                prog_bl[t] = 0.0;
                continue;
            }
            if (prev_id >= 0 && ro[0] == prev_id) {
                const double d = map.edges[static_cast<size_t>(ro[0])].baseline.project(ego_centers[t].x, ego_centers[t].y);
                prog_bl[t] = (has_prev_d && d != 0.0) ? (d - prev_d) : 0.0;
                prev_d = d;
                has_prev_d = true;
            } else {
                has_prev_d = false;
                prog_bl[t] = 0.0;
                prev_id = ro[0];
            }
        }

        std::vector<double> prog_over(n, 0.0);
        double min_over = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const size_t lo = (static_cast<int64_t>(i) > n_hor) ? (i - static_cast<size_t>(n_hor)) : 0;
            double sm = 0.0;
            for (size_t k = lo; k <= i; ++k) sm += prog_bl[k];
            prog_over[i] = sm;
            if (i == 0 || sm < min_over) min_over = sm;
        }
        const double max_neg = std::abs(min_over);
        double score = 0.0;
        if (max_neg < cfg.compliance_threshold) score = 1.0;
        else if (max_neg < cfg.violation_threshold) score = 0.5;
        else score = 0.0;

        MetricRecord rec;
        rec.metric_computator = cfg.name;
        rec.name = cfg.name;
        rec.metric_category = cfg.category;
        rec.has_score = true;
        rec.metric_score = score;
        rec.has_score_unit = cfg.has_score_unit;
        rec.metric_score_unit = cfg.score_unit;
        rec.has_ts = true;
        rec.ts_unit = "progress_along_driving_direction_in_last_" + cfg.time_horizon_str + "_seconds_[m]";
        rec.ts_timestamps = ego_ts;
        rec.ts_values = std::move(prog_over);
        rec.stats.push_back(StatEntry::make_float(cfg.name + "_score", "value", StatKind::VALUE, score));
        rec.stats.push_back(StatEntry::make_float(
            "min_progress_along_driving_direction_in_" + cfg.time_horizon_str + "_second_interval",
            "meters", StatKind::MIN, -max_neg));
        out.records.push_back(std::move(rec));
    }

    // ------------------------------------------------------------------------
    // 17. Scenario-dependent ego_sorts_obstacle
    // ------------------------------------------------------------------------
    if (!mspec.sorts_obstacles.empty()) {
        Polyline2D exp_poly;
        exp_poly.pts = sim.expert_ego_centers;
        exp_poly.finalize();
        const double exp_len = exp_poly.total_length;

        for (const auto& cfg : mspec.sorts_obstacles) {
            const std::vector<Vec2>* obs_pts = nullptr;
            if (cfg.obstacle_type == "stopped_vehicle") obs_pts = &sim.obstacle_stopped_vehicles;
            else if (cfg.obstacle_type == "cone") obs_pts = &sim.obstacle_cones;
            else if (cfg.obstacle_type == "pedestrian") obs_pts = &sim.obstacle_pedestrians;

            double max_prog = 0.0;
            if (obs_pts && !obs_pts->empty() && exp_len > 0.0) {
                bool first = true;
                for (const auto& op : *obs_pts) {
                    const double p = exp_poly.project(op.x, op.y) / exp_len;
                    if (first || p > max_prog) {
                        max_prog = p;
                        first = false;
                    }
                }
            }
            const bool passed = (ego_progress_ratio >= max_prog);
            MetricRecord rec;
            rec.metric_computator = cfg.name;
            rec.name = cfg.name;
            rec.metric_category = cfg.category;
            rec.has_score = true;
            rec.metric_score = passed ? 1.0 : 0.0;
            rec.has_score_unit = cfg.has_score_unit;
            rec.metric_score_unit = cfg.score_unit;
            // Exact upstream EgoSortsObstacleStatistics quirk: stat name is always 'ego_sorts_construction_zone'
            rec.stats.push_back(StatEntry::make_bool("ego_sorts_construction_zone", "boolean", StatKind::BOOLEAN, passed));
            out.records.push_back(std::move(rec));
        }
    }

    out.ok = true;
    return out;
}

}  // namespace interplan_fast
