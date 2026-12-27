// Direct parallel SQLite reader for nuPlan .db base scenarios (zero Python SQLite/ORM overhead).
#include "native_db.hpp"
#include "sqlite_dyn.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <mutex>
#if defined(_WIN32)
#include <sys/stat.h>
#include <sys/types.h>
#else
#include <sys/stat.h>
#endif
#include <thread>
#include <unordered_map>

namespace interplan_fast {

namespace {

inline std::string bytes_to_hex(const uint8_t* p, int n) {
    static constexpr char kHex[16] = {'0','1','2','3','4','5','6','7','8','9','a','b','c','d','e','f'};
    std::string s(static_cast<size_t>(n) * 2, '\0');
    for (int i = 0; i < n; ++i) {
        s[static_cast<size_t>(2 * i)] = kHex[p[i] >> 4];
        s[static_cast<size_t>(2 * i + 1)] = kHex[p[i] & 0x0f];
    }
    return s;
}

inline bool hex_to_bytes(const std::string& hex, std::vector<uint8_t>& out) noexcept {
    if (hex.empty() || (hex.size() & 1U) != 0) return false;
    auto hval = [](char c) noexcept -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    const size_t n = hex.size() / 2;
    out.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const int hi = hval(hex[2 * i]);
        const int lo = hval(hex[2 * i + 1]);
        if (hi < 0 || lo < 0) return false;
        out[i] = static_cast<uint8_t>((hi << 4) | lo);
    }
    return true;
}

inline double quat_to_yaw(double qw, double qx, double qy, double qz) noexcept {
    const double n = std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
    if (n > 0.0) {
        qw /= n; qx /= n; qy /= n; qz /= n;
    }
    // Exact nuplan.common.geometry.quaternion.Quaternion.yaw_pitch_roll[0] (matches pyquaternion convention)
    const double r00 = 1.0 - 2.0 * (qy * qy + qz * qz);
    const double r10 = 2.0 * (qw * qz - qx * qy);
    return std::atan2(r10, r00);
}

inline ObjType category_to_obj_type(const std::string& cat) noexcept {
    if (cat == "vehicle") return ObjType::VEHICLE;
    if (cat == "pedestrian") return ObjType::PEDESTRIAN;
    if (cat == "bicycle") return ObjType::BICYCLE;
    if (cat == "traffic_cone") return ObjType::TRAFFIC_CONE;
    if (cat == "barrier") return ObjType::BARRIER;
    if (cat == "czone_sign") return ObjType::CZONE_SIGN;
    return ObjType::GENERIC_OBJECT;
}

inline uint8_t parse_tl_status(const std::string& s) noexcept {
    if (s == "green") return 0;
    if (s == "yellow") return 1;
    if (s == "red") return 2;
    return 3;
}

inline std::vector<int64_t> parse_space_i64(const std::string& s) {
    std::vector<int64_t> out;
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == ',')) ++i;
        if (i >= n) break;
        bool neg = false;
        if (s[i] == '-') { neg = true; ++i; }
        int64_t v = 0;
        bool any = false;
        while (i < n && s[i] >= '0' && s[i] <= '9') {
            v = v * 10 + (s[i] - '0');
            any = true;
            ++i;
        }
        if (any) out.push_back(neg ? -v : v);
        while (i < n && s[i] != ' ' && s[i] != ',') ++i;
    }
    return out;
}

struct Blob16Key {
    uint64_t lo = 0;
    uint64_t hi = 0;
    uint8_t len = 0;
    bool operator==(const Blob16Key& o) const noexcept {
        return lo == o.lo && hi == o.hi && len == o.len;
    }
};

struct Blob16KeyHash {
    size_t operator()(const Blob16Key& k) const noexcept {
        uint64_t h = k.lo ^ (k.hi * 0x9e3779b97f4a7c15ULL) ^ (static_cast<uint64_t>(k.len) << 56);
        h ^= h >> 30;
        h *= 0xbf58476d1ce4e5b9ULL;
        h ^= h >> 27;
        h *= 0x94d049bb133111ebULL;
        return static_cast<size_t>(h ^ (h >> 31));
    }
};

inline Blob16Key make_blob16_key(const uint8_t* p, int n) noexcept {
    Blob16Key k{};
    if (n <= 0) return k;
    const int clamped = n < 16 ? n : 16;
    k.len = static_cast<uint8_t>(clamped);
    if (clamped <= 8) {
        std::memcpy(&k.lo, p, static_cast<size_t>(clamped));
    } else {
        std::memcpy(&k.lo, p, 8);
        std::memcpy(&k.hi, p + 8, static_cast<size_t>(clamped - 8));
    }
    return k;
}

void load_db_group(
    const std::string& log_file,
    const std::vector<size_t>& req_indices,
    const std::vector<BaseScenarioRequest>& requests,
    std::vector<BaseScenarioDbData>& results,
    int max_shards) {
    SqliteReadConn conn(log_file);
    if (!conn.ok()) return;

    // Map full 16-byte lidar_pc token -> list of (req_idx, frame_idx) for a SINGLE traffic_light_status scan per DB!
    std::unordered_map<Blob16Key, std::vector<std::pair<size_t, size_t>>, Blob16KeyHash> tl_targets;
    tl_targets.reserve(req_indices.size() * 320);

    // Pre-prepare statements reused across all requests in this .db file
    SqliteStmt st_init(conn, "SELECT timestamp, lidar_token, scene_token FROM lidar_pc WHERE token = ?");
    SqliteStmt st_scene(conn,
        "SELECT s.roadblock_ids, ep.x, ep.y, ep.qw, ep.qx, ep.qy, ep.qz "
        "FROM scene AS s LEFT JOIN ego_pose AS ep ON s.goal_ego_pose_token = ep.token "
        "WHERE s.token = ?");
    SqliteStmt st_timeline(conn,
        "SELECT lp.token, lp.timestamp, ep.x, ep.y, ep.qw, ep.qx, ep.qy, ep.qz, "
        "       ep.vx, ep.vy, ep.acceleration_x, ep.acceleration_y "
        "FROM lidar_pc AS lp "
        "INNER JOIN ego_pose AS ep ON lp.ego_pose_token = ep.token "
        "WHERE lp.lidar_token = ? AND lp.timestamp >= ? AND lp.timestamp <= ? "
        "ORDER BY lp.timestamp ASC");
    SqliteStmt st_boxes(conn,
        "SELECT c.name, lb.token, lb.track_token, lb.x, lb.y, lb.yaw, lb.width, lb.length, lb.height, lb.vx, lb.vy "
        "FROM lidar_box AS lb "
        "INNER JOIN track AS t ON t.token = lb.track_token "
        "INNER JOIN category AS c ON c.token = t.category_token "
        "WHERE lb.lidar_pc_token = ?");
    SqliteStmt st_past_ego(conn,
        "SELECT lp.timestamp, ep.x, ep.y, ep.qw, ep.qx, ep.qy, ep.qz, "
        "       ep.vx, ep.vy, ep.acceleration_x, ep.acceleration_y "
        "FROM lidar_pc AS lp "
        "INNER JOIN ego_pose AS ep ON lp.ego_pose_token = ep.token "
        "WHERE lp.lidar_token = ? AND lp.timestamp <= ? "
        "ORDER BY lp.timestamp DESC "
        "LIMIT ?");

    for (size_t ri : req_indices) {
        const auto& req = requests[ri];
        auto& out = results[ri];
        out.log_file = req.log_file;
        out.initial_lidar_token = req.initial_lidar_token;
        out.initial_timestamp_us = req.initial_lidar_timestamp;
        if (!(req.subsample_ratio > 0.0) || !std::isfinite(req.subsample_ratio)) continue;
        const int skip_rows = std::max(1, static_cast<int>(std::llround(1.0 / req.subsample_ratio)));
        out.database_interval = 0.05 * static_cast<double>(skip_rows);

        std::vector<uint8_t> init_tok_bytes;
        if (!hex_to_bytes(req.initial_lidar_token, init_tok_bytes)) continue;

        // 1. Fetch initial lidar_pc row to get timestamp, lidar_token, scene_token
        int64_t base_ts = req.initial_lidar_timestamp;
        std::vector<uint8_t> lidar_tok;
        std::vector<uint8_t> scene_tok;
        bool has_scene = false;
        st_init.reset();
        conn.api.bind_blob(st_init.stmt, 1, init_tok_bytes.data(), static_cast<int>(init_tok_bytes.size()), nullptr);
        if (st_init.step_row()) {
            base_ts = st_init.col_i64(0);
            int nb1 = 0, nb2 = 0;
            const uint8_t* b1 = st_init.col_blob(1, nb1);
            const uint8_t* b2 = st_init.col_blob(2, nb2);
            if (b1 && nb1 > 0) lidar_tok.assign(b1, b1 + nb1);
            if (b2 && nb2 > 0) { scene_tok.assign(b2, b2 + nb2); has_scene = true; }
        }
        out.initial_timestamp_us = base_ts;
        if (lidar_tok.empty()) continue;

        // 2. Fetch scene roadblock_ids & goal_ego_pose
        if (has_scene) {
            st_scene.reset();
            conn.api.bind_blob(st_scene.stmt, 1, scene_tok.data(), static_cast<int>(scene_tok.size()), nullptr);
            if (st_scene.step_row()) {
                out.scene_roadblock_fids = parse_space_i64(st_scene.col_str(0));
                if (!st_scene.is_null(1)) {
                    out.has_mission_goal = true;
                    out.mission_goal_x = st_scene.col_f64(1);
                    out.mission_goal_y = st_scene.col_f64(2);
                    out.mission_goal_heading = quat_to_yaw(
                        st_scene.col_f64(3), st_scene.col_f64(4), st_scene.col_f64(5), st_scene.col_f64(6));
                }
            }
        }

        // 3. Fetch lidar_pc + ego_pose timeline in [start_ts, end_ts] (exact inclusive match to nuPlan!)
        const int64_t start_ts = base_ts + static_cast<int64_t>(req.extraction_offset_s * 1e6);
        const int64_t end_ts = start_ts + static_cast<int64_t>(req.duration_s * 1e6);

        std::vector<uint8_t> first_tok_bytes;
        std::vector<std::vector<uint8_t>> all_frame_tok_bytes;
        if (req.load_all_frame_open_loop) all_frame_tok_bytes.reserve(320);
        st_timeline.reset();
        conn.api.bind_blob(st_timeline.stmt, 1, lidar_tok.data(), static_cast<int>(lidar_tok.size()), nullptr);
        conn.api.bind_int64(st_timeline.stmt, 2, start_ts);
        conn.api.bind_int64(st_timeline.stmt, 3, end_ts);
        int row_i = 0;
        while (st_timeline.step_row()) {
            if ((row_i % skip_rows) == 0) {
                int nb = 0;
                const uint8_t* tb = st_timeline.col_blob(0, nb);
                if (tb && nb > 0) {
                    const size_t fidx = out.lidar_tokens.size();
                    if (fidx == 0) first_tok_bytes.assign(tb, tb + nb);
                    if (req.load_all_frame_open_loop) all_frame_tok_bytes.emplace_back(tb, tb + nb);
                    tl_targets[make_blob16_key(tb, nb)].emplace_back(ri, fidx);
                    out.lidar_tokens.push_back(bytes_to_hex(tb, nb));
                    const int64_t ts = st_timeline.col_i64(1);
                    out.timestamps_us.push_back(ts);
                    DbEgoPose ep{};
                    ep.timestamp_us = ts;
                    ep.x = st_timeline.col_f64(2);
                    ep.y = st_timeline.col_f64(3);
                    ep.heading = quat_to_yaw(
                        st_timeline.col_f64(4), st_timeline.col_f64(5), st_timeline.col_f64(6), st_timeline.col_f64(7));
                    ep.vx = st_timeline.col_f64(8);
                    ep.vy = st_timeline.col_f64(9);
                    ep.ax = st_timeline.col_f64(10);
                    ep.ay = st_timeline.col_f64(11);
                    out.expert_ego.push_back(ep);
                }
            }
            ++row_i;
        }
        const size_t n_frames = out.lidar_tokens.size();
        out.traffic_lights.resize(n_frames);
        if (n_frames == 0) continue;

        // 4. Fetch frame-0 tracked objects from lidar_box via indexed PK joins (exact DB order!)
        st_boxes.reset();
        conn.api.bind_blob(st_boxes.stmt, 1, first_tok_bytes.data(), static_cast<int>(first_tok_bytes.size()), nullptr);
        int32_t next_tid = 1;
        std::unordered_map<std::string, int32_t> tid_map;
        while (st_boxes.step_row()) {
            int nb0 = 0, nb1 = 0;
            const uint8_t* b0 = st_boxes.col_blob(1, nb0);
            const uint8_t* b1 = st_boxes.col_blob(2, nb1);
            if (!b0 || !b1 || nb0 <= 0 || nb1 <= 0) continue;
            DbTrackedObj obj{};
            obj.category_name = st_boxes.col_str(0);
            obj.type = category_to_obj_type(obj.category_name);
            obj.token_hex = bytes_to_hex(b0, nb0);
            obj.track_token_hex = bytes_to_hex(b1, nb1);
            auto [it_tid, inserted] = tid_map.emplace(obj.track_token_hex, next_tid);
            if (inserted) ++next_tid;
            obj.track_id = it_tid->second;
            obj.timestamp_us = out.timestamps_us[0];
            obj.x = st_boxes.col_f64(3);
            obj.y = st_boxes.col_f64(4);
            obj.yaw = st_boxes.col_f64(5);
            obj.width = st_boxes.col_f64(6);
            obj.length = st_boxes.col_f64(7);
            obj.height = st_boxes.col_f64(8);
            obj.vx = st_boxes.col_f64(9);
            obj.vy = st_boxes.col_f64(10);
            out.frame0_objects.push_back(std::move(obj));
        }

        // 4a. Optional per-frame non-vehicle open-loop DB objects for unmodified scenarios
        if (req.load_all_frame_open_loop) {
            out.frame_open_loop_objects.resize(n_frames);
            for (const auto& o : out.frame0_objects) {
                if (o.type != ObjType::VEHICLE) out.frame_open_loop_objects[0].push_back(o);
            }
            for (size_t fidx = 1; fidx < n_frames && fidx < all_frame_tok_bytes.size(); ++fidx) {
                st_boxes.reset();
                const auto& ftok = all_frame_tok_bytes[fidx];
                conn.api.bind_blob(st_boxes.stmt, 1, ftok.data(), static_cast<int>(ftok.size()), nullptr);
                auto& dst_ol = out.frame_open_loop_objects[fidx];
                while (st_boxes.step_row()) {
                    const std::string cat = st_boxes.col_str(0);
                    const ObjType otype = category_to_obj_type(cat);
                    if (otype == ObjType::VEHICLE) continue;
                    int nb0 = 0, nb1 = 0;
                    const uint8_t* b0 = st_boxes.col_blob(1, nb0);
                    const uint8_t* b1 = st_boxes.col_blob(2, nb1);
                    if (!b0 || !b1 || nb0 <= 0 || nb1 <= 0) continue;
                    DbTrackedObj obj{};
                    obj.category_name = cat;
                    obj.type = otype;
                    obj.token_hex = bytes_to_hex(b0, nb0);
                    obj.track_token_hex = bytes_to_hex(b1, nb1);
                    auto [it_tid, inserted] = tid_map.emplace(obj.track_token_hex, next_tid);
                    if (inserted) ++next_tid;
                    obj.track_id = it_tid->second;
                    obj.timestamp_us = out.timestamps_us[fidx];
                    obj.x = st_boxes.col_f64(3);
                    obj.y = st_boxes.col_f64(4);
                    obj.yaw = st_boxes.col_f64(5);
                    obj.width = st_boxes.col_f64(6);
                    obj.length = st_boxes.col_f64(7);
                    obj.height = st_boxes.col_f64(8);
                    obj.vx = st_boxes.col_f64(9);
                    obj.vy = st_boxes.col_f64(10);
                    dst_ol.push_back(std::move(obj));
                }
            }
        }

        // 4b. Optional past ego trajectory before frame 0 (exact match to NuPlanScenario.get_ego_past_trajectory)
        if (req.past_ego_buffer_size > 0 && !out.timestamps_us.empty()) {
            const int num_samples = req.past_ego_buffer_size;
            const double time_horizon = static_cast<double>(num_samples) * out.database_interval;
            const int num_intervals = static_cast<int>(time_horizon / 0.05) + 1;
            const int step_size = std::max(1, num_intervals / num_samples);
            std::vector<int> sample_indices;
            sample_indices.reserve(static_cast<size_t>(num_samples));
            for (int idx = step_size; idx <= num_intervals && static_cast<int>(sample_indices.size()) < num_samples; idx += step_size) {
                sample_indices.push_back(idx);
            }
            if (!sample_indices.empty()) {
                const int max_idx = sample_indices.back();
                st_past_ego.reset();
                conn.api.bind_blob(st_past_ego.stmt, 1, lidar_tok.data(), static_cast<int>(lidar_tok.size()), nullptr);
                conn.api.bind_int64(st_past_ego.stmt, 2, out.timestamps_us[0]);
                conn.api.bind_int64(st_past_ego.stmt, 3, static_cast<int64_t>(max_idx + 1));
                std::vector<DbEgoPose> desc_poses;
                desc_poses.reserve(sample_indices.size());
                int row_i = 0;
                size_t si = 0;
                while (st_past_ego.step_row() && si < sample_indices.size()) {
                    if (row_i == sample_indices[si]) {
                        DbEgoPose ep{};
                        ep.timestamp_us = st_past_ego.col_i64(0);
                        ep.x = st_past_ego.col_f64(1);
                        ep.y = st_past_ego.col_f64(2);
                        ep.heading = quat_to_yaw(
                            st_past_ego.col_f64(3), st_past_ego.col_f64(4), st_past_ego.col_f64(5), st_past_ego.col_f64(6));
                        ep.vx = st_past_ego.col_f64(7);
                        ep.vy = st_past_ego.col_f64(8);
                        ep.ax = st_past_ego.col_f64(9);
                        ep.ay = st_past_ego.col_f64(10);
                        desc_poses.push_back(ep);
                        ++si;
                    }
                    ++row_i;
                }
                // Reverse to ascending timestamp order
                std::reverse(desc_poses.begin(), desc_poses.end());
                out.past_ego = std::move(desc_poses);
            }
        }
    }

    // 5. Parallel rowid-sharded scan of traffic_light_status per DB file (exact deterministic merge!)
    if (!tl_targets.empty()) {
        int64_t min_rid = 0, max_rid = -1;
        {
            SqliteStmt st_mm(conn, "SELECT min(rowid), max(rowid) FROM traffic_light_status");
            if (st_mm.step_row() && !st_mm.is_null(0) && !st_mm.is_null(1)) {
                min_rid = st_mm.col_i64(0);
                max_rid = st_mm.col_i64(1);
            }
        }
        const int64_t span = (max_rid >= min_rid) ? (max_rid - min_rid + 1) : 0;
        const int n_shards = (span > 40000 && max_shards > 1) ? std::min(4, max_shards) : 1;
        if (n_shards <= 1) {
            SqliteStmt st_tl(conn, "SELECT lidar_pc_token, lane_connector_id, status FROM traffic_light_status");
            while (st_tl.step_row()) {
                int nb = 0;
                const uint8_t* tb = st_tl.col_blob(0, nb);
                if (!tb || nb <= 0) continue;
                auto it = tl_targets.find(make_blob16_key(tb, nb));
                if (it == tl_targets.end()) continue;
                DbTrafficLight tl{};
                tl.lane_connector_fid = st_tl.col_i64(1);
                tl.status = parse_tl_status(st_tl.col_str(2));
                for (const auto& [ri, fidx] : it->second) {
                    results[ri].traffic_lights[fidx].push_back(tl);
                }
            }
        } else {
            struct TlHit {
                size_t ri;
                size_t fidx;
                DbTrafficLight tl;
            };
            std::vector<std::vector<TlHit>> shard_hits(static_cast<size_t>(n_shards));
            std::vector<std::thread> sths;
            sths.reserve(static_cast<size_t>(n_shards));
            for (int s = 0; s < n_shards; ++s) {
                const int64_t lo = min_rid + (span * s) / n_shards;
                const int64_t hi = (s + 1 == n_shards) ? max_rid : (min_rid + (span * (s + 1)) / n_shards - 1);
                sths.emplace_back([&, s, lo, hi]() {
                    SqliteReadConn sconn(log_file);
                    if (!sconn.ok()) return;
                    SqliteStmt st_tl(
                        sconn,
                        "SELECT lidar_pc_token, lane_connector_id, status FROM traffic_light_status "
                        "WHERE rowid >= ? AND rowid <= ?");
                    sconn.api.bind_int64(st_tl.stmt, 1, lo);
                    sconn.api.bind_int64(st_tl.stmt, 2, hi);
                    auto& out_hits = shard_hits[static_cast<size_t>(s)];
                    out_hits.reserve(2048);
                    while (st_tl.step_row()) {
                        int nb = 0;
                        const uint8_t* tb = st_tl.col_blob(0, nb);
                        if (!tb || nb <= 0) continue;
                        auto it = tl_targets.find(make_blob16_key(tb, nb));
                        if (it == tl_targets.end()) continue;
                        DbTrafficLight tl{};
                        tl.lane_connector_fid = st_tl.col_i64(1);
                        tl.status = parse_tl_status(st_tl.col_str(2));
                        for (const auto& [ri, fidx] : it->second) {
                            out_hits.push_back({ri, fidx, tl});
                        }
                    }
                });
            }
            for (auto& th : sths) th.join();
            for (const auto& sh : shard_hits) {
                for (const auto& h : sh) {
                    results[h.ri].traffic_lights[h.fidx].push_back(h.tl);
                }
            }
        }
    }
}

}  // namespace

std::vector<BaseScenarioDbData> load_base_scenarios_parallel(
    const std::vector<BaseScenarioRequest>& requests, int num_threads) {
    std::vector<BaseScenarioDbData> results(requests.size());
    if (requests.empty() || !get_sqlite3_api().available) return results;

    std::unordered_map<std::string, std::vector<size_t>> by_db;
    for (size_t i = 0; i < requests.size(); ++i) {
        by_db[requests[i].log_file].push_back(i);
    }
    std::vector<std::pair<std::string, std::vector<size_t>>> groups;
    groups.reserve(by_db.size());
    for (auto& kv : by_db) groups.emplace_back(kv.first, std::move(kv.second));

    const int n_th = std::min<int>(std::max(1, num_threads), static_cast<int>(groups.size()));
    // Avoid opening multiple SQLite connections per DB when >= 4 DBs already run in parallel
    // (multiple concurrent sqlite_master parses contend on SQLite's global schema mutex).
    const int per_db_shards = (num_threads <= 1 || groups.size() >= 4)
                                  ? 1
                                  : std::max(1, std::min(4, num_threads / std::max(1, n_th)));
    if (n_th <= 1) {
        for (const auto& g : groups) load_db_group(g.first, g.second, requests, results, per_db_shards);
        return results;
    }

    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(n_th));
    for (int t = 0; t < n_th; ++t) {
        threads.emplace_back([&, t, per_db_shards]() {
            for (size_t gi = static_cast<size_t>(t); gi < groups.size(); gi += static_cast<size_t>(n_th)) {
                load_db_group(groups[gi].first, groups[gi].second, requests, results, per_db_shards);
            }
        });
    }
    for (auto& th : threads) th.join();
    return results;
}

namespace {

struct DbCacheKey {
    std::string log_file;
    uint64_t ino{0};
    uint64_t size{0};
    int64_t mtime_ns{0};
    std::string tok;
    int64_t ts{0};
    uint64_t dur_bits{0};
    uint64_t off_bits{0};
    uint64_t sub_bits{0};
    int past_buf{0};
    bool load_all_ol{false};

    bool operator==(const DbCacheKey& o) const noexcept {
        return ino == o.ino && size == o.size && mtime_ns == o.mtime_ns &&
               ts == o.ts && dur_bits == o.dur_bits && off_bits == o.off_bits &&
               sub_bits == o.sub_bits && past_buf == o.past_buf &&
               load_all_ol == o.load_all_ol &&
               log_file == o.log_file && tok == o.tok;
    }
};

struct DbCacheKeyHash {
    size_t operator()(const DbCacheKey& k) const noexcept {
        size_t h = std::hash<std::string>{}(k.log_file);
        auto mix = [&](uint64_t v) {
            h ^= std::hash<uint64_t>{}(v) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        };
        mix(k.ino);
        mix(k.size);
        mix(static_cast<uint64_t>(k.mtime_ns));
        mix(std::hash<std::string>{}(k.tok));
        mix(static_cast<uint64_t>(k.ts));
        mix(k.dur_bits);
        mix(k.off_bits);
        mix(k.sub_bits);
        mix(static_cast<uint64_t>(k.past_buf));
        mix(static_cast<uint64_t>(k.load_all_ol ? 1U : 0U));
        return h;
    }
};

inline uint64_t f64_bits(double v) noexcept {
    uint64_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

inline bool make_db_cache_key(const BaseScenarioRequest& r, DbCacheKey& out) {
#if defined(_WIN32)
    struct _stat64 st {};
    if (_stat64(r.log_file.c_str(), &st) != 0) return false;
    out.log_file = r.log_file;
    out.ino = static_cast<uint64_t>(st.st_ino);
    out.size = static_cast<uint64_t>(st.st_size);
    out.mtime_ns = static_cast<int64_t>(st.st_mtime) * 1000000000LL;
#else
    struct stat st {};
    if (stat(r.log_file.c_str(), &st) != 0) return false;
    out.log_file = r.log_file;
    out.ino = static_cast<uint64_t>(st.st_ino);
    out.size = static_cast<uint64_t>(st.st_size);
#if defined(__APPLE__)
    out.mtime_ns = static_cast<int64_t>(st.st_mtimespec.tv_sec) * 1000000000LL + static_cast<int64_t>(st.st_mtimespec.tv_nsec);
#else
    out.mtime_ns = static_cast<int64_t>(st.st_mtim.tv_sec) * 1000000000LL + static_cast<int64_t>(st.st_mtim.tv_nsec);
#endif
#endif
    out.tok = r.initial_lidar_token;
    out.ts = r.initial_lidar_timestamp;
    out.dur_bits = f64_bits(r.duration_s);
    out.off_bits = f64_bits(r.extraction_offset_s);
    out.sub_bits = f64_bits(r.subsample_ratio);
    out.past_buf = r.past_ego_buffer_size;
    out.load_all_ol = r.load_all_frame_open_loop;
    return true;
}

std::mutex g_db_cache_mu;
std::unordered_map<DbCacheKey, std::shared_ptr<const BaseScenarioDbData>, DbCacheKeyHash> g_db_cache;
constexpr size_t kMaxDbCacheEntries = 256;

}  // namespace

std::vector<std::shared_ptr<const BaseScenarioDbData>> load_base_scenarios_cached(
    const std::vector<BaseScenarioRequest>& requests, int num_threads) {
    const size_t n = requests.size();
    std::vector<std::shared_ptr<const BaseScenarioDbData>> out(n);
    if (n == 0) return out;

    std::vector<DbCacheKey> keys(n);
    std::vector<bool> key_ok(n, false);
    std::vector<size_t> miss_indices;
    std::vector<BaseScenarioRequest> miss_reqs;
    miss_indices.reserve(n);
    miss_reqs.reserve(n);

    {
        std::lock_guard<std::mutex> lk(g_db_cache_mu);
        for (size_t i = 0; i < n; ++i) {
            if (make_db_cache_key(requests[i], keys[i])) {
                key_ok[i] = true;
                auto it = g_db_cache.find(keys[i]);
                if (it != g_db_cache.end()) {
                    out[i] = it->second;
                    continue;
                }
            }
            miss_indices.push_back(i);
            miss_reqs.push_back(requests[i]);
        }
    }

    if (!miss_reqs.empty()) {
        auto loaded = load_base_scenarios_parallel(miss_reqs, num_threads);
        std::lock_guard<std::mutex> lk(g_db_cache_mu);
        if (g_db_cache.size() + loaded.size() > kMaxDbCacheEntries) {
            g_db_cache.clear();
        }
        for (size_t k = 0; k < miss_indices.size(); ++k) {
            const size_t idx = miss_indices[k];
            auto sp = std::make_shared<const BaseScenarioDbData>(std::move(loaded[k]));
            out[idx] = sp;
            if (key_ok[idx]) {
                g_db_cache.emplace(keys[idx], sp);
            }
        }
    }
    return out;
}

}  // namespace interplan_fast
