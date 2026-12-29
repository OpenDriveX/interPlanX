// Shared route extraction and lane-graph BFS utilities matching nuPlan & interPlanX exactly.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "geom2d.hpp"
#include "native_map.hpp"

namespace interplan_fast {

// Exact nuPlan get_route_obj_with_candidates: checks candidates, then if len==1 checks outgoing edges.
inline void native_get_route_obj_with_candidates(
    const NativeMap& map, double x, double y, const std::vector<int32_t>& cands, std::vector<int32_t>& out) {
    out.clear();
    for (int32_t eid : cands) {
        if (map.edges[static_cast<size_t>(eid)].polygon.contains(x, y)) {
            out.push_back(eid);
        }
    }
    if (out.empty() && cands.size() == 1) {
        for (int32_t nid : map.edges[static_cast<size_t>(cands[0])].outgoing) {
            if (map.edges[static_cast<size_t>(nid)].polygon.contains(x, y)) {
                out.push_back(nid);
            }
        }
    }
}

// Exact nuPlan get_current_route_objects: returns [first_lane] if any lane contains (x,y), else all lane_connectors.
inline void native_get_current_route_objects(
    const NativeMap& map, double x, double y, std::vector<int32_t>& out) {
    out.clear();
    const int32_t *b = nullptr, *e = nullptr;
    map.lane_grid.query_point(x, y, b, e);
    for (const int32_t* p = b; p != e; ++p) {
        if (map.edges[static_cast<size_t>(*p)].polygon.contains(x, y)) {
            out.push_back(*p);
            return;
        }
    }
    map.lc_grid.query_point(x, y, b, e);
    for (const int32_t* p = b; p != e; ++p) {
        const int32_t eidx = map.num_lanes + *p;
        if (map.edges[static_cast<size_t>(eidx)].polygon.contains(x, y)) {
            out.push_back(eidx);
        }
    }
}

// Exact nuPlan get_route(map_api, poses) including proximal LC fallback & remove_extra_lane_connectors.
inline std::vector<std::vector<int32_t>> native_get_route(
    const NativeMap& map, const std::vector<Vec2>& poses) {
    const size_t n = poses.size();
    std::vector<std::vector<int32_t>> route_objs;
    route_objs.reserve(n);
    std::vector<int32_t> curr;
    std::vector<int32_t> next_buf;
    for (size_t ind = 0; ind < n; ++ind) {
        const double px = poses[ind].x;
        const double py = poses[ind].y;
        if (!curr.empty()) {
            native_get_route_obj_with_candidates(map, px, py, curr, next_buf);
            curr.swap(next_buf);
        }
        if (curr.empty()) {
            native_get_current_route_objects(map, px, py, curr);
            if (ind > 1 && !route_objs.back().empty() &&
                !map.edges[static_cast<size_t>(route_objs.back()[0])].is_lane &&
                ((!curr.empty() && !map.edges[static_cast<size_t>(curr[0])].is_lane) ||
                 (curr.empty() && map.is_in_intersection(px, py)))) {
                next_buf.clear();
                for (int32_t oid : route_objs.back()) {
                    if (map.edges[static_cast<size_t>(oid)].polygon.distance_to_point(px, py) < 5.0) {
                        next_buf.push_back(oid);
                    }
                }
                if (!next_buf.empty()) curr = next_buf;
            }
        }
        route_objs.push_back(curr);
    }

    // Exact remove_extra_lane_connectors (backward pass!)
    for (size_t k = n; k-- > 0;) {
        if (k + 1 >= n) continue;
        if (route_objs[k].size() <= 1) continue;
        const auto& after = route_objs[k + 1];
        // Note: nuPlan checks original curr_last_obj size; replicate exact lines 122-135 of route_extractor.py!
        const bool orig_gt1 = route_objs[k].size() > 1;
        if (route_objs[k].size() > after.size()) {
            bool all_in = true;
            for (int32_t aid : after) {
                if (std::find(route_objs[k].begin(), route_objs[k].end(), aid) == route_objs[k].end()) {
                    all_in = false;
                    break;
                }
            }
            if (all_in) {
                route_objs[k] = after;
            }
        }
        if (!orig_gt1) continue;
        if (!after.empty() && map.edges[static_cast<size_t>(after[0])].is_lane) {
            const auto& inc = map.edges[static_cast<size_t>(after[0])].incoming;
            next_buf.clear();
            for (int32_t oid : route_objs[k]) {
                if (std::find(inc.begin(), inc.end(), oid) != inc.end()) {
                    next_buf.push_back(oid);
                }
            }
            if (!next_buf.empty()) route_objs[k] = next_buf;
        }
    }
    return route_objs;
}

// Exact nuPlan get_route_simplified
inline std::vector<std::vector<int32_t>> native_get_route_simplified(
    const std::vector<std::vector<int32_t>>& route_list) {
    size_t first_idx = route_list.size();
    for (size_t i = 0; i < route_list.size(); ++i) {
        if (!route_list[i].empty()) {
            first_idx = i;
            break;
        }
    }
    if (first_idx == route_list.size()) return {};
    std::vector<std::vector<int32_t>> out;
    out.push_back(route_list[first_idx]);
    for (size_t i = first_idx + 1; i < route_list.size(); ++i) {
        const auto& cur = route_list[i];
        if (cur.empty()) continue;
        bool repeated = false;
        for (int32_t pid : out.back()) {
            if (std::find(cur.begin(), cur.end(), pid) != cur.end()) {
                repeated = true;
                break;
            }
        }
        if (!repeated) out.push_back(cur);
    }
    return out;
}

// Exact nuPlan BreadthFirstSearch (used by IDMMobilPlanner): target_rb at depth == target_depth.
inline std::pair<std::vector<int32_t>, bool> bfs_to_roadblock(
    const NativeMap& map,
    int32_t start_edge,
    const std::unordered_set<int32_t>& candidate_edges,
    int32_t target_rb,
    int target_depth) {
    struct Node {
        int32_t edge;
        int depth;
        int parent_idx;
    };
    std::vector<Node> nodes;
    nodes.reserve(256);
    std::deque<int> q;
    nodes.push_back({start_edge, 1, -1});
    q.push_back(0);
    q.push_back(-1);  // level sentinel

    bool path_found = false;
    int end_node = 0;
    int depth = 1;
    // Track exact parent dict semantics: key = (edge_id, depth) -> parent node idx (latest write wins!)
    auto key_of = [](int32_t e, int d) noexcept -> uint64_t {
        return (static_cast<uint64_t>(static_cast<uint32_t>(e)) << 32) | static_cast<uint32_t>(d);
    };
    std::unordered_map<uint64_t, int32_t> parent_map;
    parent_map.reserve(256);
    parent_map[key_of(start_edge, 1)] = -1;
    int32_t end_edge = start_edge;
    int end_depth = 1;

    while (!q.empty()) {
        int cur_idx = q.front();
        q.pop_front();
        if (depth > target_depth) break;
        if (cur_idx < 0) {
            ++depth;
            q.push_back(-1);
            if (q.front() < 0) break;
            continue;
        }
        const int32_t cur_edge = nodes[static_cast<size_t>(cur_idx)].edge;
        if (map.edges[static_cast<size_t>(cur_edge)].parent_rb == target_rb && depth == target_depth) {
            end_edge = cur_edge;
            end_depth = depth;
            path_found = true;
            break;
        }
        for (int32_t nxt : map.edges[static_cast<size_t>(cur_edge)].outgoing) {
            if (candidate_edges.count(nxt)) {
                const int ni = static_cast<int>(nodes.size());
                nodes.push_back({nxt, depth + 1, cur_idx});
                q.push_back(ni);
                parent_map[key_of(nxt, depth + 1)] = cur_edge;
                end_edge = nxt;
                end_depth = depth + 1;
            }
        }
    }
    (void)end_node;

    std::vector<int32_t> path;
    int32_t cur_e = end_edge;
    int cur_d = end_depth;
    path.push_back(cur_e);
    while (cur_d > 1) {
        auto it = parent_map.find(key_of(cur_e, cur_d));
        if (it == parent_map.end() || it->second < 0) break;
        cur_e = it->second;
        --cur_d;
        path.push_back(cur_e);
    }
    std::reverse(path.begin(), path.end());
    return {std::move(path), path_found};
}

// Exact interPlanX BreadthFirstSearchLaneGoal (used by ModifiedNuPlanScenario).
struct LaneGoalBfsResult {
    std::vector<int32_t> path;
    bool path_found{false};
    bool lane_change{false};
};

inline LaneGoalBfsResult bfs_to_lane_goal(
    const NativeMap& map,
    int32_t start_edge,
    const std::unordered_set<int32_t>& candidate_edges,
    int32_t target_lane,
    int target_depth) {
    auto key_of = [](int32_t e, int d) noexcept -> uint64_t {
        return (static_cast<uint64_t>(static_cast<uint32_t>(e)) << 32) | static_cast<uint32_t>(d);
    };
    std::deque<int32_t> q;
    q.push_back(start_edge);
    q.push_back(-1);

    std::unordered_map<uint64_t, int32_t> parent_map;
    parent_map.reserve(256);
    parent_map[key_of(start_edge, 1)] = -1;

    bool path_found = false;
    bool lane_change = false;
    int32_t end_edge = start_edge;
    int end_depth = 1;
    int depth = 1;
    int closest_dist_to_goal = 10000;

    const auto& tedge = map.edges[static_cast<size_t>(target_lane)];
    const int32_t target_rb = tedge.parent_rb;
    const bool target_is_lane = tedge.is_lane;
    const int32_t target_lidx = tedge.lane_index;

    while (!q.empty()) {
        const int32_t cur_edge = q.front();
        q.pop_front();
        if (depth > target_depth) break;
        if (cur_edge < 0) {
            ++depth;
            q.push_back(-1);
            if (q.front() < 0) break;
            continue;
        }
        if (cur_edge == target_lane) {
            end_edge = cur_edge;
            end_depth = depth;
            path_found = true;
            lane_change = false;
            break;
        } else if (map.edges[static_cast<size_t>(cur_edge)].parent_rb == target_rb) {
            if (target_is_lane) {
                const int d_goal = std::abs(target_lidx - map.edges[static_cast<size_t>(cur_edge)].lane_index);
                if (d_goal < closest_dist_to_goal) {
                    closest_dist_to_goal = d_goal;
                    parent_map[key_of(target_lane, depth)] = parent_map[key_of(cur_edge, depth)];
                    end_edge = target_lane;
                    end_depth = depth;
                    path_found = true;
                    lane_change = true;
                }
            }
        }
        for (int32_t nxt : map.edges[static_cast<size_t>(cur_edge)].outgoing) {
            if (candidate_edges.count(nxt)) {
                q.push_back(nxt);
                parent_map[key_of(nxt, depth + 1)] = cur_edge;
                if (!path_found) {
                    end_edge = nxt;
                    end_depth = depth + 1;
                }
            }
        }
    }

    std::vector<int32_t> path;
    int32_t cur_e = end_edge;
    int cur_d = end_depth;
    path.push_back(cur_e);
    while (cur_d > 1) {
        auto it = parent_map.find(key_of(cur_e, cur_d));
        if (it == parent_map.end() || it->second < 0) break;
        cur_e = it->second;
        --cur_d;
        path.push_back(cur_e);
    }
    std::reverse(path.begin(), path.end());
    return {std::move(path), path_found, lane_change};
}

}  // namespace interplan_fast
