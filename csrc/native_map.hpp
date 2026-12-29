// Shared read-only native C++20 city map loaded directly from NuPlan GeoPackage (.gpkg).
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "geom2d.hpp"

namespace interplan_fast {

// Uniform 2D spatial hash grid for O(1) point/AABB polygon lookup across threads (read-only after build).
struct SpatialGrid {
    double cell_size{20.0};
    double inv_cell{0.05};
    double min_x{0.0};
    double min_y{0.0};
    int nx{0};
    int ny{0};
    std::vector<uint32_t> cell_offsets;  // size nx*ny + 1
    std::vector<int32_t> cell_items;     // flat item indices

    void build(const std::vector<AABB>& boxes, double cell_sz = 20.0);

    inline void query_point(double x, double y, const int32_t*& begin, const int32_t*& end) const noexcept {
        if (nx <= 0 || ny <= 0 || !std::isfinite(x) || !std::isfinite(y)) {
            begin = end = nullptr;
            return;
        }
        const double fx = std::floor((x - min_x) * inv_cell);
        const double fy = std::floor((y - min_y) * inv_cell);
        if (!(fx >= 0.0 && fx < static_cast<double>(nx) && fy >= 0.0 && fy < static_cast<double>(ny))) {
            begin = end = nullptr;
            return;
        }
        const int ix = static_cast<int>(fx);
        const int iy = static_cast<int>(fy);
        const size_t c = static_cast<size_t>(iy) * static_cast<size_t>(nx) + static_cast<size_t>(ix);
        begin = cell_items.data() + cell_offsets[c];
        end = cell_items.data() + cell_offsets[c + 1];
    }

    void query_aabb(const AABB& q, std::vector<int32_t>& out, std::vector<uint32_t>& stamp, uint32_t cur_stamp) const;
};

struct NativeStopLine {
    int64_t fid{0};
    Polygon2D polygon;
};

// Unified graph edge: index [0 .. num_lanes-1] are Lanes, [num_lanes .. num_edges-1] are LaneConnectors.
struct NativeEdge {
    int64_t fid{0};
    int32_t id{0};          // index in NativeMap::edges
    bool is_lane{true};     // true = NuPlanLane, false = NuPlanLaneConnector
    int32_t parent_rb{-1};  // index in NativeMap::roadblocks
    int32_t lane_index{0};  // 1-based for Lane, 0 for LaneConnector
    double speed_limit_mps{0.0};  // <= 0 means None/missing
    bool has_speed_limit{false};
    bool has_traffic_lights{false};

    Polygon2D polygon;
    Polyline2D baseline;
    Vec2 left_bnd_start{};
    Vec2 left_bnd_end{};
    Vec2 right_bnd_start{};
    Vec2 right_bnd_end{};
    bool has_left_bnd{false};
    bool has_right_bnd{false};

    int32_t adj_left{-1};   // edge index or -1
    int32_t adj_right{-1};  // edge index or -1
    std::vector<int32_t> incoming;    // edge indices (DB row order)
    std::vector<int32_t> outgoing;    // edge indices (DB row order)
    std::vector<int32_t> stop_lines;  // indices into NativeMap::stop_lines
};

// Unified roadblock: [0 .. num_roadblocks-1] are RoadBlocks, [num_roadblocks .. num_rbs-1] are RoadBlockConnectors.
struct NativeRoadblock {
    int64_t fid{0};
    int32_t id{0};
    bool is_connector{false};
    Polygon2D polygon;
    std::vector<int32_t> interior_edges;         // exact DB insertion order (for AgentsModifier!)
    std::vector<int32_t> interior_edges_sorted;  // sorted by lane_index (for IDMMobilPlanner!)
    std::vector<int32_t> incoming;               // roadblock indices
    std::vector<int32_t> outgoing;               // roadblock indices
};

struct NativeMap {
    std::string gpkg_path;
    int32_t num_lanes{0};
    int32_t num_lane_connectors{0};
    int32_t num_roadblocks{0};
    int32_t num_roadblock_connectors{0};

    std::vector<NativeEdge> edges;
    std::vector<NativeRoadblock> roadblocks;
    std::vector<NativeStopLine> stop_lines;
    std::vector<Polygon2D> intersections;
    std::vector<Polygon2D> drivable_areas;  // road_segments + intersections + generic_drivable_areas + carpark_areas

    std::unordered_map<int64_t, int32_t> lane_fid_to_idx;
    std::unordered_map<int64_t, int32_t> lc_fid_to_idx;
    std::unordered_map<int64_t, int32_t> rb_fid_to_idx;
    std::unordered_map<int64_t, int32_t> rbc_fid_to_idx;
    std::unordered_map<int64_t, int32_t> any_rb_fid_to_idx;
    std::unordered_map<int64_t, int32_t> stop_fid_to_idx;

    SpatialGrid lane_grid;          // indexes [0 .. num_lanes-1]
    SpatialGrid lc_grid;            // indexes [0 .. num_lane_connectors-1] (add num_lanes for edge idx)
    SpatialGrid rb_grid;            // indexes [0 .. num_roadblocks-1]
    SpatialGrid rbc_grid;           // indexes [0 .. num_roadblock_connectors-1] (add num_roadblocks for rb idx)
    SpatialGrid intersection_grid;  // indexes intersections
    SpatialGrid drivable_grid;      // indexes drivable_areas

    // Fast O(1) spatial queries (thread-safe read-only!)
    void get_lanes_at(double x, double y, std::vector<int32_t>& out) const;
    void get_lane_connectors_at(double x, double y, std::vector<int32_t>& out) const;
    bool is_in_intersection(double x, double y) const noexcept;
    bool is_in_drivable_area(double x, double y) const noexcept;
    double dist_to_drivable_area(double x, double y, double max_search_r = 25.0) const noexcept;
    int32_t get_one_roadblock_at(double x, double y) const noexcept;
    void get_proximal_roadblocks(double x, double y, double radius, std::vector<int32_t>& out) const;

    // Exact get_starting_segment: returns (edge_idx, progress), or (-1, 0.0)
    std::pair<int32_t, double> get_starting_segment(double x, double y, double heading) const noexcept;
    // Exact get_starting_segment with corner fallback (ModifiedNuPlanScenario version)
    std::pair<int32_t, double> get_starting_segment_with_corners(const OBB& box) const noexcept;
    // Exact get_current_route_objects: lanes if any, else lane_connectors if any
    void get_current_route_objects(double x, double y, std::vector<int32_t>& out) const;
    // Nearest lane to (x, y)
    int32_t get_nearest_lane(double x, double y) const noexcept;
};

// Load a NativeMap from a .gpkg file directly via parallel libsqlite3 reads (process-local cached by file stat).
std::shared_ptr<const NativeMap> load_native_map(const std::string& gpkg_path, int num_threads = 8);

// Resolve map.gpkg path under map_root/map_name/<version>/map.gpkg matching NuPlan GPKGMapsDB.
std::string resolve_gpkg_path(const std::string& map_root, const std::string& map_version, const std::string& map_name);

}  // namespace interplan_fast
