// Shared read-only native C++20 loader for nuPlan SQLite .db base scenarios.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace interplan_fast {

struct DbEgoPose {
    int64_t timestamp_us{0};
    double x{0.0};       // rear_axle.x
    double y{0.0};       // rear_axle.y
    double heading{0.0}; // yaw
    double vx{0.0};      // rear_axle_velocity_2d.x
    double vy{0.0};      // rear_axle_velocity_2d.y
    double ax{0.0};      // rear_axle_acceleration_2d.x
    double ay{0.0};      // rear_axle_acceleration_2d.y
};

enum class ObjType : uint8_t {
    VEHICLE = 0,
    PEDESTRIAN = 1,
    BICYCLE = 2,
    TRAFFIC_CONE = 3,
    BARRIER = 4,
    CZONE_SIGN = 5,
    GENERIC_OBJECT = 6,
};

struct DbTrackedObj {
    ObjType type{ObjType::VEHICLE};
    double x{0.0};
    double y{0.0};
    double yaw{0.0};
    double width{0.0};
    double length{0.0};
    double height{0.0};
    double vx{0.0};
    double vy{0.0};
    int64_t timestamp_us{0};
    std::string token_hex;
    std::string track_token_hex;
    int32_t track_id{0};
    std::string category_name;
};

struct DbTrafficLight {
    int64_t lane_connector_fid{0};
    uint8_t status{3};  // 0=GREEN, 1=YELLOW, 2=RED, 3=UNKNOWN
};

struct BaseScenarioDbData {
    std::string log_file;
    std::string initial_lidar_token;
    int64_t initial_timestamp_us{0};
    double database_interval{0.1};
    std::vector<std::string> lidar_tokens;
    std::vector<int64_t> timestamps_us;
    std::vector<DbEgoPose> expert_ego;                        // length = lidar_tokens.size()
    std::vector<std::vector<DbTrafficLight>> traffic_lights;  // length = lidar_tokens.size()
    std::vector<int64_t> scene_roadblock_fids;
    bool has_mission_goal{false};
    double mission_goal_x{0.0};
    double mission_goal_y{0.0};
    double mission_goal_heading{0.0};
    std::vector<DbTrackedObj> frame0_objects;  // exact SQLite row order from lidar_box
    std::vector<std::vector<DbTrackedObj>> frame_open_loop_objects;  // per-frame non-vehicle DB objects when requested
    std::vector<DbEgoPose> past_ego;           // chronological past ego poses (before frame 0)
};

struct BaseScenarioRequest {
    std::string log_file;
    std::string initial_lidar_token;
    int64_t initial_lidar_timestamp{0};
    double duration_s{30.0};
    double extraction_offset_s{0.0};
    double subsample_ratio{0.5};
    int past_ego_buffer_size{0};  // > 0 requests past ego trajectory for custom planners
    bool load_all_frame_open_loop{false};  // true for unmodified scenarios needing per-frame DB open-loop detections
};

// Load unique base scenarios in parallel across .db files (1 SQLite conn per DB file!).
std::vector<BaseScenarioDbData> load_base_scenarios_parallel(
    const std::vector<BaseScenarioRequest>& requests, int num_threads = 8);

// Process-local stat-validated cached loader (fork-safe once loader threads join!).
std::vector<std::shared_ptr<const BaseScenarioDbData>> load_base_scenarios_cached(
    const std::vector<BaseScenarioRequest>& requests, int num_threads = 8);

}  // namespace interplan_fast
