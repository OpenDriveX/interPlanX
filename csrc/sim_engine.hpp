// C++20 native closed-loop simulation engine for interPlanX (AgentsModifier + IDMMobilPlanner + LQR + IDMAgentManager).
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "geom2d.hpp"
#include "native_db.hpp"
#include "native_map.hpp"

namespace interplan_fast {

enum class AgentBehavior : uint8_t {
    DEFAULT = 1,
    STOPPED = 2,
    CAUTIOUS = 3,
};

enum class IdmAgentsBehavior : uint8_t {
    DEFAULT = 1,
    ASSERTIVE = 2,
    CAUTIOUS = 3,
    MIXED = 4,
};

struct ExtraAgentSpec {
    double x{0.0};
    double y{0.0};
    double speed{0.0};
    bool snap{false};
    AgentBehavior behavior{AgentBehavior::CAUTIOUS};
};

struct PedSpec {
    double x0{0.0};
    double y0{0.0};
    double x1{0.0};
    double y1{0.0};
    int iter_to_activate{0};  // 0 means None/inactive until ego within 50m
};

struct ConeSpec {
    double x{0.0};
    double y{0.0};
    double yaw{0.0};
};

struct PlannerParams {
    double target_velocity{10.0};
    double min_gap_to_lead_agent{1.0};
    double headway_time{1.5};
    double accel_max{1.0};
    double decel_max{3.0};
    int planned_trajectory_samples{16};
    double planned_trajectory_sample_interval{0.5};
    double occupancy_map_radius{40.0};
    double politeness_factor{0.5};
    double changing_threshold{0.2};
    bool push_lane_change{true};
};

struct ControllerParams {
    double q_lon{10.0};
    double r_lon{1.0};
    double q_lat[3]{1.0, 10.0, 0.0};
    double r_lat{1.0};
    double lqr_dt{0.1};
    int tracking_horizon{10};
    double jerk_penalty{1e-4};
    double curvature_rate_penalty{1e-2};
    double init_curvature_penalty{1e-10};
    double stopping_kp{0.5};
    double stopping_velocity{0.2};

    double max_steering_angle{kPi / 3.0};
    double accel_time_constant{0.2};
    double steering_angle_time_constant{0.05};

    double veh_width{2.297};
    double veh_length{5.176};
    double veh_height{1.777};
    double wheel_base{3.089};
    double rear_axle_to_center{1.461};
};

struct ObsParams {
    double target_velocity{10.0};
    double min_gap_to_lead_agent{1.0};
    double headway_time{1.5};
    double accel_max{1.0};
    double decel_max{2.0};
    double minimum_path_length{20.0};
    double radius{100.0};
    IdmAgentsBehavior idm_behavior{IdmAgentsBehavior::ASSERTIVE};
    uint32_t open_loop_mask{0};  // bit (1u << ObjType)
};

struct ScenarioSpec {
    int32_t map_idx{0};
    int32_t base_db_idx{0};
    std::string scenario_name;
    std::string scenario_type;
    std::string log_name;
    std::string planner_name;
    std::string token;

    // Modification fields
    bool augment_agents{true};
    bool has_amount_of_agents{false};
    double amount_of_agents{1.0};
    bool has_density{false};
    char density_char{'l'};  // 'h', 'm', 'l'
    bool has_goal{false};
    char goal_char{'s'};     // 'l', 'r', 's'
    bool has_goal_location{false};
    double goal_x{0.0};
    double goal_y{0.0};
    bool has_special_scenario{false};
    int special_scenario_num{0};
    double am_dmax{2.0};
    double am_acomf{1.0};

    // Extracted mod_details for this scenario
    std::vector<Vec2> roadblock_spawn_pts;
    std::vector<ExtraAgentSpec> extra_agents;
    std::vector<Pose2D> stopped_vehicles;
    std::vector<Pose2D> stopped_buses;
    std::vector<PedSpec> pedestrians;
    std::vector<ConeSpec> cones;

    int history_buffer_size{23};  // matches 1-pickle nuPlan Simulation default

    PlannerParams planner;
    ControllerParams controller;
    ObsParams obs;
};

struct SimEgoState {
    int64_t timestamp_us{0};
    double ra_x{0.0};
    double ra_y{0.0};
    double heading{0.0};
    double cx{0.0};
    double cy{0.0};
    double vx{0.0};
    double vy{0.0};
    double ax{0.0};
    double ay{0.0};
    double angular_vel{0.0};
    double angular_accel{0.0};
    double steer_angle{0.0};
    double steer_rate{0.0};
    double rear_axle_to_center{1.461};
    OBB box{};

    inline double speed() const noexcept {
        return (vy == 0.0) ? std::abs(vx) : std::hypot(vx, vy);
    }
    inline double accel_mag() const noexcept {
        return (ay == 0.0) ? std::abs(ax) : std::hypot(ax, ay);
    }
    inline double center_ax() const noexcept {
        return (ax + rear_axle_to_center * (angular_vel * angular_vel)) + rear_axle_to_center * angular_accel;
    }
    inline double center_ay() const noexcept {
        return ay;
    }
};

struct SimObsObject {
    int32_t track_id{0};
    int32_t tok_idx{-1};  // index into NativeSimSession::track_tokens
    uint64_t track_key{0};  // unique per-track_token identity key (never collides across track_id)
    int64_t timestamp_us{0};
    ObjType type{ObjType::VEHICLE};
    bool is_agent{true};
    OBB box{};
    double height{1.777};
    double vx{0.0};
    double vy{0.0};
    double speed{0.0};
    AgentBehavior behavior{AgentBehavior::DEFAULT};
};

struct PlannedTrajSample {
    int64_t t_us{0};
    double ra_x{0.0};
    double ra_y{0.0};
    double heading{0.0};
};

struct SimResult {
    bool ok{false};
    std::string error;
    int n_iters{0};
    std::vector<SimEgoState> ego_history;
    std::vector<std::vector<SimObsObject>> obs_history;
    std::vector<Vec2> expert_ego_centers;  // length = db.lidar_tokens.size()
    std::vector<Vec2> obstacle_stopped_vehicles;
    std::vector<Vec2> obstacle_cones;
    std::vector<Vec2> obstacle_pedestrians;
};

// Interactive step-by-step C++20 closed-loop simulation session for arbitrary custom planners.
class NativeSimSession {
public:
    NativeSimSession();
    ~NativeSimSession();
    NativeSimSession(NativeSimSession&&) noexcept;
    NativeSimSession& operator=(NativeSimSession&&) noexcept;

    bool initialize(
        const ScenarioSpec& spec,
        std::shared_ptr<const NativeMap> map,
        std::shared_ptr<const BaseScenarioDbData> db,
        bool compute_past_history);

    // Advance one closed-loop step using planner's reference trajectory (GIL-safe).
    // Returns true if simulation is still running, false if finished.
    bool step(const std::vector<PlannedTrajSample>& planned_traj);

    bool is_running() const noexcept;
    size_t current_iter() const noexcept;
    size_t num_frames() const noexcept;
    double database_interval() const noexcept;
    int history_buffer_size() const noexcept;
    const std::string& error() const noexcept;

    const ScenarioSpec& spec() const noexcept;
    const NativeMap& map() const noexcept;
    const BaseScenarioDbData& db() const noexcept;
    const SimResult& result() const noexcept;
    const SimEgoState& current_ego() const noexcept;
    const std::vector<SimObsObject>& current_obs() const noexcept;

    const std::vector<int64_t>& route_roadblock_fids() const noexcept;
    bool has_mission_goal() const noexcept;
    Pose2D mission_goal() const noexcept;
    const std::vector<SimEgoState>& past_ego() const noexcept;
    const std::vector<std::vector<SimObsObject>>& past_obs() const noexcept;
    const std::vector<std::string>& track_tokens() const noexcept;

    // Frame accessor: frame_kind 0 = past_obs[idx], frame_kind 1 = obs_history[idx] or cur_obs.
    const std::vector<SimObsObject>& get_obs_frame(int frame_kind, size_t frame_idx) const;
    int64_t get_obs_frame_timestamp(int frame_kind, size_t frame_idx) const noexcept;

private:
    friend SimResult simulate_scenario(
        const ScenarioSpec& spec,
        const NativeMap& map,
        const BaseScenarioDbData& db);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

SimResult simulate_scenario(
    const ScenarioSpec& spec,
    const NativeMap& map,
    const BaseScenarioDbData& db);

}  // namespace interplan_fast
