// C++20 native evaluation metrics engine for interPlanX (all 17 benchmark metrics).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "native_db.hpp"
#include "native_map.hpp"
#include "sim_engine.hpp"

namespace interplan_fast {

enum class StatKind : uint8_t {
    MAX = 0,
    MIN = 1,
    P90 = 2,
    MEAN = 3,
    COUNT = 4,
    VALUE = 5,
    VELOCITY = 6,
    BOOLEAN = 7,
    RATIO = 8,
};

inline const char* stat_kind_str(StatKind k) noexcept {
    switch (k) {
        case StatKind::MAX: return "MAX";
        case StatKind::MIN: return "MIN";
        case StatKind::P90: return "P90";
        case StatKind::MEAN: return "MEAN";
        case StatKind::COUNT: return "COUNT";
        case StatKind::VALUE: return "VALUE";
        case StatKind::VELOCITY: return "VELOCITY";
        case StatKind::BOOLEAN: return "BOOLEAN";
        case StatKind::RATIO: return "RATIO";
    }
    return "VALUE";
}

enum class StatValType : uint8_t {
    FLOAT = 0,
    INT = 1,
    BOOL = 2,
};

struct StatEntry {
    std::string name;
    std::string unit;
    StatKind kind{StatKind::VALUE};
    StatValType val_type{StatValType::FLOAT};
    double fval{0.0};
    int64_t ival{0};
    bool bval{false};

    static StatEntry make_float(std::string n, std::string u, StatKind k, double v) {
        StatEntry e;
        e.name = std::move(n);
        e.unit = std::move(u);
        e.kind = k;
        e.val_type = StatValType::FLOAT;
        e.fval = v;
        return e;
    }
    static StatEntry make_int(std::string n, std::string u, StatKind k, int64_t v) {
        StatEntry e;
        e.name = std::move(n);
        e.unit = std::move(u);
        e.kind = k;
        e.val_type = StatValType::INT;
        e.ival = v;
        return e;
    }
    static StatEntry make_bool(std::string n, std::string u, StatKind k, bool v) {
        StatEntry e;
        e.name = std::move(n);
        e.unit = std::move(u);
        e.kind = k;
        e.val_type = StatValType::BOOL;
        e.bval = v;
        return e;
    }
};

struct MetricRecord {
    std::string metric_computator;
    std::string name;
    std::string metric_category;
    bool has_score{false};
    double metric_score{0.0};
    bool has_score_unit{false};
    std::string metric_score_unit;
    std::vector<StatEntry> stats;
    bool has_ts{false};
    std::string ts_unit;
    std::vector<int64_t> ts_timestamps;
    std::vector<double> ts_values;
};

struct MetricBaseCfg {
    bool enabled{false};
    std::string name;
    std::string category;
    bool has_score_unit{false};
    std::string score_unit;
};

struct WithinBoundCfg : MetricBaseCfg {
    double min_bound{0.0};
    double max_bound{0.0};
};

struct EgoLaneChangeCfg : MetricBaseCfg {
    double max_fail_rate{0.3};
};

struct EgoProgressCfg : MetricBaseCfg {
    double score_progress_threshold{2.0};
};

struct DrivableAreaCfg : MetricBaseCfg {
    double max_violation_threshold{0.3};
};

struct CollisionCfg : MetricBaseCfg {
    int max_violation_threshold_vru{0};
    int max_violation_threshold_vehicle{0};
    int max_violation_threshold_object{1};
};

struct TtcCfg : MetricBaseCfg {
    double time_step_size{0.1};
    double time_horizon{3.0};
    double least_min_ttc{0.95};
    std::string time_horizon_str{"3.0"};
};

struct SpeedLimitCfg : MetricBaseCfg {
    int max_violation_threshold{0};
    double max_overspeed_value_threshold{2.23};
};

struct MakingProgressCfg : MetricBaseCfg {
    double min_progress_threshold{0.2};
};

struct DrivingDirCfg : MetricBaseCfg {
    double compliance_threshold{2.0};
    double violation_threshold{6.0};
    double time_horizon{1.0};
    std::string time_horizon_str{"1"};
};

struct SortsObstacleCfg : MetricBaseCfg {
    std::string obstacle_type;  // "cone", "stopped_vehicle", "pedestrian"
};

struct MetricsSpec {
    bool enabled{false};
    EgoLaneChangeCfg ego_lane_change;
    WithinBoundCfg ego_jerk;
    WithinBoundCfg ego_lat_accel;
    WithinBoundCfg ego_lon_accel;
    WithinBoundCfg ego_lon_jerk;
    WithinBoundCfg ego_yaw_accel;
    WithinBoundCfg ego_yaw_rate;
    EgoProgressCfg ego_progress;
    MetricBaseCfg lane_changes_to_goal;
    DrivableAreaCfg drivable_area;
    CollisionCfg collisions;
    TtcCfg ttc;
    SpeedLimitCfg speed_limit;
    MetricBaseCfg ego_is_comfortable;
    MakingProgressCfg making_progress;
    DrivingDirCfg driving_direction;
    std::vector<SortsObstacleCfg> sorts_obstacles;
};

struct ScenarioMetricsOutput {
    bool ok{false};
    std::string error;
    double elapsed_s{0.0};
    int n_iters{0};
    std::vector<MetricRecord> records;
};

ScenarioMetricsOutput compute_scenario_metrics(
    const ScenarioSpec& spec,
    const MetricsSpec& mspec,
    const NativeMap& map,
    const BaseScenarioDbData& db,
    const SimResult& sim);

}  // namespace interplan_fast
