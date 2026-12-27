// CPython C-API module for interplan._fast_interplan_cpp.
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "geom2d.hpp"
#include "metrics_engine.hpp"
#include "native_db.hpp"
#include "native_map.hpp"
#include "py_mt19937.hpp"
#include "sim_engine.hpp"
#include "sqlite_dyn.hpp"

namespace {

using namespace interplan_fast;

// Self-test helper: verify PyRandom bit-exactness vs Python random.
PyObject* py_test_pyrandom(PyObject* /*self*/, PyObject* args) {
    const char* seed_s = nullptr;
    Py_ssize_t seed_len = 0;
    int n_draws = 10;
    if (!PyArg_ParseTuple(args, "s#|i", &seed_s, &seed_len, &n_draws)) return nullptr;
    PyRandom rng;
    rng.seed_str(std::string_view(seed_s, static_cast<size_t>(seed_len)));

    PyObject* rr_list = PyList_New(n_draws);
    PyObject* g_list = PyList_New(n_draws);
    PyObject* ri_list = PyList_New(n_draws);
    PyObject* h_list = PyList_New(n_draws);
    for (int i = 0; i < n_draws; ++i) {
        PyList_SET_ITEM(rr_list, i, PyLong_FromLongLong(rng.randrange(10, 50)));
        PyList_SET_ITEM(g_list, i, PyFloat_FromDouble(rng.gauss(0.25, 0.05)));
        PyList_SET_ITEM(ri_list, i, PyLong_FromLongLong(rng.randint(0, 1)));
        PyList_SET_ITEM(h_list, i, PyLong_FromUnsignedLongLong(rng.randrange_hex64()));
    }
    auto samp = rng.sample_indices(15, 7);
    PyObject* s_list = PyList_New(static_cast<Py_ssize_t>(samp.size()));
    for (size_t i = 0; i < samp.size(); ++i) {
        PyList_SET_ITEM(s_list, static_cast<Py_ssize_t>(i), PyLong_FromSize_t(samp[i]));
    }
    PyObject* res = PyTuple_Pack(5, rr_list, g_list, ri_list, h_list, s_list);
    Py_DECREF(rr_list); Py_DECREF(g_list); Py_DECREF(ri_list); Py_DECREF(h_list); Py_DECREF(s_list);
    return res;
}

bool parse_one_base_db_req(PyObject* tup, BaseScenarioRequest& r) {
    if (!PyTuple_Check(tup)) {
        PyErr_SetString(PyExc_TypeError, "each base_db_req must be a 6-, 7-, or 8-tuple");
        return false;
    }
    const Py_ssize_t sz = PyTuple_GET_SIZE(tup);
    if (sz != 6 && sz != 7 && sz != 8) {
        PyErr_SetString(PyExc_TypeError, "each base_db_req must be a 6-, 7-, or 8-tuple");
        return false;
    }
    PyObject* o0 = PyTuple_GET_ITEM(tup, 0);
    PyObject* o1 = PyTuple_GET_ITEM(tup, 1);
    if (!PyUnicode_Check(o0) || !PyUnicode_Check(o1)) {
        PyErr_SetString(PyExc_TypeError, "base_db_req[0..1] must be str");
        return false;
    }
    const char* lf = PyUnicode_AsUTF8(o0);
    const char* tok = PyUnicode_AsUTF8(o1);
    if (!lf || !tok) return false;
    r.log_file = lf;
    r.initial_lidar_token = tok;
    r.initial_lidar_timestamp = PyLong_AsLongLong(PyTuple_GET_ITEM(tup, 2));
    r.duration_s = PyFloat_AsDouble(PyTuple_GET_ITEM(tup, 3));
    r.extraction_offset_s = PyFloat_AsDouble(PyTuple_GET_ITEM(tup, 4));
    r.subsample_ratio = PyFloat_AsDouble(PyTuple_GET_ITEM(tup, 5));
    r.past_ego_buffer_size = (sz >= 7) ? static_cast<int>(PyLong_AsLongLong(PyTuple_GET_ITEM(tup, 6))) : 0;
    r.load_all_frame_open_loop = (sz >= 8) ? (PyObject_IsTrue(PyTuple_GET_ITEM(tup, 7)) != 0) : false;
    if (PyErr_Occurred()) return false;
    if (!(r.subsample_ratio > 0.0) || !std::isfinite(r.subsample_ratio)) {
        PyErr_SetString(PyExc_ValueError, "base_db_req subsample_ratio must be positive and finite");
        return false;
    }
    return true;
}

bool parse_gpkgs_and_reqs(
    PyObject* gpkg_list,
    PyObject* req_list,
    std::vector<std::string>& gpkgs,
    std::vector<BaseScenarioRequest>& reqs) {
    if (!PyList_Check(gpkg_list) || !PyList_Check(req_list)) {
        PyErr_SetString(PyExc_TypeError, "gpkgs and base_db_reqs must be lists");
        return false;
    }
    const Py_ssize_t ng = PyList_GET_SIZE(gpkg_list);
    gpkgs.reserve(static_cast<size_t>(ng));
    for (Py_ssize_t i = 0; i < ng; ++i) {
        PyObject* item = PyList_GET_ITEM(gpkg_list, i);
        if (!PyUnicode_Check(item)) {
            PyErr_SetString(PyExc_TypeError, "gpkg path must be a str");
            return false;
        }
        const char* s = PyUnicode_AsUTF8(item);
        if (!s) return false;
        gpkgs.emplace_back(s);
    }
    const Py_ssize_t nr = PyList_GET_SIZE(req_list);
    reqs.reserve(static_cast<size_t>(nr));
    for (Py_ssize_t i = 0; i < nr; ++i) {
        BaseScenarioRequest r{};
        if (!parse_one_base_db_req(PyList_GET_ITEM(req_list, i), r)) return false;
        reqs.push_back(std::move(r));
    }
    return true;
}

// Benchmark / diagnostic helper for NativeMap + NativeDb loading.
PyObject* py_benchmark_load(PyObject* /*self*/, PyObject* args) {
    PyObject* gpkg_list = nullptr;
    PyObject* req_list = nullptr;
    int num_threads = 8;
    if (!PyArg_ParseTuple(args, "OO|i", &gpkg_list, &req_list, &num_threads)) return nullptr;

    std::vector<std::string> gpkgs;
    std::vector<BaseScenarioRequest> reqs;
    if (!parse_gpkgs_and_reqs(gpkg_list, req_list, gpkgs, reqs)) return nullptr;

    double map_ms = 0.0;
    double db_ms = 0.0;
    std::vector<std::shared_ptr<const NativeMap>> maps(gpkgs.size());
    std::vector<BaseScenarioDbData> dbs;

    Py_BEGIN_ALLOW_THREADS
    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> mth;
    for (size_t i = 0; i < gpkgs.size(); ++i) {
        mth.emplace_back([&, i]() { maps[i] = load_native_map(gpkgs[i], num_threads); });
    }
    for (auto& th : mth) th.join();
    auto t1 = std::chrono::steady_clock::now();
    dbs = load_base_scenarios_parallel(reqs, num_threads);
    auto t2 = std::chrono::steady_clock::now();
    map_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    db_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    Py_END_ALLOW_THREADS

    PyObject* map_stats = PyList_New(static_cast<Py_ssize_t>(maps.size()));
    for (size_t i = 0; i < maps.size(); ++i) {
        if (maps[i]) {
            PyObject* d = Py_BuildValue(
                "{s:i,s:i,s:i,s:i,s:n,s:n}",
                "lanes", maps[i]->num_lanes,
                "lane_connectors", maps[i]->num_lane_connectors,
                "roadblocks", maps[i]->num_roadblocks,
                "roadblock_connectors", maps[i]->num_roadblock_connectors,
                "drivable_areas", static_cast<Py_ssize_t>(maps[i]->drivable_areas.size()),
                "stop_lines", static_cast<Py_ssize_t>(maps[i]->stop_lines.size()));
            PyList_SET_ITEM(map_stats, static_cast<Py_ssize_t>(i), d);
        } else {
            Py_INCREF(Py_None);
            PyList_SET_ITEM(map_stats, static_cast<Py_ssize_t>(i), Py_None);
        }
    }
    PyObject* db_stats = PyList_New(static_cast<Py_ssize_t>(dbs.size()));
    for (size_t i = 0; i < dbs.size(); ++i) {
        size_t total_tl = 0;
        for (const auto& v : dbs[i].traffic_lights) total_tl += v.size();
        PyObject* d = Py_BuildValue(
            "{s:s,s:n,s:n,s:n,s:n,s:d,s:d}",
            "token", dbs[i].initial_lidar_token.c_str(),
            "n_frames", static_cast<Py_ssize_t>(dbs[i].lidar_tokens.size()),
            "n_frame0_objs", static_cast<Py_ssize_t>(dbs[i].frame0_objects.size()),
            "n_tl", static_cast<Py_ssize_t>(total_tl),
            "n_rbs", static_cast<Py_ssize_t>(dbs[i].scene_roadblock_fids.size()),
            "ego0_x", dbs[i].expert_ego.empty() ? 0.0 : dbs[i].expert_ego[0].x,
            "ego0_h", dbs[i].expert_ego.empty() ? 0.0 : dbs[i].expert_ego[0].heading);
        PyList_SET_ITEM(db_stats, static_cast<Py_ssize_t>(i), d);
    }

    PyObject* res = Py_BuildValue(
        "{s:O,s:d,s:d,s:O,s:O}",
        "sqlite_ok", get_sqlite3_api().available ? Py_True : Py_False,
        "map_ms", map_ms,
        "db_ms", db_ms,
        "maps", map_stats,
        "dbs", db_stats);
    Py_DECREF(map_stats);
    Py_DECREF(db_stats);
    return res;
}

inline std::string get_str(PyObject* d, const char* k, const char* def = "") {
    PyObject* v = PyDict_GetItemString(d, k);
    if (!v || v == Py_None) return def;
    const char* s = PyUnicode_AsUTF8(v);
    return s ? std::string(s) : std::string(def);
}

inline int64_t get_i64(PyObject* d, const char* k, int64_t def = 0) {
    PyObject* v = PyDict_GetItemString(d, k);
    if (!v || v == Py_None) return def;
    return PyLong_AsLongLong(v);
}

inline double get_f64(PyObject* d, const char* k, double def = 0.0) {
    PyObject* v = PyDict_GetItemString(d, k);
    if (!v || v == Py_None) return def;
    return PyFloat_AsDouble(v);
}

inline bool get_bool(PyObject* d, const char* k, bool def = false) {
    PyObject* v = PyDict_GetItemString(d, k);
    if (!v || v == Py_None) return def;
    return PyObject_IsTrue(v) != 0;
}

// Parse one Python scenario spec dict into ScenarioSpec.
bool parse_one_scenario_spec(PyObject* d, ScenarioSpec& s) {
    if (!PyDict_Check(d)) {
        PyErr_SetString(PyExc_TypeError, "each scenario_spec must be a dict");
        return false;
    }
    s.map_idx = static_cast<int32_t>(get_i64(d, "map_idx", 0));
    s.base_db_idx = static_cast<int32_t>(get_i64(d, "base_db_idx", 0));
    s.scenario_name = get_str(d, "scenario_name");
    s.scenario_type = get_str(d, "scenario_type");
    s.log_name = get_str(d, "log_name");
    s.planner_name = get_str(d, "planner_name");
    s.token = get_str(d, "token");

    s.augment_agents = get_bool(d, "augment_agents", true);
    s.has_amount_of_agents = get_bool(d, "has_amount_of_agents", false);
    s.amount_of_agents = get_f64(d, "amount_of_agents", 1.0);
    s.has_density = get_bool(d, "has_density", false);
    const std::string dens = get_str(d, "density_char", "l");
    s.density_char = dens.empty() ? 'l' : dens[0];
    s.has_goal = get_bool(d, "has_goal", false);
    const std::string gch = get_str(d, "goal_char", "s");
    s.goal_char = gch.empty() ? 's' : gch[0];
    s.has_goal_location = get_bool(d, "has_goal_location", false);
    s.goal_x = get_f64(d, "goal_x", 0.0);
    s.goal_y = get_f64(d, "goal_y", 0.0);
    s.has_special_scenario = get_bool(d, "has_special_scenario", false);
    s.special_scenario_num = static_cast<int>(get_i64(d, "special_scenario_num", 0));
    s.am_dmax = get_f64(d, "am_dmax", 2.0);
    s.am_acomf = get_f64(d, "am_acomf", 1.0);
    s.history_buffer_size = static_cast<int>(get_i64(d, "history_buffer_size", 23));

    auto parse_seq_exact = [](PyObject* obj, Py_ssize_t need, const char* msg) -> PyObject* {
        PyObject* fast = PySequence_Fast(obj, msg);
        if (!fast) return nullptr;
        if (PySequence_Fast_GET_SIZE(fast) < need) {
            Py_DECREF(fast);
            PyErr_SetString(PyExc_ValueError, msg);
            return nullptr;
        }
        return fast;
    };

    if (PyObject* pts = PyDict_GetItemString(d, "roadblock_spawn_pts"); pts && PyList_Check(pts)) {
        for (Py_ssize_t k = 0; k < PyList_GET_SIZE(pts); ++k) {
            PyObject* p = parse_seq_exact(PyList_GET_ITEM(pts, k), 2, "roadblock_spawn_pts item must have >= 2 elements");
            if (!p) return false;
            const double x = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(p, 0));
            const double y = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(p, 1));
            Py_DECREF(p);
            if (PyErr_Occurred()) return false;
            s.roadblock_spawn_pts.push_back({x, y});
        }
    }
    if (PyObject* ea = PyDict_GetItemString(d, "extra_agents"); ea && PyList_Check(ea)) {
        for (Py_ssize_t k = 0; k < PyList_GET_SIZE(ea); ++k) {
            PyObject* p = parse_seq_exact(PyList_GET_ITEM(ea, k), 5, "extra_agents item must have >= 5 elements");
            if (!p) return false;
            ExtraAgentSpec e{};
            e.x = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(p, 0));
            e.y = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(p, 1));
            e.speed = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(p, 2));
            e.snap = PyObject_IsTrue(PySequence_Fast_GET_ITEM(p, 3)) != 0;
            e.behavior = static_cast<AgentBehavior>(PyLong_AsLong(PySequence_Fast_GET_ITEM(p, 4)));
            Py_DECREF(p);
            if (PyErr_Occurred()) return false;
            s.extra_agents.push_back(e);
        }
    }
    if (PyObject* sv = PyDict_GetItemString(d, "stopped_vehicles"); sv && PyList_Check(sv)) {
        for (Py_ssize_t k = 0; k < PyList_GET_SIZE(sv); ++k) {
            PyObject* p = parse_seq_exact(PyList_GET_ITEM(sv, k), 3, "stopped_vehicles item must have >= 3 elements");
            if (!p) return false;
            const double x = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(p, 0));
            const double y = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(p, 1));
            const double h = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(p, 2));
            Py_DECREF(p);
            if (PyErr_Occurred()) return false;
            s.stopped_vehicles.push_back({x, y, h});
        }
    }
    if (PyObject* sb = PyDict_GetItemString(d, "stopped_buses"); sb && PyList_Check(sb)) {
        for (Py_ssize_t k = 0; k < PyList_GET_SIZE(sb); ++k) {
            PyObject* p = parse_seq_exact(PyList_GET_ITEM(sb, k), 3, "stopped_buses item must have >= 3 elements");
            if (!p) return false;
            const double x = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(p, 0));
            const double y = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(p, 1));
            const double h = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(p, 2));
            Py_DECREF(p);
            if (PyErr_Occurred()) return false;
            s.stopped_buses.push_back({x, y, h});
        }
    }
    if (PyObject* peds = PyDict_GetItemString(d, "pedestrians"); peds && PyList_Check(peds)) {
        for (Py_ssize_t k = 0; k < PyList_GET_SIZE(peds); ++k) {
            PyObject* p = parse_seq_exact(PyList_GET_ITEM(peds, k), 5, "pedestrians item must have >= 5 elements");
            if (!p) return false;
            PedSpec ps{};
            ps.x0 = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(p, 0));
            ps.y0 = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(p, 1));
            ps.x1 = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(p, 2));
            ps.y1 = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(p, 3));
            ps.iter_to_activate = static_cast<int>(PyLong_AsLong(PySequence_Fast_GET_ITEM(p, 4)));
            Py_DECREF(p);
            if (PyErr_Occurred()) return false;
            s.pedestrians.push_back(ps);
        }
    }
    if (PyObject* cs = PyDict_GetItemString(d, "cones"); cs && PyList_Check(cs)) {
        for (Py_ssize_t k = 0; k < PyList_GET_SIZE(cs); ++k) {
            PyObject* p = parse_seq_exact(PyList_GET_ITEM(cs, k), 3, "cones item must have >= 3 elements");
            if (!p) return false;
            const double x = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(p, 0));
            const double y = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(p, 1));
            const double h = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(p, 2));
            Py_DECREF(p);
            if (PyErr_Occurred()) return false;
            s.cones.push_back({x, y, h});
        }
    }

    // PlannerParams
    if (PyObject* pd = PyDict_GetItemString(d, "planner"); pd && PyDict_Check(pd)) {
        s.planner.target_velocity = get_f64(pd, "target_velocity", 10.0);
        s.planner.min_gap_to_lead_agent = get_f64(pd, "min_gap_to_lead_agent", 1.0);
        s.planner.headway_time = get_f64(pd, "headway_time", 1.5);
        s.planner.accel_max = get_f64(pd, "accel_max", 1.0);
        s.planner.decel_max = get_f64(pd, "decel_max", 3.0);
        s.planner.planned_trajectory_samples = static_cast<int>(get_i64(pd, "planned_trajectory_samples", 16));
        s.planner.planned_trajectory_sample_interval = get_f64(pd, "planned_trajectory_sample_interval", 0.5);
        s.planner.occupancy_map_radius = get_f64(pd, "occupancy_map_radius", 40.0);
        s.planner.politeness_factor = get_f64(pd, "politeness_factor", 0.5);
        s.planner.changing_threshold = get_f64(pd, "changing_threshold", 0.2);
        s.planner.push_lane_change = get_bool(pd, "push_lane_change", true);
    }

    // ControllerParams
    if (PyObject* cd = PyDict_GetItemString(d, "controller"); cd && PyDict_Check(cd)) {
        s.controller.q_lon = get_f64(cd, "q_lon", 10.0);
        s.controller.r_lon = get_f64(cd, "r_lon", 1.0);
        s.controller.q_lat[0] = get_f64(cd, "q_lat0", 1.0);
        s.controller.q_lat[1] = get_f64(cd, "q_lat1", 10.0);
        s.controller.q_lat[2] = get_f64(cd, "q_lat2", 0.0);
        s.controller.r_lat = get_f64(cd, "r_lat", 1.0);
        s.controller.lqr_dt = get_f64(cd, "lqr_dt", 0.1);
        s.controller.tracking_horizon = static_cast<int>(get_i64(cd, "tracking_horizon", 10));
        s.controller.jerk_penalty = get_f64(cd, "jerk_penalty", 1e-4);
        s.controller.curvature_rate_penalty = get_f64(cd, "curvature_rate_penalty", 1e-2);
        s.controller.init_curvature_penalty = get_f64(cd, "init_curvature_penalty", 1e-10);
        s.controller.stopping_kp = get_f64(cd, "stopping_kp", 0.5);
        s.controller.stopping_velocity = get_f64(cd, "stopping_velocity", 0.2);
        s.controller.max_steering_angle = get_f64(cd, "max_steering_angle", kPi / 3.0);
        s.controller.accel_time_constant = get_f64(cd, "accel_time_constant", 0.2);
        s.controller.steering_angle_time_constant = get_f64(cd, "steering_angle_time_constant", 0.05);
        s.controller.veh_width = get_f64(cd, "veh_width", 2.297);
        s.controller.veh_length = get_f64(cd, "veh_length", 5.176);
        s.controller.veh_height = get_f64(cd, "veh_height", 1.777);
        s.controller.wheel_base = get_f64(cd, "wheel_base", 3.089);
        s.controller.rear_axle_to_center = get_f64(cd, "rear_axle_to_center", 1.461);
    }

    // ObsParams
    if (PyObject* od = PyDict_GetItemString(d, "obs"); od && PyDict_Check(od)) {
        s.obs.target_velocity = get_f64(od, "target_velocity", 10.0);
        s.obs.min_gap_to_lead_agent = get_f64(od, "min_gap_to_lead_agent", 1.0);
        s.obs.headway_time = get_f64(od, "headway_time", 1.5);
        s.obs.accel_max = get_f64(od, "accel_max", 1.0);
        s.obs.decel_max = get_f64(od, "decel_max", 2.0);
        s.obs.minimum_path_length = get_f64(od, "minimum_path_length", 20.0);
        s.obs.radius = get_f64(od, "radius", 100.0);
        s.obs.idm_behavior = static_cast<IdmAgentsBehavior>(get_i64(od, "idm_behavior", 2));
        s.obs.open_loop_mask = static_cast<uint32_t>(get_i64(od, "open_loop_mask", 0));
    }
    return !PyErr_Occurred();
}

// Parse Python list of scenario spec dicts into ScenarioSpec vector.
bool parse_scenario_specs(PyObject* list_obj, std::vector<ScenarioSpec>& out) {
    if (!PyList_Check(list_obj)) {
        PyErr_SetString(PyExc_TypeError, "scenario_specs must be a list");
        return false;
    }

    const Py_ssize_t n = PyList_GET_SIZE(list_obj);
    out.resize(static_cast<size_t>(n));
    for (Py_ssize_t i = 0; i < n; ++i) {
        if (!parse_one_scenario_spec(PyList_GET_ITEM(list_obj, i), out[static_cast<size_t>(i)])) return false;
    }
    return true;
}

// Diagnostic / Milestone 4.2 verification: run all scenarios in parallel C++20 threads & return trajectory summaries.
PyObject* py_run_sims_summary(PyObject* /*self*/, PyObject* args) {
    PyObject* gpkg_list = nullptr;
    PyObject* req_list = nullptr;
    PyObject* spec_list = nullptr;
    int num_threads = 32;
    if (!PyArg_ParseTuple(args, "OOO|i", &gpkg_list, &req_list, &spec_list, &num_threads)) return nullptr;

    std::vector<std::string> gpkgs;
    std::vector<BaseScenarioRequest> reqs;
    if (!parse_gpkgs_and_reqs(gpkg_list, req_list, gpkgs, reqs)) return nullptr;
    std::vector<ScenarioSpec> specs;
    if (!parse_scenario_specs(spec_list, specs)) return nullptr;

    struct Summary {
        bool ok{false};
        int n_iters{0};
        int n_obs0{0};
        double x0{0}, y0{0}, h0{0}, v0{0};
        double xf{0}, yf{0}, hf{0}, vf{0};
    };
    std::vector<Summary> summaries(specs.size());
    double load_ms = 0.0, sim_ms = 0.0;

    Py_BEGIN_ALLOW_THREADS
    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::shared_ptr<const NativeMap>> maps(gpkgs.size());
    std::vector<BaseScenarioDbData> dbs;
    {
        if (num_threads <= 1) {
            for (size_t i = 0; i < gpkgs.size(); ++i) maps[i] = load_native_map(gpkgs[i], 1);
            dbs = load_base_scenarios_parallel(reqs, 1);
        } else {
            const int db_th = reqs.empty() ? 1 : std::max(1, std::min<int>(num_threads, static_cast<int>(reqs.size())));
            const int map_th = std::min(24, std::max(4, num_threads));
            std::vector<std::thread> lth;
            for (size_t i = 0; i < gpkgs.size(); ++i) {
                lth.emplace_back([&, i, map_th]() { maps[i] = load_native_map(gpkgs[i], map_th); });
            }
            dbs = load_base_scenarios_parallel(reqs, db_th);
            for (auto& th : lth) th.join();
        }
    }
    auto t1 = std::chrono::steady_clock::now();

    // LPT order: high-density and highest-agent-count scenarios first for minimal tail latency!
    std::vector<size_t> order(specs.size());
    for (size_t i = 0; i < specs.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        auto prio = [&](const ScenarioSpec& s) -> int {
            if (s.has_density && s.density_char == 'h') return 0;
            if (s.has_density && s.density_char == 'm') return 1;
            if (s.has_density) return 2;
            return 3;
        };
        const int pa = prio(specs[a]);
        const int pb = prio(specs[b]);
        if (pa != pb) return pa < pb;
        const size_t oa = (specs[a].base_db_idx >= 0 && static_cast<size_t>(specs[a].base_db_idx) < dbs.size())
                              ? dbs[static_cast<size_t>(specs[a].base_db_idx)].frame0_objects.size()
                              : 0;
        const size_t ob = (specs[b].base_db_idx >= 0 && static_cast<size_t>(specs[b].base_db_idx) < dbs.size())
                              ? dbs[static_cast<size_t>(specs[b].base_db_idx)].frame0_objects.size()
                              : 0;
        return oa > ob;
    });

    std::atomic<size_t> next_job{0};
    const int n_th = std::min<int>(std::max(1, num_threads), static_cast<int>(specs.size()));
    auto worker = [&]() {
        while (true) {
            const size_t oi = next_job.fetch_add(1, std::memory_order_relaxed);
            if (oi >= order.size()) break;
            const size_t idx = order[oi];
            const auto& sp = specs[idx];
            if (sp.map_idx < 0 || static_cast<size_t>(sp.map_idx) >= maps.size() || !maps[static_cast<size_t>(sp.map_idx)]) continue;
            if (sp.base_db_idx < 0 || static_cast<size_t>(sp.base_db_idx) >= dbs.size()) continue;
            SimResult r = simulate_scenario(sp, *maps[static_cast<size_t>(sp.map_idx)], dbs[static_cast<size_t>(sp.base_db_idx)]);
            auto& sm = summaries[idx];
            sm.ok = r.ok;
            sm.n_iters = r.n_iters;
            if (!r.ego_history.empty()) {
                sm.x0 = r.ego_history.front().cx;
                sm.y0 = r.ego_history.front().cy;
                sm.h0 = r.ego_history.front().heading;
                sm.v0 = r.ego_history.front().speed();
                sm.xf = r.ego_history.back().cx;
                sm.yf = r.ego_history.back().cy;
                sm.hf = r.ego_history.back().heading;
                sm.vf = r.ego_history.back().speed();
                sm.n_obs0 = r.obs_history.empty() ? 0 : static_cast<int>(r.obs_history.front().size());
            }
        }
    };
    if (n_th <= 1) {
        worker();
    } else {
        std::vector<std::thread> ths;
        ths.reserve(static_cast<size_t>(n_th));
        for (int t = 0; t < n_th; ++t) ths.emplace_back(worker);
        for (auto& th : ths) th.join();
    }
    auto t2 = std::chrono::steady_clock::now();
    load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    sim_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    Py_END_ALLOW_THREADS

    PyObject* out_list = PyList_New(static_cast<Py_ssize_t>(summaries.size()));
    for (size_t i = 0; i < summaries.size(); ++i) {
        const auto& sm = summaries[i];
        PyObject* tup = Py_BuildValue(
            "(sOiiidddddddd)",
            specs[i].scenario_name.c_str(),
            sm.ok ? Py_True : Py_False,
            sm.n_iters, sm.n_obs0, static_cast<int>(i),
            sm.x0, sm.y0, sm.h0, sm.v0,
            sm.xf, sm.yf, sm.hf, sm.vf);
        PyList_SET_ITEM(out_list, static_cast<Py_ssize_t>(i), tup);
    }
    PyObject* res = Py_BuildValue("{s:d,s:d,s:O}", "load_ms", load_ms, "sim_ms", sim_ms, "results", out_list);
    Py_DECREF(out_list);
    return res;
}

// Diagnostic helper: return per-step ego trajectory [(t_us, cx, cy, h, speed, n_obs), ...] for a single scenario.
PyObject* py_trace_sim(PyObject* /*self*/, PyObject* args) {
    PyObject* gpkg_list = nullptr;
    PyObject* req_list = nullptr;
    PyObject* spec_list = nullptr;
    if (!PyArg_ParseTuple(args, "OOO", &gpkg_list, &req_list, &spec_list)) return nullptr;
    std::vector<std::string> gpkgs;
    std::vector<BaseScenarioRequest> reqs;
    if (!parse_gpkgs_and_reqs(gpkg_list, req_list, gpkgs, reqs)) return nullptr;
    std::vector<ScenarioSpec> specs;
    if (!parse_scenario_specs(spec_list, specs) || specs.empty()) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "spec_list must be non-empty");
        return nullptr;
    }
    if (specs[0].map_idx < 0 || static_cast<size_t>(specs[0].map_idx) >= gpkgs.size() ||
        specs[0].base_db_idx < 0 || static_cast<size_t>(specs[0].base_db_idx) >= reqs.size()) {
        PyErr_SetString(PyExc_IndexError, "trace_sim map_idx or base_db_idx out of range");
        return nullptr;
    }
    SimResult r;
    Py_BEGIN_ALLOW_THREADS
    auto m = load_native_map(gpkgs[static_cast<size_t>(specs[0].map_idx)], 8);
    auto dbs = load_base_scenarios_parallel(reqs, 4);
    if (m) r = simulate_scenario(specs[0], *m, dbs[static_cast<size_t>(specs[0].base_db_idx)]);
    Py_END_ALLOW_THREADS
    PyObject* out = PyList_New(static_cast<Py_ssize_t>(r.ego_history.size()));
    for (size_t i = 0; i < r.ego_history.size(); ++i) {
        const auto& e = r.ego_history[i];
        const int nobs = (i < r.obs_history.size()) ? static_cast<int>(r.obs_history[i].size()) : 0;
        PyObject* obs_l = nullptr;
        if (i < 8 && i < r.obs_history.size()) {
            obs_l = PyList_New(static_cast<Py_ssize_t>(r.obs_history[i].size()));
            for (size_t j = 0; j < r.obs_history[i].size(); ++j) {
                const auto& o = r.obs_history[i][j];
                PyList_SET_ITEM(obs_l, static_cast<Py_ssize_t>(j),
                                Py_BuildValue("(idddd)", o.track_id, o.box.cx, o.box.cy, o.box.heading, o.speed));
            }
        } else {
            obs_l = Py_None;
            Py_INCREF(Py_None);
        }
        PyList_SET_ITEM(out, static_cast<Py_ssize_t>(i),
                        Py_BuildValue("(LddddiO)", static_cast<long long>(e.timestamp_us), e.cx, e.cy, e.heading, e.speed(), nobs, obs_l));
        Py_DECREF(obs_l);
    }
    return out;
}

bool parse_base_metric_cfg(PyObject* d, MetricBaseCfg& cfg) {
    if (!d || !PyDict_Check(d)) return false;
    cfg.enabled = true;
    cfg.name = get_str(d, "name", "");
    cfg.category = get_str(d, "category", "");
    PyObject* su = PyDict_GetItemString(d, "score_unit");
    if (su && su != Py_None && PyUnicode_Check(su)) {
        cfg.has_score_unit = true;
        const char* s = PyUnicode_AsUTF8(su);
        cfg.score_unit = s ? s : "";
    } else {
        cfg.has_score_unit = false;
        cfg.score_unit.clear();
    }
    return !PyErr_Occurred();
}

bool parse_metrics_spec(PyObject* md, MetricsSpec& ms) {
    ms = MetricsSpec{};
    if (!md || md == Py_None || !PyDict_Check(md)) return true;
    ms.enabled = get_bool(md, "enabled", false);
    if (!ms.enabled) return true;

    if (PyObject* o = PyDict_GetItemString(md, "ego_lane_change"); o && PyDict_Check(o)) {
        if (!parse_base_metric_cfg(o, ms.ego_lane_change)) return false;
        ms.ego_lane_change.max_fail_rate = get_f64(o, "max_fail_rate", 0.3);
    }
    auto parse_wb = [&](const char* key, WithinBoundCfg& c) -> bool {
        if (PyObject* o = PyDict_GetItemString(md, key); o && PyDict_Check(o)) {
            if (!parse_base_metric_cfg(o, c)) return false;
            c.min_bound = get_f64(o, "min_bound", 0.0);
            c.max_bound = get_f64(o, "max_bound", 0.0);
        }
        return !PyErr_Occurred();
    };
    if (!parse_wb("ego_jerk", ms.ego_jerk)) return false;
    if (!parse_wb("ego_lat_accel", ms.ego_lat_accel)) return false;
    if (!parse_wb("ego_lon_accel", ms.ego_lon_accel)) return false;
    if (!parse_wb("ego_lon_jerk", ms.ego_lon_jerk)) return false;
    if (!parse_wb("ego_yaw_accel", ms.ego_yaw_accel)) return false;
    if (!parse_wb("ego_yaw_rate", ms.ego_yaw_rate)) return false;

    if (PyObject* o = PyDict_GetItemString(md, "ego_progress"); o && PyDict_Check(o)) {
        if (!parse_base_metric_cfg(o, ms.ego_progress)) return false;
        ms.ego_progress.score_progress_threshold = get_f64(o, "score_progress_threshold", 2.0);
    }
    if (PyObject* o = PyDict_GetItemString(md, "lane_changes_to_goal"); o && PyDict_Check(o)) {
        if (!parse_base_metric_cfg(o, ms.lane_changes_to_goal)) return false;
    }
    if (PyObject* o = PyDict_GetItemString(md, "drivable_area"); o && PyDict_Check(o)) {
        if (!parse_base_metric_cfg(o, ms.drivable_area)) return false;
        ms.drivable_area.max_violation_threshold = get_f64(o, "max_violation_threshold", 0.3);
    }
    if (PyObject* o = PyDict_GetItemString(md, "collisions"); o && PyDict_Check(o)) {
        if (!parse_base_metric_cfg(o, ms.collisions)) return false;
        ms.collisions.max_violation_threshold_vru = static_cast<int>(get_i64(o, "max_violation_threshold_vru", 0));
        ms.collisions.max_violation_threshold_vehicle = static_cast<int>(get_i64(o, "max_violation_threshold_vehicle", 0));
        ms.collisions.max_violation_threshold_object = static_cast<int>(get_i64(o, "max_violation_threshold_object", 1));
    }
    if (PyObject* o = PyDict_GetItemString(md, "ttc"); o && PyDict_Check(o)) {
        if (!parse_base_metric_cfg(o, ms.ttc)) return false;
        ms.ttc.time_step_size = get_f64(o, "time_step_size", 0.1);
        ms.ttc.time_horizon = get_f64(o, "time_horizon", 3.0);
        ms.ttc.least_min_ttc = get_f64(o, "least_min_ttc", 0.95);
        ms.ttc.time_horizon_str = get_str(o, "time_horizon_str", "3.0");
    }
    if (PyObject* o = PyDict_GetItemString(md, "speed_limit"); o && PyDict_Check(o)) {
        if (!parse_base_metric_cfg(o, ms.speed_limit)) return false;
        ms.speed_limit.max_violation_threshold = static_cast<int>(get_i64(o, "max_violation_threshold", 0));
        ms.speed_limit.max_overspeed_value_threshold = get_f64(o, "max_overspeed_value_threshold", 2.23);
    }
    if (PyObject* o = PyDict_GetItemString(md, "ego_is_comfortable"); o && PyDict_Check(o)) {
        if (!parse_base_metric_cfg(o, ms.ego_is_comfortable)) return false;
    }
    if (PyObject* o = PyDict_GetItemString(md, "making_progress"); o && PyDict_Check(o)) {
        if (!parse_base_metric_cfg(o, ms.making_progress)) return false;
        ms.making_progress.min_progress_threshold = get_f64(o, "min_progress_threshold", 0.2);
    }
    if (PyObject* o = PyDict_GetItemString(md, "driving_direction"); o && PyDict_Check(o)) {
        if (!parse_base_metric_cfg(o, ms.driving_direction)) return false;
        ms.driving_direction.compliance_threshold = get_f64(o, "compliance_threshold", 2.0);
        ms.driving_direction.violation_threshold = get_f64(o, "violation_threshold", 6.0);
        ms.driving_direction.time_horizon = get_f64(o, "time_horizon", 1.0);
        ms.driving_direction.time_horizon_str = get_str(o, "time_horizon_str", "1");
    }
    if (PyObject* sl = PyDict_GetItemString(md, "sorts_obstacles"); sl && PyList_Check(sl)) {
        for (Py_ssize_t i = 0; i < PyList_GET_SIZE(sl); ++i) {
            PyObject* o = PyList_GET_ITEM(sl, i);
            SortsObstacleCfg sc{};
            if (!parse_base_metric_cfg(o, sc)) return false;
            sc.obstacle_type = get_str(o, "obstacle_type", "");
            ms.sorts_obstacles.push_back(std::move(sc));
        }
    }
    return !PyErr_Occurred();
}

PyObject* stat_val_to_py(const StatEntry& se) {
    switch (se.val_type) {
        case StatValType::FLOAT: return PyFloat_FromDouble(se.fval);
        case StatValType::INT: return PyLong_FromLongLong(static_cast<long long>(se.ival));
        case StatValType::BOOL: return PyBool_FromLong(se.bval ? 1 : 0);
    }
    Py_RETURN_NONE;
}

void pack_outputs_to_py(
    const std::vector<ScenarioSpec>& specs,
    const std::vector<ScenarioMetricsOutput>& outputs,
    int columnar_handoff,
    PyObject*& out_groups,
    PyObject*& out_per_scen) {
    const size_t n_sc = specs.size();
    out_groups = Py_None;
    out_per_scen = Py_None;

    if (columnar_handoff) {
        struct RowRef {
            size_t sc_idx;
            const MetricRecord* rec;
        };
        std::vector<std::string> group_names;
        std::unordered_map<std::string, size_t> group_map;
        std::vector<std::vector<RowRef>> group_rows;

        for (size_t i = 0; i < n_sc; ++i) {
            if (!outputs[i].ok) continue;
            for (const auto& rec : outputs[i].records) {
                auto [it, ins] = group_map.emplace(rec.name, group_names.size());
                if (ins) {
                    group_names.push_back(rec.name);
                    group_rows.emplace_back();
                }
                group_rows[it->second].push_back({i, &rec});
            }
        }

        std::unordered_map<std::string, PyObject*> str_intern;
        str_intern.reserve(n_sc * 2 + 128);
        auto intern_str = [&](const std::string& s) -> PyObject* {
            auto it = str_intern.find(s);
            if (it != str_intern.end()) {
                Py_INCREF(it->second);
                return it->second;
            }
            PyObject* o = PyUnicode_FromStringAndSize(s.data(), static_cast<Py_ssize_t>(s.size()));
            str_intern.emplace(s, o);
            Py_INCREF(o);
            return o;
        };
        auto intern_cstr = [&](const char* s) -> PyObject* {
            return intern_str(std::string(s));
        };
        std::vector<PyObject*> sc_log(n_sc), sc_sname(n_sc), sc_stype(n_sc), sc_pname(n_sc);
        for (size_t i = 0; i < n_sc; ++i) {
            sc_log[i] = intern_str(specs[i].log_name);
            sc_sname[i] = intern_str(specs[i].scenario_name);
            sc_stype[i] = intern_str(specs[i].scenario_type);
            sc_pname[i] = intern_str(specs[i].planner_name);
        }

        out_groups = PyDict_New();
        for (size_t gi = 0; gi < group_names.size(); ++gi) {
            const auto& rows = group_rows[gi];
            const size_t R = rows.size();

            PyObject* l_log = PyList_New(static_cast<Py_ssize_t>(R));
            PyObject* l_sname = PyList_New(static_cast<Py_ssize_t>(R));
            PyObject* l_stype = PyList_New(static_cast<Py_ssize_t>(R));
            PyObject* l_pname = PyList_New(static_cast<Py_ssize_t>(R));
            PyObject* l_comp = PyList_New(static_cast<Py_ssize_t>(R));
            PyObject* l_mname = PyList_New(static_cast<Py_ssize_t>(R));
            PyObject* l_score = PyList_New(static_cast<Py_ssize_t>(R));
            PyObject* l_sunit = PyList_New(static_cast<Py_ssize_t>(R));
            PyObject* l_cat = PyList_New(static_cast<Py_ssize_t>(R));
            PyObject* l_ts_unit = PyList_New(static_cast<Py_ssize_t>(R));

            std::vector<std::string> stat_names;
            std::unordered_map<std::string, size_t> stat_col_idx;
            bool has_any_ts = false;
            bool has_null_ts = false;
            size_t total_ts_len = 0;
            bool any_score = false;
            bool any_score_unit = false;

            for (size_t r = 0; r < R; ++r) {
                const auto& rec = *rows[r].rec;
                if (rec.has_score) any_score = true;
                if (rec.has_score_unit) any_score_unit = true;
                if (rec.has_ts) {
                    has_any_ts = true;
                    total_ts_len += rec.ts_timestamps.size();
                } else {
                    has_null_ts = true;
                }
                for (const auto& se : rec.stats) {
                    if (stat_col_idx.emplace(se.name, stat_names.size()).second) {
                        stat_names.push_back(se.name);
                    }
                }
            }

            const size_t S = stat_names.size();
            std::vector<PyObject*> st_types(S), st_units(S), st_vals(S);
            std::vector<uint8_t> st_vflags(S, 0);
            std::vector<size_t> st_present(S, 0);
            for (size_t s = 0; s < S; ++s) {
                st_types[s] = PyList_New(static_cast<Py_ssize_t>(R));
                st_units[s] = PyList_New(static_cast<Py_ssize_t>(R));
                st_vals[s] = PyList_New(static_cast<Py_ssize_t>(R));
            }

            PyObject* b_off = nullptr;
            PyObject* b_ts = nullptr;
            PyObject* b_val = nullptr;
            PyObject* b_mask = nullptr;
            int32_t* off_ptr = nullptr;
            int64_t* ts_ptr = nullptr;
            double* val_ptr = nullptr;
            uint8_t* mask_ptr = nullptr;
            if (has_any_ts) {
                b_off = PyBytes_FromStringAndSize(nullptr, static_cast<Py_ssize_t>((R + 1) * sizeof(int32_t)));
                b_ts = PyBytes_FromStringAndSize(nullptr, static_cast<Py_ssize_t>(total_ts_len * sizeof(int64_t)));
                b_val = PyBytes_FromStringAndSize(nullptr, static_cast<Py_ssize_t>(total_ts_len * sizeof(double)));
                off_ptr = reinterpret_cast<int32_t*>(PyBytes_AS_STRING(b_off));
                ts_ptr = reinterpret_cast<int64_t*>(PyBytes_AS_STRING(b_ts));
                val_ptr = reinterpret_cast<double*>(PyBytes_AS_STRING(b_val));
                if (has_null_ts) {
                    b_mask = PyBytes_FromStringAndSize(nullptr, static_cast<Py_ssize_t>(R));
                    mask_ptr = reinterpret_cast<uint8_t*>(PyBytes_AS_STRING(b_mask));
                }
            }

            size_t ts_cursor = 0;
            for (size_t r = 0; r < R; ++r) {
                const size_t sci = rows[r].sc_idx;
                const auto& rec = *rows[r].rec;
                const Py_ssize_t pr = static_cast<Py_ssize_t>(r);

                Py_INCREF(sc_log[sci]);   PyList_SET_ITEM(l_log, pr, sc_log[sci]);
                Py_INCREF(sc_sname[sci]); PyList_SET_ITEM(l_sname, pr, sc_sname[sci]);
                Py_INCREF(sc_stype[sci]); PyList_SET_ITEM(l_stype, pr, sc_stype[sci]);
                Py_INCREF(sc_pname[sci]); PyList_SET_ITEM(l_pname, pr, sc_pname[sci]);
                PyList_SET_ITEM(l_comp, pr, intern_str(rec.metric_computator));
                PyList_SET_ITEM(l_mname, pr, intern_str(rec.name));
                if (rec.has_score) {
                    PyList_SET_ITEM(l_score, pr, PyFloat_FromDouble(rec.metric_score));
                } else {
                    Py_INCREF(Py_None);
                    PyList_SET_ITEM(l_score, pr, Py_None);
                }
                if (rec.has_score_unit) {
                    PyList_SET_ITEM(l_sunit, pr, intern_str(rec.metric_score_unit));
                } else {
                    Py_INCREF(Py_None);
                    PyList_SET_ITEM(l_sunit, pr, Py_None);
                }
                PyList_SET_ITEM(l_cat, pr, intern_str(rec.metric_category));

                for (const auto& se : rec.stats) {
                    const size_t s = stat_col_idx[se.name];
                    PyObject* old_t = PyList_GET_ITEM(st_types[s], pr);
                    if (old_t) {
                        Py_DECREF(old_t);
                        Py_DECREF(PyList_GET_ITEM(st_units[s], pr));
                        Py_DECREF(PyList_GET_ITEM(st_vals[s], pr));
                    } else {
                        ++st_present[s];
                    }
                    st_vflags[s] |= static_cast<uint8_t>(1u << static_cast<uint8_t>(se.val_type));
                    PyList_SET_ITEM(st_types[s], pr, intern_cstr(stat_kind_str(se.kind)));
                    PyList_SET_ITEM(st_units[s], pr, intern_str(se.unit));
                    PyList_SET_ITEM(st_vals[s], pr, stat_val_to_py(se));
                }

                if (rec.has_ts) {
                    PyList_SET_ITEM(l_ts_unit, pr, intern_str(rec.ts_unit));
                    if (off_ptr) {
                        off_ptr[r] = static_cast<int32_t>(ts_cursor);
                        const size_t klen = rec.ts_timestamps.size();
                        if (klen > 0) {
                            std::memcpy(ts_ptr + ts_cursor, rec.ts_timestamps.data(), klen * sizeof(int64_t));
                            std::memcpy(val_ptr + ts_cursor, rec.ts_values.data(), klen * sizeof(double));
                            ts_cursor += klen;
                        }
                        if (mask_ptr) mask_ptr[r] = 0;
                    }
                } else {
                    Py_INCREF(Py_None);
                    PyList_SET_ITEM(l_ts_unit, pr, Py_None);
                    if (off_ptr) {
                        off_ptr[r] = static_cast<int32_t>(ts_cursor);
                        if (mask_ptr) mask_ptr[r] = 1;
                    }
                }
            }
            if (off_ptr) off_ptr[R] = static_cast<int32_t>(ts_cursor);

            bool any_missing_stat = false;
            PyObject* py_stat_cols = PyList_New(static_cast<Py_ssize_t>(S));
            for (size_t s = 0; s < S; ++s) {
                const bool col_miss = (st_present[s] != R);
                if (col_miss) {
                    any_missing_stat = true;
                    for (size_t r = 0; r < R; ++r) {
                        const Py_ssize_t pr = static_cast<Py_ssize_t>(r);
                        if (!PyList_GET_ITEM(st_types[s], pr)) {
                            Py_INCREF(Py_None); PyList_SET_ITEM(st_types[s], pr, Py_None);
                            Py_INCREF(Py_None); PyList_SET_ITEM(st_units[s], pr, Py_None);
                            Py_INCREF(Py_None); PyList_SET_ITEM(st_vals[s], pr, Py_None);
                        }
                    }
                }
                PyObject* tup = Py_BuildValue(
                    "(sOOOiO)",
                    stat_names[s].c_str(),
                    st_types[s],
                    st_units[s],
                    st_vals[s],
                    static_cast<int>(st_vflags[s]),
                    col_miss ? Py_True : Py_False);
                Py_DECREF(st_types[s]);
                Py_DECREF(st_units[s]);
                Py_DECREF(st_vals[s]);
                PyList_SET_ITEM(py_stat_cols, static_cast<Py_ssize_t>(s), tup);
            }

            PyObject* gdict = PyDict_New();
            auto set_steal = [&](const char* k, PyObject* v) {
                PyDict_SetItemString(gdict, k, v);
                Py_DECREF(v);
            };
            set_steal("n_rows", PyLong_FromSize_t(R));
            set_steal("log_name", l_log);
            set_steal("scenario_name", l_sname);
            set_steal("scenario_type", l_stype);
            set_steal("planner_name", l_pname);
            set_steal("metric_computator", l_comp);
            set_steal("metric_statistics_name", l_mname);
            set_steal("metric_score", l_score);
            set_steal("metric_score_unit", l_sunit);
            set_steal("metric_category", l_cat);
            set_steal("any_score", PyBool_FromLong(any_score ? 1 : 0));
            set_steal("any_score_unit", PyBool_FromLong(any_score_unit ? 1 : 0));
            set_steal("has_missing_stats", PyBool_FromLong(any_missing_stat ? 1 : 0));
            set_steal("stat_cols", py_stat_cols);
            set_steal("has_any_ts", PyBool_FromLong(has_any_ts ? 1 : 0));
            set_steal("has_null_ts", PyBool_FromLong(has_null_ts ? 1 : 0));
            set_steal("ts_unit", l_ts_unit);
            if (has_any_ts) {
                set_steal("ts_offsets", b_off);
                set_steal("ts_timestamps", b_ts);
                set_steal("ts_values", b_val);
                if (b_mask) {
                    set_steal("ts_null_mask", b_mask);
                } else {
                    PyDict_SetItemString(gdict, "ts_null_mask", Py_None);
                }
            }
            PyDict_SetItemString(out_groups, group_names[gi].c_str(), gdict);
            Py_DECREF(gdict);
        }
        for (size_t i = 0; i < n_sc; ++i) {
            Py_DECREF(sc_log[i]);
            Py_DECREF(sc_sname[i]);
            Py_DECREF(sc_stype[i]);
            Py_DECREF(sc_pname[i]);
        }
        for (auto& kv : str_intern) {
            Py_DECREF(kv.second);
        }
    } else {
        out_per_scen = PyList_New(static_cast<Py_ssize_t>(n_sc));
        for (size_t i = 0; i < n_sc; ++i) {
            const auto& sp = specs[i];
            const auto& mo = outputs[i];
            PyObject* recs_list = PyList_New(static_cast<Py_ssize_t>(mo.records.size()));
            for (size_t r = 0; r < mo.records.size(); ++r) {
                const auto& rec = mo.records[r];
                PyObject* d = PyDict_New();
                auto set_steal = [&](const char* k, PyObject* v) {
                    PyDict_SetItemString(d, k, v);
                    Py_DECREF(v);
                };
                set_steal("log_name", PyUnicode_FromString(sp.log_name.c_str()));
                set_steal("scenario_name", PyUnicode_FromString(sp.scenario_name.c_str()));
                set_steal("scenario_type", PyUnicode_FromString(sp.scenario_type.c_str()));
                set_steal("planner_name", PyUnicode_FromString(sp.planner_name.c_str()));
                set_steal("metric_computator", PyUnicode_FromString(rec.metric_computator.c_str()));
                set_steal("metric_statistics_name", PyUnicode_FromString(rec.name.c_str()));
                if (rec.has_score) {
                    set_steal("metric_score", PyFloat_FromDouble(rec.metric_score));
                } else {
                    PyDict_SetItemString(d, "metric_score", Py_None);
                }
                if (rec.has_score_unit) {
                    set_steal("metric_score_unit", PyUnicode_FromString(rec.metric_score_unit.c_str()));
                } else {
                    PyDict_SetItemString(d, "metric_score_unit", Py_None);
                }
                set_steal("metric_category", PyUnicode_FromString(rec.metric_category.c_str()));
                for (const auto& se : rec.stats) {
                    const std::string kt = se.name + "_stat_type";
                    const std::string ku = se.name + "_stat_unit";
                    const std::string kv = se.name + "_stat_value";
                    set_steal(kt.c_str(), PyUnicode_FromString(stat_kind_str(se.kind)));
                    PyObject* lu = PyList_New(1);
                    PyList_SET_ITEM(lu, 0, PyUnicode_FromString(se.unit.c_str()));
                    set_steal(ku.c_str(), lu);
                    PyObject* lv = PyList_New(1);
                    PyList_SET_ITEM(lv, 0, stat_val_to_py(se));
                    set_steal(kv.c_str(), lv);
                }
                if (!rec.has_ts) {
                    for (const char* tk : {"time_series_unit", "time_series_timestamps", "time_series_values", "time_series_selected_frames"}) {
                        PyObject* nl = PyList_New(1);
                        Py_INCREF(Py_None);
                        PyList_SET_ITEM(nl, 0, Py_None);
                        set_steal(tk, nl);
                    }
                } else {
                    PyObject* lu = PyList_New(1);
                    PyList_SET_ITEM(lu, 0, PyUnicode_FromString(rec.ts_unit.c_str()));
                    set_steal("time_series_unit", lu);

                    PyObject* tsl = PyList_New(static_cast<Py_ssize_t>(rec.ts_timestamps.size()));
                    for (size_t k = 0; k < rec.ts_timestamps.size(); ++k) {
                        PyList_SET_ITEM(tsl, static_cast<Py_ssize_t>(k), PyLong_FromLongLong(static_cast<long long>(rec.ts_timestamps[k])));
                    }
                    PyObject* lt = PyList_New(1);
                    PyList_SET_ITEM(lt, 0, tsl);
                    set_steal("time_series_timestamps", lt);

                    PyObject* vsl = PyList_New(static_cast<Py_ssize_t>(rec.ts_values.size()));
                    for (size_t k = 0; k < rec.ts_values.size(); ++k) {
                        PyList_SET_ITEM(vsl, static_cast<Py_ssize_t>(k), PyFloat_FromDouble(rec.ts_values[k]));
                    }
                    PyObject* lv = PyList_New(1);
                    PyList_SET_ITEM(lv, 0, vsl);
                    set_steal("time_series_values", lv);

                    PyObject* lsf = PyList_New(1);
                    Py_INCREF(Py_None);
                    PyList_SET_ITEM(lsf, 0, Py_None);
                    set_steal("time_series_selected_frames", lsf);
                }
                PyList_SET_ITEM(recs_list, static_cast<Py_ssize_t>(r), d);
            }
            PyList_SET_ITEM(out_per_scen, static_cast<Py_ssize_t>(i), recs_list);
        }
    }
}

PyObject* py_run_batch_sim_and_metrics(PyObject* /*self*/, PyObject* args) {
    PyObject* gpkg_list = nullptr;
    PyObject* req_list = nullptr;
    PyObject* spec_list = nullptr;
    int num_threads = 32;
    int columnar_handoff = 1;
    if (!PyArg_ParseTuple(args, "OOO|ip", &gpkg_list, &req_list, &spec_list, &num_threads, &columnar_handoff)) {
        return nullptr;
    }

    std::vector<std::string> gpkgs;
    std::vector<BaseScenarioRequest> reqs;
    if (!parse_gpkgs_and_reqs(gpkg_list, req_list, gpkgs, reqs)) return nullptr;
    std::vector<ScenarioSpec> specs;
    if (!parse_scenario_specs(spec_list, specs)) return nullptr;

    std::vector<MetricsSpec> mspecs(specs.size());
    for (size_t i = 0; i < specs.size(); ++i) {
        PyObject* d = PyList_GET_ITEM(spec_list, static_cast<Py_ssize_t>(i));
        PyObject* md = PyDict_GetItemString(d, "metrics");
        if (!parse_metrics_spec(md, mspecs[i])) return nullptr;
    }

    std::vector<ScenarioMetricsOutput> outputs(specs.size());
    double load_ms = 0.0, sim_metrics_ms = 0.0;

    Py_BEGIN_ALLOW_THREADS
    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::shared_ptr<const NativeMap>> maps(gpkgs.size());
    std::vector<std::shared_ptr<const BaseScenarioDbData>> dbs;
    {
        if (num_threads <= 1) {
            for (size_t i = 0; i < gpkgs.size(); ++i) maps[i] = load_native_map(gpkgs[i], 1);
            dbs = load_base_scenarios_cached(reqs, 1);
        } else {
            const int db_th = reqs.empty() ? 1 : std::max(1, std::min<int>(num_threads, static_cast<int>(reqs.size())));
            const int map_th = std::min(24, std::max(4, num_threads));
            std::vector<std::thread> lth;
            for (size_t i = 0; i < gpkgs.size(); ++i) {
                lth.emplace_back([&, i, map_th]() { maps[i] = load_native_map(gpkgs[i], map_th); });
            }
            dbs = load_base_scenarios_cached(reqs, db_th);
            for (auto& th : lth) th.join();
        }
    }
    auto t1 = std::chrono::steady_clock::now();

    // LPT order: high-density and highest-agent-count scenarios first for minimal tail latency
    std::vector<size_t> order(specs.size());
    for (size_t i = 0; i < specs.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        auto prio = [&](const ScenarioSpec& s) -> int {
            if (s.has_density && s.density_char == 'h') return 0;
            if (s.has_density && s.density_char == 'm') return 1;
            if (s.has_density) return 2;
            return 3;
        };
        const int pa = prio(specs[a]);
        const int pb = prio(specs[b]);
        if (pa != pb) return pa < pb;
        const size_t oa = (specs[a].base_db_idx >= 0 && static_cast<size_t>(specs[a].base_db_idx) < dbs.size() && dbs[static_cast<size_t>(specs[a].base_db_idx)])
                              ? dbs[static_cast<size_t>(specs[a].base_db_idx)]->frame0_objects.size()
                              : 0;
        const size_t ob = (specs[b].base_db_idx >= 0 && static_cast<size_t>(specs[b].base_db_idx) < dbs.size() && dbs[static_cast<size_t>(specs[b].base_db_idx)])
                              ? dbs[static_cast<size_t>(specs[b].base_db_idx)]->frame0_objects.size()
                              : 0;
        return oa > ob;
    });

    std::atomic<size_t> next_job{0};
    const int n_th = std::min<int>(std::max(1, num_threads), static_cast<int>(specs.size()));
    auto worker = [&]() {
        while (true) {
            const size_t oi = next_job.fetch_add(1, std::memory_order_relaxed);
            if (oi >= order.size()) break;
            const size_t idx = order[oi];
            const auto& sp = specs[idx];
            auto ts0 = std::chrono::steady_clock::now();
            if (sp.map_idx < 0 || static_cast<size_t>(sp.map_idx) >= maps.size() || !maps[static_cast<size_t>(sp.map_idx)]) {
                outputs[idx].ok = false;
                outputs[idx].error = "map failed to load";
                continue;
            }
            if (sp.base_db_idx < 0 || static_cast<size_t>(sp.base_db_idx) >= dbs.size() || !dbs[static_cast<size_t>(sp.base_db_idx)]) {
                outputs[idx].ok = false;
                outputs[idx].error = "base db missing";
                continue;
            }
            const auto& map_ref = *maps[static_cast<size_t>(sp.map_idx)];
            const auto& db_ref = *dbs[static_cast<size_t>(sp.base_db_idx)];
            SimResult sim = simulate_scenario(sp, map_ref, db_ref);
            ScenarioMetricsOutput mo = compute_scenario_metrics(sp, mspecs[idx], map_ref, db_ref, sim);
            auto ts1 = std::chrono::steady_clock::now();
            mo.elapsed_s = std::chrono::duration<double>(ts1 - ts0).count();
            outputs[idx] = std::move(mo);
        }
    };
    if (n_th <= 1) {
        worker();
    } else {
        std::vector<std::thread> ths;
        ths.reserve(static_cast<size_t>(n_th));
        for (int t = 0; t < n_th; ++t) ths.emplace_back(worker);
        for (auto& th : ths) th.join();
    }
    auto t2 = std::chrono::steady_clock::now();
    load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    sim_metrics_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    Py_END_ALLOW_THREADS

    const size_t n_sc = specs.size();
    PyObject* py_reports = PyList_New(static_cast<Py_ssize_t>(n_sc));
    for (size_t i = 0; i < n_sc; ++i) {
        const auto& mo = outputs[i];
        PyList_SET_ITEM(py_reports, static_cast<Py_ssize_t>(i),
                        Py_BuildValue("(Osdi)", mo.ok ? Py_True : Py_False, mo.error.c_str(), mo.elapsed_s, mo.n_iters));
    }

    PyObject* py_groups = Py_None;
    PyObject* py_per_scen = Py_None;
    pack_outputs_to_py(specs, outputs, columnar_handoff, py_groups, py_per_scen);

    PyObject* res = PyDict_New();
    auto set_res = [&](const char* k, PyObject* v) {
        PyDict_SetItemString(res, k, v);
        Py_DECREF(v);
    };
    set_res("load_ms", PyFloat_FromDouble(load_ms));
    set_res("sim_metrics_ms", PyFloat_FromDouble(sim_metrics_ms));
    set_res("reports", py_reports);
    if (columnar_handoff) {
        set_res("metric_groups", py_groups);
        PyDict_SetItemString(res, "per_scenario_records", Py_None);
    } else {
        PyDict_SetItemString(res, "metric_groups", Py_None);
        set_res("per_scenario_records", py_per_scen);
    }
    return res;
}

// ============================================================================
// Interactive C++20 SimSession API for arbitrary custom user planners
// ============================================================================

struct SessionHolder {
    NativeSimSession session;
    std::vector<PyObject*> py_tok_strs;
    std::unordered_map<int64_t, PyObject*> py_lc_fid_cache;
    std::unordered_map<int64_t, PyObject*> py_ts_int_cache;
    std::unordered_map<int64_t, PyObject*> py_ts_tp_cache;

    ~SessionHolder() {
        for (PyObject* o : py_tok_strs) Py_XDECREF(o);
        for (auto& kv : py_lc_fid_cache) Py_XDECREF(kv.second);
        for (auto& kv : py_ts_int_cache) Py_XDECREF(kv.second);
        for (auto& kv : py_ts_tp_cache) Py_XDECREF(kv.second);
    }

    PyObject* get_lc_fid(int64_t fid) {
        auto it = py_lc_fid_cache.find(fid);
        if (it != py_lc_fid_cache.end()) return it->second;
        PyObject* o = PyLong_FromLongLong(static_cast<long long>(fid));
        if (!o) return nullptr;
        py_lc_fid_cache.emplace(fid, o);
        return o;
    }

    PyObject* get_ts_int(int64_t ts_us) {
        auto it = py_ts_int_cache.find(ts_us);
        if (it != py_ts_int_cache.end()) return it->second;
        PyObject* o = PyLong_FromLongLong(static_cast<long long>(ts_us));
        if (!o) return nullptr;
        py_ts_int_cache.emplace(ts_us, o);
        return o;
    }
};

constexpr const char* kSessionCapsuleName = "interplan._fast_interplan_cpp.SimSession";

void session_capsule_destructor(PyObject* cap) {
    auto* holder = static_cast<SessionHolder*>(PyCapsule_GetPointer(cap, kSessionCapsuleName));
    delete holder;
}

inline PyObject* ego_state_to_tuple(const SimEgoState& e) {
    return Py_BuildValue(
        "(Lddddddddddd)",
        static_cast<long long>(e.timestamp_us),
        e.ra_x, e.ra_y, e.heading,
        e.vx, e.vy, e.ax, e.ay,
        e.angular_vel, e.angular_accel,
        e.steer_angle, e.steer_rate);
}

// Preload all unique NativeMap and BaseScenarioDbData objects in parallel C++20 threads (fork-safe!).
PyObject* py_preload_native_resources(PyObject* /*self*/, PyObject* args) {
    PyObject* gpkg_list = nullptr;
    PyObject* req_list = nullptr;
    int num_threads = 16;
    if (!PyArg_ParseTuple(args, "OO|i", &gpkg_list, &req_list, &num_threads)) return nullptr;

    std::vector<std::string> gpkgs;
    std::vector<BaseScenarioRequest> reqs;
    if (!parse_gpkgs_and_reqs(gpkg_list, req_list, gpkgs, reqs)) return nullptr;

    double load_ms = 0.0;
    Py_BEGIN_ALLOW_THREADS
    auto t0 = std::chrono::steady_clock::now();
    if (num_threads <= 1) {
        for (const auto& gp : gpkgs) (void)load_native_map(gp, 1);
        (void)load_base_scenarios_cached(reqs, 1);
    } else {
        const int db_th = reqs.empty() ? 1 : std::max(1, std::min<int>(num_threads, static_cast<int>(reqs.size())));
        const int map_th = std::min(24, std::max(4, num_threads));
        std::vector<std::thread> lth;
        lth.reserve(gpkgs.size());
        for (size_t i = 0; i < gpkgs.size(); ++i) {
            lth.emplace_back([&, i, map_th]() { (void)load_native_map(gpkgs[i], map_th); });
        }
        (void)load_base_scenarios_cached(reqs, db_th);
        for (auto& th : lth) th.join();
    }
    auto t1 = std::chrono::steady_clock::now();
    load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    Py_END_ALLOW_THREADS

    return PyFloat_FromDouble(load_ms);
}

// Create and initialize an interactive NativeSimSession (GIL released during init!).
PyObject* py_create_sim_session(PyObject* /*self*/, PyObject* args) {
    const char* gpkg_c = nullptr;
    PyObject* req_tup = nullptr;
    PyObject* spec_dict = nullptr;
    int compute_past = 1;
    int map_load_threads = 4;
    if (!PyArg_ParseTuple(args, "sOO|pi", &gpkg_c, &req_tup, &spec_dict, &compute_past, &map_load_threads)) {
        return nullptr;
    }
    map_load_threads = std::max(1, map_load_threads);

    BaseScenarioRequest req{};
    if (!parse_one_base_db_req(req_tup, req)) return nullptr;
    ScenarioSpec sp{};
    if (!parse_one_scenario_spec(spec_dict, sp)) return nullptr;
    const std::string gpkg_path(gpkg_c);

    auto holder = std::make_unique<SessionHolder>();
    bool ok = false;
    std::string err;

    Py_BEGIN_ALLOW_THREADS
    auto map_sp = load_native_map(gpkg_path, map_load_threads);
    std::vector<BaseScenarioRequest> one_req{req};
    auto dbs = load_base_scenarios_cached(one_req, 1);
    auto db_sp = dbs.empty() ? nullptr : dbs[0];
    if (!map_sp) {
        err = "failed to load native map";
    } else if (!db_sp) {
        err = "failed to load base scenario DB";
    } else {
        ok = holder->session.initialize(sp, std::move(map_sp), std::move(db_sp), compute_past != 0);
        if (!ok) err = holder->session.error();
    }
    Py_END_ALLOW_THREADS

    if (!ok) {
        PyErr_SetString(PyExc_RuntimeError, err.empty() ? "NativeSimSession initialization failed" : err.c_str());
        return nullptr;
    }

    const auto& sess = holder->session;
    const auto& rbs = sess.route_roadblock_fids();
    PyObject* py_rbs = PyList_New(static_cast<Py_ssize_t>(rbs.size()));
    for (size_t i = 0; i < rbs.size(); ++i) {
        const std::string s = std::to_string(rbs[i]);
        PyList_SET_ITEM(py_rbs, static_cast<Py_ssize_t>(i), PyUnicode_FromStringAndSize(s.data(), static_cast<Py_ssize_t>(s.size())));
    }

    const auto& pego = sess.past_ego();
    PyObject* py_past_ego = PyList_New(static_cast<Py_ssize_t>(pego.size()));
    for (size_t i = 0; i < pego.size(); ++i) {
        PyList_SET_ITEM(py_past_ego, static_cast<Py_ssize_t>(i), ego_state_to_tuple(pego[i]));
    }

    PyObject* py_ego0 = ego_state_to_tuple(sess.current_ego());
    const Pose2D mg = sess.mission_goal();
    PyObject* py_mg = sess.has_mission_goal() ? Py_BuildValue("(ddd)", mg.x, mg.y, mg.heading) : (Py_INCREF(Py_None), Py_None);

    PyObject* info = PyDict_New();
    auto set_steal = [&](const char* k, PyObject* v) {
        PyDict_SetItemString(info, k, v);
        Py_DECREF(v);
    };
    set_steal("n_frames", PyLong_FromSize_t(sess.num_frames()));
    set_steal("database_interval", PyFloat_FromDouble(sess.database_interval()));
    set_steal("history_buffer_size", PyLong_FromLong(sess.history_buffer_size()));
    set_steal("route_roadblock_ids", py_rbs);
    set_steal("mission_goal", py_mg);
    set_steal("past_ego", py_past_ego);
    set_steal("n_past_obs", PyLong_FromSize_t(sess.past_obs().size()));
    set_steal("ego0", py_ego0);

    PyObject* cap = PyCapsule_New(holder.release(), kSessionCapsuleName, session_capsule_destructor);
    if (!cap) {
        Py_DECREF(info);
        return nullptr;
    }
    PyObject* ret = PyTuple_Pack(2, cap, info);
    Py_DECREF(cap);
    Py_DECREF(info);
    return ret;
}

// Step interactive session using contiguous NumPy/memoryview arrays (GIL released during C++ step!).
// Supports 3-arg: (cap, times_us[N], linear[N,8], headings[N])
//       or 4-arg: (cap, times_us[N], ra_x[N], ra_y[N], headings[N])
bool is_i64_buf(const Py_buffer& b) noexcept {
    if (b.itemsize != static_cast<Py_ssize_t>(sizeof(int64_t))) return false;
    if (!b.format) return false;
    const char* f = b.format;
    if (*f == '@' || *f == '=' || *f == '<') ++f;
    return (*f == 'q' || *f == 'l') && f[1] == '\0';
}

bool is_f64_buf(const Py_buffer& b) noexcept {
    if (b.itemsize != static_cast<Py_ssize_t>(sizeof(double))) return false;
    if (!b.format) return false;
    const char* f = b.format;
    if (*f == '@' || *f == '=' || *f == '<') ++f;
    return (*f == 'd') && f[1] == '\0';
}

bool parse_traj_buffers(
    PyObject* o_t,
    PyObject* o_a,
    PyObject* o_b,
    PyObject* o_c,
    std::vector<PlannedTrajSample>& traj) {
    Py_buffer bt{}, ba{}, bb{}, bc{};
    const int flags = PyBUF_FORMAT | PyBUF_C_CONTIGUOUS;
    if (PyObject_GetBuffer(o_t, &bt, flags) != 0) return false;
    if (PyObject_GetBuffer(o_a, &ba, flags) != 0) {
        PyBuffer_Release(&bt);
        return false;
    }
    if (PyObject_GetBuffer(o_b, &bb, flags) != 0) {
        PyBuffer_Release(&bt); PyBuffer_Release(&ba);
        return false;
    }
    const bool four_arg = (o_c != nullptr);
    if (four_arg && PyObject_GetBuffer(o_c, &bc, flags) != 0) {
        PyBuffer_Release(&bt); PyBuffer_Release(&ba); PyBuffer_Release(&bb);
        return false;
    }

    bool shape_ok = is_i64_buf(bt) && bt.ndim == 1 && bt.shape != nullptr && bt.shape[0] >= 2;
    const size_t n = shape_ok ? static_cast<size_t>(bt.shape[0]) : 0;
    if (four_arg) {
        shape_ok = shape_ok &&
                   is_f64_buf(ba) && ba.ndim == 1 && ba.shape != nullptr && static_cast<size_t>(ba.shape[0]) == n &&
                   is_f64_buf(bb) && bb.ndim == 1 && bb.shape != nullptr && static_cast<size_t>(bb.shape[0]) == n &&
                   is_f64_buf(bc) && bc.ndim == 1 && bc.shape != nullptr && static_cast<size_t>(bc.shape[0]) == n;
    } else {
        shape_ok = shape_ok &&
                   is_f64_buf(ba) && ba.ndim == 2 && ba.shape != nullptr &&
                   static_cast<size_t>(ba.shape[0]) == n && ba.shape[1] == 8 &&
                   is_f64_buf(bb) && bb.ndim == 1 && bb.shape != nullptr && static_cast<size_t>(bb.shape[0]) == n;
    }

    if (shape_ok) {
        traj.resize(n);
        const auto* tp = static_cast<const int64_t*>(bt.buf);
        if (four_arg) {
            const auto* xp = static_cast<const double*>(ba.buf);
            const auto* yp = static_cast<const double*>(bb.buf);
            const auto* hp = static_cast<const double*>(bc.buf);
            for (size_t i = 0; i < n; ++i) {
                traj[i] = {tp[i], xp[i], yp[i], hp[i]};
            }
        } else {
            const auto* lp = static_cast<const double*>(ba.buf);
            const auto* hp = static_cast<const double*>(bb.buf);
            for (size_t i = 0; i < n; ++i) {
                traj[i] = {tp[i], lp[i * 8 + 1], lp[i * 8 + 2], hp[i]};
            }
        }
    }
    PyBuffer_Release(&bt);
    PyBuffer_Release(&ba);
    PyBuffer_Release(&bb);
    if (four_arg) PyBuffer_Release(&bc);

    if (!shape_ok) {
        PyErr_SetString(PyExc_ValueError, "invalid contiguous int64/float64 trajectory array dtype or shapes");
        return false;
    }
    return true;
}

PyObject* py_session_step_arrays(PyObject* /*self*/, PyObject* args) {
    PyObject* cap = nullptr;
    PyObject* o_t = nullptr;
    PyObject* o_a = nullptr;
    PyObject* o_b = nullptr;
    PyObject* o_c = nullptr;
    if (!PyArg_ParseTuple(args, "OOOO|O", &cap, &o_t, &o_a, &o_b, &o_c)) return nullptr;

    auto* holder = static_cast<SessionHolder*>(PyCapsule_GetPointer(cap, kSessionCapsuleName));
    if (!holder) return nullptr;

    std::vector<PlannedTrajSample> traj;
    if (!parse_traj_buffers(o_t, o_a, o_b, o_c, traj)) return nullptr;

    bool still_running = false;
    Py_BEGIN_ALLOW_THREADS
    still_running = holder->session.step(traj);
    Py_END_ALLOW_THREADS

    if (!still_running && !holder->session.error().empty()) {
        PyErr_SetString(PyExc_ValueError, holder->session.error().c_str());
        return nullptr;
    }

    PyObject* py_next_ego = still_running ? ego_state_to_tuple(holder->session.current_ego()) : (Py_INCREF(Py_None), Py_None);
    PyObject* ret = Py_BuildValue(
        "(OnO)",
        still_running ? Py_True : Py_False,
        static_cast<Py_ssize_t>(holder->session.current_iter()),
        py_next_ego);
    Py_DECREF(py_next_ego);
    return ret;
}

// Step a batch of NativeSimSessions in parallel C++20 threads (single GIL-free wave for batched GPU planners).
PyObject* py_session_batch_step_arrays(PyObject* /*self*/, PyObject* args) {
    PyObject* items = nullptr;
    int num_threads = 8;
    if (!PyArg_ParseTuple(args, "O|i", &items, &num_threads)) return nullptr;
    if (!PyList_Check(items)) {
        PyErr_SetString(PyExc_TypeError, "items must be a list of (cap, times, a, b[, c]) tuples");
        return nullptr;
    }
    const Py_ssize_t n = PyList_GET_SIZE(items);
    if (n == 0) return PyList_New(0);

    std::vector<SessionHolder*> holders(static_cast<size_t>(n), nullptr);
    std::unordered_set<SessionHolder*> seen_holders;
    seen_holders.reserve(static_cast<size_t>(n));
    std::vector<std::vector<PlannedTrajSample>> trajs(static_cast<size_t>(n));
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* tup = PyList_GET_ITEM(items, i);
        if (!PyTuple_Check(tup) || (PyTuple_GET_SIZE(tup) != 4 && PyTuple_GET_SIZE(tup) != 5)) {
            PyErr_SetString(PyExc_TypeError, "each item must be a 4- or 5-tuple");
            return nullptr;
        }
        auto* h = static_cast<SessionHolder*>(PyCapsule_GetPointer(PyTuple_GET_ITEM(tup, 0), kSessionCapsuleName));
        if (!h) return nullptr;
        if (!seen_holders.insert(h).second) {
            PyErr_SetString(PyExc_ValueError, "duplicate session capsule in session_batch_step_arrays");
            return nullptr;
        }
        holders[static_cast<size_t>(i)] = h;
        PyObject* o_c = (PyTuple_GET_SIZE(tup) == 5) ? PyTuple_GET_ITEM(tup, 4) : nullptr;
        if (!parse_traj_buffers(
                PyTuple_GET_ITEM(tup, 1), PyTuple_GET_ITEM(tup, 2), PyTuple_GET_ITEM(tup, 3), o_c,
                trajs[static_cast<size_t>(i)])) {
            return nullptr;
        }
    }

    std::vector<uint8_t> running(static_cast<size_t>(n), 0);
    Py_BEGIN_ALLOW_THREADS
    const int n_th = std::max(1, std::min<int>(num_threads, static_cast<int>(n)));
    if (n_th <= 1 || n <= 2) {
        for (size_t i = 0; i < static_cast<size_t>(n); ++i) {
            running[i] = holders[i]->session.step(trajs[i]) ? 1 : 0;
        }
    } else {
        std::atomic<size_t> next_idx{0};
        std::vector<std::thread> workers;
        workers.reserve(static_cast<size_t>(n_th));
        for (int t = 0; t < n_th; ++t) {
            workers.emplace_back([&]() {
                while (true) {
                    const size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                    if (i >= static_cast<size_t>(n)) break;
                    running[i] = holders[i]->session.step(trajs[i]) ? 1 : 0;
                }
            });
        }
        for (auto& w : workers) w.join();
    }
    Py_END_ALLOW_THREADS

    for (Py_ssize_t i = 0; i < n; ++i) {
        auto* h = holders[static_cast<size_t>(i)];
        if (running[static_cast<size_t>(i)] == 0 && !h->session.error().empty()) {
            PyErr_SetString(PyExc_ValueError, h->session.error().c_str());
            return nullptr;
        }
    }

    PyObject* out = PyList_New(n);
    if (!out) return nullptr;
    for (Py_ssize_t i = 0; i < n; ++i) {
        const bool sr = running[static_cast<size_t>(i)] != 0;
        auto* h = holders[static_cast<size_t>(i)];
        PyObject* py_next_ego = sr ? ego_state_to_tuple(h->session.current_ego()) : (Py_INCREF(Py_None), Py_None);
        PyObject* tup = Py_BuildValue(
            "(OnO)",
            sr ? Py_True : Py_False,
            static_cast<Py_ssize_t>(h->session.current_iter()),
            py_next_ego);
        Py_DECREF(py_next_ego);
        if (!tup) { Py_DECREF(out); return nullptr; }
        PyList_SET_ITEM(out, i, tup);
    }
    return out;
}

// Fetch traffic lights for iteration iter_idx as list of (lane_connector_fid, status_int) tuples.
PyObject* py_session_get_traffic_lights(PyObject* /*self*/, PyObject* args) {
    PyObject* cap = nullptr;
    Py_ssize_t iter_idx = 0;
    if (!PyArg_ParseTuple(args, "On", &cap, &iter_idx)) return nullptr;

    auto* holder = static_cast<SessionHolder*>(PyCapsule_GetPointer(cap, kSessionCapsuleName));
    if (!holder) return nullptr;

    const auto& tls = holder->session.db().traffic_lights;
    if (iter_idx < 0 || static_cast<size_t>(iter_idx) >= tls.size()) {
        return PyList_New(0);
    }
    const auto& frame_tl = tls[static_cast<size_t>(iter_idx)];
    PyObject* out = PyList_New(static_cast<Py_ssize_t>(frame_tl.size()));
    for (size_t i = 0; i < frame_tl.size(); ++i) {
        PyList_SET_ITEM(
            out,
            static_cast<Py_ssize_t>(i),
            Py_BuildValue("(Li)", static_cast<long long>(frame_tl[i].lane_connector_fid), static_cast<int>(frame_tl[i].status)));
    }
    return out;
}

// Materialize authentic nuPlan TrackedObjects([Agent|StaticObject, ...]) in C using cached Python classes.
struct FastPyKeys {
    bool ready = false;
    PyObject* x = nullptr;
    PyObject* y = nullptr;
    PyObject* heading = nullptr;
    PyObject* _x = nullptr;
    PyObject* _y = nullptr;
    PyObject* _array = nullptr;
    PyObject* time_us = nullptr;
    PyObject* _center = nullptr;
    PyObject* _length = nullptr;
    PyObject* _width = nullptr;
    PyObject* _height = nullptr;
    PyObject* timestamp_us = nullptr;
    PyObject* token = nullptr;
    PyObject* track_id = nullptr;
    PyObject* track_token = nullptr;
    PyObject* category_name = nullptr;
    PyObject* _initial_time_stamp = nullptr;
    PyObject* _predictions = nullptr;
    PyObject* _past_trajectory = nullptr;
    PyObject* _metadata = nullptr;
    PyObject* instance_token = nullptr;
    PyObject* _tracked_object_type = nullptr;
    PyObject* _box = nullptr;
    PyObject* _velocity = nullptr;
    PyObject* _angular_velocity = nullptr;
    PyObject* predictions = nullptr;
    PyObject* past_trajectory = nullptr;
    PyObject* velocity = nullptr;
    PyObject* tracked_objects = nullptr;
    PyObject* _vehicle_parameters = nullptr;
    PyObject* _exact_rear_axle = nullptr;
    PyObject* _rear_axle_to_center_dist = nullptr;
    PyObject* _angular_acceleration = nullptr;
    PyObject* _rear_axle_velocity_2d = nullptr;
    PyObject* _rear_axle_acceleration_2d = nullptr;
    PyObject* _tire_steering_rate = nullptr;
    PyObject* _car_footprint = nullptr;
    PyObject* _tire_steering_angle = nullptr;
    PyObject* _is_in_auto_mode = nullptr;
    PyObject* _time_point = nullptr;
    PyObject* _dynamic_car_state = nullptr;
    PyObject* status = nullptr;
    PyObject* lane_connector_id = nullptr;
    PyObject* timestamp = nullptr;

    void init() {
        if (ready) return;
        auto I = [](const char* s) -> PyObject* { return PyUnicode_InternFromString(s); };
        x = I("x"); y = I("y"); heading = I("heading");
        _x = I("_x"); _y = I("_y"); _array = I("_array");
        time_us = I("time_us");
        _center = I("_center"); _length = I("_length"); _width = I("_width"); _height = I("_height");
        timestamp_us = I("timestamp_us"); token = I("token"); track_id = I("track_id");
        track_token = I("track_token"); category_name = I("category_name");
        _initial_time_stamp = I("_initial_time_stamp"); _predictions = I("_predictions");
        _past_trajectory = I("_past_trajectory"); _metadata = I("_metadata");
        instance_token = I("instance_token"); _tracked_object_type = I("_tracked_object_type");
        _box = I("_box"); _velocity = I("_velocity"); _angular_velocity = I("_angular_velocity");
        predictions = I("predictions"); past_trajectory = I("past_trajectory"); velocity = I("velocity");
        tracked_objects = I("tracked_objects");
        _vehicle_parameters = I("_vehicle_parameters"); _exact_rear_axle = I("_exact_rear_axle");
        _rear_axle_to_center_dist = I("_rear_axle_to_center_dist");
        _angular_acceleration = I("_angular_acceleration");
        _rear_axle_velocity_2d = I("_rear_axle_velocity_2d");
        _rear_axle_acceleration_2d = I("_rear_axle_acceleration_2d");
        _tire_steering_rate = I("_tire_steering_rate");
        _car_footprint = I("_car_footprint"); _tire_steering_angle = I("_tire_steering_angle");
        _is_in_auto_mode = I("_is_in_auto_mode"); _time_point = I("_time_point");
        _dynamic_car_state = I("_dynamic_car_state");
        status = I("status"); lane_connector_id = I("lane_connector_id"); timestamp = I("timestamp");
        ready = true;
    }
};

FastPyKeys g_py_keys;

inline bool set_attr_steal(PyObject* obj, PyObject* key, PyObject* val) {
    if (!val) return false;
    const int rc = PyObject_SetAttr(obj, key, val);
    Py_DECREF(val);
    return rc == 0;
}

inline bool set_dict_steal(PyObject* dict, PyObject* key, PyObject* val) {
    if (!val) return false;
    const int rc = PyDict_SetItem(dict, key, val);
    Py_DECREF(val);
    return rc == 0;
}

inline PyObject* fast_make_se2(PyTypeObject* tp, double xv, double yv, double hv) {
    PyObject* o = tp->tp_alloc(tp, 0);
    if (!o) return nullptr;
    if (!set_attr_steal(o, g_py_keys.x, PyFloat_FromDouble(xv)) ||
        !set_attr_steal(o, g_py_keys.y, PyFloat_FromDouble(yv)) ||
        !set_attr_steal(o, g_py_keys.heading, PyFloat_FromDouble(hv))) {
        Py_DECREF(o);
        return nullptr;
    }
    return o;
}

inline PyObject* fast_make_vec2(PyTypeObject* tp, double xv, double yv) {
    PyObject* o = tp->tp_alloc(tp, 0);
    if (!o) return nullptr;
    if (!set_attr_steal(o, g_py_keys._x, PyFloat_FromDouble(xv)) ||
        !set_attr_steal(o, g_py_keys._y, PyFloat_FromDouble(yv)) ||
        PyObject_SetAttr(o, g_py_keys._array, Py_None) != 0) {
        Py_DECREF(o);
        return nullptr;
    }
    return o;
}

inline PyObject* fast_make_timepoint(PyTypeObject* tp, PyObject* py_ts) {
    PyObject* o = tp->tp_alloc(tp, 0);
    if (!o) return nullptr;
    if (PyObject_SetAttr(o, g_py_keys.time_us, py_ts) != 0) {
        Py_DECREF(o);
        return nullptr;
    }
    return o;
}

PyObject* py_session_materialize_obs(PyObject* /*self*/, PyObject* args) {
    PyObject* cap = nullptr;
    int frame_kind = 1;
    Py_ssize_t frame_idx = 0;
    PyObject* py_types = nullptr;
    if (!PyArg_ParseTuple(args, "OinO", &cap, &frame_kind, &frame_idx, &py_types)) return nullptr;

    auto* holder = static_cast<SessionHolder*>(PyCapsule_GetPointer(cap, kSessionCapsuleName));
    if (!holder) return nullptr;
    if (!PyTuple_Check(py_types) || (PyTuple_GET_SIZE(py_types) != 9 && PyTuple_GET_SIZE(py_types) != 10)) {
        PyErr_SetString(PyExc_TypeError, "py_types must be a 9- or 10-tuple");
        return nullptr;
    }
    g_py_keys.init();

    PyObject* cls_tracked_objs = PyTuple_GET_ITEM(py_types, 0);
    PyObject* cls_agent = PyTuple_GET_ITEM(py_types, 1);
    PyObject* cls_static = PyTuple_GET_ITEM(py_types, 2);
    PyObject* cls_obb = PyTuple_GET_ITEM(py_types, 3);
    PyObject* cls_se2 = PyTuple_GET_ITEM(py_types, 4);
    PyObject* cls_vec2 = PyTuple_GET_ITEM(py_types, 5);
    PyObject* cls_meta = PyTuple_GET_ITEM(py_types, 6);
    PyObject* obj_types_tup = PyTuple_GET_ITEM(py_types, 7);
    PyObject* cat_strs_tup = PyTuple_GET_ITEM(py_types, 8);
    PyObject* cls_tp = (PyTuple_GET_SIZE(py_types) == 10) ? PyTuple_GET_ITEM(py_types, 9) : nullptr;

    const auto& toks = holder->session.track_tokens();
    if (holder->py_tok_strs.size() < toks.size()) {
        const size_t old_sz = holder->py_tok_strs.size();
        holder->py_tok_strs.resize(toks.size(), nullptr);
        for (size_t i = old_sz; i < toks.size(); ++i) {
            holder->py_tok_strs[i] = PyUnicode_FromStringAndSize(toks[i].data(), static_cast<Py_ssize_t>(toks[i].size()));
        }
    }

    const auto& objs = holder->session.get_obs_frame(frame_kind, static_cast<size_t>(std::max<Py_ssize_t>(0, frame_idx)));
    const int64_t fallback_ts_us = holder->session.get_obs_frame_timestamp(frame_kind, static_cast<size_t>(std::max<Py_ssize_t>(0, frame_idx)));

    const size_t n_objs = objs.size();
    PyObject* obj_list = PyList_New(static_cast<Py_ssize_t>(n_objs));
    if (!obj_list) return nullptr;

    auto get_cached_tp = [&](PyTypeObject* tp_tp, int64_t ts_us, PyObject* py_ts_int) -> PyObject* {
        auto it = holder->py_ts_tp_cache.find(ts_us);
        if (it != holder->py_ts_tp_cache.end()) return it->second;
        PyObject* tp_obj = fast_make_timepoint(tp_tp, py_ts_int);
        if (!tp_obj) return nullptr;
        holder->py_ts_tp_cache.emplace(ts_us, tp_obj);
        return tp_obj;
    };

    // Fast path: direct tp_alloc + slot/dict population + O(N) 7-bucket stable sort matching TrackedObjects.__init__
    // Strictly guarded by tp_dictoffset != 0 for full forward compatibility if nuplan classes switch to __slots__.
    if (cls_tp != nullptr && PyType_Check(cls_tracked_objs) && PyType_Check(cls_agent) &&
        PyType_Check(cls_static) && PyType_Check(cls_obb) && PyType_Check(cls_se2) &&
        PyType_Check(cls_vec2) && PyType_Check(cls_meta) && PyType_Check(cls_tp) &&
        reinterpret_cast<PyTypeObject*>(cls_tracked_objs)->tp_dictoffset != 0 &&
        reinterpret_cast<PyTypeObject*>(cls_agent)->tp_dictoffset != 0 &&
        reinterpret_cast<PyTypeObject*>(cls_static)->tp_dictoffset != 0 &&
        reinterpret_cast<PyTypeObject*>(cls_obb)->tp_dictoffset != 0 &&
        reinterpret_cast<PyTypeObject*>(cls_meta)->tp_dictoffset != 0) {
        auto* tp_to = reinterpret_cast<PyTypeObject*>(cls_tracked_objs);
        auto* tp_agent = reinterpret_cast<PyTypeObject*>(cls_agent);
        auto* tp_static = reinterpret_cast<PyTypeObject*>(cls_static);
        auto* tp_obb = reinterpret_cast<PyTypeObject*>(cls_obb);
        auto* tp_se2 = reinterpret_cast<PyTypeObject*>(cls_se2);
        auto* tp_vec2 = reinterpret_cast<PyTypeObject*>(cls_vec2);
        auto* tp_meta = reinterpret_cast<PyTypeObject*>(cls_meta);
        auto* tp_tp = reinterpret_cast<PyTypeObject*>(cls_tp);

        // O(N) stable bucket counting sort by tracked_object_type.value (0..6)
        std::array<size_t, 7> bcounts{};
        for (size_t i = 0; i < n_objs; ++i) {
            ++bcounts[std::min<size_t>(static_cast<size_t>(objs[i].type), 6)];
        }
        std::array<size_t, 7> boff{};
        size_t acc = 0;
        for (size_t b = 0; b < 7; ++b) {
            boff[b] = acc;
            acc += bcounts[b];
        }

        for (size_t i = 0; i < n_objs; ++i) {
            const auto& o = objs[i];
            const size_t ti = std::min<size_t>(static_cast<size_t>(o.type), 6);
            const size_t out_pos = boff[ti]++;
            PyObject* py_ot = PyTuple_GET_ITEM(obj_types_tup, static_cast<Py_ssize_t>(ti));
            PyObject* py_cat = PyTuple_GET_ITEM(cat_strs_tup, static_cast<Py_ssize_t>(ti));
            const int64_t obj_ts = (o.timestamp_us != 0) ? o.timestamp_us : fallback_ts_us;
            PyObject* py_ts = holder->get_ts_int(obj_ts);
            if (!py_ts) { Py_DECREF(obj_list); return nullptr; }

            PyObject* py_se2 = fast_make_se2(tp_se2, o.box.cx, o.box.cy, o.box.heading);
            if (!py_se2) { Py_DECREF(obj_list); return nullptr; }

            PyObject* py_obb = tp_obb->tp_alloc(tp_obb, 0);
            if (!py_obb) { Py_DECREF(py_se2); Py_DECREF(obj_list); return nullptr; }
            PyObject* obb_d = PyObject_GenericGetDict(py_obb, nullptr);
            if (!obb_d ||
                !set_dict_steal(obb_d, g_py_keys._center, py_se2) ||
                !set_dict_steal(obb_d, g_py_keys._length, PyFloat_FromDouble(o.box.length)) ||
                !set_dict_steal(obb_d, g_py_keys._width, PyFloat_FromDouble(o.box.width)) ||
                !set_dict_steal(obb_d, g_py_keys._height, PyFloat_FromDouble(o.height))) {
                Py_XDECREF(obb_d); Py_DECREF(py_obb); Py_DECREF(obj_list); return nullptr;
            }
            Py_DECREF(obb_d);

            PyObject* py_tok_str = nullptr;
            bool owned_tok = false;
            if (o.tok_idx >= 0 && static_cast<size_t>(o.tok_idx) < holder->py_tok_strs.size() && holder->py_tok_strs[static_cast<size_t>(o.tok_idx)]) {
                py_tok_str = holder->py_tok_strs[static_cast<size_t>(o.tok_idx)];
            } else {
                const std::string fallback = std::to_string(o.track_id);
                py_tok_str = PyUnicode_FromStringAndSize(fallback.data(), static_cast<Py_ssize_t>(fallback.size()));
                if (!py_tok_str) { Py_DECREF(py_obb); Py_DECREF(obj_list); return nullptr; }
                owned_tok = true;
            }

            PyObject* py_meta = tp_meta->tp_alloc(tp_meta, 0);
            if (!py_meta) {
                if (owned_tok) Py_DECREF(py_tok_str);
                Py_DECREF(py_obb); Py_DECREF(obj_list); return nullptr;
            }
            PyObject* meta_d = PyObject_GenericGetDict(py_meta, nullptr);
            bool meta_ok = meta_d &&
                PyDict_SetItem(meta_d, g_py_keys.timestamp_us, py_ts) == 0 &&
                PyDict_SetItem(meta_d, g_py_keys.token, py_tok_str) == 0 &&
                set_dict_steal(meta_d, g_py_keys.track_id, PyLong_FromLong(static_cast<long>(o.track_id))) &&
                PyDict_SetItem(meta_d, g_py_keys.track_token, py_tok_str) == 0 &&
                PyDict_SetItem(meta_d, g_py_keys.category_name, py_cat) == 0;
            Py_XDECREF(meta_d);
            if (owned_tok) Py_DECREF(py_tok_str);
            if (!meta_ok) { Py_DECREF(py_meta); Py_DECREF(py_obb); Py_DECREF(obj_list); return nullptr; }

            PyObject* py_obj = nullptr;
            if (o.is_agent) {
                PyObject* shared_tp = get_cached_tp(tp_tp, obj_ts, py_ts);
                if (!shared_tp) { Py_DECREF(py_meta); Py_DECREF(py_obb); Py_DECREF(obj_list); return nullptr; }
                PyObject* py_vel = fast_make_vec2(tp_vec2, o.vx, o.vy);
                if (!py_vel) { Py_DECREF(py_meta); Py_DECREF(py_obb); Py_DECREF(obj_list); return nullptr; }
                py_obj = tp_agent->tp_alloc(tp_agent, 0);
                if (!py_obj) { Py_DECREF(py_vel); Py_DECREF(py_meta); Py_DECREF(py_obb); Py_DECREF(obj_list); return nullptr; }
                PyObject* ad = PyObject_GenericGetDict(py_obj, nullptr);
                bool aok = ad &&
                    PyDict_SetItem(ad, g_py_keys._initial_time_stamp, shared_tp) == 0 &&
                    set_dict_steal(ad, g_py_keys._predictions, PyList_New(0)) &&
                    PyDict_SetItem(ad, g_py_keys._past_trajectory, Py_None) == 0 &&
                    PyDict_SetItem(ad, g_py_keys._metadata, py_meta) == 0 &&
                    PyDict_SetItem(ad, g_py_keys.instance_token, Py_None) == 0 &&
                    PyDict_SetItem(ad, g_py_keys._tracked_object_type, py_ot) == 0 &&
                    PyDict_SetItem(ad, g_py_keys._box, py_obb) == 0 &&
                    PyDict_SetItem(ad, g_py_keys._velocity, py_vel) == 0 &&
                    PyDict_SetItem(ad, g_py_keys._angular_velocity, Py_None) == 0;
                Py_XDECREF(ad);
                Py_DECREF(py_vel);
                if (!aok) { Py_DECREF(py_obj); Py_DECREF(py_meta); Py_DECREF(py_obb); Py_DECREF(obj_list); return nullptr; }
            } else {
                PyObject* py_zvel = fast_make_vec2(tp_vec2, 0.0, 0.0);
                if (!py_zvel) { Py_DECREF(py_meta); Py_DECREF(py_obb); Py_DECREF(obj_list); return nullptr; }
                py_obj = tp_static->tp_alloc(tp_static, 0);
                if (!py_obj) { Py_DECREF(py_zvel); Py_DECREF(py_meta); Py_DECREF(py_obb); Py_DECREF(obj_list); return nullptr; }
                PyObject* sd = PyObject_GenericGetDict(py_obj, nullptr);
                bool sok = sd &&
                    PyDict_SetItem(sd, g_py_keys._metadata, py_meta) == 0 &&
                    PyDict_SetItem(sd, g_py_keys.instance_token, Py_None) == 0 &&
                    PyDict_SetItem(sd, g_py_keys._tracked_object_type, py_ot) == 0 &&
                    PyDict_SetItem(sd, g_py_keys._box, py_obb) == 0 &&
                    PyDict_SetItem(sd, g_py_keys.predictions, Py_None) == 0 &&
                    PyDict_SetItem(sd, g_py_keys.past_trajectory, Py_None) == 0 &&
                    PyDict_SetItem(sd, g_py_keys.velocity, py_zvel) == 0;
                Py_XDECREF(sd);
                Py_DECREF(py_zvel);
                if (!sok) { Py_DECREF(py_obj); Py_DECREF(py_meta); Py_DECREF(py_obb); Py_DECREF(obj_list); return nullptr; }
            }
            Py_DECREF(py_obb);
            Py_DECREF(py_meta);
            PyList_SET_ITEM(obj_list, static_cast<Py_ssize_t>(out_pos), py_obj);
        }

        PyObject* py_to = tp_to->tp_alloc(tp_to, 0);
        if (!py_to) { Py_DECREF(obj_list); return nullptr; }
        PyObject* tod = PyObject_GenericGetDict(py_to, nullptr);
        const bool tok = tod && PyDict_SetItem(tod, g_py_keys.tracked_objects, obj_list) == 0;
        Py_XDECREF(tod);
        Py_DECREF(obj_list);
        if (!tok) { Py_DECREF(py_to); return nullptr; }
        return py_to;
    }

    // Fallback path via PyObject_Vectorcall (also used if any class uses __slots__)
    for (size_t i = 0; i < n_objs; ++i) {
        const auto& o = objs[i];
        const size_t ti = std::min<size_t>(static_cast<size_t>(o.type), 6);
        PyObject* py_ot = PyTuple_GET_ITEM(obj_types_tup, static_cast<Py_ssize_t>(ti));
        PyObject* py_cat = PyTuple_GET_ITEM(cat_strs_tup, static_cast<Py_ssize_t>(ti));
        const int64_t obj_ts = (o.timestamp_us != 0) ? o.timestamp_us : fallback_ts_us;
        PyObject* py_ts = holder->get_ts_int(obj_ts);
        if (!py_ts) { Py_DECREF(obj_list); return nullptr; }

        PyObject* px = PyFloat_FromDouble(o.box.cx);
        PyObject* py = PyFloat_FromDouble(o.box.cy);
        PyObject* ph = PyFloat_FromDouble(o.box.heading);
        PyObject* se2_args[3] = {px, py, ph};
        PyObject* py_se2 = PyObject_Vectorcall(cls_se2, se2_args, 3, nullptr);
        Py_DECREF(px); Py_DECREF(py); Py_DECREF(ph);
        if (!py_se2) { Py_DECREF(obj_list); return nullptr; }

        PyObject* pl = PyFloat_FromDouble(o.box.length);
        PyObject* pw = PyFloat_FromDouble(o.box.width);
        PyObject* pht = PyFloat_FromDouble(o.height);
        PyObject* obb_args[4] = {py_se2, pl, pw, pht};
        PyObject* py_obb = PyObject_Vectorcall(cls_obb, obb_args, 4, nullptr);
        Py_DECREF(py_se2); Py_DECREF(pl); Py_DECREF(pw); Py_DECREF(pht);
        if (!py_obb) { Py_DECREF(obj_list); return nullptr; }

        PyObject* py_tok_str = nullptr;
        bool owned_tok = false;
        if (o.tok_idx >= 0 && static_cast<size_t>(o.tok_idx) < holder->py_tok_strs.size() && holder->py_tok_strs[static_cast<size_t>(o.tok_idx)]) {
            py_tok_str = holder->py_tok_strs[static_cast<size_t>(o.tok_idx)];
        } else {
            const std::string fallback = std::to_string(o.track_id);
            py_tok_str = PyUnicode_FromStringAndSize(fallback.data(), static_cast<Py_ssize_t>(fallback.size()));
            owned_tok = true;
        }
        PyObject* py_tid = PyLong_FromLong(static_cast<long>(o.track_id));
        PyObject* meta_args[5] = {py_ts, py_tok_str, py_tid, py_tok_str, py_cat};
        PyObject* py_meta = PyObject_Vectorcall(cls_meta, meta_args, 5, nullptr);
        Py_DECREF(py_tid);
        if (owned_tok) Py_DECREF(py_tok_str);
        if (!py_meta) { Py_DECREF(py_obb); Py_DECREF(obj_list); return nullptr; }

        PyObject* py_obj = nullptr;
        if (o.is_agent) {
            PyObject* pvx = PyFloat_FromDouble(o.vx);
            PyObject* pvy = PyFloat_FromDouble(o.vy);
            PyObject* v_args[2] = {pvx, pvy};
            PyObject* py_vel = PyObject_Vectorcall(cls_vec2, v_args, 2, nullptr);
            Py_DECREF(pvx); Py_DECREF(pvy);
            if (!py_vel) { Py_DECREF(py_meta); Py_DECREF(py_obb); Py_DECREF(obj_list); return nullptr; }
            PyObject* ag_args[4] = {py_ot, py_obb, py_vel, py_meta};
            py_obj = PyObject_Vectorcall(cls_agent, ag_args, 4, nullptr);
            Py_DECREF(py_vel);
        } else {
            PyObject* st_args[3] = {py_ot, py_obb, py_meta};
            py_obj = PyObject_Vectorcall(cls_static, st_args, 3, nullptr);
        }
        Py_DECREF(py_obb);
        Py_DECREF(py_meta);
        if (!py_obj) { Py_DECREF(obj_list); return nullptr; }
        PyList_SET_ITEM(obj_list, static_cast<Py_ssize_t>(i), py_obj);
    }

    PyObject* to_args[1] = {obj_list};
    PyObject* py_to = PyObject_Vectorcall(cls_tracked_objs, to_args, 1, nullptr);
    Py_DECREF(obj_list);
    return py_to;
}

// Export raw observation frames as compact C-contiguous PyBytes (zero Python Agent/TrackedObjects allocation!).
// frame_specs: sequence of (frame_kind: int, frame_idx: int) 2-tuples.
// Returns (total_m, b_offsets_i32, b_otypes_u8, b_tlo_u64, b_thi_u64, b_boxes_f64_m7).
PyObject* py_session_export_obs_frames_raw(PyObject* /*self*/, PyObject* args) {
    PyObject* cap = nullptr;
    PyObject* specs_obj = nullptr;
    if (!PyArg_ParseTuple(args, "OO", &cap, &specs_obj)) return nullptr;
    auto* holder = static_cast<SessionHolder*>(PyCapsule_GetPointer(cap, kSessionCapsuleName));
    if (!holder) return nullptr;

    PyObject* seq = PySequence_Fast(specs_obj, "frame_specs must be a sequence");
    if (!seq) return nullptr;
    const Py_ssize_t n_frames = PySequence_Fast_GET_SIZE(seq);
    std::vector<std::pair<int, size_t>> specs;
    specs.reserve(static_cast<size_t>(n_frames));
    for (Py_ssize_t i = 0; i < n_frames; ++i) {
        PyObject* item = PySequence_Fast_GET_ITEM(seq, i);
        if (!PyTuple_Check(item) || PyTuple_GET_SIZE(item) != 2) {
            Py_DECREF(seq);
            PyErr_SetString(PyExc_TypeError, "each frame_spec must be a (frame_kind, frame_idx) 2-tuple");
            return nullptr;
        }
        const int fk = static_cast<int>(PyLong_AsLong(PyTuple_GET_ITEM(item, 0)));
        const Py_ssize_t fi = PyLong_AsSsize_t(PyTuple_GET_ITEM(item, 1));
        if (PyErr_Occurred()) {
            Py_DECREF(seq);
            return nullptr;
        }
        specs.emplace_back(fk, static_cast<size_t>(std::max<Py_ssize_t>(0, fi)));
    }
    Py_DECREF(seq);

    size_t total_m = 0;
    for (const auto& [fk, fi] : specs) {
        total_m += holder->session.get_obs_frame(fk, fi).size();
    }

    PyObject* b_off = PyBytes_FromStringAndSize(nullptr, static_cast<Py_ssize_t>((specs.size() + 1) * sizeof(int32_t)));
    PyObject* b_ot = PyBytes_FromStringAndSize(nullptr, static_cast<Py_ssize_t>(total_m * sizeof(uint8_t)));
    PyObject* b_tlo = PyBytes_FromStringAndSize(nullptr, static_cast<Py_ssize_t>(total_m * sizeof(uint64_t)));
    PyObject* b_thi = PyBytes_FromStringAndSize(nullptr, static_cast<Py_ssize_t>(total_m * sizeof(uint64_t)));
    PyObject* b_box = PyBytes_FromStringAndSize(nullptr, static_cast<Py_ssize_t>(total_m * 7U * sizeof(double)));
    if (!b_off || !b_ot || !b_tlo || !b_thi || !b_box) {
        Py_XDECREF(b_off); Py_XDECREF(b_ot); Py_XDECREF(b_tlo); Py_XDECREF(b_thi); Py_XDECREF(b_box);
        return nullptr;
    }

    auto* off_p = reinterpret_cast<int32_t*>(PyBytes_AS_STRING(b_off));
    auto* ot_p = reinterpret_cast<uint8_t*>(PyBytes_AS_STRING(b_ot));
    auto* tlo_p = reinterpret_cast<uint64_t*>(PyBytes_AS_STRING(b_tlo));
    auto* thi_p = reinterpret_cast<uint64_t*>(PyBytes_AS_STRING(b_thi));
    auto* box_p = reinterpret_cast<double*>(PyBytes_AS_STRING(b_box));

    size_t cursor = 0;
    off_p[0] = 0;
    for (size_t f = 0; f < specs.size(); ++f) {
        const auto& objs = holder->session.get_obs_frame(specs[f].first, specs[f].second);
        const size_t nf = objs.size();
        std::array<size_t, 7> bcounts{};
        for (size_t i = 0; i < nf; ++i) {
            ++bcounts[std::min<size_t>(static_cast<size_t>(objs[i].type), 6)];
        }
        std::array<size_t, 7> boff{};
        size_t acc = cursor;
        for (size_t b = 0; b < 7; ++b) {
            boff[b] = acc;
            acc += bcounts[b];
        }
        for (size_t i = 0; i < nf; ++i) {
            const auto& o = objs[i];
            const size_t ti = std::min<size_t>(static_cast<size_t>(o.type), 6);
            const size_t pos = boff[ti]++;
            ot_p[pos] = static_cast<uint8_t>(ti);
            if (o.tok_idx >= 0) {
                thi_p[pos] = 0ULL;
                tlo_p[pos] = static_cast<uint64_t>(o.tok_idx);
            } else {
                thi_p[pos] = 1ULL;
                tlo_p[pos] = static_cast<uint64_t>(static_cast<int64_t>(o.track_id));
            }
            double* bp = box_p + pos * 7U;
            bp[0] = o.box.cx;
            bp[1] = o.box.cy;
            bp[2] = o.box.heading;
            bp[3] = o.is_agent ? o.vx : 0.0;
            bp[4] = o.is_agent ? o.vy : 0.0;
            bp[5] = o.box.width;
            bp[6] = o.box.length;
        }
        cursor += nf;
        off_p[f + 1] = static_cast<int32_t>(cursor);
    }

    PyObject* py_m = PyLong_FromSize_t(total_m);
    if (!py_m) {
        Py_DECREF(b_off); Py_DECREF(b_ot); Py_DECREF(b_tlo); Py_DECREF(b_thi); Py_DECREF(b_box);
        return nullptr;
    }
    PyObject* ret = PyTuple_Pack(6, py_m, b_off, b_ot, b_tlo, b_thi, b_box);
    Py_DECREF(py_m); Py_DECREF(b_off); Py_DECREF(b_ot); Py_DECREF(b_tlo); Py_DECREF(b_thi); Py_DECREF(b_box);
    return ret;
}

// Export single observation frame boxes (cx, cy, heading, width, length) as float64[N, 5] PyBytes.
// Preserves exact 7-bucket type sort order matching TrackedObjects.__init__.
PyObject* py_session_export_single_obs_boxes_raw(PyObject* /*self*/, PyObject* args) {
    PyObject* cap = nullptr;
    int frame_kind = 1;
    Py_ssize_t frame_idx = 0;
    if (!PyArg_ParseTuple(args, "Oin", &cap, &frame_kind, &frame_idx)) return nullptr;
    auto* holder = static_cast<SessionHolder*>(PyCapsule_GetPointer(cap, kSessionCapsuleName));
    if (!holder) return nullptr;

    const auto& objs = holder->session.get_obs_frame(
        frame_kind, static_cast<size_t>(std::max<Py_ssize_t>(0, frame_idx)));
    const size_t n = objs.size();
    PyObject* b_box = PyBytes_FromStringAndSize(nullptr, static_cast<Py_ssize_t>(n * 5U * sizeof(double)));
    if (!b_box) return nullptr;
    auto* box_p = reinterpret_cast<double*>(PyBytes_AS_STRING(b_box));

    std::array<size_t, 7> bcounts{};
    for (size_t i = 0; i < n; ++i) {
        ++bcounts[std::min<size_t>(static_cast<size_t>(objs[i].type), 6)];
    }
    std::array<size_t, 7> boff{};
    size_t acc = 0;
    for (size_t b = 0; b < 7; ++b) {
        boff[b] = acc;
        acc += bcounts[b];
    }
    for (size_t i = 0; i < n; ++i) {
        const auto& o = objs[i];
        const size_t ti = std::min<size_t>(static_cast<size_t>(o.type), 6);
        const size_t pos = boff[ti]++;
        double* bp = box_p + pos * 5U;
        bp[0] = o.box.cx;
        bp[1] = o.box.cy;
        bp[2] = o.box.heading;
        bp[3] = o.box.width;
        bp[4] = o.box.length;
    }

    PyObject* py_n = PyLong_FromSize_t(n);
    if (!py_n) { Py_DECREF(b_box); return nullptr; }
    PyObject* ret = PyTuple_Pack(2, py_n, b_box);
    Py_DECREF(py_n);
    Py_DECREF(b_box);
    return ret;
}

PyObject* build_tl_list_from_session(
    SessionHolder* holder,
    size_t iter_idx,
    int64_t ts_us,
    PyObject* cls_tl,
    PyObject* tl_enums) {
    const auto& db = holder->session.db();
    if (iter_idx >= db.traffic_lights.size()) {
        return PyList_New(0);
    }
    const auto& tls = db.traffic_lights[iter_idx];
    const size_t n = tls.size();
    PyObject* out = PyList_New(static_cast<Py_ssize_t>(n));
    if (!out || n == 0) return out;

    PyObject* py_ts = PyLong_FromLongLong(static_cast<long long>(ts_us));
    if (!py_ts) { Py_DECREF(out); return nullptr; }
    auto* tp_tl = reinterpret_cast<PyTypeObject*>(cls_tl);
    const bool fast_dict = (tp_tl->tp_dictoffset != 0);

    for (size_t i = 0; i < n; ++i) {
        const size_t st = std::min<size_t>(static_cast<size_t>(tls[i].status), 3);
        PyObject* py_st = PyTuple_GET_ITEM(tl_enums, static_cast<Py_ssize_t>(st));
        PyObject* py_fid = holder->get_lc_fid(tls[i].lane_connector_fid);
        if (!py_fid) { Py_DECREF(py_ts); Py_DECREF(out); return nullptr; }
        PyObject* o = nullptr;
        if (fast_dict) {
            o = tp_tl->tp_alloc(tp_tl, 0);
            if (!o) { Py_DECREF(py_ts); Py_DECREF(out); return nullptr; }
            PyObject* d = PyObject_GenericGetDict(o, nullptr);
            bool ok = d &&
                PyDict_SetItem(d, g_py_keys.status, py_st) == 0 &&
                PyDict_SetItem(d, g_py_keys.lane_connector_id, py_fid) == 0 &&
                PyDict_SetItem(d, g_py_keys.timestamp, py_ts) == 0;
            Py_XDECREF(d);
            if (!ok) { Py_DECREF(o); Py_DECREF(py_ts); Py_DECREF(out); return nullptr; }
        } else {
            PyObject* tl_args[3] = {py_st, py_fid, py_ts};
            o = PyObject_Vectorcall(cls_tl, tl_args, 3, nullptr);
            if (!o) { Py_DECREF(py_ts); Py_DECREF(out); return nullptr; }
        }
        PyList_SET_ITEM(out, static_cast<Py_ssize_t>(i), o);
    }
    Py_DECREF(py_ts);
    return out;
}

PyObject* py_session_get_traffic_lights_py(PyObject* /*self*/, PyObject* args) {
    PyObject* cap = nullptr;
    Py_ssize_t iter_idx = 0;
    long long ts_us = 0;
    PyObject* cls_tl = nullptr;
    PyObject* tl_enums = nullptr;
    if (!PyArg_ParseTuple(args, "OnLOO", &cap, &iter_idx, &ts_us, &cls_tl, &tl_enums)) return nullptr;

    auto* holder = static_cast<SessionHolder*>(PyCapsule_GetPointer(cap, kSessionCapsuleName));
    if (!holder) return nullptr;
    if (!PyType_Check(cls_tl) || !PyTuple_Check(tl_enums) || PyTuple_GET_SIZE(tl_enums) < 4) {
        PyErr_SetString(PyExc_TypeError, "invalid cls_tl or tl_enums");
        return nullptr;
    }
    g_py_keys.init();
    if (iter_idx < 0) return PyList_New(0);
    return build_tl_list_from_session(holder, static_cast<size_t>(iter_idx), static_cast<int64_t>(ts_us), cls_tl, tl_enums);
}

PyObject* build_ego_state_from_vals(
    int64_t ts_us,
    double rx, double ry, double rh,
    double vx, double vy, double ax, double ay,
    double ang_vel, double ang_acc,
    double steer_ang, double steer_rate,
    PyObject* py_vp,
    double r2c, double length, double width, double height,
    PyObject* py_ego_types) {
    auto* tp_ego = reinterpret_cast<PyTypeObject*>(PyTuple_GET_ITEM(py_ego_types, 0));
    auto* tp_cf = reinterpret_cast<PyTypeObject*>(PyTuple_GET_ITEM(py_ego_types, 1));
    auto* tp_dcs = reinterpret_cast<PyTypeObject*>(PyTuple_GET_ITEM(py_ego_types, 2));
    auto* tp_se2 = reinterpret_cast<PyTypeObject*>(PyTuple_GET_ITEM(py_ego_types, 3));
    auto* tp_vec2 = reinterpret_cast<PyTypeObject*>(PyTuple_GET_ITEM(py_ego_types, 4));
    auto* tp_tp = reinterpret_cast<PyTypeObject*>(PyTuple_GET_ITEM(py_ego_types, 5));

    PyObject* py_ts = PyLong_FromLongLong(static_cast<long long>(ts_us));
    if (!py_ts) return nullptr;

    // Fallback to Python EgoState.build_from_rear_axle if any class lacks __dict__ (future __slots__)
    if (tp_ego->tp_dictoffset == 0 || tp_cf->tp_dictoffset == 0 || tp_dcs->tp_dictoffset == 0) {
        PyObject* py_ra = fast_make_se2(tp_se2, rx, ry, rh);
        PyObject* py_vel = fast_make_vec2(tp_vec2, vx, vy);
        PyObject* py_acc = fast_make_vec2(tp_vec2, ax, ay);
        PyObject* py_tp = fast_make_timepoint(tp_tp, py_ts);
        Py_DECREF(py_ts);
        if (!py_ra || !py_vel || !py_acc || !py_tp) {
            Py_XDECREF(py_ra); Py_XDECREF(py_vel); Py_XDECREF(py_acc); Py_XDECREF(py_tp);
            return nullptr;
        }
        PyObject* fn = PyObject_GetAttrString(reinterpret_cast<PyObject*>(tp_ego), "build_from_rear_axle");
        if (!fn) {
            Py_DECREF(py_ra); Py_DECREF(py_vel); Py_DECREF(py_acc); Py_DECREF(py_tp);
            return nullptr;
        }
        PyObject* p_sa = PyFloat_FromDouble(steer_ang);
        PyObject* p_av = PyFloat_FromDouble(ang_vel);
        PyObject* p_aa = PyFloat_FromDouble(ang_acc);
        PyObject* p_sr = PyFloat_FromDouble(steer_rate);
        PyObject* call_args[10] = {py_ra, py_vel, py_acc, p_sa, py_tp, py_vp, Py_True, p_av, p_aa, p_sr};
        PyObject* res = PyObject_Vectorcall(fn, call_args, 10, nullptr);
        Py_DECREF(fn); Py_DECREF(py_ra); Py_DECREF(py_vel); Py_DECREF(py_acc); Py_DECREF(py_tp);
        Py_XDECREF(p_sa); Py_XDECREF(p_av); Py_XDECREF(p_aa); Py_XDECREF(p_sr);
        return res;
    }

    PyObject* py_ra = fast_make_se2(tp_se2, rx, ry, rh);
    if (!py_ra) { Py_DECREF(py_ts); return nullptr; }
    const double cx = rx + std::cos(rh) * r2c;
    const double cy = ry + std::sin(rh) * r2c;
    PyObject* py_cen = fast_make_se2(tp_se2, cx, cy, rh);
    if (!py_cen) { Py_DECREF(py_ra); Py_DECREF(py_ts); return nullptr; }

    PyObject* py_cf = tp_cf->tp_alloc(tp_cf, 0);
    if (!py_cf) { Py_DECREF(py_cen); Py_DECREF(py_ra); Py_DECREF(py_ts); return nullptr; }
    PyObject* cfd = PyObject_GenericGetDict(py_cf, nullptr);
    bool cf_ok = cfd &&
        PyDict_SetItem(cfd, g_py_keys._center, py_cen) == 0 &&
        set_dict_steal(cfd, g_py_keys._length, PyFloat_FromDouble(length)) &&
        set_dict_steal(cfd, g_py_keys._width, PyFloat_FromDouble(width)) &&
        set_dict_steal(cfd, g_py_keys._height, PyFloat_FromDouble(height)) &&
        PyDict_SetItem(cfd, g_py_keys._vehicle_parameters, py_vp) == 0 &&
        PyDict_SetItem(cfd, g_py_keys._exact_rear_axle, py_ra) == 0;
    Py_XDECREF(cfd);
    Py_DECREF(py_cen);
    Py_DECREF(py_ra);
    if (!cf_ok) { Py_DECREF(py_cf); Py_DECREF(py_ts); return nullptr; }

    PyObject* py_vel = fast_make_vec2(tp_vec2, vx, vy);
    if (!py_vel) { Py_DECREF(py_cf); Py_DECREF(py_ts); return nullptr; }
    PyObject* py_acc = fast_make_vec2(tp_vec2, ax, ay);
    if (!py_acc) { Py_DECREF(py_vel); Py_DECREF(py_cf); Py_DECREF(py_ts); return nullptr; }

    PyObject* py_dcs = tp_dcs->tp_alloc(tp_dcs, 0);
    if (!py_dcs) { Py_DECREF(py_acc); Py_DECREF(py_vel); Py_DECREF(py_cf); Py_DECREF(py_ts); return nullptr; }
    PyObject* dcsd = PyObject_GenericGetDict(py_dcs, nullptr);
    bool dcs_ok = dcsd &&
        set_dict_steal(dcsd, g_py_keys._rear_axle_to_center_dist, PyFloat_FromDouble(r2c)) &&
        set_dict_steal(dcsd, g_py_keys._angular_velocity, PyFloat_FromDouble(ang_vel)) &&
        set_dict_steal(dcsd, g_py_keys._angular_acceleration, PyFloat_FromDouble(ang_acc)) &&
        PyDict_SetItem(dcsd, g_py_keys._rear_axle_velocity_2d, py_vel) == 0 &&
        PyDict_SetItem(dcsd, g_py_keys._rear_axle_acceleration_2d, py_acc) == 0 &&
        set_dict_steal(dcsd, g_py_keys._tire_steering_rate, PyFloat_FromDouble(steer_rate));
    Py_XDECREF(dcsd);
    Py_DECREF(py_acc);
    Py_DECREF(py_vel);
    if (!dcs_ok) { Py_DECREF(py_dcs); Py_DECREF(py_cf); Py_DECREF(py_ts); return nullptr; }

    PyObject* py_tp = fast_make_timepoint(tp_tp, py_ts);
    Py_DECREF(py_ts);
    if (!py_tp) { Py_DECREF(py_dcs); Py_DECREF(py_cf); return nullptr; }

    PyObject* py_ego = tp_ego->tp_alloc(tp_ego, 0);
    if (!py_ego) { Py_DECREF(py_tp); Py_DECREF(py_dcs); Py_DECREF(py_cf); return nullptr; }
    PyObject* egod = PyObject_GenericGetDict(py_ego, nullptr);
    bool ego_ok = egod &&
        PyDict_SetItem(egod, g_py_keys._car_footprint, py_cf) == 0 &&
        PyDict_SetItem(egod, g_py_keys._dynamic_car_state, py_dcs) == 0 &&
        set_dict_steal(egod, g_py_keys._tire_steering_angle, PyFloat_FromDouble(steer_ang)) &&
        PyDict_SetItem(egod, g_py_keys._is_in_auto_mode, Py_True) == 0 &&
        PyDict_SetItem(egod, g_py_keys._time_point, py_tp) == 0;
    Py_XDECREF(egod);
    Py_DECREF(py_tp);
    Py_DECREF(py_dcs);
    Py_DECREF(py_cf);
    if (!ego_ok) { Py_DECREF(py_ego); return nullptr; }
    return py_ego;
}

inline PyObject* build_ego_state_from_sim(
    const SimEgoState& e,
    PyObject* py_vp,
    double r2c, double length, double width, double height,
    PyObject* py_ego_types) {
    return build_ego_state_from_vals(
        e.timestamp_us,
        e.ra_x, e.ra_y, e.heading,
        e.vx, e.vy, e.ax, e.ay,
        e.angular_vel, e.angular_accel,
        e.steer_angle, e.steer_rate,
        py_vp, r2c, length, width, height, py_ego_types);
}

PyObject* py_build_ego_state_fast(PyObject* /*self*/, PyObject* args) {
    PyObject* ego_tup = nullptr;
    PyObject* py_vp = nullptr;
    double r2c = 0.0, length = 0.0, width = 0.0, height = 0.0;
    PyObject* py_ego_types = nullptr;
    if (!PyArg_ParseTuple(args, "OOddddO", &ego_tup, &py_vp, &r2c, &length, &width, &height, &py_ego_types)) {
        return nullptr;
    }
    if (!PyTuple_Check(ego_tup) || PyTuple_GET_SIZE(ego_tup) != 12) {
        PyErr_SetString(PyExc_TypeError, "ego_tup must be a 12-tuple");
        return nullptr;
    }
    if (!PyTuple_Check(py_ego_types) || PyTuple_GET_SIZE(py_ego_types) != 6) {
        PyErr_SetString(PyExc_TypeError, "py_ego_types must be a 6-tuple");
        return nullptr;
    }
    g_py_keys.init();
    const int64_t ts_us = static_cast<int64_t>(PyLong_AsLongLong(PyTuple_GET_ITEM(ego_tup, 0)));
    const double rx = PyFloat_AsDouble(PyTuple_GET_ITEM(ego_tup, 1));
    const double ry = PyFloat_AsDouble(PyTuple_GET_ITEM(ego_tup, 2));
    const double rh = PyFloat_AsDouble(PyTuple_GET_ITEM(ego_tup, 3));
    const double vx = PyFloat_AsDouble(PyTuple_GET_ITEM(ego_tup, 4));
    const double vy = PyFloat_AsDouble(PyTuple_GET_ITEM(ego_tup, 5));
    const double ax = PyFloat_AsDouble(PyTuple_GET_ITEM(ego_tup, 6));
    const double ay = PyFloat_AsDouble(PyTuple_GET_ITEM(ego_tup, 7));
    const double av = PyFloat_AsDouble(PyTuple_GET_ITEM(ego_tup, 8));
    const double aa = PyFloat_AsDouble(PyTuple_GET_ITEM(ego_tup, 9));
    const double sa = PyFloat_AsDouble(PyTuple_GET_ITEM(ego_tup, 10));
    const double sr = PyFloat_AsDouble(PyTuple_GET_ITEM(ego_tup, 11));
    if (PyErr_Occurred()) return nullptr;
    return build_ego_state_from_vals(
        ts_us, rx, ry, rh, vx, vy, ax, ay, av, aa, sa, sr,
        py_vp, r2c, length, width, height, py_ego_types);
}

// Build initial ego0 + kept past_ego EgoStates directly from C++ SimEgoStates (zero 12-tuple roundtrip!).
PyObject* py_session_init_ego_states(PyObject* /*self*/, PyObject* args) {
    PyObject* cap = nullptr;
    PyObject* py_vp = nullptr;
    double r2c = 0.0, length = 0.0, width = 0.0, height = 0.0;
    PyObject* py_ego_types = nullptr;
    Py_ssize_t past_start = 0;
    if (!PyArg_ParseTuple(args, "OOddddO|n", &cap, &py_vp, &r2c, &length, &width, &height, &py_ego_types, &past_start)) {
        return nullptr;
    }
    auto* holder = static_cast<SessionHolder*>(PyCapsule_GetPointer(cap, kSessionCapsuleName));
    if (!holder) return nullptr;
    if (!PyTuple_Check(py_ego_types) || PyTuple_GET_SIZE(py_ego_types) != 6) {
        PyErr_SetString(PyExc_TypeError, "py_ego_types must be a 6-tuple");
        return nullptr;
    }
    g_py_keys.init();

    const auto& sess = holder->session;
    const auto& pego = sess.past_ego();
    const size_t start = static_cast<size_t>(std::max<Py_ssize_t>(0, past_start));
    const size_t n_keep = (start < pego.size()) ? (pego.size() - start) : 0;

    PyObject* py_past = PyList_New(static_cast<Py_ssize_t>(n_keep));
    if (!py_past) return nullptr;
    for (size_t i = 0; i < n_keep; ++i) {
        PyObject* eobj = build_ego_state_from_sim(pego[start + i], py_vp, r2c, length, width, height, py_ego_types);
        if (!eobj) { Py_DECREF(py_past); return nullptr; }
        PyList_SET_ITEM(py_past, static_cast<Py_ssize_t>(i), eobj);
    }
    PyObject* py_ego0 = build_ego_state_from_sim(sess.current_ego(), py_vp, r2c, length, width, height, py_ego_types);
    if (!py_ego0) { Py_DECREF(py_past); return nullptr; }

    PyObject* ret = PyTuple_Pack(2, py_ego0, py_past);
    Py_DECREF(py_ego0);
    Py_DECREF(py_past);
    return ret;
}

bool parse_step_args_tuple(PyObject* step_tup, std::vector<PlannedTrajSample>& traj) {
    if (!PyTuple_Check(step_tup)) {
        PyErr_SetString(PyExc_TypeError, "step_args must be a 3- or 4-tuple");
        return false;
    }
    const Py_ssize_t sz = PyTuple_GET_SIZE(step_tup);
    if (sz != 3 && sz != 4) {
        PyErr_SetString(PyExc_TypeError, "step_args must be a 3- or 4-tuple");
        return false;
    }
    PyObject* o_c = (sz == 4) ? PyTuple_GET_ITEM(step_tup, 3) : nullptr;
    return parse_traj_buffers(
        PyTuple_GET_ITEM(step_tup, 0), PyTuple_GET_ITEM(step_tup, 1), PyTuple_GET_ITEM(step_tup, 2), o_c, traj);
}

// Fused GIL-free step + direct C EgoState & TrafficLightStatusData construction (eliminates tuple roundtrip).
PyObject* py_session_step_build_fast(PyObject* /*self*/, PyObject* args) {
    PyObject* cap = nullptr;
    PyObject* step_tup = nullptr;
    PyObject* py_vp = nullptr;
    double r2c = 0.0, length = 0.0, width = 0.0, height = 0.0;
    PyObject* py_ego_types = nullptr;
    PyObject* cls_tl = nullptr;
    PyObject* tl_enums = nullptr;
    if (!PyArg_ParseTuple(
            args, "OOOddddOOO",
            &cap, &step_tup, &py_vp, &r2c, &length, &width, &height,
            &py_ego_types, &cls_tl, &tl_enums)) {
        return nullptr;
    }
    auto* holder = static_cast<SessionHolder*>(PyCapsule_GetPointer(cap, kSessionCapsuleName));
    if (!holder) return nullptr;
    if (!PyTuple_Check(py_ego_types) || PyTuple_GET_SIZE(py_ego_types) != 6 ||
        !PyType_Check(cls_tl) || !PyTuple_Check(tl_enums) || PyTuple_GET_SIZE(tl_enums) < 4) {
        PyErr_SetString(PyExc_TypeError, "invalid type tuples for session_step_build_fast");
        return nullptr;
    }
    std::vector<PlannedTrajSample> traj;
    if (!parse_step_args_tuple(step_tup, traj)) return nullptr;
    g_py_keys.init();

    bool still_running = false;
    Py_BEGIN_ALLOW_THREADS
    still_running = holder->session.step(traj);
    Py_END_ALLOW_THREADS

    if (!still_running) {
        if (!holder->session.error().empty()) {
            PyErr_SetString(PyExc_ValueError, holder->session.error().c_str());
            return nullptr;
        }
        PyObject* ret = Py_BuildValue(
            "(OnLOO)",
            Py_False,
            static_cast<Py_ssize_t>(holder->session.current_iter()),
            0LL,
            Py_None,
            Py_None);
        return ret;
    }
    const size_t next_iter = holder->session.current_iter();
    const SimEgoState& ne = holder->session.current_ego();
    PyObject* py_ego = build_ego_state_from_sim(ne, py_vp, r2c, length, width, height, py_ego_types);
    if (!py_ego) return nullptr;
    PyObject* py_tl = build_tl_list_from_session(holder, next_iter, ne.timestamp_us, cls_tl, tl_enums);
    if (!py_tl) { Py_DECREF(py_ego); return nullptr; }
    PyObject* ret = Py_BuildValue(
        "(OnLOO)",
        Py_True,
        static_cast<Py_ssize_t>(next_iter),
        static_cast<long long>(ne.timestamp_us),
        py_ego,
        py_tl);
    Py_DECREF(py_ego);
    Py_DECREF(py_tl);
    return ret;
}

// Fused parallel C++20 wave step + direct C EgoState & TrafficLightStatusData construction for batched GPU planners.
PyObject* py_session_batch_step_build_fast(PyObject* /*self*/, PyObject* args) {
    PyObject* items = nullptr;
    int num_threads = 8;
    PyObject* py_ego_types = nullptr;
    PyObject* cls_tl = nullptr;
    PyObject* tl_enums = nullptr;
    if (!PyArg_ParseTuple(args, "OiOOO", &items, &num_threads, &py_ego_types, &cls_tl, &tl_enums)) {
        return nullptr;
    }
    if (!PyList_Check(items) || !PyTuple_Check(py_ego_types) || PyTuple_GET_SIZE(py_ego_types) != 6 ||
        !PyType_Check(cls_tl) || !PyTuple_Check(tl_enums) || PyTuple_GET_SIZE(tl_enums) < 4) {
        PyErr_SetString(PyExc_TypeError, "invalid arguments for session_batch_step_build_fast");
        return nullptr;
    }
    g_py_keys.init();
    const Py_ssize_t n = PyList_GET_SIZE(items);
    if (n == 0) return PyList_New(0);

    struct BatchStepItem {
        SessionHolder* holder = nullptr;
        PyObject* vp = nullptr;
        double r2c = 0.0, length = 0.0, width = 0.0, height = 0.0;
    };
    std::vector<BatchStepItem> meta(static_cast<size_t>(n));
    std::unordered_set<SessionHolder*> seen_holders;
    seen_holders.reserve(static_cast<size_t>(n));
    std::vector<std::vector<PlannedTrajSample>> trajs(static_cast<size_t>(n));

    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* tup = PyList_GET_ITEM(items, i);
        if (!PyTuple_Check(tup) || PyTuple_GET_SIZE(tup) != 7) {
            PyErr_SetString(PyExc_TypeError, "each item must be a 7-tuple (cap, step_args, vp, r2c, l, w, h)");
            return nullptr;
        }
        auto* h = static_cast<SessionHolder*>(PyCapsule_GetPointer(PyTuple_GET_ITEM(tup, 0), kSessionCapsuleName));
        if (!h) return nullptr;
        if (!seen_holders.insert(h).second) {
            PyErr_SetString(PyExc_ValueError, "duplicate session capsule in session_batch_step_build_fast");
            return nullptr;
        }
        if (!parse_step_args_tuple(PyTuple_GET_ITEM(tup, 1), trajs[static_cast<size_t>(i)])) return nullptr;
        auto& m = meta[static_cast<size_t>(i)];
        m.holder = h;
        m.vp = PyTuple_GET_ITEM(tup, 2);
        m.r2c = PyFloat_AsDouble(PyTuple_GET_ITEM(tup, 3));
        m.length = PyFloat_AsDouble(PyTuple_GET_ITEM(tup, 4));
        m.width = PyFloat_AsDouble(PyTuple_GET_ITEM(tup, 5));
        m.height = PyFloat_AsDouble(PyTuple_GET_ITEM(tup, 6));
        if (PyErr_Occurred()) return nullptr;
    }

    std::vector<uint8_t> running(static_cast<size_t>(n), 0);
    Py_BEGIN_ALLOW_THREADS
    const int n_th = std::max(1, std::min<int>(num_threads, static_cast<int>(n)));
    if (n_th <= 1 || n <= 2) {
        for (size_t i = 0; i < static_cast<size_t>(n); ++i) {
            running[i] = meta[i].holder->session.step(trajs[i]) ? 1 : 0;
        }
    } else {
        std::atomic<size_t> next_idx{0};
        std::vector<std::thread> workers;
        workers.reserve(static_cast<size_t>(n_th));
        for (int t = 0; t < n_th; ++t) {
            workers.emplace_back([&]() {
                while (true) {
                    const size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                    if (i >= static_cast<size_t>(n)) break;
                    running[i] = meta[i].holder->session.step(trajs[i]) ? 1 : 0;
                }
            });
        }
        for (auto& w : workers) w.join();
    }
    Py_END_ALLOW_THREADS

    for (Py_ssize_t i = 0; i < n; ++i) {
        const auto& m = meta[static_cast<size_t>(i)];
        if (running[static_cast<size_t>(i)] == 0 && !m.holder->session.error().empty()) {
            PyErr_SetString(PyExc_ValueError, m.holder->session.error().c_str());
            return nullptr;
        }
    }

    PyObject* out = PyList_New(n);
    if (!out) return nullptr;
    for (Py_ssize_t i = 0; i < n; ++i) {
        const auto& m = meta[static_cast<size_t>(i)];
        if (running[static_cast<size_t>(i)] == 0) {
            PyObject* tup = Py_BuildValue(
                "(OnLOO)",
                Py_False,
                static_cast<Py_ssize_t>(m.holder->session.current_iter()),
                0LL,
                Py_None,
                Py_None);
            if (!tup) { Py_DECREF(out); return nullptr; }
            PyList_SET_ITEM(out, i, tup);
        } else {
            const size_t next_iter = m.holder->session.current_iter();
            const SimEgoState& ne = m.holder->session.current_ego();
            PyObject* py_ego = build_ego_state_from_sim(ne, m.vp, m.r2c, m.length, m.width, m.height, py_ego_types);
            if (!py_ego) { Py_DECREF(out); return nullptr; }
            PyObject* py_tl = build_tl_list_from_session(m.holder, next_iter, ne.timestamp_us, cls_tl, tl_enums);
            if (!py_tl) { Py_DECREF(py_ego); Py_DECREF(out); return nullptr; }
            PyObject* tup = Py_BuildValue(
                "(OnLOO)",
                Py_True,
                static_cast<Py_ssize_t>(next_iter),
                static_cast<long long>(ne.timestamp_us),
                py_ego,
                py_tl);
            Py_DECREF(py_ego);
            Py_DECREF(py_tl);
            if (!tup) { Py_DECREF(out); return nullptr; }
            PyList_SET_ITEM(out, i, tup);
        }
    }
    return out;
}

// Compact binary serialization of ScenarioMetricsOutput for zero-overhead IPC across forked workers.
void serialize_metrics_output(const ScenarioMetricsOutput& mo, std::string& buf) {
    auto write_pod = [&](const auto& v) {
        const char* p = reinterpret_cast<const char*>(&v);
        buf.append(p, sizeof(v));
    };
    auto write_str = [&](const std::string& s) {
        const uint32_t len = static_cast<uint32_t>(s.size());
        write_pod(len);
        if (len > 0) buf.append(s.data(), len);
    };
    const uint8_t ok_b = mo.ok ? 1 : 0;
    write_pod(ok_b);
    const int32_t ni = static_cast<int32_t>(mo.n_iters);
    write_pod(ni);
    write_pod(mo.elapsed_s);
    write_str(mo.error);
    const uint32_t n_recs = static_cast<uint32_t>(mo.records.size());
    write_pod(n_recs);
    for (const auto& rec : mo.records) {
        write_str(rec.metric_computator);
        write_str(rec.name);
        write_str(rec.metric_category);
        const uint8_t hs = rec.has_score ? 1 : 0;
        write_pod(hs);
        if (rec.has_score) write_pod(rec.metric_score);
        const uint8_t hsu = rec.has_score_unit ? 1 : 0;
        write_pod(hsu);
        if (rec.has_score_unit) write_str(rec.metric_score_unit);
        const uint32_t ns = static_cast<uint32_t>(rec.stats.size());
        write_pod(ns);
        for (const auto& se : rec.stats) {
            write_str(se.name);
            write_str(se.unit);
            const uint8_t kd = static_cast<uint8_t>(se.kind);
            const uint8_t vt = static_cast<uint8_t>(se.val_type);
            write_pod(kd);
            write_pod(vt);
            if (se.val_type == StatValType::FLOAT) write_pod(se.fval);
            else if (se.val_type == StatValType::INT) write_pod(se.ival);
            else {
                const uint8_t bv = se.bval ? 1 : 0;
                write_pod(bv);
            }
        }
        const uint8_t hts = rec.has_ts ? 1 : 0;
        write_pod(hts);
        if (rec.has_ts) {
            write_str(rec.ts_unit);
            const uint32_t nt = static_cast<uint32_t>(rec.ts_timestamps.size());
            write_pod(nt);
            if (nt > 0) {
                buf.append(reinterpret_cast<const char*>(rec.ts_timestamps.data()), nt * sizeof(int64_t));
                buf.append(reinterpret_cast<const char*>(rec.ts_values.data()), nt * sizeof(double));
            }
        }
    }
}

bool deserialize_metrics_output(const char* data, size_t len, ScenarioMetricsOutput& mo) {
    size_t pos = 0;
    auto read_pod = [&](auto& v) -> bool {
        if (pos + sizeof(v) > len) return false;
        std::memcpy(&v, data + pos, sizeof(v));
        pos += sizeof(v);
        return true;
    };
    auto read_str = [&](std::string& s) -> bool {
        uint32_t sl = 0;
        if (!read_pod(sl) || pos + sl > len) return false;
        s.assign(data + pos, sl);
        pos += sl;
        return true;
    };
    uint8_t ok_b = 0;
    int32_t ni = 0;
    if (!read_pod(ok_b) || !read_pod(ni) || !read_pod(mo.elapsed_s) || !read_str(mo.error)) return false;
    mo.ok = (ok_b != 0);
    mo.n_iters = static_cast<int>(ni);
    uint32_t n_recs = 0;
    if (!read_pod(n_recs)) return false;
    // Each MetricRecord needs at least 19 bytes (3 str len + has_score + has_score_unit + ns + has_ts)
    if (static_cast<size_t>(n_recs) > (len - pos) / 19U) return false;
    mo.records.resize(n_recs);
    for (uint32_t r = 0; r < n_recs; ++r) {
        auto& rec = mo.records[r];
        if (!read_str(rec.metric_computator) || !read_str(rec.name) || !read_str(rec.metric_category)) return false;
        uint8_t hs = 0;
        if (!read_pod(hs)) return false;
        rec.has_score = (hs != 0);
        if (rec.has_score && !read_pod(rec.metric_score)) return false;
        uint8_t hsu = 0;
        if (!read_pod(hsu)) return false;
        rec.has_score_unit = (hsu != 0);
        if (rec.has_score_unit && !read_str(rec.metric_score_unit)) return false;
        uint32_t ns = 0;
        if (!read_pod(ns)) return false;
        // Each StatEntry needs at least 11 bytes (2 str len + kind + val_type + >=1 byte value)
        if (static_cast<size_t>(ns) > (len - pos) / 11U) return false;
        rec.stats.resize(ns);
        for (uint32_t s = 0; s < ns; ++s) {
            auto& se = rec.stats[s];
            uint8_t kd = 0, vt = 0;
            if (!read_str(se.name) || !read_str(se.unit) || !read_pod(kd) || !read_pod(vt)) return false;
            if (kd > static_cast<uint8_t>(StatKind::RATIO) || vt > static_cast<uint8_t>(StatValType::BOOL)) return false;
            se.kind = static_cast<StatKind>(kd);
            se.val_type = static_cast<StatValType>(vt);
            if (se.val_type == StatValType::FLOAT) {
                if (!read_pod(se.fval)) return false;
            } else if (se.val_type == StatValType::INT) {
                if (!read_pod(se.ival)) return false;
            } else {
                uint8_t bv = 0;
                if (!read_pod(bv)) return false;
                se.bval = (bv != 0);
            }
        }
        uint8_t hts = 0;
        if (!read_pod(hts)) return false;
        rec.has_ts = (hts != 0);
        if (rec.has_ts) {
            uint32_t nt = 0;
            if (!read_str(rec.ts_unit) || !read_pod(nt)) return false;
            if (static_cast<size_t>(nt) > (len - pos) / (sizeof(int64_t) + sizeof(double))) return false;
            const size_t ts_bytes = static_cast<size_t>(nt) * sizeof(int64_t);
            const size_t val_bytes = static_cast<size_t>(nt) * sizeof(double);
            rec.ts_timestamps.resize(nt);
            rec.ts_values.resize(nt);
            if (nt > 0) {
                std::memcpy(rec.ts_timestamps.data(), data + pos, ts_bytes);
                pos += ts_bytes;
                std::memcpy(rec.ts_values.data(), data + pos, val_bytes);
                pos += val_bytes;
            }
        }
    }
    return pos == len;
}

// Compute all benchmark metrics for a finished NativeSimSession (GIL released!) and return compact bytes blob.
PyObject* py_session_compute_metrics_blob(PyObject* /*self*/, PyObject* args) {
    PyObject* cap = nullptr;
    PyObject* metrics_dict = nullptr;
    if (!PyArg_ParseTuple(args, "OO", &cap, &metrics_dict)) return nullptr;

    auto* holder = static_cast<SessionHolder*>(PyCapsule_GetPointer(cap, kSessionCapsuleName));
    if (!holder) return nullptr;

    MetricsSpec mspec{};
    if (!parse_metrics_spec(metrics_dict, mspec)) return nullptr;

    std::string blob;
    Py_BEGIN_ALLOW_THREADS
    ScenarioMetricsOutput mo = compute_scenario_metrics(
        holder->session.spec(), mspec, holder->session.map(), holder->session.db(), holder->session.result());
    blob.reserve(8192);
    serialize_metrics_output(mo, blob);
    Py_END_ALLOW_THREADS

    return PyBytes_FromStringAndSize(blob.data(), static_cast<Py_ssize_t>(blob.size()));
}

// Pack a list of metric blobs (from in-process or forked workers) into exact columnar PyArrow dicts or per-scenario records.
PyObject* py_pack_metric_blobs_to_py(PyObject* /*self*/, PyObject* args) {
    PyObject* meta_list = nullptr;  // list of (log_name, scenario_name, scenario_type, planner_name)
    PyObject* blob_list = nullptr;  // list of bytes (or None)
    int columnar_handoff = 1;
    if (!PyArg_ParseTuple(args, "OO|p", &meta_list, &blob_list, &columnar_handoff)) return nullptr;
    if (!PyList_Check(meta_list) || !PyList_Check(blob_list)) {
        PyErr_SetString(PyExc_TypeError, "meta_list and blob_list must be lists");
        return nullptr;
    }
    const Py_ssize_t n = PyList_GET_SIZE(meta_list);
    if (PyList_GET_SIZE(blob_list) != n) {
        PyErr_SetString(PyExc_ValueError, "meta_list and blob_list length mismatch");
        return nullptr;
    }

    std::vector<ScenarioSpec> specs(static_cast<size_t>(n));
    std::vector<ScenarioMetricsOutput> outputs(static_cast<size_t>(n));
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* mt = PyList_GET_ITEM(meta_list, i);
        if (!PyTuple_Check(mt) || PyTuple_GET_SIZE(mt) != 4) {
            PyErr_SetString(PyExc_TypeError, "each meta entry must be a 4-tuple");
            return nullptr;
        }
        const char* s0 = PyUnicode_AsUTF8(PyTuple_GET_ITEM(mt, 0));
        const char* s1 = PyUnicode_AsUTF8(PyTuple_GET_ITEM(mt, 1));
        const char* s2 = PyUnicode_AsUTF8(PyTuple_GET_ITEM(mt, 2));
        const char* s3 = PyUnicode_AsUTF8(PyTuple_GET_ITEM(mt, 3));
        if (!s0 || !s1 || !s2 || !s3) return nullptr;
        specs[static_cast<size_t>(i)].log_name = s0;
        specs[static_cast<size_t>(i)].scenario_name = s1;
        specs[static_cast<size_t>(i)].scenario_type = s2;
        specs[static_cast<size_t>(i)].planner_name = s3;

        PyObject* b = PyList_GET_ITEM(blob_list, i);
        if (b && b != Py_None) {
            if (!PyBytes_Check(b)) {
                PyErr_SetString(PyExc_TypeError, "each blob must be bytes or None");
                return nullptr;
            }
            const char* raw = PyBytes_AS_STRING(b);
            const Py_ssize_t rlen = PyBytes_GET_SIZE(b);
            if (!deserialize_metrics_output(raw, static_cast<size_t>(rlen), outputs[static_cast<size_t>(i)])) {
                PyErr_SetString(PyExc_ValueError, "corrupted metrics blob");
                return nullptr;
            }
        }
    }

    PyObject* py_groups = Py_None;
    PyObject* py_per_scen = Py_None;
    pack_outputs_to_py(specs, outputs, columnar_handoff, py_groups, py_per_scen);
    if (columnar_handoff) return py_groups;
    return py_per_scen;
}

PyMethodDef kMethods[] = {
    {"test_pyrandom", py_test_pyrandom, METH_VARARGS, "Verify bit-exact CPython MT19937 RNG parity."},
    {"benchmark_load", py_benchmark_load, METH_VARARGS, "Benchmark parallel NativeMap and NativeDb loading."},
    {"run_sims_summary", py_run_sims_summary, METH_VARARGS, "Run parallel C++20 simulations and return trajectory summaries."},
    {"run_batch_sim_and_metrics", py_run_batch_sim_and_metrics, METH_VARARGS, "Run parallel C++20 simulations and all benchmark metrics."},
    {"trace_sim", py_trace_sim, METH_VARARGS, "Return full per-step ego trajectory for a single scenario."},
    {"preload_native_resources", py_preload_native_resources, METH_VARARGS, "Preload NativeMaps and BaseScenarioDbData in parallel C++20 threads."},
    {"create_sim_session", py_create_sim_session, METH_VARARGS, "Create and initialize an interactive C++20 NativeSimSession."},
    {"session_step_arrays", py_session_step_arrays, METH_VARARGS, "Step a NativeSimSession using contiguous trajectory arrays (GIL-free)."},
    {"session_batch_step_arrays", py_session_batch_step_arrays, METH_VARARGS, "Step a batch of NativeSimSessions in parallel C++20 threads (GIL-free)."},
    {"session_get_traffic_lights", py_session_get_traffic_lights, METH_VARARGS, "Get traffic light statuses for an iteration in a NativeSimSession."},
    {"session_get_traffic_lights_py", py_session_get_traffic_lights_py, METH_VARARGS, "Construct List[TrafficLightStatusData] directly in C for an iteration."},
    {"build_ego_state_fast", py_build_ego_state_fast, METH_VARARGS, "Construct authentic EgoState directly in C from a 12-tuple."},
    {"session_init_ego_states", py_session_init_ego_states, METH_VARARGS, "Construct ego0 and past_ego EgoStates directly from a NativeSimSession."},
    {"session_step_build_fast", py_session_step_build_fast, METH_VARARGS, "Fused GIL-free step + direct C EgoState and traffic light list builder."},
    {"session_batch_step_build_fast", py_session_batch_step_build_fast, METH_VARARGS, "Fused parallel C++20 wave step + direct C EgoState and traffic light builders."},
    {"session_materialize_obs", py_session_materialize_obs, METH_VARARGS, "Materialize TrackedObjects directly in C from a NativeSimSession frame."},
    {"session_export_obs_frames_raw", py_session_export_obs_frames_raw, METH_VARARGS, "Export raw multi-frame observation buffers as compact C-contiguous bytes."},
    {"session_export_single_obs_boxes_raw", py_session_export_single_obs_boxes_raw, METH_VARARGS, "Export single-frame observation (cx,cy,h,w,l) boxes as float64 bytes."},
    {"session_compute_metrics_blob", py_session_compute_metrics_blob, METH_VARARGS, "Compute all benchmark metrics for a finished NativeSimSession (GIL-free)."},
    {"pack_metric_blobs_to_py", py_pack_metric_blobs_to_py, METH_VARARGS, "Pack serialized metric blobs into PyArrow columnar dicts or per-scenario records."},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef kModuleDef = {
    PyModuleDef_HEAD_INIT,
    "_fast_interplan_cpp",
    "C++20 native simulation and evaluation engine for interPlanX.",
    -1,
    kMethods,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
};

}  // namespace

extern "C" __attribute__((visibility("default"))) PyObject* PyInit__fast_interplan_cpp(void) {
    return PyModule_Create(&kModuleDef);
}
