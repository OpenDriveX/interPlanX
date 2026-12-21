// CPython C-API module for interplan._fast_interplan_cpp.
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <atomic>
#include <chrono>
#include <string>
#include <thread>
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
        PyObject* tup = PyList_GET_ITEM(req_list, i);
        if (!PyTuple_Check(tup) || PyTuple_GET_SIZE(tup) != 6) {
            PyErr_SetString(PyExc_TypeError, "each base_db_req must be a 6-tuple");
            return false;
        }
        BaseScenarioRequest r{};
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
        if (PyErr_Occurred()) return false;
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

// Parse Python list of scenario spec dicts into ScenarioSpec vector.
bool parse_scenario_specs(PyObject* list_obj, std::vector<ScenarioSpec>& out) {
    if (!PyList_Check(list_obj)) {
        PyErr_SetString(PyExc_TypeError, "scenario_specs must be a list");
        return false;
    }

    const Py_ssize_t n = PyList_GET_SIZE(list_obj);
    out.resize(static_cast<size_t>(n));
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* d = PyList_GET_ITEM(list_obj, i);
        if (!PyDict_Check(d)) {
            PyErr_SetString(PyExc_TypeError, "each scenario_spec must be a dict");
            return false;
        }
        auto& s = out[static_cast<size_t>(i)];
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

        if (PyObject* pts = PyDict_GetItemString(d, "roadblock_spawn_pts"); pts && PyList_Check(pts)) {
            for (Py_ssize_t k = 0; k < PyList_GET_SIZE(pts); ++k) {
                PyObject* p = PyList_GET_ITEM(pts, k);
                s.roadblock_spawn_pts.push_back({PyFloat_AsDouble(PySequence_Fast_GET_ITEM(p, 0)),
                                                 PyFloat_AsDouble(PySequence_Fast_GET_ITEM(p, 1))});
            }
        }
        if (PyObject* ea = PyDict_GetItemString(d, "extra_agents"); ea && PyList_Check(ea)) {
            for (Py_ssize_t k = 0; k < PyList_GET_SIZE(ea); ++k) {
                PyObject* p = PyList_GET_ITEM(ea, k);
                ExtraAgentSpec e{};
                e.x = PyFloat_AsDouble(PyTuple_GetItem(p, 0));
                e.y = PyFloat_AsDouble(PyTuple_GetItem(p, 1));
                e.speed = PyFloat_AsDouble(PyTuple_GetItem(p, 2));
                e.snap = PyObject_IsTrue(PyTuple_GetItem(p, 3)) != 0;
                e.behavior = static_cast<AgentBehavior>(PyLong_AsLong(PyTuple_GetItem(p, 4)));
                s.extra_agents.push_back(e);
            }
        }
        if (PyObject* sv = PyDict_GetItemString(d, "stopped_vehicles"); sv && PyList_Check(sv)) {
            for (Py_ssize_t k = 0; k < PyList_GET_SIZE(sv); ++k) {
                PyObject* p = PyList_GET_ITEM(sv, k);
                s.stopped_vehicles.push_back({PyFloat_AsDouble(PyTuple_GetItem(p, 0)),
                                              PyFloat_AsDouble(PyTuple_GetItem(p, 1)),
                                              PyFloat_AsDouble(PyTuple_GetItem(p, 2))});
            }
        }
        if (PyObject* sb = PyDict_GetItemString(d, "stopped_buses"); sb && PyList_Check(sb)) {
            for (Py_ssize_t k = 0; k < PyList_GET_SIZE(sb); ++k) {
                PyObject* p = PyList_GET_ITEM(sb, k);
                s.stopped_buses.push_back({PyFloat_AsDouble(PyTuple_GetItem(p, 0)),
                                           PyFloat_AsDouble(PyTuple_GetItem(p, 1)),
                                           PyFloat_AsDouble(PyTuple_GetItem(p, 2))});
            }
        }
        if (PyObject* peds = PyDict_GetItemString(d, "pedestrians"); peds && PyList_Check(peds)) {
            for (Py_ssize_t k = 0; k < PyList_GET_SIZE(peds); ++k) {
                PyObject* p = PyList_GET_ITEM(peds, k);
                PedSpec ps{};
                ps.x0 = PyFloat_AsDouble(PyTuple_GetItem(p, 0));
                ps.y0 = PyFloat_AsDouble(PyTuple_GetItem(p, 1));
                ps.x1 = PyFloat_AsDouble(PyTuple_GetItem(p, 2));
                ps.y1 = PyFloat_AsDouble(PyTuple_GetItem(p, 3));
                ps.iter_to_activate = static_cast<int>(PyLong_AsLong(PyTuple_GetItem(p, 4)));
                s.pedestrians.push_back(ps);
            }
        }
        if (PyObject* cs = PyDict_GetItemString(d, "cones"); cs && PyList_Check(cs)) {
            for (Py_ssize_t k = 0; k < PyList_GET_SIZE(cs); ++k) {
                PyObject* p = PyList_GET_ITEM(cs, k);
                s.cones.push_back({PyFloat_AsDouble(PyTuple_GetItem(p, 0)),
                                   PyFloat_AsDouble(PyTuple_GetItem(p, 1)),
                                   PyFloat_AsDouble(PyTuple_GetItem(p, 2))});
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
        if (PyErr_Occurred()) return false;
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
            auto ts0 = std::chrono::steady_clock::now();
            if (sp.map_idx < 0 || static_cast<size_t>(sp.map_idx) >= maps.size() || !maps[static_cast<size_t>(sp.map_idx)]) {
                outputs[idx].ok = false;
                outputs[idx].error = "map failed to load";
                continue;
            }
            if (sp.base_db_idx < 0 || static_cast<size_t>(sp.base_db_idx) >= dbs.size()) {
                outputs[idx].ok = false;
                outputs[idx].error = "base db missing";
                continue;
            }
            const auto& map_ref = *maps[static_cast<size_t>(sp.map_idx)];
            const auto& db_ref = dbs[static_cast<size_t>(sp.base_db_idx)];
            SimResult sim = simulate_scenario(sp, map_ref, db_ref);
            ScenarioMetricsOutput mo = compute_scenario_metrics(sp, mspecs[idx], map_ref, db_ref, sim);
            auto ts1 = std::chrono::steady_clock::now();
            mo.elapsed_s = std::chrono::duration<double>(ts1 - ts0).count();
            outputs[idx] = std::move(mo);
            // sim is destroyed immediately here so peak RSS stays minimal!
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

    // Build reports list: [(ok, err_str, elapsed_s, n_iters), ...]
    const size_t n_sc = specs.size();
    PyObject* py_reports = PyList_New(static_cast<Py_ssize_t>(n_sc));
    for (size_t i = 0; i < n_sc; ++i) {
        const auto& mo = outputs[i];
        PyList_SET_ITEM(py_reports, static_cast<Py_ssize_t>(i),
                        Py_BuildValue("(Osdi)", mo.ok ? Py_True : Py_False, mo.error.c_str(), mo.elapsed_s, mo.n_iters));
    }

    PyObject* py_groups = Py_None;
    PyObject* py_per_scen = Py_None;

    if (columnar_handoff) {
        // Group records across all scenarios by metric name in deterministic scenario order 0..N-1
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

        // Intern repeated Python unicode strings once across all groups & scenarios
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

        py_groups = PyDict_New();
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

            // Discover ordered union of stat names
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

            // Allocate flat C buffers for zero-copy Arrow ListArray construction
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
            PyDict_SetItemString(py_groups, group_names[gi].c_str(), gdict);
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
        // Non-handoff path: exact per-scenario List[Dict] matching construct_dataframe() for .pickle.temp files
        py_per_scen = PyList_New(static_cast<Py_ssize_t>(n_sc));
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
            PyList_SET_ITEM(py_per_scen, static_cast<Py_ssize_t>(i), recs_list);
        }
    }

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

PyMethodDef kMethods[] = {
    {"test_pyrandom", py_test_pyrandom, METH_VARARGS, "Verify bit-exact CPython MT19937 RNG parity."},
    {"benchmark_load", py_benchmark_load, METH_VARARGS, "Benchmark parallel NativeMap and NativeDb loading."},
    {"run_sims_summary", py_run_sims_summary, METH_VARARGS, "Run parallel C++20 simulations and return trajectory summaries."},
    {"run_batch_sim_and_metrics", py_run_batch_sim_and_metrics, METH_VARARGS, "Run parallel C++20 simulations and all benchmark metrics."},
    {"trace_sim", py_trace_sim, METH_VARARGS, "Return full per-step ego trajectory for a single scenario."},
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
