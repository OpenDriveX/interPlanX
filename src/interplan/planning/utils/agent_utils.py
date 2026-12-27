import math
import warnings
from typing import List, Tuple

import numpy as np
from nuplan._fast.config import is_exact_math_mode, is_fast_enabled
from nuplan._fast.geometry_cpp import get_fast_sim_cpp_geos
from nuplan._fast.occupancy import (
    fast_flat_buffer_linestring,
    fast_square_buffer_linestring,
    fast_union_pair,
)
from nuplan.common.actor_state.agent import Agent
from nuplan.common.actor_state.state_representation import ProgressStateSE2, StateSE2
from nuplan.common.geometry.transform import rotate_angle
from nuplan.planning.simulation.observation.idm.utils import path_to_linestring
from nuplan.planning.simulation.path.utils import convert_se2_path_to_progress_path
from shapely.geometry import Polygon
from shapely.geometry.base import CAP_STYLE
from shapely.ops import unary_union

warnings.filterwarnings("ignore", message="(.|\n)*invalid value encountered in line_locate_point")

_SQRT2 = math.sqrt(2.0)


def _constant_velocity_endpoints(agent: Agent, seconds: float = 3.0) -> Tuple[float, float, float, float, float, float]:
    """Compute exact collinear polyline endpoints ``(bx, by, fx0, fy0, fx1, fy1)`` of constant-velocity path.

    Preserves upstream ``get_agent_constant_velocity_path`` rotation/stepping semantics identically.
    """
    box = agent._box
    center = box._center
    cx = float(center.x)
    cy = float(center.y)
    heading = float(center.heading)
    half_len = float(box._length) * 0.5

    cos_h = math.cos(heading)
    sin_h = math.sin(heading)
    # Match upstream: heading + pi -> (-cos_h, -sin_h)
    bx = cx - half_len * cos_h
    by = cy - half_len * sin_h
    fx0 = cx + half_len * cos_h
    fy0 = cy + half_len * sin_h

    vel = agent._velocity
    vx = float(vel._x)
    vy = float(vel._y)
    if is_exact_math_mode():
        # math_exact (NEW-1): Agent.velocity is already in global frame; do not double-rotate by +heading
        rvx = vx
        rvy = vy
    else:
        # Upstream algo_exact: rotate_angle(StateSE2(vx, vy, heading), -heading)
        # nuplan's rotate_angle computes [vx, vy] @ [[cos(-h), -sin(-h)], [sin(-h), cos(-h)]]
        # = [cos(h)*vx - sin(h)*vy, sin(h)*vx + cos(h)*vy]
        rvx = cos_h * vx - sin_h * vy
        rvy = sin_h * vx + cos_h * vy

    # Match np.arange(0, seconds + 0.1, 0.1)[-1]
    if seconds == 3.0:
        t_end = 3.0
    elif seconds == 2.0:
        t_end = 2.0
    else:
        n_steps = int(math.ceil((seconds + 0.1) / 0.1)) - 1
        t_end = n_steps * 0.1 if n_steps > 0 else 0.0
    fx1 = fx0 + t_end * rvx
    fy1 = fy0 + t_end * rvy
    return bx, by, fx0, fy0, fx1, fy1


def get_agent_constant_velocity_aabb(agent: Agent, seconds: float = 3.0) -> Tuple[float, float, float, float]:
    """Return a guaranteed conservative tight AABB ``(xmin, ymin, xmax, ymax)`` for constant-velocity geometry."""
    bx, by, fx0, fy0, fx1, fy1 = _constant_velocity_endpoints(agent, seconds)
    box = agent._box
    half_w = float(box._width) * 0.5
    pad = half_w * _SQRT2 + 1e-9
    xmin = min(bx, fx0, fx1) - pad
    xmax = max(bx, fx0, fx1) + pad
    ymin = min(by, fy0, fy1) - pad
    ymax = max(by, fy0, fy1) + pad
    return xmin, ymin, xmax, ymax


def get_agent_constant_velocity_vertices(agent: Agent, seconds: float = 3.0) -> np.ndarray:
    """Return minimal collinear vertex array ``float64[K, 2]`` (K=2 or 3) defining the exact polyline."""
    bx, by, fx0, fy0, fx1, fy1 = _constant_velocity_endpoints(agent, seconds)
    if fx1 == fx0 and fy1 == fy0:
        pts = np.empty((2, 2), dtype=np.float64)
        pts[0, 0] = bx
        pts[0, 1] = by
        pts[1, 0] = fx0
        pts[1, 1] = fy0
        return pts
    pts = np.empty((3, 2), dtype=np.float64)
    pts[0, 0] = bx
    pts[0, 1] = by
    pts[1, 0] = fx0
    pts[1, 1] = fy0
    pts[2, 0] = fx1
    pts[2, 1] = fy1
    return pts


def get_agent_constant_velocity_path(agent: Agent, seconds: float = 3) -> List[ProgressStateSE2]:
    exact_mode = is_exact_math_mode()
    if not is_fast_enabled():
        back_center_agent_point = StateSE2(
            agent.center.x + agent.box.half_length * math.cos(agent.center.heading + math.pi),
            agent.center.y + agent.box.half_length * math.sin(agent.center.heading + math.pi),
            agent.center.heading,
        )
        path = [StateSE2(*back_center_agent_point), StateSE2(*agent.center)]
        if exact_mode:
            rvx = float(agent.velocity.x)
            rvy = float(agent.velocity.y)
        else:
            rotated_velocity = rotate_angle(
                StateSE2(agent.velocity.x, agent.velocity.y, agent.center.heading), -agent.center.heading
            )
            rvx = rotated_velocity.x
            rvy = rotated_velocity.y
        for i in np.arange(0, seconds + 0.1, 0.1):
            new_agent_center = StateSE2(
                agent.center.x + i * rvx,
                agent.center.y + i * rvy,
                agent.center.heading,
            )
            front_center_agent_point = StateSE2(
                new_agent_center.x + agent.box.half_length * math.cos(new_agent_center.heading),
                new_agent_center.y + agent.box.half_length * math.sin(new_agent_center.heading),
                new_agent_center.heading,
            )
            path.append(
                StateSE2(
                    front_center_agent_point.x,
                    front_center_agent_point.y,
                    front_center_agent_point.heading,
                )
            )
        return convert_se2_path_to_progress_path(path)

    box = agent._box
    center = box._center
    cx = float(center.x)
    cy = float(center.y)
    h = float(center.heading)
    hl = float(box._length) * 0.5
    cos_h = math.cos(h)
    sin_h = math.sin(h)
    hl_cos_h = hl * cos_h
    hl_sin_h = hl * sin_h
    vel = agent._velocity
    vx = float(vel._x)
    vy = float(vel._y)
    if exact_mode:
        rvx = vx
        rvy = vy
    else:
        # Match upstream rotate_angle(StateSE2(vx, vy, h), -h)
        cos_mh = math.cos(-h)
        sin_mh = math.sin(-h)
        rvx = vx * cos_mh + vy * sin_mh
        rvy = vx * (-sin_mh) + vy * cos_mh

    times = np.arange(0, seconds + 0.1, 0.1)
    n_t = len(times)
    xs = np.empty(n_t + 2, dtype=np.float64)
    ys = np.empty(n_t + 2, dtype=np.float64)
    xs[0] = cx + hl * math.cos(h + math.pi)
    ys[0] = cy + hl * math.sin(h + math.pi)
    xs[1] = cx
    ys[1] = cy
    xs[2:] = (cx + times * rvx) + hl_cos_h
    ys[2:] = (cy + times * rvy) + hl_sin_h

    if exact_mode:
        se2_path = [StateSE2(float(x), float(y), h) for x, y in zip(xs.tolist(), ys.tolist())]
        return convert_se2_path_to_progress_path(se2_path)

    dx = np.diff(xs)
    dy = np.diff(ys)
    seg_d = np.sqrt(dx * dx + dy * dy)
    progs = np.empty(n_t + 2, dtype=np.float64)
    progs[0] = 0.0
    np.cumsum(seg_d, out=progs[1:])
    return [
        ProgressStateSE2(x, y, h, p)
        for x, y, p in zip(xs.tolist(), ys.tolist(), progs.tolist())
    ]


def get_agent_constant_velocity_flat_buffer(agent: Agent, seconds: float = 2.0) -> Polygon:
    """Fast flat-capped buffer of the agent's constant-velocity polyline (used by ``AgentsModifier``)."""
    if is_fast_enabled() and not is_exact_math_mode():
        vel = agent._velocity
        vy = float(vel._y)
        vx = float(vel._x)
        if vy == 0.0 and vx >= 0.0:
            box = agent._box
            w = float(box._width)
            length = float(box._length)
            if w > 0.0 and length > 0.0:
                cpp = get_fast_sim_cpp_geos()
                box_poly = getattr(cpp, "geos_box_polygon", None) if cpp is not None else None
                if box_poly is not None:
                    center = box._center
                    cx = float(center.x)
                    cy = float(center.y)
                    h = float(center.heading)
                    hl = length * 0.5
                    if seconds == 2.0:
                        t_end = 2.0
                    elif seconds == 3.0:
                        t_end = 3.0
                    else:
                        n_steps = int(math.ceil((seconds + 0.1) / 0.1)) - 1
                        t_end = n_steps * 0.1 if n_steps > 0 else 0.0
                    s_max = hl + t_end * vx
                    rect_l = s_max + hl
                    if rect_l > 0.0 and math.isfinite(rect_l):
                        mid = 0.5 * (s_max - hl)
                        return box_poly(cx + mid * math.cos(h), cy + mid * math.sin(h), h, w, rect_l)
        if vx >= 0.0:
            pts = get_agent_constant_velocity_vertices(agent, seconds)
            return fast_flat_buffer_linestring(pts, float(agent._box._width) * 0.5)
    return path_to_linestring(get_agent_constant_velocity_path(agent, seconds)).buffer(
        (agent.box.width / 2), cap_style=CAP_STYLE.flat
    )


def get_agent_constant_velocity_geometry(agent: Agent, seconds: float = 3.0) -> Polygon:
    """
    Returns the agent's expanded path (constant velocity, going straight) as a Polygon.
    :return: A polygon representing the agent's path.
    """
    if is_fast_enabled() and not is_exact_math_mode():
        vel = agent._velocity
        vy = float(vel._y)
        vx = float(vel._x)
        if vy == 0.0 and vx >= 0.0:
            box = agent._box
            w = float(box._width)
            length = float(box._length)
            if w > 0.0 and length > 0.0:
                cpp = get_fast_sim_cpp_geos()
                box_poly = getattr(cpp, "geos_box_polygon", None) if cpp is not None else None
                if box_poly is not None:
                    center = box._center
                    cx = float(center.x)
                    cy = float(center.y)
                    h = float(center.heading)
                    hl = length * 0.5
                    if seconds == 3.0:
                        t_end = 3.0
                    elif seconds == 2.0:
                        t_end = 2.0
                    else:
                        n_steps = int(math.ceil((seconds + 0.1) / 0.1)) - 1
                        t_end = n_steps * 0.1 if n_steps > 0 else 0.0
                    s_max = hl + t_end * vx
                    rect_l = s_max + hl + w
                    if rect_l > 0.0 and math.isfinite(rect_l):
                        mid = 0.5 * (s_max - hl)
                        return box_poly(cx + mid * math.cos(h), cy + mid * math.sin(h), h, w, rect_l)
        if vx >= 0.0:
            pts = get_agent_constant_velocity_vertices(agent, seconds)
            expanded_path = fast_square_buffer_linestring(pts, float(agent._box._width) * 0.5)
            return fast_union_pair(expanded_path, agent._box.geometry)
    path_to_go = get_agent_constant_velocity_path(agent, seconds)
    expanded_path = path_to_linestring(path_to_go).buffer((agent.box.width / 2), cap_style=CAP_STYLE.square)
    return unary_union([expanded_path, agent.box.geometry])
