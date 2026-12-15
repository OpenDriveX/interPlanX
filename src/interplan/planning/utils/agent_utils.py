import math
import warnings
from typing import List, Tuple

import numpy as np
from nuplan._fast.config import is_fast_enabled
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
    # Upstream: rotate_angle(StateSE2(vx, vy, heading), -heading)
    # nuplan's rotate_angle computes [vx, vy] @ [[cos(-h), -sin(-h)], [sin(-h), cos(-h)]]
    # = [cos(h)*vx - sin(h)*vy, sin(h)*vx + cos(h)*vy]
    rvx = cos_h * vx - sin_h * vy
    rvy = sin_h * vx + cos_h * vy

    # Match np.arange(0, seconds + 0.1, 0.1)[-1]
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
    if not is_fast_enabled():
        back_center_agent_point = StateSE2(
            agent.center.x + agent.box.half_length * math.cos(agent.center.heading + math.pi),
            agent.center.y + agent.box.half_length * math.sin(agent.center.heading + math.pi),
            agent.center.heading,
        )
        path = [StateSE2(*back_center_agent_point), StateSE2(*agent.center)]
        rotated_velocity = rotate_angle(
            StateSE2(agent.velocity.x, agent.velocity.y, agent.center.heading), -agent.center.heading
        )
        for i in np.arange(0, seconds + 0.1, 0.1):
            new_agent_center = StateSE2(
                agent.center.x + i * rotated_velocity.x,
                agent.center.y + i * rotated_velocity.y,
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
    vel = agent._velocity
    vx = float(vel._x)
    vy = float(vel._y)
    rvx = cos_h * vx - sin_h * vy
    rvy = sin_h * vx + cos_h * vy

    fx0 = cx + hl * cos_h
    fy0 = cy + hl * sin_h
    step_d = math.hypot(0.1 * rvx, 0.1 * rvy)
    times = np.arange(0.0, seconds + 0.1, 0.1)

    res: List[ProgressStateSE2] = [
        ProgressStateSE2(cx - hl * cos_h, cy - hl * sin_h, h, 0.0),
        ProgressStateSE2(cx, cy, h, hl),
    ]
    prog = 2.0 * hl
    for idx in range(len(times)):
        t = float(times[idx])
        if idx > 0:
            prog += step_d
        res.append(ProgressStateSE2(fx0 + t * rvx, fy0 + t * rvy, h, prog))
    return res


def get_agent_constant_velocity_flat_buffer(agent: Agent, seconds: float = 2.0) -> Polygon:
    """Fast flat-capped buffer of the agent's constant-velocity polyline (used by ``AgentsModifier``)."""
    if is_fast_enabled():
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
    if is_fast_enabled():
        pts = get_agent_constant_velocity_vertices(agent, seconds)
        expanded_path = fast_square_buffer_linestring(pts, float(agent._box._width) * 0.5)
        return fast_union_pair(expanded_path, agent._box.geometry)
    path_to_go = get_agent_constant_velocity_path(agent, seconds)
    expanded_path = path_to_linestring(path_to_go).buffer((agent.box.width / 2), cap_style=CAP_STYLE.square)
    return unary_union([expanded_path, agent.box.geometry])
