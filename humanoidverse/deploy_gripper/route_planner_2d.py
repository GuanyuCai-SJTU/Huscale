"""Coarse 2D root-route planning with inflated 3D scene obstacles."""

from __future__ import annotations

import heapq
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


# The ordinary route keeps the full configured safety margin.  At an authored
# interaction endpoint, however, a conservative circular root envelope may
# overlap only the *extra* margin around the target support even though the
# nominal robot envelope remains collision-free.  SONIC's generated-root
# validator uses this same 3 cm floor before the articulated MuJoCo validation.
NATURAL_ENDPOINT_SAFETY_MARGIN_CAP_M = 0.03


@dataclass(frozen=True)
class PlanarPose:
    x: float
    y: float
    yaw: float

    @property
    def xy(self) -> tuple[float, float]:
        return (float(self.x), float(self.y))


@dataclass(frozen=True)
class Obstacle2D:
    name: str
    min_x: float
    min_y: float
    max_x: float
    max_y: float
    z_min: float
    z_max: float
    source: str

    def inflated(self, margin: float) -> "Obstacle2D":
        margin = max(0.0, float(margin))
        return Obstacle2D(
            name=self.name,
            min_x=float(self.min_x - margin),
            min_y=float(self.min_y - margin),
            max_x=float(self.max_x + margin),
            max_y=float(self.max_y + margin),
            z_min=float(self.z_min),
            z_max=float(self.z_max),
            source=self.source,
        )

    def contains_xy(self, x: float, y: float) -> bool:
        return self.min_x <= float(x) <= self.max_x and self.min_y <= float(y) <= self.max_y

    def signed_clearance_xy(self, x: float, y: float) -> float:
        x = float(x)
        y = float(y)
        if self.contains_xy(x, y):
            return -min(x - self.min_x, self.max_x - x, y - self.min_y, self.max_y - y)
        dx = max(self.min_x - x, 0.0, x - self.max_x)
        dy = max(self.min_y - y, 0.0, y - self.max_y)
        return math.hypot(dx, dy)

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "source": self.source,
            "min_xy": [self.min_x, self.min_y],
            "max_xy": [self.max_x, self.max_y],
            "z_range": [self.z_min, self.z_max],
        }


@dataclass(frozen=True)
class RoutePlan:
    path_scene_xy: list[list[float]]
    root_waypoints_scene_xy: list[list[float]]
    start_yaw_rad: float
    goal_yaw_rad: float
    path_length_m: float
    terminal_turn_point_scene_xy: list[float]
    terminal_straight_length_m: float
    terminal_turn_table_clearance_m: float | None
    min_inflated_obstacle_clearance_m: float | None
    obstacles: list[Obstacle2D]
    inflated_obstacles: list[Obstacle2D]
    planner: dict[str, Any]

    def to_json(self) -> dict[str, Any]:
        return {
            "path_scene_xy": self.path_scene_xy,
            "root_waypoints_scene_xy": self.root_waypoints_scene_xy,
            "start_yaw_rad": self.start_yaw_rad,
            "goal_yaw_rad": self.goal_yaw_rad,
            "path_length_m": self.path_length_m,
            "terminal_turn_point_scene_xy": self.terminal_turn_point_scene_xy,
            "terminal_straight_length_m": self.terminal_straight_length_m,
            "terminal_turn_table_clearance_m": self.terminal_turn_table_clearance_m,
            "min_inflated_obstacle_clearance_m": self.min_inflated_obstacle_clearance_m,
            "obstacles": [obstacle.to_json() for obstacle in self.obstacles],
            "inflated_obstacles": [obstacle.to_json() for obstacle in self.inflated_obstacles],
            "planner": dict(self.planner),
        }


def load_scene_metadata(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).expanduser().resolve().read_text(encoding="utf-8"))


def quat_wxyz_to_yaw(quat: Iterable[float] | None) -> float:
    if quat is None:
        return 0.0
    values = [float(v) for v in quat]
    if len(values) != 4:
        return 0.0
    w, x, y, z = values
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _finite_xy(values: Any) -> tuple[float, float] | None:
    if not isinstance(values, (list, tuple)) or len(values) < 2:
        return None
    try:
        x = float(values[0])
        y = float(values[1])
    except (TypeError, ValueError):
        return None
    if not math.isfinite(x) or not math.isfinite(y):
        return None
    return x, y


def _table_by_name(metadata: dict[str, Any], name: str) -> dict[str, Any] | None:
    for table in metadata.get("tables", []) or []:
        if isinstance(table, dict) and str(table.get("name", "")) == str(name):
            return table
    return None


def _metadata_root_xy(metadata: dict[str, Any]) -> tuple[float, float] | None:
    root = metadata.get("robot_state", {}).get("root", {}) if isinstance(metadata.get("robot_state"), dict) else {}
    return _finite_xy(root.get("position") if isinstance(root, dict) else None)


def _dominant_table_front_axis(
    pick_center_xy: tuple[float, float],
    *,
    current_root_xy: tuple[float, float] | None,
) -> tuple[float, float]:
    if current_root_xy is None:
        return (-1.0, 0.0)
    dx = float(current_root_xy[0]) - float(pick_center_xy[0])
    dy = float(current_root_xy[1]) - float(pick_center_xy[1])
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return (-1.0, 0.0)
    if abs(dx) >= abs(dy):
        return (-1.0 if dx < 0.0 else 1.0, 0.0)
    return (0.0, -1.0 if dy < 0.0 else 1.0)


def _table_front_pose(table: dict[str, Any], axis_xy: tuple[float, float], standoff_m: float) -> PlanarPose:
    center = _finite_xy(table.get("position"))
    size = _finite_xy(table.get("size"))
    if center is None:
        raise RuntimeError(f"table {table.get('name', '<unnamed>')} has no finite XY position")
    if size is None:
        size = (0.6, 0.6)
    axis_len = math.hypot(float(axis_xy[0]), float(axis_xy[1]))
    if axis_len < 1e-6:
        axis = (-1.0, 0.0)
    else:
        axis = (float(axis_xy[0]) / axis_len, float(axis_xy[1]) / axis_len)
    half_extent = 0.5 * (abs(axis[0]) * abs(float(size[0])) + abs(axis[1]) * abs(float(size[1])))
    distance = half_extent + max(0.05, float(standoff_m))
    x = float(center[0]) + axis[0] * distance
    y = float(center[1]) + axis[1] * distance
    yaw = math.atan2(-axis[1], -axis[0])
    return PlanarPose(x, y, yaw)


def table_front_route_from_metadata(
    metadata: dict[str, Any],
    *,
    pick_table_name: str = "pick_table",
    place_table_name: str = "place_table",
    current_root_xy: tuple[float, float] | None = None,
    standoff_m: float = 0.55,
) -> tuple[PlanarPose, PlanarPose]:
    """Return default pick-table-front to place-table-front route endpoints."""

    pick_table = _table_by_name(metadata, str(pick_table_name))
    place_table = _table_by_name(metadata, str(place_table_name))
    if pick_table is None:
        raise RuntimeError(f"scene metadata has no pick table named {pick_table_name!r}")
    if place_table is None:
        raise RuntimeError(f"scene metadata has no place table named {place_table_name!r}")

    pick_center = _finite_xy(pick_table.get("position"))
    if pick_center is None:
        raise RuntimeError(f"table {pick_table_name!r} has no finite XY position")
    root_xy = current_root_xy if current_root_xy is not None else _metadata_root_xy(metadata)
    axis = _dominant_table_front_axis(pick_center, current_root_xy=root_xy)
    return (
        _table_front_pose(pick_table, axis, standoff_m),
        _table_front_pose(place_table, axis, standoff_m),
    )


def _pose_yaw(pose: dict[str, Any] | None) -> float:
    if not isinstance(pose, dict):
        return 0.0
    if pose.get("yaw_rad") is not None:
        return float(pose["yaw_rad"])
    return quat_wxyz_to_yaw(pose.get("quaternion"))


def _rotated_aabb_xy(center_xy: tuple[float, float], half_xy: tuple[float, float], yaw: float) -> tuple[float, float, float, float]:
    cx, cy = float(center_xy[0]), float(center_xy[1])
    hx, hy = abs(float(half_xy[0])), abs(float(half_xy[1]))
    c = math.cos(float(yaw))
    s = math.sin(float(yaw))
    corners = []
    for sx in (-hx, hx):
        for sy in (-hy, hy):
            corners.append((cx + c * sx - s * sy, cy + s * sx + c * sy))
    xs = [point[0] for point in corners]
    ys = [point[1] for point in corners]
    return min(xs), min(ys), max(xs), max(ys)


def _rotated_local_bounds_aabb_xy(
    origin_xy: tuple[float, float],
    bounds_min: list[float],
    bounds_max: list[float],
    yaw: float,
) -> tuple[float, float, float, float]:
    ox, oy = float(origin_xy[0]), float(origin_xy[1])
    c = math.cos(float(yaw))
    s = math.sin(float(yaw))
    corners: list[tuple[float, float]] = []
    for x in (float(bounds_min[0]), float(bounds_max[0])):
        for y in (float(bounds_min[1]), float(bounds_max[1])):
            corners.append((ox + c * x - s * y, oy + s * x + c * y))
    xs = [point[0] for point in corners]
    ys = [point[1] for point in corners]
    return min(xs), min(ys), max(xs), max(ys)


def _z_overlaps(a_min: float, a_max: float, b_min: float, b_max: float) -> bool:
    return max(float(a_min), float(b_min)) <= min(float(a_max), float(b_max))


def _table_obstacles(metadata: dict[str, Any]) -> list[Obstacle2D]:
    obstacles: list[Obstacle2D] = []
    for index, table in enumerate(metadata.get("tables", []) or []):
        if not isinstance(table, dict):
            continue
        position = [float(v) for v in table.get("position", [0.0, 0.0, 0.0])]
        size = [float(v) for v in table.get("size", [0.6, 0.6, 0.7])]
        if len(position) < 3 or len(size) < 3:
            continue
        pose = table.get("pose") if isinstance(table.get("pose"), dict) else table
        planning_padding = _finite_xy(table.get("planning_padding_xy"))
        if planning_padding is None:
            planning_padding = (0.0, 0.0)
        min_x, min_y, max_x, max_y = _rotated_aabb_xy(
            (position[0], position[1]),
            (
                0.5 * abs(size[0]) + max(0.0, float(planning_padding[0])),
                0.5 * abs(size[1]) + max(0.0, float(planning_padding[1])),
            ),
            _pose_yaw(pose),
        )
        obstacles.append(
            Obstacle2D(
                name=str(table.get("name", f"table_{index}")),
                min_x=min_x,
                min_y=min_y,
                max_x=max_x,
                max_y=max_y,
                z_min=float(position[2] - 0.5 * abs(size[2])),
                z_max=float(position[2] + 0.5 * abs(size[2])),
                source="table",
            )
        )
    return obstacles


def _object_obstacles(metadata: dict[str, Any]) -> list[Obstacle2D]:
    objects = metadata.get("scene_graph", {}).get("objects", []) if isinstance(metadata.get("scene_graph"), dict) else []
    obstacles: list[Obstacle2D] = []
    for index, obj in enumerate(objects or []):
        if not isinstance(obj, dict):
            continue
        if obj.get("planning_obstacle") is False or str(
            obj.get("type", "")
        ).strip().lower() == "placement_target":
            # A placement marker is a task-space goal, not scene collision
            # geometry. Physical containers/tables remain represented by
            # their real scene obstacles.
            continue
        pose = obj.get("pose", {})
        if not isinstance(pose, dict) or pose.get("position") is None:
            continue
        position = [float(v) for v in pose.get("position", [0.0, 0.0, 0.0])]
        if len(position) < 3:
            continue
        bounds = obj.get("local_bounds")
        yaw = _pose_yaw(pose)
        if isinstance(bounds, dict) and bounds.get("min") is not None and bounds.get("max") is not None:
            bounds_min = [float(v) for v in bounds["min"]]
            bounds_max = [float(v) for v in bounds["max"]]
            if len(bounds_min) < 3 or len(bounds_max) < 3:
                continue
            min_x, min_y, max_x, max_y = _rotated_local_bounds_aabb_xy(
                (position[0], position[1]),
                bounds_min,
                bounds_max,
                yaw,
            )
            z_min = position[2] + min(bounds_min[2], bounds_max[2])
            z_max = position[2] + max(bounds_min[2], bounds_max[2])
        else:
            size = [float(v) for v in obj.get("size", [0.10, 0.10, 0.10])]
            if len(size) < 3:
                continue
            half_xy = (0.5 * abs(size[0]), 0.5 * abs(size[1]))
            center_xy = (position[0], position[1])
            z_min = position[2] - 0.5 * abs(size[2])
            z_max = position[2] + 0.5 * abs(size[2])
            min_x, min_y, max_x, max_y = _rotated_aabb_xy(center_xy, half_xy, yaw)
        obstacles.append(
            Obstacle2D(
                name=str(obj.get("name", f"object_{index}")),
                min_x=min_x,
                min_y=min_y,
                max_x=max_x,
                max_y=max_y,
                z_min=float(z_min),
                z_max=float(z_max),
                source="object",
            )
        )
    return obstacles


def scene_obstacles_from_metadata(
    metadata: dict[str, Any],
    *,
    robot_z_min: float = 0.02,
    robot_z_max: float = 1.45,
) -> list[Obstacle2D]:
    obstacles = [*_table_obstacles(metadata), *_object_obstacles(metadata)]
    return [
        obstacle
        for obstacle in obstacles
        if _z_overlaps(obstacle.z_min, obstacle.z_max, float(robot_z_min), float(robot_z_max))
    ]


def path_length(points: list[tuple[float, float]] | list[list[float]]) -> float:
    if len(points) < 2:
        return 0.0
    return float(
        sum(
            math.hypot(float(points[idx + 1][0]) - float(points[idx][0]), float(points[idx + 1][1]) - float(points[idx][1]))
            for idx in range(len(points) - 1)
        )
    )


def _point_blocked(point: tuple[float, float], obstacles: list[Obstacle2D]) -> bool:
    return any(obstacle.contains_xy(point[0], point[1]) for obstacle in obstacles)


def _segment_clear(
    a: tuple[float, float],
    b: tuple[float, float],
    obstacles: list[Obstacle2D],
    *,
    step_m: float,
) -> bool:
    # Exact slab intersection: sampled points can miss a short corner crossing
    # next to an off-grid endpoint. Keep step_m only for API compatibility.
    for obstacle in obstacles:
        enter, leave = 0.0, 1.0
        for axis, lower, upper in ((0, obstacle.min_x, obstacle.max_x),
                                   (1, obstacle.min_y, obstacle.max_y)):
            delta = float(b[axis]) - float(a[axis])
            if abs(delta) < 1e-15:
                if not lower <= float(a[axis]) <= upper:
                    enter, leave = 1.0, 0.0
                    break
            else:
                t0, t1 = sorted(((lower-float(a[axis]))/delta,
                                 (upper-float(a[axis]))/delta))
                enter, leave = max(enter, t0), min(leave, t1)
                if enter > leave:
                    break
        if enter <= leave:
            return False
    return True


def _grid_bounds(points: list[tuple[float, float]], obstacles: list[Obstacle2D], margin: float) -> tuple[float, float, float, float]:
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    for obstacle in obstacles:
        xs.extend([obstacle.min_x, obstacle.max_x])
        ys.extend([obstacle.min_y, obstacle.max_y])
    margin = max(0.5, float(margin))
    return min(xs) - margin, min(ys) - margin, max(xs) + margin, max(ys) + margin


def _astar_grid(
    start: tuple[float, float],
    goal: tuple[float, float],
    obstacles: list[Obstacle2D],
    *,
    resolution_m: float,
    bounds_margin_m: float,
) -> list[tuple[float, float]]:
    resolution = max(0.02, float(resolution_m))
    min_x, min_y, max_x, max_y = _grid_bounds([start, goal], obstacles, bounds_margin_m)
    width = int(math.ceil((max_x - min_x) / resolution)) + 1
    height = int(math.ceil((max_y - min_y) / resolution)) + 1
    if width * height > 2_000_000:
        raise RuntimeError(
            f"route planning grid too large: {width}x{height} at {resolution:.3f}m resolution"
        )

    def to_cell(point: tuple[float, float]) -> tuple[int, int]:
        return (
            int(round((float(point[0]) - min_x) / resolution)),
            int(round((float(point[1]) - min_y) / resolution)),
        )

    def to_world(cell: tuple[int, int]) -> tuple[float, float]:
        # Keep the endpoint nodes at the requested free-space locations.
        # Rounding a valid endpoint to a grid centre can put it inside a table;
        # checking only that centre then incorrectly makes A* unreachable.
        if cell == start_cell:
            return start
        if cell == goal_cell:
            return goal
        return (min_x + float(cell[0]) * resolution, min_y + float(cell[1]) * resolution)

    start_cell = to_cell(start)
    goal_cell = to_cell(goal)
    if _point_blocked(start, obstacles):
        names = [obstacle.name for obstacle in obstacles if obstacle.contains_xy(start[0], start[1])]
        raise RuntimeError(f"route start lies inside inflated obstacle(s): {names}")
    if _point_blocked(goal, obstacles):
        names = [obstacle.name for obstacle in obstacles if obstacle.contains_xy(goal[0], goal[1])]
        raise RuntimeError(f"route goal lies inside inflated obstacle(s): {names}")
    if start_cell == goal_cell:
        if _segment_clear(start, goal, obstacles, step_m=0.5 * resolution):
            return [start, goal]
        raise RuntimeError('Endpoints share a grid cell but their connection is obstructed')

    def in_bounds(cell: tuple[int, int]) -> bool:
        return 0 <= cell[0] < width and 0 <= cell[1] < height

    def blocked_cell(cell: tuple[int, int]) -> bool:
        return _point_blocked(to_world(cell), obstacles)

    neighbors = [
        (-1, -1, math.sqrt(2.0)),
        (-1, 0, 1.0),
        (-1, 1, math.sqrt(2.0)),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (1, -1, math.sqrt(2.0)),
        (1, 0, 1.0),
        (1, 1, math.sqrt(2.0)),
    ]
    frontier: list[tuple[float, tuple[int, int]]] = [(0.0, start_cell)]
    came_from: dict[tuple[int, int], tuple[int, int] | None] = {start_cell: None}
    cost_so_far: dict[tuple[int, int], float] = {start_cell: 0.0}

    while frontier:
        _, current = heapq.heappop(frontier)
        if current == goal_cell:
            break
        current_world = to_world(current)
        for dx, dy, step_cost in neighbors:
            nxt = (current[0] + dx, current[1] + dy)
            if not in_bounds(nxt) or blocked_cell(nxt):
                continue
            nxt_world = to_world(nxt)
            if not _segment_clear(current_world, nxt_world, obstacles, step_m=0.5 * resolution):
                continue
            new_cost = cost_so_far[current] + step_cost * resolution
            if nxt not in cost_so_far or new_cost < cost_so_far[nxt]:
                cost_so_far[nxt] = new_cost
                priority = new_cost + math.hypot(nxt_world[0] - goal[0], nxt_world[1] - goal[1])
                heapq.heappush(frontier, (priority, nxt))
                came_from[nxt] = current

    if goal_cell not in came_from:
        raise RuntimeError("A* failed to find a collision-free root route")

    cells: list[tuple[int, int]] = []
    current: tuple[int, int] | None = goal_cell
    while current is not None:
        cells.append(current)
        current = came_from[current]
    cells.reverse()
    points = [to_world(cell) for cell in cells]
    points[0] = start
    points[-1] = goal
    return points


def _shortcut(points: list[tuple[float, float]], obstacles: list[Obstacle2D], *, step_m: float, preserve: set[int]) -> list[tuple[float, float]]:
    if len(points) <= 2:
        return points
    output: list[tuple[float, float]] = []
    preserve = {idx for idx in preserve if 0 <= idx < len(points)}
    idx = 0
    while idx < len(points):
        output.append(points[idx])
        if idx == len(points) - 1:
            break
        if idx in preserve:
            idx += 1
            continue
        next_preserve = min([p for p in preserve if p > idx], default=len(points) - 1)
        target = next_preserve
        while target > idx + 1 and not _segment_clear(points[idx], points[target], obstacles, step_m=step_m):
            target -= 1
        idx = max(idx + 1, target)
    return _dedupe_points(output)


def _dedupe_points(points: list[tuple[float, float]], *, min_distance_m: float = 1e-4) -> list[tuple[float, float]]:
    output: list[tuple[float, float]] = []
    for point in points:
        if not output or math.hypot(point[0] - output[-1][0], point[1] - output[-1][1]) > min_distance_m:
            output.append((float(point[0]), float(point[1])))
    return output


def _handle_point(
    pose: PlanarPose,
    *,
    direction: float,
    distance_m: float,
    obstacles: list[Obstacle2D],
    step_m: float,
) -> tuple[float, float] | None:
    distance = max(0.0, float(distance_m))
    if distance <= 1e-6:
        return None
    heading = (math.cos(float(pose.yaw)), math.sin(float(pose.yaw)))
    point = (float(pose.x) + float(direction) * distance * heading[0], float(pose.y) + float(direction) * distance * heading[1])
    if _point_blocked(point, obstacles):
        return None
    if not _segment_clear(pose.xy, point, obstacles, step_m=step_m):
        return None
    return point


def _point_clearance(
    point: tuple[float, float],
    obstacles: list[Obstacle2D],
) -> float | None:
    if not obstacles:
        return None
    return float(min(obstacle.signed_clearance_xy(point[0], point[1]) for obstacle in obstacles))


def _terminal_turn_point(
    goal: PlanarPose,
    *,
    obstacles: list[Obstacle2D],
    terminal_straight_m: float,
    terminal_turn_table_clearance_m: float,
    terminal_straight_max_m: float,
    step_m: float,
) -> tuple[tuple[float, float], float, float | None]:
    """Find a table-safe turn point followed by an optional straight approach.

    The robot may approach this point from any collision-free direction. From
    the returned point onward, however, its root path is exactly collinear with
    the requested goal heading. This places the final heading change outside
    the table workspace instead of allowing it at an optional short goal
    handle next to the object.
    """

    minimum_length = max(0.0, float(terminal_straight_m))
    maximum_length = max(minimum_length, float(terminal_straight_max_m))
    required_table_clearance = max(0.0, float(terminal_turn_table_clearance_m))
    heading = (math.cos(float(goal.yaw)), math.sin(float(goal.yaw)))
    table_obstacles = [obstacle for obstacle in obstacles if obstacle.source == "table"]
    search_step = max(0.02, min(0.10, float(step_m)))
    candidate_count = max(1, int(math.ceil((maximum_length - minimum_length) / search_step)) + 1)

    best_reason = "no collision-free terminal corridor"
    for idx in range(candidate_count):
        distance = min(maximum_length, minimum_length + float(idx) * search_step)
        point = (
            float(goal.x) - distance * heading[0],
            float(goal.y) - distance * heading[1],
        )
        if _point_blocked(point, obstacles):
            best_reason = "candidate turn point lies inside an inflated obstacle"
            continue
        if not _segment_clear(point, goal.xy, obstacles, step_m=step_m):
            best_reason = "candidate-to-goal straight segment intersects an inflated obstacle"
            continue
        table_clearance = _point_clearance(point, table_obstacles)
        if table_clearance is not None and table_clearance + 1e-9 < required_table_clearance:
            best_reason = (
                f"turn/table clearance {table_clearance:.3f}m is below "
                f"the required {required_table_clearance:.3f}m"
            )
            continue
        return point, float(distance), table_clearance

    raise RuntimeError(
        "Auto Route could not establish the mandatory table-safe final straight corridor: "
        f"goal=({goal.x:.3f},{goal.y:.3f}), goal_yaw={goal.yaw:.3f}rad, "
        f"straight_range=[{minimum_length:.3f},{maximum_length:.3f}]m; {best_reason}"
    )


def _minimum_clearance(points: list[tuple[float, float]], obstacles: list[Obstacle2D], *, step_m: float) -> float | None:
    if not obstacles or not points:
        return None
    best = math.inf
    for idx in range(len(points) - 1):
        a = points[idx]
        b = points[idx + 1]
        distance = math.hypot(b[0] - a[0], b[1] - a[1])
        steps = max(1, int(math.ceil(distance / max(1e-3, float(step_m)))))
        for sample_idx in range(steps + 1):
            t = float(sample_idx) / float(steps)
            x = a[0] * (1.0 - t) + b[0] * t
            y = a[1] * (1.0 - t) + b[1] * t
            best = min(best, min(obstacle.signed_clearance_xy(x, y) for obstacle in obstacles))
    return None if math.isinf(best) else float(best)


def plan_scene_route(
    metadata: dict[str, Any],
    *,
    start: PlanarPose,
    goal: PlanarPose,
    required_via_points: Iterable[tuple[float, float]] | None = None,
    grid_resolution_m: float = 0.08,
    robot_radius_m: float = 0.18,
    safety_margin_m: float = 0.03,
    robot_z_min: float = 0.02,
    robot_z_max: float = 1.45,
    bounds_margin_m: float = 1.0,
    heading_handle_m: float = 0.35,
    terminal_straight_m: float = 0.80,
    terminal_turn_table_clearance_m: float = 0.55,
    terminal_straight_max_m: float = 1.60,
    min_turning_radius_m: float = 0.25,
    terminal_heading_settle_m: float = 0.15,
    allow_start_inside_obstacles: bool = False,
    allow_goal_inside_obstacles: bool = False,
    generated_root_collision_diagnostics_only: bool = False,
) -> RoutePlan:
    obstacles = scene_obstacles_from_metadata(metadata, robot_z_min=robot_z_min, robot_z_max=robot_z_max)
    configured_safety_margin = max(0.0, float(safety_margin_m))
    inflation = max(0.0, float(robot_radius_m) + configured_safety_margin)
    inflated = [obstacle.inflated(inflation) for obstacle in obstacles]
    sample_step = max(0.02, 0.5 * float(grid_resolution_m))
    requested_terminal_straight_m = max(0.0, float(terminal_straight_m))
    turning_radius_m = max(0.0, float(min_turning_radius_m))
    heading_settle_m = max(0.0, float(terminal_heading_settle_m))
    natural_omnidirectional_mode = bool(
        float(heading_handle_m) <= 1.0e-9
        and requested_terminal_straight_m <= 1.0e-9
        and float(terminal_turn_table_clearance_m) <= 1.0e-9
        and float(terminal_straight_max_m) <= 1.0e-9
        and turning_radius_m <= 1.0e-9
        and heading_settle_m <= 1.0e-9
    )
    required_via = [
        (float(point[0]), float(point[1]))
        for point in (required_via_points or ())
    ]
    if any(not math.isfinite(value) for point in required_via for value in point):
        raise ValueError("required_via_points must contain finite world-XY pairs")
    endpoint_relaxed_obstacle_names: list[str] = []
    start_collision_exempt_obstacle_names: list[str] = []
    goal_collision_exempt_obstacle_names: list[str] = []
    endpoint_inflation = inflation
    if natural_omnidirectional_mode:
        endpoint_safety_margin = min(
            configured_safety_margin,
            NATURAL_ENDPOINT_SAFETY_MARGIN_CAP_M,
        )
        endpoint_inflation = max(
            0.0, float(robot_radius_m) + endpoint_safety_margin
        )
        endpoint_inflated = [
            obstacle.inflated(endpoint_inflation) for obstacle in obstacles
        ]
        for endpoint_name, endpoint in (("start", start.xy), ("goal", goal.xy)):
            nominal_blockers = {
                obstacle.name
                for obstacle in inflated
                if obstacle.contains_xy(endpoint[0], endpoint[1])
            }
            if not nominal_blockers:
                continue
            endpoint_blockers = [
                obstacle.name
                for obstacle in endpoint_inflated
                if obstacle.contains_xy(endpoint[0], endpoint[1])
            ]
            if endpoint_blockers:
                if endpoint_name == "start" and bool(
                    allow_start_inside_obstacles
                ):
                    if not required_via:
                        raise RuntimeError(
                            "allow_start_inside_obstacles requires an explicit "
                            "first retreat waypoint"
                        )
                    start_collision_exempt_obstacle_names.extend(
                        sorted(endpoint_blockers)
                    )
                elif endpoint_name == "goal" and bool(
                    allow_goal_inside_obstacles
                ):
                    goal_collision_exempt_obstacle_names.extend(
                        sorted(endpoint_blockers)
                    )
                else:
                    raise RuntimeError(
                        f"route {endpoint_name} lies inside the nominal robot "
                        "collision envelope of obstacle(s): "
                        f"{endpoint_blockers}; endpoint_inflation="
                        f"{endpoint_inflation:.3f}m"
                    )
            endpoint_relaxed_obstacle_names.extend(sorted(nominal_blockers))
        relaxed_names = set(endpoint_relaxed_obstacle_names)
        exempt_names = set(goal_collision_exempt_obstacle_names)
        relaxed_names.difference_update(exempt_names)
        if relaxed_names or exempt_names:
            # Only target/start obstacles whose *extra* safety shell contains
            # an authored endpoint are relaxed. Other obstacles and the rest
            # of the configured route retain the full safety margin.
            inflated = [
                (
                    obstacle.inflated(endpoint_inflation)
                    if obstacle.name in relaxed_names
                    else obstacle.inflated(inflation)
                )
                for obstacle in obstacles
                if obstacle.name not in exempt_names
            ]
            endpoint_relaxed_obstacle_names = sorted(relaxed_names)
            goal_collision_exempt_obstacle_names = sorted(exempt_names)
    for point in required_via:
        if _point_blocked(point, inflated):
            names = [
                obstacle.name
                for obstacle in inflated
                if obstacle.contains_xy(point[0], point[1])
            ]
            raise RuntimeError(
                "required route via point lies inside inflated obstacle(s): "
                f"point={point}, obstacles={names}"
            )

    start_escape_point: tuple[float, float] | None = None
    start_escape_obstacles = set(start_collision_exempt_obstacle_names)
    if start_escape_obstacles:
        # Keep a dedicated validation copy.  An obstacle can contain both the
        # interaction start and the next interaction goal; it is removed from
        # ordinary route search for the allowed goal, but the connector must
        # still prove that it first exits that obstacle monotonically.
        start_escape_inflated = [
            obstacle.inflated(endpoint_inflation)
            for obstacle in obstacles
            if obstacle.name in start_escape_obstacles
        ]
        start_escape_point = required_via[0]
        escape_vector = (
            float(start_escape_point[0]) - float(start.x),
            float(start_escape_point[1]) - float(start.y),
        )
        escape_length = math.hypot(*escape_vector)
        if escape_length <= 1.0e-6:
            raise RuntimeError("departure retreat waypoint must differ from route start")
        sample_count = max(2, int(math.ceil(escape_length / sample_step)) + 1)
        previous_clearance: dict[str, float] = {}
        for sample_index in range(sample_count):
            amount = float(sample_index) / float(sample_count - 1)
            point = (
                float(start.x) + amount * escape_vector[0],
                float(start.y) + amount * escape_vector[1],
            )
            for obstacle in obstacles:
                # At an interaction endpoint the root XY may project under a
                # table top even though the full 3-D robot is collision-free.
                # The explicitly supplied connector is allowed to leave only
                # those start obstacles; the inflated-clearance check below
                # still requires monotonic departure and a fully clear end.
                if (
                    obstacle.name not in start_escape_obstacles
                    and obstacle.contains_xy(point[0], point[1])
                ):
                    raise RuntimeError(
                        "departure retreat intersects physical obstacle "
                        f"{obstacle.name!r} at {point}"
                    )
            for obstacle in start_escape_inflated:
                clearance = float(obstacle.signed_clearance_xy(*point))
                prior = previous_clearance.get(obstacle.name)
                if prior is not None and clearance + 1.0e-8 < prior:
                    raise RuntimeError(
                        "departure retreat does not monotonically leave "
                        f"inflated obstacle {obstacle.name!r}"
                    )
                previous_clearance[obstacle.name] = clearance
            for obstacle in inflated:
                if (
                    obstacle.name not in start_escape_obstacles
                    and obstacle.signed_clearance_xy(*point) < -1.0e-8
                ):
                    raise RuntimeError(
                        "departure retreat enters unrelated inflated obstacle "
                        f"{obstacle.name!r} at {point}"
                    )
        uncleared = [
            name
            for name in sorted(start_escape_obstacles)
            if previous_clearance.get(name, -math.inf) < -1.0e-8
        ]
        if uncleared:
            raise RuntimeError(
                "departure retreat endpoint remains inside inflated obstacle(s): "
                f"{uncleared}"
            )

    direct_distance = math.hypot(goal.x - start.x, goal.y - start.y)
    handle_distance = min(max(0.0, float(heading_handle_m)), max(0.0, 0.35 * direct_distance))
    start_handle = _handle_point(start, direction=1.0, distance_m=handle_distance, obstacles=inflated, step_m=sample_step)
    initial_start_handle = start_handle
    effective_terminal_straight_m = requested_terminal_straight_m
    terminal_turn_angle_rad = 0.0
    start_handle_suppressed_backtracking = False

    # Plan once to learn the incoming direction, then move the turn point
    # outward when a radius-limited heading change would otherwise continue
    # into the terminal manipulation corridor. This keeps XY and body facing
    # consistent and leaves a straight, settled approach before either hand
    # starts reaching toward the object.
    for _ in range(8):
        terminal_turn_point, terminal_straight_length, terminal_turn_table_clearance = _terminal_turn_point(
            goal,
            obstacles=inflated,
            terminal_straight_m=effective_terminal_straight_m,
            terminal_turn_table_clearance_m=terminal_turn_table_clearance_m,
            terminal_straight_max_m=terminal_straight_max_m,
            step_m=sample_step,
        )
        candidate_start_handle = initial_start_handle
        start_handle_suppressed_backtracking = False
        if candidate_start_handle is not None:
            start_step = (
                float(candidate_start_handle[0]) - float(start.x),
                float(candidate_start_handle[1]) - float(start.y),
            )
            toward_turn = (
                float(terminal_turn_point[0]) - float(start.x),
                float(terminal_turn_point[1]) - float(start.y),
            )
            if start_step[0] * toward_turn[0] + start_step[1] * toward_turn[1] <= 0.0:
                # Respecting the initial heading here would first move toward
                # the table and then reverse to reach the safe turn point.
                candidate_start_handle = None
                start_handle_suppressed_backtracking = True

        core_start = candidate_start_handle if candidate_start_handle is not None else (
            start_escape_point if start_escape_point is not None else start.xy
        )
        core_goal = terminal_turn_point
        route_via = required_via[1:] if start_escape_point is not None else required_via
        anchors = [core_start, *route_via, core_goal]
        core: list[tuple[float, float]] = []
        straight = True
        for anchor_start, anchor_goal in zip(anchors, anchors[1:]):
            segment_straight = _segment_clear(
                anchor_start, anchor_goal, inflated, step_m=sample_step
            )
            straight = bool(straight and segment_straight)
            if segment_straight:
                segment = [anchor_start, anchor_goal]
            else:
                segment = _astar_grid(
                    anchor_start,
                    anchor_goal,
                    inflated,
                    resolution_m=grid_resolution_m,
                    bounds_margin_m=bounds_margin_m,
                )
            core.extend(segment if not core else segment[1:])
        incoming_start = core[-2] if len(core) >= 2 else core_start
        incoming_yaw = math.atan2(
            float(terminal_turn_point[1]) - float(incoming_start[1]),
            float(terminal_turn_point[0]) - float(incoming_start[0]),
        )
        terminal_turn_angle_rad = abs(
            math.atan2(
                math.sin(float(goal.yaw) - incoming_yaw),
                math.cos(float(goal.yaw) - incoming_yaw),
            )
        )
        required_straight_m = max(
            requested_terminal_straight_m,
            turning_radius_m * terminal_turn_angle_rad + heading_settle_m,
        )
        start_handle = candidate_start_handle
        if required_straight_m <= terminal_straight_length + 1e-9:
            break
        effective_terminal_straight_m = required_straight_m

    points: list[tuple[float, float]] = [start.xy]
    if start_escape_point is not None:
        points.append(start_escape_point)
    if start_handle is not None:
        points.append(start_handle)
    points.extend(core)
    points.append(terminal_turn_point)
    points.append(goal.xy)
    points = _dedupe_points(points)

    if (
        requested_terminal_straight_m <= 1.0e-9
        and start_handle is None
        and start_escape_point is None
    ):
        # In SONIC omnidirectional mode there is no authored start/goal handle
        # to preserve.  Let collision-checked line-of-sight shortcutting remove
        # the A* grid's tiny first/last kinks; those kinks otherwise become
        # unnecessary stop/replan events in the velocity planner.
        preserve: set[int] = set()
    else:
        preserve = {0, len(points) - 1}
        if start_escape_point is not None:
            preserve.add(1)
        if start_handle is not None:
            preserve.add(1)
        preserve.add(len(points) - 2)
    for index, point in enumerate(points):
        if any(
            math.hypot(point[0] - via[0], point[1] - via[1]) <= 1.0e-6
            for via in required_via
        ):
            preserve.add(index)
    points = _shortcut(points, inflated, step_m=sample_step, preserve=preserve)
    points = _dedupe_points(points)

    first_regular_segment = 1 if start_escape_point is not None else 0
    if not all(
        _segment_clear(points[idx], points[idx + 1], inflated, step_m=sample_step)
        for idx in range(first_regular_segment, len(points) - 1)
    ):
        raise RuntimeError("planned route failed post-smoothing collision validation")

    path_out = [[float(point[0]), float(point[1])] for point in points]
    full_path_clearance = _minimum_clearance(
        points, inflated, step_m=sample_step
    )
    regular_clearance_points = (
        points[1:] if start_escape_point is not None else points
    )
    regular_path_clearance = _minimum_clearance(
        regular_clearance_points, inflated, step_m=sample_step
    )
    return RoutePlan(
        path_scene_xy=path_out,
        root_waypoints_scene_xy=path_out[1:-1],
        start_yaw_rad=float(start.yaw),
        goal_yaw_rad=float(goal.yaw),
        path_length_m=path_length(points),
        terminal_turn_point_scene_xy=[float(terminal_turn_point[0]), float(terminal_turn_point[1])],
        terminal_straight_length_m=float(terminal_straight_length),
        terminal_turn_table_clearance_m=terminal_turn_table_clearance,
        # The protected connector escape is validated separately against the
        # physical obstacles and for monotonic departure.  Dataset quality
        # gates apply to the ordinary route after that escape.
        min_inflated_obstacle_clearance_m=regular_path_clearance,
        obstacles=obstacles,
        inflated_obstacles=inflated,
        planner={
            "algorithm": "inflated-grid-astar-2d",
            "grid_resolution_m": float(grid_resolution_m),
            "robot_radius_m": float(robot_radius_m),
            "safety_margin_m": float(safety_margin_m),
            "inflation_m": float(inflation),
            "natural_omnidirectional_mode": natural_omnidirectional_mode,
            "endpoint_safety_margin_cap_m": float(
                NATURAL_ENDPOINT_SAFETY_MARGIN_CAP_M
            ),
            "endpoint_inflation_m": float(endpoint_inflation),
            "endpoint_relaxed_obstacle_names": list(
                endpoint_relaxed_obstacle_names
            ),
            "allow_start_inside_obstacles": bool(allow_start_inside_obstacles),
            "start_collision_exempt_obstacle_names": list(
                start_collision_exempt_obstacle_names
            ),
            "start_escape_point_scene_xy": (
                None
                if start_escape_point is None
                else [float(start_escape_point[0]), float(start_escape_point[1])]
            ),
            "full_path_min_inflated_obstacle_clearance_m": (
                None
                if full_path_clearance is None
                else float(full_path_clearance)
            ),
            "regular_path_min_inflated_obstacle_clearance_m": (
                None
                if regular_path_clearance is None
                else float(regular_path_clearance)
            ),
            "allow_goal_inside_obstacles": bool(allow_goal_inside_obstacles),
            "goal_collision_exempt_obstacle_names": list(
                goal_collision_exempt_obstacle_names
            ),
            "generated_root_collision_diagnostics_only": bool(
                generated_root_collision_diagnostics_only
            ),
            "robot_z_range_m": [float(robot_z_min), float(robot_z_max)],
            "bounds_margin_m": float(bounds_margin_m),
            "heading_handle_m": float(heading_handle_m),
            "terminal_straight_m": float(terminal_straight_m),
            "effective_terminal_straight_m": float(effective_terminal_straight_m),
            "terminal_straight_max_m": float(terminal_straight_max_m),
            "min_turning_radius_m": float(turning_radius_m),
            "terminal_turn_angle_rad": float(terminal_turn_angle_rad),
            "terminal_heading_settle_m": float(heading_settle_m),
            "terminal_turn_table_clearance_required_m": float(terminal_turn_table_clearance_m),
            "terminal_turn_point_scene_xy": [float(terminal_turn_point[0]), float(terminal_turn_point[1])],
            "terminal_straight_length_m": float(terminal_straight_length),
            "terminal_turn_table_clearance_m": terminal_turn_table_clearance,
            "terminal_straight_hard_constraint": bool(
                requested_terminal_straight_m > 1.0e-9
            ),
            "straight_line_used": bool(straight and start_handle is None),
            "start_heading_handle_used": bool(start_handle is not None),
            "start_heading_handle_suppressed_backtracking": bool(start_handle_suppressed_backtracking),
            "goal_heading_handle_used": bool(
                requested_terminal_straight_m > 1.0e-9
            ),
            "required_via_points_scene_xy": [
                [float(point[0]), float(point[1])] for point in required_via
            ],
        },
    )
