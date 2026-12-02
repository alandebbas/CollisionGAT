from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch_geometric.data import Data

from .config import (
    ACTION_SPEED_MAX,
    ACTION_SPEED_MIN,
    AGENT_RADIUS_MAX,
    AGENT_RADIUS_MIN,
    BASE_SPEED_MAX,
    BASE_SPEED_MIN,
    BOUNDARY_MARGINS,
    CASE_EXPECTED_LABELS,
    FIXED_OBSTACLE_POSITIONS,
    INITIAL_ACTION_SPEED_MAX,
    INITIAL_ACTION_SPEED_MIN,
    NUM_MOVING_AGENTS,
    OBSTACLE_HALF_SIZE,
    ROTATION_ANGLES,
    SPEED_SCALES,
    WORLD_SIZE,
)
from .graph import (
    MovingState,
    ObstacleState,
    build_graph,
    endpoint_labels,
    normalize,
    validate_raw7_graph,
)


INTERACTION_OBSTACLE = 0
INTERACTION_AGENT = 1


@dataclass
class ActionSample:
    speed: float
    base_speed: float
    scale: float
    mode_code: int  # 0=initial, 1=repair


def rotate(vector: np.ndarray, degrees: float) -> np.ndarray:
    radians = np.deg2rad(degrees)
    rotation = np.array(
        [
            [np.cos(radians), -np.sin(radians)],
            [np.sin(radians), np.cos(radians)],
        ],
        dtype=float,
    )
    return rotation @ vector


def sample_action_speed(
    rng: np.random.Generator,
    minimum: float = ACTION_SPEED_MIN,
    maximum: float = ACTION_SPEED_MAX,
) -> ActionSample:
    minimum = max(float(minimum), ACTION_SPEED_MIN)
    maximum = min(float(maximum), ACTION_SPEED_MAX)
    if minimum > maximum:
        raise ValueError(f"Invalid speed interval: [{minimum}, {maximum}]")

    for _ in range(500):
        if rng.random() < 0.30:
            speed = float(
                rng.uniform(INITIAL_ACTION_SPEED_MIN, INITIAL_ACTION_SPEED_MAX)
            )
            sample = ActionSample(
                speed=speed,
                base_speed=speed,
                scale=1.0,
                mode_code=0,
            )
        else:
            scale = float(
                rng.choice(
                    SPEED_SCALES,
                    p=(0.50, 0.18, 0.17, 0.15),
                )
            )
            base_speed = float(rng.uniform(BASE_SPEED_MIN, BASE_SPEED_MAX))
            sample = ActionSample(
                speed=base_speed * scale,
                base_speed=base_speed,
                scale=scale,
                mode_code=1,
            )

        if minimum <= sample.speed <= maximum:
            return sample

    speed = 0.5 * (minimum + maximum)
    compatible = [
        scale
        for scale in SPEED_SCALES
        if BASE_SPEED_MIN <= speed / scale <= BASE_SPEED_MAX
    ]
    if compatible:
        scale = float(compatible[0])
        return ActionSample(speed, speed / scale, scale, 1)
    return ActionSample(speed, speed, 1.0, 0)


def d4_transform(point: np.ndarray, transform_code: int) -> np.ndarray:
    center = np.array([WORLD_SIZE / 2.0, WORLD_SIZE / 2.0], dtype=float)
    relative = np.asarray(point, dtype=float) - center
    if transform_code >= 4:
        relative[0] *= -1.0
    for _ in range(transform_code % 4):
        relative = np.array([-relative[1], relative[0]], dtype=float)
    return center + relative


def sample_obstacles(
    rng: np.random.Generator,
) -> Tuple[List[ObstacleState], int]:
    if rng.random() < 0.75:
        transform_code = int(rng.integers(0, 8))
        jitter = rng.uniform(-0.35, 0.35, size=2)
        obstacles = [
            ObstacleState(
                obstacle_id=1000 + idx,
                position=d4_transform(np.asarray(position), transform_code) + jitter,
                half_size=OBSTACLE_HALF_SIZE,
            )
            for idx, position in enumerate(FIXED_OBSTACLE_POSITIONS)
        ]
        return obstacles, transform_code

    obstacles = []
    for idx in range(len(FIXED_OBSTACLE_POSITIONS)):
        obstacles.append(
            ObstacleState(
                obstacle_id=1000 + idx,
                position=rng.uniform(3.0, WORLD_SIZE - 3.0, size=2),
                half_size=float(rng.uniform(0.60, 0.95)),
            )
        )
    return obstacles, -1


def obstacle_endpoint_margin(
    position: np.ndarray,
    radius: float,
    obstacle: ObstacleState,
) -> Tuple[float, float]:
    delta = np.abs(position - obstacle.position)
    expanded = radius + obstacle.half_size
    return float(delta[0] - expanded), float(delta[1] - expanded)


def is_clear_of_obstacles(
    position: np.ndarray,
    radius: float,
    obstacles: Sequence[ObstacleState],
    clearance: float,
) -> bool:
    for obstacle in obstacles:
        margin_x, margin_y = obstacle_endpoint_margin(position, radius, obstacle)
        if max(margin_x, margin_y) <= clearance:
            return False
    return True


def sample_distractor_action(
    rng: np.random.Generator,
    position: np.ndarray,
) -> Tuple[np.ndarray, ActionSample, float]:
    action = sample_action_speed(rng)
    if rng.random() < 0.70:
        goal = np.array([WORLD_SIZE - 1.0, WORLD_SIZE - 1.0], dtype=float)
        goal_direction = normalize(goal - position)
        angle = float(rng.choice(ROTATION_ANGLES))
        direction = normalize(rotate(goal_direction, angle))
    else:
        angle = float(rng.uniform(-180.0, 180.0))
        direction = np.array(
            [np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))],
            dtype=float,
        )
    return direction, action, angle


def sample_safe_distractors(
    rng: np.random.Generator,
    count: int,
    first_agent_id: int,
    obstacles: Sequence[ObstacleState],
) -> List[MovingState]:
    movers: List[MovingState] = []
    for offset in range(count):
        for _ in range(5000):
            radius = float(rng.uniform(AGENT_RADIUS_MIN, AGENT_RADIUS_MAX))
            position = rng.uniform(0.75, WORLD_SIZE - 0.75, size=2)
            direction, action, _ = sample_distractor_action(rng, position)
            future = np.clip(
                position + action.speed * direction,
                0.0,
                WORLD_SIZE,
            )

            if not is_clear_of_obstacles(position, radius, obstacles, 0.70):
                continue
            if not is_clear_of_obstacles(future, radius, obstacles, 0.70):
                continue

            safe = True
            for other in movers:
                other_future = np.clip(
                    other.position + other.speed * other.direction,
                    0.0,
                    WORLD_SIZE,
                )
                required = radius + other.radius + 0.25
                if np.linalg.norm(position - other.position) <= required:
                    safe = False
                    break
                if np.linalg.norm(future - other_future) <= required:
                    safe = False
                    break
            if not safe:
                continue

            movers.append(
                MovingState(
                    agent_id=first_agent_id + offset,
                    position=position,
                    direction=direction,
                    speed=action.speed,
                    radius=radius,
                    base_speed=action.base_speed,
                )
            )
            break
        else:
            raise RuntimeError("Unable to sample a safe distractor")
    return movers


def choose_side(rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, int]:
    side_code = int(rng.integers(0, 4))
    normals = (
        np.array([-1.0, 0.0]),
        np.array([1.0, 0.0]),
        np.array([0.0, -1.0]),
        np.array([0.0, 1.0]),
    )
    normal = normals[side_code]
    tangent = np.array([-normal[1], normal[0]], dtype=float)
    return normal, tangent, side_code


def action_with_direction(
    agent_id: int,
    position: np.ndarray,
    direction: np.ndarray,
    action: ActionSample,
    radius: float,
) -> MovingState:
    return MovingState(
        agent_id=agent_id,
        position=np.asarray(position, dtype=float),
        direction=normalize(direction),
        speed=float(action.speed),
        radius=float(radius),
        base_speed=float(action.base_speed),
    )


def make_obstacle_focus_case(
    rng: np.random.Generator,
    obstacle: ObstacleState,
    radius: float,
    case_code: int,
) -> Tuple[MovingState, Dict[str, float]]:
    margin = float(rng.choice(BOUNDARY_MARGINS))
    second_margin = float(rng.choice(BOUNDARY_MARGINS))
    expanded = obstacle.half_size + radius
    normal, tangent, side_code = choose_side(rng)
    tangent_sign = float(rng.choice((-1.0, 1.0)))
    repair_angle = float(rng.choice(ROTATION_ANGLES))

    if case_code in (0, 4):
        final_normal = expanded + (-margin if case_code == 0 else margin)
        cosine = float(rng.uniform(0.65, 0.98))
        minimum_speed = (margin + 0.01) / cosine
        action = sample_action_speed(rng, minimum_speed, min(0.95, 1.6 * expanded))
        sine = tangent_sign * np.sqrt(max(0.0, 1.0 - cosine * cosine))
        direction = -cosine * normal + sine * tangent
        step = action.speed * direction
        final_tangent = 0.5 * float(np.dot(step, tangent))
        final = obstacle.position + final_normal * normal + final_tangent * tangent
        start = final - step

    elif case_code in (1, 5):
        sign_x = float(rng.choice((-1.0, 1.0)))
        sign_y = float(rng.choice((-1.0, 1.0)))
        angle = float(rng.uniform(np.deg2rad(30.0), np.deg2rad(60.0)))
        components = np.array([np.cos(angle), np.sin(angle)], dtype=float)
        direction = np.array(
            [-sign_x * components[0], -sign_y * components[1]],
            dtype=float,
        )

        if case_code == 1:
            final_local = np.array(
                [sign_x * (expanded - margin), sign_y * (expanded - second_margin)]
            )
            required = max(
                (margin + 0.01) / components[0],
                (second_margin + 0.01) / components[1],
            )
        else:
            final_local = np.array(
                [sign_x * (expanded + margin), sign_y * (expanded - second_margin)]
            )
            required = (second_margin + 0.01) / components[1]

        action = sample_action_speed(rng, required, min(1.0, 1.8 * expanded))
        final = obstacle.position + final_local
        start = final - action.speed * direction
        side_code = 4 + int((sign_x > 0) * 2 + (sign_y > 0))

    elif case_code == 2:
        action = sample_action_speed(rng, ACTION_SPEED_MIN, min(0.80, 1.2 * expanded))
        direction = tangent_sign * tangent
        step = action.speed * direction
        normal_coordinate = expanded - margin
        final = obstacle.position + normal_coordinate * normal + 0.5 * step
        start = final - step

    elif case_code == 3:
        normal_delta = margin + second_margin
        action = sample_action_speed(rng, normal_delta, min(0.95, 1.6 * expanded))
        cosine = normal_delta / action.speed
        sine = tangent_sign * np.sqrt(max(0.0, 1.0 - cosine * cosine))
        direction = cosine * normal + sine * tangent
        step = action.speed * direction
        start = obstacle.position + (expanded - margin) * normal - 0.5 * np.dot(
            step, tangent
        ) * tangent
        final = start + step

    elif case_code == 6:
        action = sample_action_speed(rng, ACTION_SPEED_MIN, min(0.80, 1.2 * expanded))
        direction = tangent_sign * tangent
        step = action.speed * direction
        normal_coordinate = expanded + margin
        final = obstacle.position + normal_coordinate * normal + 0.5 * step
        start = final - step

    elif case_code == 7:
        action = sample_action_speed(rng, ACTION_SPEED_MIN, min(0.90, 1.4 * expanded))
        cosine = float(rng.uniform(0.70, 1.0))
        sine = tangent_sign * np.sqrt(max(0.0, 1.0 - cosine * cosine))
        direction = cosine * normal + sine * tangent
        step = action.speed * direction
        start = obstacle.position + (expanded + margin) * normal - 0.5 * np.dot(
            step, tangent
        ) * tangent
        final = start + step

    else:
        raise ValueError(f"Unknown obstacle case: {case_code}")

    mover = action_with_direction(0, start, direction, action, radius)
    current_margin_x, current_margin_y = obstacle_endpoint_margin(
        mover.position, radius, obstacle
    )
    future_margin_x, future_margin_y = obstacle_endpoint_margin(
        mover.position + mover.speed * mover.direction,
        radius,
        obstacle,
    )
    metadata = {
        "side_code": float(side_code),
        "margin_magnitude": margin,
        "current_margin_x": current_margin_x,
        "current_margin_y": current_margin_y,
        "future_margin_x": future_margin_x,
        "future_margin_y": future_margin_y,
        "action_mode_code": float(action.mode_code),
        "action_scale": action.scale,
        "repair_angle": repair_angle,
    }
    return mover, metadata


def point_clear_for_pair(
    point: np.ndarray,
    radius: float,
    obstacles: Sequence[ObstacleState],
) -> bool:
    if bool(np.any(point < 0.4)) or bool(np.any(point > WORLD_SIZE - 0.4)):
        return False
    return is_clear_of_obstacles(point, radius, obstacles, 0.15)


def pair_step_vectors(
    rng: np.random.Generator,
    axis: np.ndarray,
    current_separation: float,
    future_separation: float,
) -> Tuple[np.ndarray, np.ndarray, ActionSample]:
    relative_half_change = 0.5 * (current_separation - future_separation)
    minimum = max(abs(relative_half_change), ACTION_SPEED_MIN)
    action = sample_action_speed(rng, minimum, min(0.90, ACTION_SPEED_MAX))
    tangent = np.array([-axis[1], axis[0]], dtype=float)
    common = np.sqrt(max(0.0, action.speed**2 - relative_half_change**2))
    common *= float(rng.choice((-1.0, 1.0)))
    step_first = common * tangent + relative_half_change * axis
    step_second = common * tangent - relative_half_change * axis
    return step_first, step_second, action


def make_agent_focus_case(
    rng: np.random.Generator,
    obstacles: Sequence[ObstacleState],
    distractors: Sequence[MovingState],
    radius_first: float,
    radius_second: float,
    case_code: int,
) -> Tuple[List[MovingState], Dict[str, float]]:
    collision_distance = radius_first + radius_second
    margin = float(rng.choice(BOUNDARY_MARGINS))
    second_margin = float(rng.choice(BOUNDARY_MARGINS))
    axis_angle = float(rng.uniform(0.0, 2.0 * np.pi))
    axis = np.array([np.cos(axis_angle), np.sin(axis_angle)], dtype=float)

    if case_code in (0, 1):
        future_separation = collision_distance - margin
        current_separation = collision_distance + max(second_margin, 0.05)
    elif case_code == 2:
        future_separation = collision_distance - margin
        current_separation = collision_distance - second_margin
    elif case_code == 3:
        current_separation = collision_distance - margin
        future_separation = collision_distance + second_margin
    elif case_code == 4:
        future_separation = collision_distance + margin
        current_separation = future_separation + max(second_margin, 0.05)
    elif case_code == 5:
        separation = collision_distance + margin
        future_separation = -separation
        current_separation = separation
    elif case_code == 6:
        future_separation = collision_distance + margin
        current_separation = future_separation
    elif case_code == 7:
        current_separation = collision_distance + margin
        future_separation = current_separation + max(second_margin, 0.08)
    else:
        raise ValueError(f"Unknown agent case: {case_code}")

    if case_code == 5:
        speed = abs(current_separation)
        if speed > ACTION_SPEED_MAX:
            speed = ACTION_SPEED_MAX
        step_first = speed * axis
        step_second = -speed * axis
        action = ActionSample(speed, speed, 1.0, 0)
    else:
        step_first, step_second, action = pair_step_vectors(
            rng,
            axis,
            current_separation,
            future_separation,
        )

    for _ in range(5000):
        center = rng.uniform(2.0, WORLD_SIZE - 2.0, size=2)
        future_first = center - 0.5 * future_separation * axis
        future_second = center + 0.5 * future_separation * axis
        current_first = future_first - step_first
        current_second = future_second - step_second

        if not all(
            (
                point_clear_for_pair(current_first, radius_first, obstacles),
                point_clear_for_pair(future_first, radius_first, obstacles),
                point_clear_for_pair(current_second, radius_second, obstacles),
                point_clear_for_pair(future_second, radius_second, obstacles),
            )
        ):
            continue

        unintended = False
        for distractor in distractors:
            distractor_future = distractor.position + distractor.speed * distractor.direction
            for point, radius in (
                (current_first, radius_first),
                (future_first, radius_first),
                (current_second, radius_second),
                (future_second, radius_second),
            ):
                if np.linalg.norm(point - distractor.position) <= radius + distractor.radius + 0.15:
                    unintended = True
                if np.linalg.norm(point - distractor_future) <= radius + distractor.radius + 0.15:
                    unintended = True
            if unintended:
                break
        if unintended:
            continue

        first = MovingState(
            agent_id=0,
            position=current_first,
            direction=normalize(step_first),
            speed=float(np.linalg.norm(step_first)),
            radius=radius_first,
            base_speed=action.base_speed,
        )
        second = MovingState(
            agent_id=1,
            position=current_second,
            direction=normalize(step_second),
            speed=float(np.linalg.norm(step_second)),
            radius=radius_second,
            base_speed=action.base_speed,
        )

        actual_current = float(np.linalg.norm(current_first - current_second))
        actual_future = float(np.linalg.norm(future_first - future_second))
        metadata = {
            "side_code": -1.0,
            "margin_magnitude": margin,
            "current_radial_margin": actual_current - collision_distance,
            "future_radial_margin": actual_future - collision_distance,
            "action_mode_code": float(action.mode_code),
            "action_scale": action.scale,
            "repair_angle": float(rng.choice(ROTATION_ANGLES)),
        }
        return [first, second], metadata

    raise RuntimeError("Unable to place the targeted agent pair")


def attach_metadata(
    data: Data,
    *,
    scenario_id: int,
    split_code: int,
    interaction_code: int,
    case_code: int,
    focus_indices: Sequence[int],
    partner_id: int,
    transform_code: int,
    metadata: Dict[str, float],
) -> Data:
    focus_mask = torch.zeros(data.x.size(0), dtype=torch.bool)
    focus_mask[list(focus_indices)] = True
    data.focus_mask = focus_mask
    data.scenario_id = torch.tensor([scenario_id], dtype=torch.long)
    data.split_code = torch.tensor([split_code], dtype=torch.long)
    data.interaction_code = torch.tensor([interaction_code], dtype=torch.long)
    data.case_code = torch.tensor([case_code], dtype=torch.long)
    data.expected_focus_label = torch.tensor(
        [CASE_EXPECTED_LABELS[case_code]], dtype=torch.long
    )
    data.focus_partner_id = torch.tensor([partner_id], dtype=torch.long)
    data.transform_code = torch.tensor([transform_code], dtype=torch.long)

    diagnostic_keys = (
        "side_code",
        "margin_magnitude",
        "current_margin_x",
        "current_margin_y",
        "future_margin_x",
        "future_margin_y",
        "current_radial_margin",
        "future_radial_margin",
        "action_mode_code",
        "action_scale",
        "repair_angle",
    )
    for key in diagnostic_keys:
        value = metadata.get(key, float("nan"))
        setattr(data, key, torch.tensor([float(value)], dtype=torch.float32))
    return data


def generate_scenario_variants(
    scenario_id: int,
    split_code: int,
    seed: int,
) -> List[Data]:
    base_rng = np.random.default_rng(seed)
    obstacles, transform_code = sample_obstacles(base_rng)
    interaction_code = scenario_id % 2

    if interaction_code == INTERACTION_OBSTACLE:
        distractors = sample_safe_distractors(
            base_rng,
            count=NUM_MOVING_AGENTS - 1,
            first_agent_id=1,
            obstacles=obstacles,
        )
        focus_obstacle = obstacles[int(base_rng.integers(0, len(obstacles)))]
        focus_radius = float(base_rng.uniform(AGENT_RADIUS_MIN, AGENT_RADIUS_MAX))
    else:
        distractors = sample_safe_distractors(
            base_rng,
            count=NUM_MOVING_AGENTS - 2,
            first_agent_id=2,
            obstacles=obstacles,
        )
        radius_first = float(base_rng.uniform(AGENT_RADIUS_MIN, AGENT_RADIUS_MAX))
        radius_second = float(base_rng.uniform(AGENT_RADIUS_MIN, AGENT_RADIUS_MAX))

    variants = []
    for case_code, expected_label in enumerate(CASE_EXPECTED_LABELS):
        for attempt in range(100):
            rng = np.random.default_rng(seed + 10_000 * (case_code + 1) + attempt)
            if interaction_code == INTERACTION_OBSTACLE:
                focus, metadata = make_obstacle_focus_case(
                    rng,
                    obstacle=focus_obstacle,
                    radius=focus_radius,
                    case_code=case_code,
                )
                movers = [focus, *distractors]
                focus_indices = (0,)
                partner_id = focus_obstacle.obstacle_id
            else:
                focus_pair, metadata = make_agent_focus_case(
                    rng,
                    obstacles=obstacles,
                    distractors=distractors,
                    radius_first=radius_first,
                    radius_second=radius_second,
                    case_code=case_code,
                )
                movers = [*focus_pair, *distractors]
                focus_indices = (0, 1)
                partner_id = 1

            labels, _ = endpoint_labels(movers, obstacles, WORLD_SIZE)
            if all(int(labels[index]) == expected_label for index in focus_indices):
                data = build_graph(movers, obstacles, labels)
                attach_metadata(
                    data,
                    scenario_id=scenario_id,
                    split_code=split_code,
                    interaction_code=interaction_code,
                    case_code=case_code,
                    focus_indices=focus_indices,
                    partner_id=partner_id,
                    transform_code=transform_code,
                    metadata=metadata,
                )
                validate_raw7_graph(data)
                variants.append(data)
                break
        else:
            raise RuntimeError(
                f"Could not generate scenario={scenario_id} case={case_code}"
            )

    return variants


def generate_split(
    num_scenarios: int,
    split_code: int,
    seed: int,
    scenario_offset: int,
) -> List[Data]:
    graphs: List[Data] = []
    for local_scenario in range(num_scenarios):
        scenario_id = scenario_offset + local_scenario
        graphs.extend(
            generate_scenario_variants(
                scenario_id=scenario_id,
                split_code=split_code,
                seed=seed + local_scenario * 1_009,
            )
        )
    return graphs
