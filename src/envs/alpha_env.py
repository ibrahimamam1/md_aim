"""
alpha_env.py
------------
Single-agent intersection environment for the baseline.

Observation (47 values, normalized):
  Ego (7): [x, y, d_goal, speed, left, right, straight]
  Leader (5): [gap, speed, left, right, straight]
  + 5 cross-traffic neighbor slots, each 6 values:
    [rel_x, rel_y, other_speed, left, right, straight]
  + 5 attention mask values (1 = real neighbor, 0 = padding).

One-hot intention order: [left, right, straight].
Leader gap: ego front bumper to leader rear bumper [m].
Leader padding: [1.0, 0.0, 0.0, 0.0, 0.0].

Reward:
  Dense: +progress_reward (0.001) on each step with forward progress.
  Terminal: +goal_reward (+1) on success, fail_penalty (-1) on collision.
"""

import os
import sys
import numpy as np
from gymnasium.spaces import Box
from shapely.geometry import Point

# Ensure local imports resolve
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
# "No conflicting neighbor" sentinel for the raw-seconds safety gap (|d_eta|).
from base_env_single import Env_N, D_ETA_SAFE_SENTINEL

# Normalization maxima for the observation space.
# Positions: network x, y span [-100, 100] m (incoming edges start at +-100).
MAX_COORD = 100.0
# Relative neighbor position per axis: other - ego spans [-200, 200] m.
MAX_REL_COORD = 200.0
# Longest route: 88 m incoming + 24 m straight junction + 10 m outgoing = 122 m.
MAX_ROUTE_LENGTH = 122.0
# Actual speed cap in the environment: lane speed limit 13.89 m/s.
# vType max_speed=55 is not reached because the speed mode considers lane
# limits and speed_dev is 0.0. Verified for ego (RL) and NonRL vehicles.
MAX_SPEED = 13.89
# Same-path distance tolerance for leader selection [m].
SAME_PATH_TOLERANCE = 2.0


class AlphaEnv(Env_N):
    """Single-agent intersection environment."""

    def __init__(
        self,
        env_params,
        sim_params,
        network,
        simulator="traci",
        # Reward parameters
        goal_reward=1.0,
        fail_penalty=-1.0,
        progress_reward=0.001,
        # Telemetry conflict threshold
        d_eta_threshold=0.2,
        seed=None,
    ):
        self.max_neighbours = 5
        self.perception_radius = 100.0  # legacy telemetry default only

        # Ego: [x, y, d_goal, speed, left, right, straight]
        self.ego_obs_features = 7
        # Leader: [gap, speed, left, right, straight]
        self.leader_obs_features = 5
        # Neighbor: [rel_x, rel_y, speed, left, right, straight]
        self.neighbour_obs_features = 6
        self.routes = dict()
        self.intentions = dict()
        self.last_leader_info = None

        super().__init__(env_params, sim_params, network, simulator=simulator, seed=seed)

        # Action space: normalized acceleration in [-1, 1]
        self.action_space = Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)

        # Observation space:
        # 7 ego + 5 leader + 5 neighbor slots * 6 features + 5 mask = 47
        total_obs_len = (
            self.ego_obs_features
            + self.leader_obs_features
            + (self.neighbour_obs_features * self.max_neighbours)
            + self.max_neighbours
        )
        self.observation_space = Box(
            low=-1.0, high=1.0, shape=(total_obs_len,), dtype=np.float32
        )

        self.last_obs = np.zeros(self.observation_space.shape[0], dtype=np.float32)
        self.last_neighbors_info = []

        # Dense scalar reward parameters
        self.goal_reward = float(goal_reward)
        self.fail_penalty = float(fail_penalty)
        self.progress_reward = float(progress_reward)

        # Telemetry conflict threshold
        self.d_eta_threshold = float(d_eta_threshold)

        self._init_episode_telemetry()

    def _init_episode_telemetry(self):
        """Initializes or resets episode telemetry."""
        self.episode_telemetry = {
            # Safety metrics
            "near_collision_count": 0,
            "min_ttc": float("inf"),
            "min_safe_gap": D_ETA_SAFE_SENTINEL,
            "emergency_braking_count": 0,
            # Efficiency metrics
            "waiting_time": 0.0,
            "stops_count": 0,
            # Comfort metrics
            "accelerations": [],
            "jerks": [],
            "speeds": [],
            "max_deceleration": 0.0,
            # Reward diagnostics
            "reward_progress": 0.0,
            "reward_goal": 0.0,
            "reward_collision": 0.0,
            "reward_total": 0.0,
        }
        self._was_stopped = False

    def reset(self, *, seed=None, options=None):
        self._init_episode_telemetry()
        self.total_route_length = None
        self.last_valid_distance = 0.0
        self.prev_distance = 0.0
        self._last_step_cache = None
        self.routes = {}
        self.intentions = {}
        self.last_leader_info = None
        obs, info = super().reset(seed=seed, options=options)
        return obs, info

    def _compute_route_length(self, agent_id):
        """Computes total route length including junction internal lanes."""
        if agent_id is None:
            return 100.0
        try:
            traci = self.k.kernel_api
            route = traci.vehicle.getRoute(agent_id)
            if not route:
                return 100.0
            total_len = 0.0
            for i, edge in enumerate(route):
                lanes = [l for l in traci.lane.getIDList() if l.startswith(edge + "_")]
                edge_len = (
                    traci.lane.getLength(lanes[0])
                    if lanes
                    else self.k.network.edge_length(edge)
                )
                total_len += edge_len
                if i < len(route) - 1:
                    next_edge = route[i + 1]
                    links = traci.lane.getLinks(lanes[0]) if lanes else []
                    for link in links:
                        if link[0].startswith(next_edge + "_"):
                            internal_lane = link[4]
                            if (
                                internal_lane
                                and internal_lane in traci.lane.getIDList()
                            ):
                                total_len += traci.lane.getLength(internal_lane)
                            break
            return max(float(total_len), 1.0)
        except Exception:
            try:
                route = self.k.vehicle.get_route(agent_id)
                return max(
                    sum([self.k.network.edge_length(e) for e in route]), 100.0
                )
            except Exception:
                return 100.0

    def _update_routes(self):
        """Updates stored routes for active vehicles and removes departed."""
        current_ids = self.k.vehicle.get_ids()
        for veh_id in current_ids:
            if veh_id not in self.routes:
                self.routes[veh_id] = self.k.vehicle.get_route(veh_id)
        active_set = set(current_ids)
        for veh_id in list(self.routes.keys()):
            if veh_id not in active_set:
                del self.routes[veh_id]
        for veh_id in list(self.intentions.keys()):
            if veh_id not in active_set:
                del self.intentions[veh_id]

    def _intention_one_hot(self, veh_id):
        """Returns one-hot [left, right, straight] for a vehicle's route."""
        cached = self.intentions.get(veh_id)
        if cached is not None:
            return cached

        route = self.routes.get(veh_id)
        if not route:
            route = self.k.vehicle.get_route(veh_id) or ()
        macro = [edge for edge in route if not str(edge).startswith(":")]

        direction = None
        if len(macro) >= 2:
            direction = self.connection_dirs.get((macro[0], macro[1]))
            if direction is None:
                direction = self.connection_dirs.get((macro[0], macro[-1]))

        if direction == "l":
            one_hot = [1.0, 0.0, 0.0]
        elif direction == "r":
            one_hot = [0.0, 1.0, 0.0]
        else:
            one_hot = [0.0, 0.0, 1.0]

        self.intentions[veh_id] = one_hot
        return one_hot

    def _get_remaining_edges(self, ego_id):
        """Returns the edges of the ego's remaining path, in order."""
        route = self.routes.get(ego_id)
        if not route:
            route = self.k.vehicle.get_route(ego_id) or ()
        macro = [edge for edge in route if not str(edge).startswith(":")]
        current_edge = self.k.vehicle.get_edge(ego_id)

        if current_edge.startswith(":"):
            remaining = [current_edge]
            if macro and macro[-1] not in remaining:
                remaining.append(macro[-1])
            return remaining

        remaining = [current_edge]
        if current_edge in macro:
            idx = macro.index(current_edge)
            if idx + 1 < len(macro):
                next_edge = macro[idx + 1]
                internal = self.internal_connections.get(
                    (current_edge, next_edge)
                )
                if internal:
                    remaining.append(internal)
                remaining.append(next_edge)
        else:
            for edge in macro:
                if edge != current_edge and edge not in remaining:
                    remaining.append(edge)
        return remaining

    def _select_leader(self, ego_id, ego_line, ego_proj, ego_remaining_edges):
        """Finds the closest same-path vehicle ahead of the ego."""
        best = None
        for other_id in self.k.vehicle.get_ids():
            if other_id == ego_id:
                continue

            other_edge = self.k.vehicle.get_edge(other_id)
            if other_edge not in ego_remaining_edges:
                continue

            other_pos = self.k.vehicle.get_2d_position(other_id)
            if (
                other_pos is None
                or other_pos == -1001
                or other_pos == (-1001.0, -1001.0)
            ):
                continue

            other_point = Point(other_pos[0], other_pos[1])
            if ego_line.distance(other_point) > SAME_PATH_TOLERANCE:
                continue

            other_proj = ego_line.project(other_point)
            if other_proj <= ego_proj:
                continue

            other_length = self.k.vehicle.get_length(other_id)
            gap = max(
                0.0, other_proj - ego_proj - float(other_length or 0.0)
            )
            if best is None or gap < best["gap"]:
                best = {
                    "veh_id": other_id,
                    "gap": gap,
                    "speed": max(
                        self.k.vehicle.get_speed(other_id) or 0.0, 0.0
                    ),
                    "intention": self._intention_one_hot(other_id),
                }
        return best

    @staticmethod
    def _normalize(value, maximum, low, high):
        """Divides by maximum and clips to the observation range."""
        if maximum <= 0:
            return 0.0
        return float(np.clip(float(value) / float(maximum), low, high))

    def get_state(self):
        """Constructs the 47-dim attention observation vector."""
        self._update_routes()
        rl_ids = self.k.vehicle.get_rl_ids()
        if self.agent_id not in rl_ids:
            return self.last_obs

        obs, neighbors_info = self._get_local_observation(self.agent_id)
        self.last_obs = obs
        self.last_neighbors_info = neighbors_info
        return obs

    def _get_local_observation(self, ego_id):
        # 1. Ego state
        total_route_length = getattr(self, "total_route_length", None)
        if total_route_length is None or total_route_length <= 0:
            total_route_length = self._compute_route_length(ego_id)
            self.total_route_length = total_route_length

        ego_dis = self.k.vehicle.get_distance(ego_id)
        if ego_dis == -1001 or ego_dis is None:
            ego_dis = getattr(self, "last_valid_distance", 0.0)
        else:
            self.last_valid_distance = ego_dis

        dis_to_goal = max(0.0, total_route_length - ego_dis)
        ego_speed = max(self.k.vehicle.get_speed(ego_id) or 0.0, 0.0)

        pos_ret = self.k.vehicle.get_2d_position(ego_id)
        if pos_ret is None or pos_ret == -1001 or pos_ret == (-1001.0, -1001.0):
            return self.last_obs, []

        ego_x, ego_y = pos_ret
        ego_intention = self._intention_one_hot(ego_id)

        # Normalized ego state: [x, y, d_goal, speed, left, right, straight]
        obs_vector = [
            self._normalize(ego_x, MAX_COORD, -1.0, 1.0),
            self._normalize(ego_y, MAX_COORD, -1.0, 1.0),
            self._normalize(dis_to_goal, MAX_ROUTE_LENGTH, 0.0, 1.0),
            self._normalize(ego_speed, MAX_SPEED, 0.0, 1.0),
        ]
        obs_vector.extend(ego_intention)

        # 2. Ego future path and leader
        ego_line, ego_pos_on_edge = self._get_vehicle_polyline(ego_id)
        ego_point = Point(ego_x, ego_y)
        ego_proj = ego_line.project(ego_point)
        ego_remaining_edges = self._get_remaining_edges(ego_id)

        leader = self._select_leader(
            ego_id, ego_line, ego_proj, ego_remaining_edges
        )
        self.last_leader_info = leader
        if leader is None:
            # No leader: max gap, zero speed, zero one-hot.
            obs_vector.extend([1.0, 0.0, 0.0, 0.0, 0.0])
        else:
            obs_vector.append(
                self._normalize(leader["gap"], MAX_ROUTE_LENGTH, 0.0, 1.0)
            )
            obs_vector.append(
                self._normalize(leader["speed"], MAX_SPEED, 0.0, 1.0)
            )
            obs_vector.extend(leader["intention"])

        # 3. Cross-traffic neighbors whose paths intersect the ego path
        neighbors_info = []
        for other_id in self.k.vehicle.get_ids():
            if other_id == ego_id:
                continue

            other_edge = self.k.vehicle.get_edge(other_id)
            # Same-lane / same-path traffic belongs to the leader slot only.
            if other_edge in ego_remaining_edges:
                continue

            other_pos = self.k.vehicle.get_2d_position(other_id)
            if (
                other_pos is None
                or other_pos == -1001
                or other_pos == (-1001.0, -1001.0)
            ):
                continue
            other_x, other_y = other_pos
            distance = np.sqrt(
                (other_x - ego_x) ** 2 + (other_y - ego_y) ** 2
            )

            other_line, other_pos_on_edge = self._get_vehicle_polyline(
                other_id
            )
            intersection = ego_line.intersection(other_line)
            if intersection.is_empty:
                continue

            ego_dist_to_cp = 0.0
            other_dist_to_cp = 0.0
            geom_type = intersection.geom_type

            if geom_type in ["Point", "MultiPoint"]:
                if geom_type == "MultiPoint":
                    ego_proj_cp = min(
                        [ego_line.project(p) for p in intersection.geoms]
                    )
                    other_proj_cp = min(
                        [other_line.project(p) for p in intersection.geoms]
                    )
                else:
                    ego_proj_cp = ego_line.project(intersection)
                    other_proj_cp = other_line.project(intersection)
                ego_dist_to_cp = max(0.0, ego_proj_cp - ego_pos_on_edge)
                other_dist_to_cp = max(0.0, other_proj_cp - other_pos_on_edge)
            else:
                # LineString / MultiLineString / GeometryCollection (merge).
                candidates = []
                if hasattr(intersection, "geoms"):
                    for geom in intersection.geoms:
                        if hasattr(geom, "coords") and len(geom.coords) > 0:
                            candidates.append(Point(geom.coords[0]))
                        elif hasattr(geom, "geoms"):
                            for sub_geom in geom.geoms:
                                if (
                                    hasattr(sub_geom, "coords")
                                    and len(sub_geom.coords) > 0
                                ):
                                    candidates.append(Point(sub_geom.coords[0]))
                elif (
                    hasattr(intersection, "coords")
                    and len(intersection.coords) > 0
                ):
                    candidates.append(Point(intersection.coords[0]))
                if not candidates:
                    continue
                overlap_start = min(
                    candidates, key=lambda p: ego_line.project(p)
                )
                ego_dist_to_cp = max(
                    0.0, ego_line.project(overlap_start) - ego_pos_on_edge
                )
                other_dist_to_cp = max(
                    0.0, other_line.project(overlap_start) - other_pos_on_edge
                )

            other_speed = max(
                self.k.vehicle.get_speed(other_id) or 0.0, 0.0
            )
            other_intention = self._intention_one_hot(other_id)

            # Arrival-time gap in seconds: d_eta = ego ETA - other ETA.
            ego_eta = ego_dist_to_cp / max(ego_speed, 0.5)
            other_eta = other_dist_to_cp / max(other_speed, 0.5)
            delta_eta = ego_eta - other_eta

            neighbors_info.append(
                {
                    "veh_id": other_id,
                    "rel_x": other_x - ego_x,
                    "rel_y": other_y - ego_y,
                    "ego_dist_to_cp": ego_dist_to_cp,
                    "other_dist_to_cp": other_dist_to_cp,
                    "other_speed": other_speed,
                    "intention": other_intention,
                    "d_eta": delta_eta,
                    "distance": distance,
                }
            )

        # Sort by distance and take the five closest cross-traffic vehicles.
        neighbors_info.sort(key=lambda n: n["distance"])
        neighbors_info = neighbors_info[: self.max_neighbours]

        for neighbor in neighbors_info:
            obs_vector.append(
                self._normalize(neighbor["rel_x"], MAX_REL_COORD, -1.0, 1.0)
            )
            obs_vector.append(
                self._normalize(neighbor["rel_y"], MAX_REL_COORD, -1.0, 1.0)
            )
            obs_vector.append(
                self._normalize(
                    neighbor["other_speed"], MAX_SPEED, 0.0, 1.0
                )
            )
            obs_vector.extend(neighbor["intention"])

        # Padding for missing neighbors: zero values, mask marks padding.
        num_actual = len(neighbors_info)
        if num_actual < self.max_neighbours:
            for _ in range(self.max_neighbours - num_actual):
                obs_vector.extend([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

        # Attention mask: 1.0 for a real neighbor, 0.0 for padding.
        neighbor_mask = [1.0] * num_actual + [0.0] * (
            self.max_neighbours - num_actual
        )
        obs_vector.extend(neighbor_mask)

        obs_array = np.array(obs_vector, dtype=np.float32)
        return obs_array, neighbors_info

    def _apply_rl_actions(self, rl_action):
        max_accel = self.env_params.additional_params["max_accel"]
        max_decel = self.env_params.additional_params["max_decel"]

        try:
            action_val = (
                float(rl_action[0])
                if isinstance(rl_action, (list, np.ndarray))
                else float(rl_action)
            )
        except (TypeError, ValueError):
            action_val = 0.0

        if np.isnan(action_val) or np.isinf(action_val):
            action_val = 0.0
        action_val = float(np.clip(action_val, -1.0, 1.0))

        if action_val >= 0:
            real_action = action_val * max_accel
        else:
            real_action = action_val * max_decel

        if self.agent_id in self.k.vehicle.get_ids():
            self.k.vehicle.apply_acceleration([self.agent_id], [real_action])

    def additional_command(self):
        for veh_id in self.k.vehicle.get_human_ids():
            self.k.vehicle.set_observed(veh_id)

    def compute_conflict_features(self, neighbors_info):
        """Computes minimum TTC and arrival-time gap telemetry."""
        min_d_eta = D_ETA_SAFE_SENTINEL
        min_ttc = float("inf")
        if neighbors_info:
            ego_speed = 0.0
            if self.agent_id in self.k.vehicle.get_ids():
                ego_speed = max(self.k.vehicle.get_speed(self.agent_id) or 0.0, 0.0)

            for n in neighbors_info:
                d_eta = abs(float(n.get("d_eta", D_ETA_SAFE_SENTINEL)))
                dist = float(n.get("distance", self.perception_radius))
                ego_dist_cp = float(n.get("ego_dist_to_cp", self.perception_radius))
                other_dist_cp = float(n.get("other_dist_to_cp", self.perception_radius))
                other_speed = float(n.get("other_speed", 0.0))

                ego_time_to_cp = ego_dist_cp / max(ego_speed, 0.5)
                other_time_to_cp = other_dist_cp / max(other_speed, 0.5)

                if abs(ego_time_to_cp - other_time_to_cp) < 2.0:
                    ttc_est = min(ego_time_to_cp, other_time_to_cp)
                else:
                    ttc_est = (
                        dist / max(ego_speed - other_speed, 0.5)
                        if ego_speed > other_speed
                        else float("inf")
                    )

                if ttc_est > 0:
                    min_ttc = min(min_ttc, ttc_est)
                min_d_eta = min(min_d_eta, d_eta)

        return {
            "min_ttc": float(min_ttc),
            "min_d_eta": float(min_d_eta),
        }

    def compute_reward_components(self, agent_id, fail, goal_reached):
        """Returns (r_prog, r_goal, r_collision)."""
        if fail:
            return 0.0, 0.0, float(self.fail_penalty)

        if goal_reached:
            return 0.0, float(self.goal_reward), 0.0

        if agent_id not in self.k.vehicle.get_ids():
            return 0.0, 0.0, 0.0

        # Progress reward: fixed bonus when distance advanced since last step.
        ego_dis = self.k.vehicle.get_distance(agent_id)
        if ego_dis is None or ego_dis == -1001:
            ego_dis = getattr(self, "last_valid_distance", 0.0)
        elif ego_dis < 0:
            ego_dis = 0.0
        else:
            self.last_valid_distance = ego_dis

        r_prog = 0.0
        prev_dis = getattr(self, "prev_distance", 0.0)
        if ego_dis > prev_dis:
            r_prog = float(self.progress_reward)
        self.prev_distance = ego_dis
        return r_prog, 0.0, 0.0

    def compute_reward(self, agent_id, fail, goal_reached):
        """Computes the scalar step reward."""
        neighbors_info = getattr(self, "last_neighbors_info", []) or []
        conflict_info = self.compute_conflict_features(neighbors_info)

        r_prog, r_goal, r_col = self.compute_reward_components(
            agent_id, fail=fail, goal_reached=goal_reached
        )
        scalar_reward = float(r_prog + r_goal + r_col)

        self._last_step_cache = {
            "r_progress": r_prog,
            "r_goal": r_goal,
            "r_collision": r_col,
            "scalar_reward": scalar_reward,
            "conflict_info": conflict_info,
            "crashed": bool(fail),
            "goal_reached": bool(goal_reached),
        }
        return scalar_reward

    def step(self, action):
        obs, _raw_scalar_reward, terminated, truncated, infos = super().step(action)

        cache = self._last_step_cache
        r_prog = cache["r_progress"]
        r_goal = cache["r_goal"]
        r_col = cache["r_collision"]
        scalar_reward = cache["scalar_reward"]
        conflict_info = cache["conflict_info"]
        crashed = cache["crashed"]
        goal_reached = cache["goal_reached"]

        self._update_episode_telemetry(
            scalar_reward,
            conflict_info,
            r_prog=r_prog,
            r_goal=r_goal,
            r_col=r_col,
        )

        if terminated or truncated:
            infos["episode_telemetry"] = self._compile_final_telemetry(
                crashed, goal_reached
            )

        return obs, scalar_reward, terminated, truncated, infos

    def _update_episode_telemetry(
        self,
        scalar_reward,
        conflict_info,
        r_prog=0.0,
        r_goal=0.0,
        r_col=0.0,
    ):
        self.episode_telemetry["reward_progress"] += float(r_prog)
        self.episode_telemetry["reward_goal"] += float(r_goal)
        self.episode_telemetry["reward_collision"] += float(r_col)
        self.episode_telemetry["reward_total"] += float(scalar_reward)

        if (
            conflict_info["min_d_eta"] < self.d_eta_threshold
            or conflict_info["min_ttc"] < 1.5
        ):
            self.episode_telemetry["near_collision_count"] += 1

        self.episode_telemetry["min_ttc"] = min(
            self.episode_telemetry["min_ttc"], conflict_info["min_ttc"]
        )
        self.episode_telemetry["min_safe_gap"] = min(
            self.episode_telemetry["min_safe_gap"], conflict_info["min_d_eta"]
        )

        if self.agent_id in self.k.vehicle.get_ids():
            speed = float(self.k.vehicle.get_speed(self.agent_id) or 0.0)
            accel = self._get_current_accel(self.agent_id)

            self.episode_telemetry["speeds"].append(speed)
            self.episode_telemetry["accelerations"].append(accel)

            if accel < -3.0:
                self.episode_telemetry["emergency_braking_count"] += 1
            if accel < self.episode_telemetry["max_deceleration"]:
                self.episode_telemetry["max_deceleration"] = accel

            if speed < 0.2:
                self.episode_telemetry["waiting_time"] += self.sim_step
                if not self._was_stopped:
                    self.episode_telemetry["stops_count"] += 1
                    self._was_stopped = True
            else:
                self._was_stopped = False

            if len(self.episode_telemetry["accelerations"]) > 1:
                prev_accel = self.episode_telemetry["accelerations"][-2]
                jerk = (accel - prev_accel) / max(self.sim_step, 1e-4)
                self.episode_telemetry["jerks"].append(float(jerk))

    def _compile_final_telemetry(self, crashed, goal_reached):
        accels = (
            np.array(self.episode_telemetry["accelerations"], dtype=np.float32)
            if self.episode_telemetry["accelerations"]
            else np.zeros(1)
        )
        jerks = (
            np.array(self.episode_telemetry["jerks"], dtype=np.float32)
            if self.episode_telemetry["jerks"]
            else np.zeros(1)
        )
        speeds = (
            np.array(self.episode_telemetry["speeds"], dtype=np.float32)
            if self.episode_telemetry["speeds"]
            else np.zeros(1)
        )

        traversal_time = self.telemetry.get("agent_finish_time") or self.time_counter
        spawn_time = self.telemetry.get("agent_spawn_time") or 0.0
        duration = max(0.0, traversal_time - spawn_time)

        min_ttc = self.episode_telemetry["min_ttc"]
        if np.isinf(min_ttc):
            min_ttc = 99.0

        return {
            "collision": 1 if crashed else 0,
            "success": 1 if goal_reached else 0,
            "progress_reward": float(self.episode_telemetry["reward_progress"]),
            "goal_reward": float(self.episode_telemetry["reward_goal"]),
            "collision_penalty": float(
                self.episode_telemetry["reward_collision"]
            ),
            "total_reward": float(self.episode_telemetry["reward_total"]),
            "near_collision_count": int(
                self.episode_telemetry["near_collision_count"]
            ),
            "min_ttc": float(min_ttc),
            "min_safe_gap": float(self.episode_telemetry["min_safe_gap"]),
            "emergency_braking_count": int(
                self.episode_telemetry["emergency_braking_count"]
            ),
            "traversal_time": float(duration),
            "waiting_time": float(self.episode_telemetry["waiting_time"]),
            "average_speed": float(np.mean(speeds)),
            "stops_count": int(self.episode_telemetry["stops_count"]),
            "max_deceleration": float(
                self.episode_telemetry["max_deceleration"]
            ),
            "mean_abs_jerk": float(np.mean(np.abs(jerks))),
            "jerk_variance": float(np.var(jerks)),
        }
