"""
traffic_scenarios.py
--------------------
Evaluation traffic scenarios S1..S5.

S1: All low (150 veh/h on N, S, E).
S2: Mixed medium-low (two edges at 275, one fixed edge at 150).
S3: All medium (275 veh/h on N, S, E).
S4: Mixed medium-high (two edges at 275, one fixed edge at 400).
S5: All high (400 veh/h on N, S, E).

The West edge (E#L-X) is the ego spawn edge. It has no background inflow.
"""

import os
import sys
from copy import deepcopy

sys.path.append(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from networks.asymetric_random import AsymmetricRandomNetwork

from flow.core.params import (
    VehicleParams,
    NetParams,
    InitialConfig,
    TrafficLightParams,
    EnvParams,
    SumoParams,
    SumoCarFollowingParams,
    InFlows,
)
from flow.controllers import RLController, IDMController

LOW_RATE = 150
MEDIUM_RATE = 275
HIGH_RATE = 400
NON_WEST_EDGES = ("N", "S", "E")


def build_inflows(traffic_rate, rl_prob=0.8, warmup_steps=50):
    """Builds InFlows from directional traffic rates (veh/hour)."""
    inflow = InFlows()
    inflow.add(
        veh_type="NonRL",
        edge="E#T-X",
        probability=traffic_rate["N"] / 3600.0,
        depart_lane=0,
        depart_speed=0,
        begin=1,
        color="green",
    )
    inflow.add(
        veh_type="NonRL",
        edge="E#R-X",
        probability=traffic_rate["E"] / 3600.0,
        depart_lane=0,
        depart_speed=0,
        begin=1,
        color="green",
    )
    inflow.add(
        veh_type="NonRL",
        edge="E#D-X",
        probability=traffic_rate["S"] / 3600.0,
        depart_lane=0,
        depart_speed=0,
        begin=1,
        color="green",
    )
    # No background traffic on the ego spawn edge (West / E#L-X).
    inflow.add(
        veh_type="RL",
        edge="E#L-X",
        probability=rl_prob,
        depart_lane=0,
        depart_speed=0,
        begin=warmup_steps,
        color="blue",
    )
    return inflow


def get_scenario_definition(scenario_id, root_dir):
    """Returns the complete parameter configuration for S1..S5."""
    scen = scenario_id.upper()
    net_dir = os.path.join(root_dir, "networks")

    min_gap = 2.5
    max_accel = 2.6
    max_decel = 4.5
    max_speed = 55.0
    horizon = 180
    sim_step = 0.25
    warmup_steps = 50

    net_file = os.path.join(net_dir, "100m_right_before_left.net.xml")
    net_class = AsymmetricRandomNetwork
    perception_radius_override = None

    non_rl_min_gap = 2.5
    non_rl_tau = 0.8
    non_rl_accel = 2.6
    non_rl_decel = 4.5
    non_rl_speed_factor = 1.0
    non_rl_speed_dev = 0.1
    non_rl_impatience = 0.0

    if scen == "S1":
        traffic_rates = {"N": LOW_RATE, "S": LOW_RATE, "W": 0, "E": LOW_RATE}
        desc = f"S1 - All Low ({LOW_RATE} veh/h on N, S, E)"

    elif scen == "S2":
        # Fixed layout for reproducibility: N low, S and E medium.
        low_edge = "N"
        traffic_rates = {
            edge: (LOW_RATE if edge == low_edge else MEDIUM_RATE)
            for edge in NON_WEST_EDGES
        }
        traffic_rates["W"] = 0
        desc = (
            f"S2 - Mixed Medium-Low (N {LOW_RATE} veh/h, S/E {MEDIUM_RATE} veh/h)"
        )

    elif scen == "S3":
        traffic_rates = {
            "N": MEDIUM_RATE,
            "S": MEDIUM_RATE,
            "W": 0,
            "E": MEDIUM_RATE,
        }
        desc = f"S3 - All Medium ({MEDIUM_RATE} veh/h on N, S, E)"

    elif scen == "S4":
        # Fixed layout for reproducibility: N high, S and E medium.
        high_edge = "N"
        traffic_rates = {
            edge: (HIGH_RATE if edge == high_edge else MEDIUM_RATE)
            for edge in NON_WEST_EDGES
        }
        traffic_rates["W"] = 0
        desc = f"S4 - Mixed Medium-High (N {HIGH_RATE} veh/h, S/E {MEDIUM_RATE} veh/h)"

    elif scen == "S5":
        traffic_rates = {
            "N": HIGH_RATE,
            "S": HIGH_RATE,
            "W": 0,
            "E": HIGH_RATE,
        }
        desc = f"S5 - All High ({HIGH_RATE} veh/h on N, S, E)"

    else:
        raise ValueError(f"Unknown scenario ID: {scenario_id}. Choose S1..S5.")

    inflows = build_inflows(traffic_rates, rl_prob=0.8, warmup_steps=warmup_steps)

    vehicles = VehicleParams()
    rl_cfp = SumoCarFollowingParams(
        speed_mode=0,
        accel=max_accel,
        decel=max_decel,
        sigma=0.0,
        tau=0.8,
        min_gap=min_gap,
        max_speed=max_speed,
        speed_factor=1.0,
        speed_dev=0.1,
        impatience=0.0,
        car_follow_model="IDM",
    )
    non_rl_cfp = SumoCarFollowingParams(
        speed_mode=31,
        accel=non_rl_accel,
        decel=non_rl_decel,
        sigma=0.0,
        tau=non_rl_tau,
        min_gap=non_rl_min_gap,
        max_speed=max_speed,
        speed_factor=non_rl_speed_factor,
        speed_dev=non_rl_speed_dev,
        impatience=non_rl_impatience,
        car_follow_model="IDM",
    )
    vehicles.add(
        veh_id="RL",
        acceleration_controller=(RLController, {}),
        initial_speed=0,
        num_vehicles=0,
        car_following_params=rl_cfp,
        lane_change_params=None,
        color="blue",
    )
    vehicles.add(
        veh_id="NonRL",
        acceleration_controller=(IDMController, {}),
        initial_speed=0,
        num_vehicles=0,
        car_following_params=non_rl_cfp,
        lane_change_params=None,
        color="red",
    )

    net_params = NetParams(osm_path=None, template=net_file, inflows=inflows)
    initial_config = InitialConfig(
        shuffle=False,
        spacing="uniform",
        min_gap=12,
        perturbation=5.0,
        x0=5,
        bunching=0,
        lanes_distribution=float("inf"),
        edges_distribution=["E#D-X", "E#L-X", "E#R-X", "E#T-X"],
    )
    env_params = EnvParams(
        additional_params={
            "max_accel": max_accel,
            "max_decel": max_decel,
            "target_velocity": max_speed,
            "sort_vehicles": False,
        },
        horizon=horizon,
        warmup_steps=warmup_steps,
        sims_per_step=1,
        evaluate=False,
        clip_actions=True,
    )
    sim_params = SumoParams(
        port=None,
        sim_step=sim_step,
        lateral_resolution=None,
        no_step_log=True,
        render=False,
        save_render=False,
        sight_radius=25,
        show_radius=False,
        pxpm=2,
        force_color_update=False,
        overtake_right=False,
        seed=42,
        restart_instance=True,
        print_warnings=False,
        teleport_time=0,
        num_clients=1,
        color_by_speed=False,
        use_ballistic=False,
    )

    return {
        "scenario_id": scen,
        "description": desc,
        "traffic_rates": traffic_rates,
        "net_file": net_file,
        "net_class": net_class,
        "vehicles": vehicles,
        "net_params": net_params,
        "initial_config": initial_config,
        "env_params": env_params,
        "sim_params": sim_params,
        "perception_radius_override": perception_radius_override,
    }


def create_scenario_env(
    scenario_id,
    root_dir,
    render=False,
    seed=None,
    port=None,
    **env_kwargs,
):
    """Creates an AlphaEnv configured for the specified scenario."""
    from src.envs.alpha_env import AlphaEnv

    scen_def = get_scenario_definition(scenario_id, root_dir)
    sim_params = deepcopy(scen_def["sim_params"])
    sim_params.render = render
    if port is not None:
        sim_params.port = int(port)
    if seed is not None:
        sim_params.seed = int(seed)

    net = scen_def["net_class"](
        name=f"Scenario_{scenario_id}",
        vehicles=deepcopy(scen_def["vehicles"]),
        net_params=scen_def["net_params"],
        initial_config=scen_def["initial_config"],
        traffic_lights=TrafficLightParams(),
    )

    env = AlphaEnv(
        env_params=scen_def["env_params"],
        sim_params=sim_params,
        network=net,
        simulator="traci",
        perception_radius_override=scen_def["perception_radius_override"],
        seed=seed,
        **env_kwargs,
    )
    return env
