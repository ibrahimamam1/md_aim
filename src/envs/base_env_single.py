"""Base environment class. This is the parent of all other environments."""
from abc import ABCMeta, abstractmethod
from copy import deepcopy
import os
import atexit
import numpy as np
import random
import gymnasium as gym
from traci.exceptions import FatalTraCIError
from traci.exceptions import TraCIException
from shapely.geometry import LineString
import sumolib

# "No conflicting neighbor" sentinel for the raw-seconds safety gap (|d_eta|).
# Matches the old normalized "1.0 = safe" convention: with the previous tanh
# scaling, raw d_eta = 5 s encoded to ~0.76 and anything >= 5 s was treated as
# fully separated. AlphaEnv uses this constant.
D_ETA_SAFE_SENTINEL = 5.0
from flow.core.kernel import Kernel

# Fallback mapping of (incoming edge, outgoing edge) -> internal junction edge.
# This matches 100m_right_before_left.net.xml. The per-network mapping is read
# from the loaded net.xml at runtime (see Env_N._build_connection_maps), because
# internal-edge numbering depends on how netconvert generated the junction.
DEFAULT_INTERNAL_CONNECTIONS = {
    ('E#D-X', 'E#X-R'): ':X_6',
    ('E#D-X', 'E#X-T'): ':X_7',
    ('E#D-X', 'E#X-L'): ':X_8',
    ('E#L-X', 'E#X-D'): ':X_9',
    ('E#L-X', 'E#X-R'): ':X_10',
    ('E#L-X', 'E#X-T'): ':X_11',
    ('E#R-X', 'E#X-T'): ':X_3',
    ('E#R-X', 'E#X-L'): ':X_4',
    ('E#R-X', 'E#X-D'): ':X_5',
    ('E#T-X', 'E#X-L'): ':X_0',
    ('E#T-X', 'E#X-D'): ':X_1',
    ('E#T-X', 'E#X-R'): ':X_2',
}

# Turn direction ('l', 's', 'r') for each (incoming, outgoing) connection.
# This matches 100m_right_before_left.net.xml and is used as a fallback when
# the net.xml does not provide the 'dir' attribute.
DEFAULT_CONNECTION_DIRS = {
    ('E#D-X', 'E#X-R'): 'r',
    ('E#D-X', 'E#X-T'): 's',
    ('E#D-X', 'E#X-L'): 'l',
    ('E#L-X', 'E#X-D'): 'r',
    ('E#L-X', 'E#X-R'): 's',
    ('E#L-X', 'E#X-T'): 'l',
    ('E#R-X', 'E#X-T'): 'r',
    ('E#R-X', 'E#X-L'): 's',
    ('E#R-X', 'E#X-D'): 'l',
    ('E#T-X', 'E#X-L'): 'r',
    ('E#T-X', 'E#X-D'): 's',
    ('E#T-X', 'E#X-R'): 'l',
}

def port_is_available(port):
    """True if a SUMO/traci listener could bind ``port`` right now."""
    import socket
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        # SUMO binds INADDR_ANY, and SO_REUSEADDR reproduces its behaviour for
        # sockets left in TIME_WAIT, so this matches what SUMO will actually do.
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("0.0.0.0", int(port)))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def _listening_inodes(port):
    """Inodes of the listening TCP sockets bound to ``port`` (Linux only)."""
    inodes = set()
    for path in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            with open(path) as f:
                next(f)  # header
                for line in f:
                    parts = line.split()
                    if len(parts) < 10 or parts[3] != "0A":  # 0A == LISTEN
                        continue
                    if int(parts[1].rsplit(":", 1)[1], 16) == int(port):
                        inodes.add(parts[9])
        except (OSError, StopIteration, ValueError, IndexError):
            continue
    return inodes


def _proc_cmdline(pid):
    try:
        with open("/proc/%d/cmdline" % pid, "rb") as f:
            raw = f.read().decode("utf-8", "replace")
    except OSError:
        return ""
    return " ".join(raw.split("\x00")).strip()


def port_owner(port):
    """Best-effort ``(pid, cmdline)`` of the process listening on ``port``."""
    inodes = _listening_inodes(port)
    if not inodes:
        return None
    wanted = {"socket:[%s]" % inode for inode in inodes}
    try:
        pids = [int(entry) for entry in os.listdir("/proc") if entry.isdigit()]
    except OSError:
        return None
    for pid in pids:
        try:
            fds = os.listdir("/proc/%d/fd" % pid)
        except OSError:
            continue
        for fd in fds:
            try:
                if os.readlink("/proc/%d/fd/%s" % (pid, fd)) in wanted:
                    return pid, _proc_cmdline(pid)
            except OSError:
                continue
    return None


def check_ports_available(ports):
    """Raise RuntimeError naming every port in ``ports`` that is already taken.

    A caller-supplied port only helps if nothing else is listening on it:
    otherwise SUMO exits with "Address already in use" and traci retries for
    ~10 s before giving up, which surfaces as a bare EOFError (or a broken
    connection) when the env runs inside a SubprocVecEnv worker.
    """
    busy = [int(port) for port in ports if not port_is_available(port)]
    if not busy:
        return

    details = []
    for port in busy:
        owner = port_owner(port)
        if owner is None:
            details.append("  port %d: already in use (owner not identifiable)" % port)
        else:
            pid, cmdline = owner
            details.append("  port %d: pid %d: %s" % (port, pid, cmdline[:160] or "<unknown>"))

    raise RuntimeError(
        "SUMO/traci port(s) already in use, so SUMO cannot bind them:\n"
        + "\n".join(details)
        + "\nAnother SUMO/Flow run is probably still alive. Stop that process, or "
          "choose a free --port / SUMO_PORT (multi-worker runs reserve "
          "NUM_WORKERS consecutive ports starting at the given one)."
    )


class Env_N(gym.Env, metaclass=ABCMeta):
    """Base environment class for the single-agent baseline."""

    def __init__(self,
                 env_params,
                 sim_params,
                 network=None,
                 simulator='traci',
                 seed=None,
                 ):
        
        self.agent_id = None 
        self.env_params = env_params
        self.network = network
        self.net_params = self.network.net_params
        self.initial_config = self.network.initial_config
        self.sim_params = deepcopy(sim_params)
        self._explicit_seed = int(seed) if seed is not None else None
        self._episode_seed_offset = 0
        if self._explicit_seed is not None:
            self.sim_params.seed = self._explicit_seed
            self._seed_random_generators(self._explicit_seed)
        
        # Keep a caller-supplied port; otherwise generate a unique one to
        # prevent collisions during parallel training.
        if self.sim_params.port is None:
            self.sim_params.port = sumolib.miscutils.getFreeSocketPort()
        else:
            # Fail fast and say who holds the port instead of letting SUMO
            # silently retry and the worker die with an opaque EOFError.
            check_ports_available([self.sim_params.port])
        
        self.time_counter = 0
        self.step_counter = 0
        self.initial_state = {}

        self.sim_step = sim_params.sim_step
        self.simulator = simulator

        # Telemetry Accumulators
        self._init_telemetry()

        # --- FLOW KERNEL INITIALIZATION ---
        self.k = Kernel(simulator=self.simulator, sim_params=self.sim_params)
        self.k.network.generate_network(self.network)
        self.k.vehicle.initialize(deepcopy(self.network.vehicles))
        
        kernel_api = self.k.simulation.start_simulation(
            network=self.k.network, sim_params=self.sim_params)
        
        self.k.pass_api(kernel_api)
        self.initial_ids = deepcopy(self.network.vehicles.ids)

        # Snapshot for restarts
        self.k.vehicle.kernel_api = None
        self.k.vehicle.master_kernel = None
        self.initial_vehicles = deepcopy(self.k.vehicle)
        self.k.vehicle.kernel_api = self.k.kernel_api
        self.k.vehicle.master_kernel = self.k

        # Snapshot for junctions
        self.k.junction.kernel_api = None
        self.k.junction.master_kernel = None
        self.initial_junction = deepcopy(self.k.junction)
        self.k.junction.kernel_api = self.k.kernel_api
        self.k.junction.master_kernel = self.k

        self.setup_initial_state()

        # (in->out) -> internal edge and internal edge -> (out) mappings, parsed
        # from the network's <connection> table at runtime so the geometry is
        # correct for whichever net.xml is loaded.
        self.internal_connections, self.internal_to_out = self._build_connection_maps()

        atexit.register(self.terminate)

    def restart_simulation(self, sim_params):
        """Restart the simulation."""
        self.k.close()
        if self.simulator == 'traci':
            if hasattr(self.k, 'simulation') and self.k.simulation is not None:
                sim = self.k.simulation
                if hasattr(sim, 'sumo_proc') and sim.sumo_proc is not None:
                    proc = sim.sumo_proc
                    for stream in (proc.stdin, proc.stdout, proc.stderr):
                        if stream is not None:
                            try:
                                stream.close()
                            except Exception:
                                pass
                    try:
                        proc.kill()
                        proc.wait(timeout=0.5)
                    except Exception:
                        pass
                    sim.sumo_proc = None

        self.k.network.generate_network(self.network)
        self.k.vehicle.initialize(deepcopy(self.network.vehicles))
        kernel_api = self.k.simulation.start_simulation(
            network=self.k.network, sim_params=self.sim_params)
        self.k.pass_api(kernel_api)
        self.setup_initial_state()

    # --- TELEMETRY HELPERS ---
    def _seed_random_generators(self, seed):
        """Seed the RNGs used by route generation."""
        seed = int(seed)
        random.seed(seed)
        np.random.seed(seed % (2 ** 32))

    def _init_telemetry(self):
        """Resets telemetry storage for a new episode (Agent Only)."""
        self.telemetry = {
            # --- Agent-only telemetry ---
            "agent_speeds": [],          # List of speeds for every step agent is alive
            "agent_accelerations": [],   # List of accels for every step agent is alive
            "agent_times": [],           # List of times since spawn for every step agent is alive
            "agent_distances": [],       # List of cumulative distance for every step agent is alive
            "agent_jerks": [],           # List of jerk values for every step agent is alive
            "agent_spawn_time": None,    # Time step agent first appeared
            "agent_finish_time": None,   # Time step agent left (success or crash)
            "agent_total_distance": 0.0, # Approximate distance travelled
        }

    def _get_current_accel(self, veh_id):
        """Return the current acceleration from SUMO in m/s^2."""
        try:
            accel = self.k.kernel_api.vehicle.getAcceleration(veh_id)
        except Exception:
            accel = None
        if accel is None:
            accel = self.k.vehicle.get_accel(veh_id)
        return float(accel) if accel is not None else 0.0

    def _update_telemetry_step(self):
        """
        Updates internal accumulators for the specific RL agent only.
        """
        current_time = self.time_counter
        
        # If agent hasn't spawned or is already gone, do nothing
        if self.agent_id is None:
            return

        # Check if agent is currently in the network
        if self.agent_id in self.k.vehicle.get_ids():
            # 1. Capture Spawn Time
            if self.telemetry["agent_spawn_time"] is None:
                self.telemetry["agent_spawn_time"] = current_time

            # 2. Get Agent Physics
            speed = self.k.vehicle.get_speed(self.agent_id)
            if speed is None:
                speed = 0.0
            accel = self._get_current_accel(self.agent_id)
            
            # 3. Update Stats
            self.telemetry["agent_speeds"].append(float(speed))
            self.telemetry["agent_total_distance"] += speed * self.sim_step
            self.telemetry["agent_distances"].append(float(self.telemetry["agent_total_distance"]))

            rel_time = current_time - self.telemetry["agent_spawn_time"] if self.telemetry["agent_spawn_time"] is not None else 0.0
            self.telemetry["agent_times"].append(float(rel_time))

            if len(self.telemetry["agent_accelerations"]) > 0:
                prev_accel = self.telemetry["agent_accelerations"][-1]
                jerk = (accel - prev_accel) / max(self.sim_step, 1e-5)
            else:
                jerk = 0.0

            self.telemetry["agent_accelerations"].append(float(accel))
            self.telemetry["agent_jerks"].append(float(jerk))

        # 4. Check Collisions specifically for this agent
        colliding_ids = self.k.kernel_api.simulation.getCollidingVehiclesIDList()
        if self.agent_id in colliding_ids:
            self.telemetry["agent_finish_time"] = current_time

    def _compute_telemetry_stats(self):
        """Returns the raw agent statistics when the episode ends."""
        return {
            "agent_times": list(self.telemetry["agent_times"]),
            "agent_distances": list(self.telemetry["agent_distances"]),
            "agent_speeds": list(self.telemetry["agent_speeds"]),
            "agent_accelerations": list(self.telemetry["agent_accelerations"]),
            "agent_jerks": list(self.telemetry["agent_jerks"]),
        }
    
    def step(self, action):
        """
        Advance the environment by one step.
        """
        # Snapshot of agents before step
        sorted_ids = set(self.sorted_ids)
        if self.agent_id in sorted_ids:
            self.apply_rl_actions(action) 
        if hasattr(self, "additional_command"):
            self.additional_command()
        
        # 2. Simulation Step (Inner Loop)
        for inner_step in range(self.env_params.sims_per_step):
            self.time_counter += self.sim_step
            self.step_counter += 1
            
            self._apply_non_rl_controls()
                
            # Advance Simulator
            self.k.simulation.simulation_step()
            self.k.update(reset=False)

            self._update_telemetry_step()

        # 3. Retrieve Observations
        obs = self.get_state()
        colliding_ids = set(self.k.kernel_api.simulation.getCollidingVehiclesIDList())
        rl_ids_set = set(self.k.vehicle.get_rl_ids())
        rl_crash_ids = colliding_ids & rl_ids_set  # Only RL vehicles that actually crashed
        
        crashed = self.agent_id in rl_crash_ids
        goal_reached = (self.agent_id not in self.sorted_ids) and not crashed  #agent spawned then left
        truncated = (self.time_counter >= self.env_params.horizon)
       
        # Only terminate if an RL agent crashed OR successfully arrived
        terminated = crashed or goal_reached
        
        if goal_reached and self.telemetry["agent_finish_time"] is None:
            self.telemetry["agent_finish_time"] = self.time_counter
        
        reward = self.compute_reward(self.agent_id, crashed, goal_reached)
        
        # --- COMPUTE TELEMETRY ---
        telemetry_stats = None
        if (terminated or truncated):
            telemetry_stats = self._compute_telemetry_stats()
        
        infos = {}
        if telemetry_stats is not None:
            infos["telemetry"] = telemetry_stats
        return obs, reward, terminated, truncated, infos

    def _apply_non_rl_controls(self):
        """Helper to handle IDM/LaneChange controllers for non-RL vehicles."""
        if len(self.k.vehicle.get_controlled_ids()) > 0:
            accel = []
            for veh_id in self.k.vehicle.get_controlled_ids():
                action = self.k.vehicle.get_acc_controller(veh_id).get_action(self)
                accel.append(action)
            self.k.vehicle.apply_acceleration(
                self.k.vehicle.get_controlled_ids(), accel)

        if len(self.k.vehicle.get_controlled_lc_ids()) > 0:
            direction = []
            for veh_id in self.k.vehicle.get_controlled_lc_ids():
                target_lane = self.k.vehicle.get_lane_changing_controller(veh_id).get_action(self)
                direction.append(target_lane)
            self.k.vehicle.apply_lane_change(
                self.k.vehicle.get_controlled_lc_ids(), direction=direction)

    def reset(self, *, seed=None, options=None):
        """
        Reset the environment with a spawn safety valve.
        """
        # --- RESET TELEMETRY ---
        self._init_telemetry()
        # -----------------------

        # Call parent reset (if using gymnasium.Env, though Env_N inherits directly from gym.Env)
        super().reset(seed=seed)
        
        self.last_neighbors_info = []
        # Ensure observation space is respected (Box vs Discrete check might be needed depending on subclass)
        if hasattr(self.observation_space, 'shape'):
            self.last_obs = np.zeros(self.observation_space.shape[0], dtype=np.float32)
        else:
            self.last_obs = np.zeros(0, dtype=np.float32)

        self.time_counter = 0
        self.agent_id = None

        # Standard Flow restart logic
        if self.sim_params.restart_instance or (self.step_counter > 2e6 and self.simulator != 'aimsun'):
            self.step_counter = 0
            # Handle seeding for deterministic behavior if needed
            if seed is not None:
                self.sim_params.seed = int(seed)
            elif getattr(self, "_explicit_seed", None) is not None:
                self.sim_params.seed = (
                    self._explicit_seed + self._episode_seed_offset
                )
                self._episode_seed_offset += 1
            else:
                self.sim_params.seed = random.randint(0, 100000)
            self._seed_random_generators(self.sim_params.seed)
            
            self.k.vehicle = deepcopy(self.initial_vehicles)
            self.k.vehicle.master_kernel = self.k
            self.k.junction = deepcopy(self.initial_junction)
            self.k.junction.master_kernel = self.k
            self.restart_simulation(self.sim_params)
        elif self.initial_config.shuffle:
            self.setup_initial_state()

        if self.simulator == 'traci':
            try:
                for veh_id in self.k.kernel_api.vehicle.getIDList():
                    self.k.vehicle.remove(veh_id)
            except:
                pass

        self.k.vehicle.reset()

        # Re-add initial vehicles
        for veh_id in self.initial_ids:
            type_id, edge, lane_index, pos, speed = self.initial_state[veh_id]
            try:
                self.k.vehicle.add(veh_id, type_id, edge, lane_index, pos, speed)
            except (FatalTraCIError, TraCIException):
                self.k.vehicle.remove(veh_id)
                if self.simulator == 'traci':
                    self.k.kernel_api.vehicle.remove(veh_id)
                self.k.vehicle.add(veh_id, type_id, edge, lane_index, pos, speed)

        self.k.simulation.simulation_step()
        self.k.update(reset=True)

        # Warmup: advance the simulation with background traffic only.
        # env_params.warmup_steps is given in seconds.
        warmup_end = float(getattr(self.env_params, "warmup_steps", 0) or 0)
        while self.k.kernel_api.simulation.getTime() < warmup_end:
            self._apply_non_rl_controls()
            self.k.simulation.simulation_step()
            self.k.update(reset=False)
            self.step_counter += 1

        # Insert exactly one RL ego vehicle on the West edge (E#L-X).
        self._ego_episode_counter = getattr(self, "_ego_episode_counter", 0) + 1
        ego_id = "ego_%d" % self._ego_episode_counter
        self.k.vehicle.add(ego_id, "RL", "E#L-X", 0, 0, 0)
        for _ in range(int(round(10.0 / self.sim_step))):
            self.k.simulation.simulation_step()
            self.k.update(reset=False)
            self.step_counter += 1
            if ego_id in self.k.vehicle.get_rl_ids():
                break
        if ego_id not in self.k.vehicle.get_rl_ids():
            raise RuntimeError(
                "Ego vehicle %s failed to enter the network." % ego_id
            )
        self.agent_id = ego_id
        self.telemetry["agent_spawn_time"] = self.time_counter
        self.k.vehicle.set_color(self.agent_id, (255, 0, 0))
            
        obs = self.get_state()
        return obs, {}
    

    def _build_connection_maps(self):
        """
        Build the junction connection maps from the loaded network file.

        The internal-edge ids in a net.xml depend on how netconvert generated
        the junction, so they must be read from the file at runtime. This is
        what makes the Frenet geometry correct for any intersection layout
        (the training and evaluation networks number their internal edges
        differently).

        Returns
        -------
        (connections, internal_to_out)
            connections     : {(from_edge, to_edge): internal_edge}
            internal_to_out : {internal_edge: to_edge}
        """
        connections = {}
        connection_dirs = {}
        net_file = getattr(self.net_params, 'template', None)
        if net_file and os.path.exists(net_file):
            import xml.etree.ElementTree as ET
            try:
                root = ET.parse(net_file).getroot()
                for conn in root.iter('connection'):
                    from_edge = conn.get('from')
                    to_edge = conn.get('to')
                    via = conn.get('via')
                    if from_edge and to_edge and via:
                        # 'via' is the internal LANE id (e.g. ':X_3_0'); strip
                        # the lane suffix to get the internal EDGE id (':X_3').
                        internal_edge = via.rsplit('_', 1)[0] if via.startswith(':') else via
                        connections[(from_edge, to_edge)] = internal_edge
                        direction = conn.get('dir')
                        if direction:
                            connection_dirs[(from_edge, to_edge)] = direction
            except Exception:
                connections = {}
                connection_dirs = {}

        if not connections:
            connections = DEFAULT_INTERNAL_CONNECTIONS
            connection_dirs = dict(DEFAULT_CONNECTION_DIRS)
        elif not connection_dirs:
            connection_dirs = dict(DEFAULT_CONNECTION_DIRS)

        # Stored on the env so AlphaEnv can encode turn intentions.
        self.connection_dirs = connection_dirs

        internal_to_out = {}
        for (_, to_edge), internal_edge in connections.items():
            internal_to_out.setdefault(internal_edge, to_edge)

        return connections, internal_to_out

    def _get_vehicle_polyline(self, veh_id):
        """
        Builds a continuous Shapely LineString of the vehicle's future path, 
        stitching the gap across the junction using known internal connections.
        """
        current_edge = self.k.vehicle.get_edge(veh_id)
        route = self.k.vehicle.get_route(veh_id)
        pos = self.k.vehicle.get_position(veh_id)
     
        # 1. Start with the current edge's shape
        # Note: If Flow complains about missing shapes, you may need to append '_0' 
        # to target the specific lane, e.g., self.k.network.get_edge_shape(f"{current_edge}_0")
        coords = list(self.k.kernel_api.lane.getShape(current_edge + "_0"))
     
        # 2. Check if we need to stitch the intersection gap
        if not current_edge.startswith(':'):
            try:
                current_idx = route.index(current_edge)
                if current_idx + 1 < len(route):
                    next_edge = route[current_idx + 1]
                    
                    # 3. Lookup the internal edge from our dictionary
                    internal_edge = self.internal_connections.get((current_edge, next_edge))
                    
                    if internal_edge:
                        # Fetch internal junction shape. Append '_0' to target the lane 
                        # if Flow's wrapper requires lane IDs instead of edge IDs.
                        internal_lane = f"{internal_edge}_0" 
                        coords.extend(self.k.kernel_api.lane.getShape(internal_lane))
                    
                    # 4. Add the next macro edge's shape
                    coords.extend(self.k.kernel_api.lane.getShape(next_edge + "_0"))
            except ValueError:
                pass # Vehicle is likely at the very end of its route
                
        # Handle the case where the vehicle is already inside the intersection (on an internal edge)
        elif current_edge.startswith(':'):
            try:
                # Stitch the OUTGOING macro edge of the connection that passes
                # through this internal edge. The vehicle's route contains only
                # macro edges, so route[0] is the ORIGIN edge, not the destination.
                next_edge = self.internal_to_out.get(current_edge)
                if next_edge:
                    coords.extend(self.k.kernel_api.lane.getShape(next_edge + "_0"))
            except IndexError:
                pass
    
        # Drop consecutive duplicate coordinates (macro and internal edge shapes
        # share their junction-boundary endpoint, which creates zero-length
        # segments that make Shapely project() return NaN).
        deduped = [c for i, c in enumerate(coords) if i == 0 or c != coords[i - 1]]
    
        # Fallback to avoid Shapely crashing on single-coordinate lines
        if len(deduped) < 2:
            x, y = self.k.vehicle.get_2d_position(veh_id)
            # Create a tiny arbitrary line indicating a stopped/lost vehicle
            return LineString([(x, y), (x+0.1, y+0.1)]), pos
            
        return LineString(deduped), pos 

    @property
    def sorted_ids(self):
        """Sort the vehicle ids of vehicles in the network by position.""" 
        return self.k.vehicle.get_rl_ids()
    
    def apply_rl_actions(self, action):
        self._apply_rl_actions(action)

    @abstractmethod
    def _apply_rl_actions(self, rl_actions):
        pass

    @abstractmethod
    def get_state(self):
        pass

    @abstractmethod
    def compute_reward(self, agent_id, fail, goal_reached):
        pass

    def setup_initial_state(self):
        if isinstance(self.initial_config.edges_distribution, list):
            random.shuffle(self.initial_config.edges_distribution)

        if self.initial_config.shuffle:
            random.shuffle(self.initial_ids)

        start_pos, start_lanes = self.k.network.generate_starting_positions(
            initial_config=self.initial_config,
            num_vehicles=len(self.initial_ids))

        occupied_edges = set()

        for i, veh_id in enumerate(self.initial_ids):
            type_id = self.k.vehicle.get_type(veh_id)
            pos = start_pos[i][1]
            speed = self.k.vehicle.get_initial_speed(veh_id)

            available_edges = [e for e in self.initial_config.edges_distribution if e not in occupied_edges]
            if available_edges:
                edge = random.choice(available_edges)
            else:
                edge = random.choice(self.initial_config.edges_distribution)
            occupied_edges.add(edge)

            self.initial_state[veh_id] = (type_id, edge, 0, pos, speed)

    def additional_command(self):
        pass
    
    def close(self):
        """Close environment and release all TraCI and SUMO resources."""
        self.terminate()

    def __del__(self):
        try:
            self.terminate()
        except Exception:
            pass

    def terminate(self):
        """Clean teardown: release atexit reference, close TraCI, kill SUMO, and close streams."""
        try:
            import atexit
            try:
                atexit.unregister(self.terminate)
            except Exception:
                pass

            if hasattr(self, 'k') and self.k is not None:
                try:
                    self.k.close()
                except Exception:
                    pass
                if hasattr(self, 'simulator') and self.simulator == 'traci':
                    if hasattr(self.k, 'simulation') and self.k.simulation is not None:
                        sim = self.k.simulation
                        if hasattr(sim, 'sumo_proc') and sim.sumo_proc is not None:
                            proc = sim.sumo_proc
                            for stream in (proc.stdin, proc.stdout, proc.stderr):
                                if stream is not None:
                                    try:
                                        stream.close()
                                    except Exception:
                                        pass
                            try:
                                proc.kill()
                                proc.wait(timeout=0.5)
                            except Exception:
                                pass
                            sim.sumo_proc = None
                        if hasattr(sim, 'kernel_api') and sim.kernel_api is not None:
                            try:
                                sim.kernel_api.close()
                            except Exception:
                                pass
                            sim.kernel_api = None
                self.k = None
        except Exception:
            pass
