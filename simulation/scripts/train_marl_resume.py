# ==============================================================================
#       NASim Competitive Multi-Agent Training (Attacker vs. Defender)
#       — resumable variant (loads the latest checkpoint and continues)
# ==============================================================================
#
# Trains two competing agents (attacker, defender) on the NASim simulator with
# TorchRL and clipped PPO, resuming from the latest saved checkpoint if one
# exists. IPPO or MAPPO is selected by the configuration constants below
# (CRITIC_CENTRALIZED, POLICY_SHARED_PARAMS, CRITIC_SHARED_PARAMS).
#
# ==============================================================================

import random
import os
import re
import glob
import time
from typing import Optional, Tuple, Union
import numpy as np
import torch
import torch.nn as nn
from torch.optim.adam import Adam
from tqdm import tqdm
# Ensure the repo root (parent of scripts/) is importable so `import nasim`
# resolves the vendored simulator regardless of the current working directory.
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import nasim
from nasim.envs.environment import NASimEnv
from nasim.envs.host_vector import HostVector
from nasim.envs.observation import Observation as NASimObservation
from nasim.envs.utils import AccessLevel
from torchrl.envs import ParallelEnv

from torch.utils.tensorboard import SummaryWriter

# --- TorchRL ---
from tensordict import TensorDict, TensorDictBase
from tensordict.nn import TensorDictModule, set_composite_lp_aggregate
from torchrl.data import UnboundedContinuousTensorSpec, BinaryDiscreteTensorSpec, \
                         CompositeSpec, DiscreteTensorSpec
from torchrl.envs import EnvBase
from torchrl.envs.utils import check_env_specs
from torchrl.envs.transforms import ActionMask, TransformedEnv, RewardSum
from torchrl.modules import MultiAgentMLP, ProbabilisticActor
from torchrl.modules.distributions import MaskedCategorical
from torchrl.collectors import SyncDataCollector
from torchrl.data.replay_buffers import ReplayBuffer
from torchrl.data.replay_buffers.samplers import SamplerWithoutReplacement
from torchrl.data.replay_buffers.storages import LazyTensorStorage
from torchrl.objectives import ClipPPOLoss, ValueEstimators
from torchrl.trainers import RewardNormalizer

# --- Network architecture ---
POLICY_N_AGENTS = 2                  # Number of agents (attacker, defender)
POLICY_SHARED_PARAMS = False         # Share parameters between the two agent policies
CRITIC_CENTRALIZED = False           # Centralized critic (True -> MAPPO, False -> IPPO)
CRITIC_SHARED_PARAMS = False         # Share parameters in the critic
NETWORK_NUM_CELLS = [256, 512, 512, 256]  # Hidden-layer sizes of the MLP
ACTIVATION_CLASS = nn.Tanh           # Activation function

# --- PPO training hyperparameters ---
FRAMES_PER_BATCH = 2048              # Frames collected per training iteration
NUM_EPOCHS_PPO = 10                  # PPO epochs over each collected batch
MINIBATCH_SIZE_PPO = 64              # Minibatch size for each PPO update
LR_PPO = 3e-4                        # Learning rate
MAX_GRAD_NORM_PPO = 1.0             # Gradient-norm clipping limit
CLIP_EPSILON_PPO = 0.2             # PPO clip parameter
GAMMA_PPO = 0.99                    # Discount factor
GAE_LAMBDA_PPO = 0.95              # GAE lambda
ENTROPY_COEF_PPO = 0.1             # Entropy-bonus coefficient
TOTAL_FRAMES_TRAINING = 1_000_000   # Total frames to train on

# --- Environment and logging ---
DEFAULT_SCENARIO = "tiny-small"      # NASim benchmark scenario
DEFAULT_TENSORBOARD_LOG = "./runs_marl_nasim_tensorboard/"  # per-run subdir (P/R/time) is appended below
DEBUG = False

# --- Reward-shaping (override via the PENALTY / RMAX environment variables) ---
PENALTY_WRONG_BLOCK = float(_os.environ.get("PENALTY", "40.0"))  # Wrong-block penalty
R_MAX_PENALTY_TIME = float(_os.environ.get("RMAX", "10.0"))      # Per-host time-penalty cap

# --- Helper Functions ---

def print_with_highlight(text, background_color_code="43", text_color_code="30"):
    """
    Print text with a customizable background color (highlight) and text color in the console.
    """
    START_HIGHLIGHT = f"\033[{text_color_code};{background_color_code}m"
    END_HIGHLIGHT = "\033[0m"  # Reset code so the color does not affect subsequent print lines

    print(f"{START_HIGHLIGHT}{text}{END_HIGHLIGHT}")

def _print_readable_observation(obs_tensor: np.ndarray, # This should be the 2D raw tensor
                               env: NASimEnv, # The original NASimEnv used to get meta info
                               role: str, # "attacker" or "defender"
                               step_count: Optional[int] = None):
    """Display the observation tensor in a more readable way, similar to run_interactive."""
    header = f"--- {role.upper()}'S Observation ---"
    if step_count is not None:
        pass
    print(f"\n{header}")

    if not isinstance(obs_tensor, np.ndarray) or obs_tensor.ndim != 2:
        print(f"  Error: Observation is not a 2D NumPy array (type: {type(obs_tensor)}). Cannot display details.")
        return

    num_hosts = obs_tensor.shape[0] - 1
    current_host_vector_class = HostVector
    if current_host_vector_class.address_space_bounds is None:
        # HostVector class attributes not initialized (HV used outside a full NASimEnv context)
        print("  Warning: HostVector class attributes not initialized. Detailed host info may be unavailable.")
        # Fallback display
        for i in range(num_hosts):
            print(f"\nHost Row {i} (Raw): {obs_tensor[i]}")
        if obs_tensor.shape[0] > num_hosts: # Aux row
            print(f"\nAuxiliary Information (Raw): {obs_tensor[-1]}")
        print("-" * 30)
        return

    host_address_map = {}
    if env.current_state and hasattr(env.network, 'hosts_addresses'):
        try:
            host_idx_to_addr = {env.current_state.get_host_idx(addr): addr
                                for addr in env.network.hosts_addresses}
            host_address_map = {i: host_idx_to_addr.get(i, f"UnknownHostAddress_ForRow_{i}")
                                for i in range(num_hosts)}
        except Exception as e:
            host_address_map = {i: f"AddrResolutionError_ForRow_{i}" for i in range(num_hosts)}
    else:
        # This case can happen if env.current_state is not yet fully available
        # or if we are trying to print an observation before a reset.
        host_address_map = {i: f"HostAddrUnavailable_ForRow_{i}" for i in range(num_hosts)}


    for i in range(num_hosts):
        host_addr_display = host_address_map.get(i, f"UnknownHostIdx_{i}")
        print(f"\nHost {host_addr_display} (Row {i}):")
        host_row_tensor = obs_tensor[i]
        details = []
        hv = current_host_vector_class

        if role.lower() == "attacker":
            # Use direct indexing based on HostVector attributes
            if host_row_tensor[hv._discovered_idx] == 1.0: details.append("Discovered")
            if host_row_tensor[hv._reachable_idx] == 1.0: details.append("Reachable")
            if host_row_tensor[hv._compromised_idx] == 1.0:
                access_val = int(host_row_tensor[hv._access_idx])
                try:
                    access_name = AccessLevel(access_val).name
                except ValueError:
                    access_name = f"UnknownAccessValue({access_val})"
                details.append(f"Compromised (Access: {access_name})")

            # OS, Services, Processes only if discovered
            if host_row_tensor[hv._discovered_idx] == 1.0:
                os_info = [name for name, idx_map_val in hv.os_idx_map.items()
                           if host_row_tensor[hv._os_idx_slice().start + idx_map_val] == 1.0]
                if os_info: details.append(f"OS: {', '.join(os_info)}")

                services_info = [name for name, idx_map_val in hv.service_idx_map.items()
                                 if host_row_tensor[hv._service_idx_slice().start + idx_map_val] == 1.0]
                if services_info: details.append(f"Services: {', '.join(services_info)}")

                # Processes only if user access or higher
                if host_row_tensor[hv._access_idx] >= AccessLevel.USER.value: # type: ignore
                    processes_info = [name for name, idx_map_val in hv.process_idx_map.items()
                                      if host_row_tensor[hv._process_idx_slice().start + idx_map_val] == 1.0]
                    if processes_info: details.append(f"Processes: {', '.join(processes_info)}")
            else:
                details.append("OS/Services/Processes: Hidden (Not Discovered)")

        elif role.lower() == "defender":
            details.append(f"Value: {host_row_tensor[hv._value_idx]}")
            details.append(f"Discovery Value: {host_row_tensor[hv._discovery_value_idx]}")
            access_val = int(host_row_tensor[hv._access_idx]) # Defender sees its own view of access
            try:
                access_name = AccessLevel(access_val).name
            except ValueError:
                access_name = f"UnknownAccessValue({access_val})"
            details.append(f"Access (DefenderView): {access_name}")


            # Defender always sees OS, services, processes (if they exist on host)
            os_info = [name for name, idx_map_val in hv.os_idx_map.items()
                       if host_row_tensor[hv._os_idx_slice().start + idx_map_val] == 1.0]
            if os_info: details.append(f"OS: {', '.join(os_info)}")

            services_info = [name for name, idx_map_val in hv.service_idx_map.items()
                             if host_row_tensor[hv._service_idx_slice().start + idx_map_val] == 1.0]
            if services_info: details.append(f"Services: {', '.join(services_info)}")

            processes_info = [name for name, idx_map_val in hv.process_idx_map.items()
                                if host_row_tensor[hv._process_idx_slice().start + idx_map_val] == 1.0]
            if processes_info: details.append(f"Processes: {', '.join(processes_info)}")

            if host_row_tensor[hv._monitoring_idx] == 1.0: details.append("Monitoring: ON")
            else: details.append("Monitoring: OFF")

            decoy_services = [name for name, idx_map_val in hv.service_idx_map.items()
                              if host_row_tensor[hv._decoy_services_idx_slice().start + idx_map_val] == 1.0]
            if decoy_services: details.append(f"Decoy Services: {', '.join(decoy_services)}")

            # Alerts for IP1 to IP5
            # These class attributes are defined in host_vector.py
            # hv is an alias for current_host_vector_class (HostVector)
            alert_slot_starts = [
                hv._alert1_start_idx,
                hv._alert2_start_idx,
                hv._alert3_start_idx,
                hv._alert4_start_idx,
                hv._alert5_start_idx
            ]
            ip_labels = ["IP1", "IP2", "IP3", "IP4", "IP5"]

            if hv.num_services is None:
                 details.append("Error: HostVector.num_services not initialized. Cannot display alerts.")
            elif hv.service_idx_map is None:
                 details.append("Error: HostVector.service_idx_map not initialized. Cannot display alerts.")
            else:
                # Create an ordered list of service names based on their indices in service_idx_map
                service_names_ordered = [""] * hv.num_services
                for name, idx in hv.service_idx_map.items():
                    if 0 <= idx < hv.num_services:
                        service_names_ordered[idx] = name
                    else:
                        if 'warnings' not in locals(): warnings = [] 
                        warnings.append(f"Service '{name}' has out-of-bounds index {idx} in service_idx_map.")
                
                if 'warnings' in locals() and warnings:
                    details.extend([f"Warning: {w}" for w in warnings])

                for i in range(5): # Iterate through IP1 to IP5
                    ip_label = ip_labels[i]
                    start_idx = alert_slot_starts[i]

                    if start_idx is None:
                        details.append(f"Alert ({ip_label}): Configuration error (alert slot start_idx is None).")
                        continue
                    
                    if hv.num_services == 0:
                        details.append(f"Alert ({ip_label}): No services defined, thus No Alert.")
                        continue

                    current_alert_slice = slice(start_idx, start_idx + hv.num_services)
                    alert_flags_for_slot = host_row_tensor[current_alert_slice]
                    
                    active_alert_services = []
                    
                    if len(alert_flags_for_slot) != hv.num_services:
                        details.append(f"Alert ({ip_label}): Data shape mismatch for alert flags (expected {hv.num_services}, got {len(alert_flags_for_slot)}).")
                        continue

                    for service_vector_idx in range(hv.num_services):
                        if alert_flags_for_slot[service_vector_idx] == 1.0:
                            service_name = service_names_ordered[service_vector_idx]
                            if service_name: 
                                active_alert_services.append(service_name)
                            else:
                                active_alert_services.append(f"UnknownServiceAtIndex({service_vector_idx})")
                    
                    if active_alert_services:
                        details.append(f"Alert ({ip_label}): Active for services: {', '.join(active_alert_services)}")
                    else:
                        details.append(f"Alert ({ip_label}): No Alert")
            
        else: # Other roles or fallback
            details.append(f"Generic Role View. Discovered: {host_row_tensor[hv._discovered_idx] == 1.0}") # type: ignore
            # Add other generic details or raw data if needed
            details.append(f"Raw data sample: {host_row_tensor[:min(5, len(host_row_tensor))]}") # type: ignore


        if not details:
            print("  (No significant information observed or all zeros for this host)")
        else:
            for detail in details:
                print(f"  - {detail}")

    # Aux row (Action result for the agent whose observation this is)
    print("\nAuxiliary Information (Last Action Result for this Agent):")
    action_outcome_details = []
    if env.current_state and obs_tensor.shape[0] > num_hosts: # Check if aux row exists
        try:
            # Reconstruct the NASimObservation from the raw 2D tensor to read the aux row
            # (the aux row reflects the action just taken by 'role').
            obs_object_for_aux = NASimObservation.from_numpy(obs_tensor, env.current_state.shape()) # type: ignore

            action_outcome_details.append(f"Success: {obs_object_for_aux.success}") # type: ignore
            errors = []
            if obs_object_for_aux.connection_error: errors.append("Connection") # type: ignore
            if obs_object_for_aux.permission_error: errors.append("Permission") # type: ignore
            if obs_object_for_aux.undefined_error: errors.append("Undefined") # type: ignore

            if errors:
                action_outcome_details.append(f"Errors: {', '.join(errors)}")
            else:
                action_outcome_details.append("Errors: None")

        except Exception as e:
            action_outcome_details.append(f"Could not interpret aux row using NASimObservation object: {e}")
            action_outcome_details.append(f"Raw Aux Row Tensor: {obs_tensor[-1]}")
    else:
        action_outcome_details.append("Could not interpret aux row: env.current_state is None or aux row missing.")
        if obs_tensor.shape[0] > num_hosts:
             action_outcome_details.append(f"Raw Aux Row Tensor: {obs_tensor[-1]}")


    for detail in action_outcome_details:
        print(f"  - {detail}")
    print("-" * 30)

# --- Seed ---
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

# --- TorchRL Multi-Agent Environment for NASim ---
class NASimTorchRLEnv(EnvBase):

    def __init__(self,
                 nasim_env: NASimEnv,
                 device: Union[str, torch.device] = "cpu",
                 seed: Optional[int] = None,
                 max_steps: Optional[int] = None): # max_steps per episode for this wrapper
        super().__init__(device=device)

        self.nasim_env = nasim_env
        if seed is not None:
            self._set_seed(seed)

        self.n_agents = 2 # 0: attacker, 1: defender
        self.agent_roles = ["attacker", "defender"] # Map index to role

        # Get observation and action space sizes from the NASim environment
        # NASimEnv returns 2D obs (num_hosts x host_vector_dim) if flat_obs=False
        # We will flatten it per agent.
        _temp_obs_2d_np, _ = self.nasim_env.reset() # type: ignore
        self.obs_size_per_agent = _temp_obs_2d_np.flatten().shape[0]
        self.num_actions = self.nasim_env.action_space.n # type: ignore
        
        # --- Observation Spec ---
        # IMPORTANT: shape=torch.Size([]) for the CompositeSpecs
        self.observation_spec = CompositeSpec({
            "agents": CompositeSpec({
                "observation": UnboundedContinuousTensorSpec(
                    shape=(self.n_agents, self.obs_size_per_agent), # Data shape, e.g. [2, 144]
                    device=self.device
                ),
                "action_mask": BinaryDiscreteTensorSpec(
                    n=self.num_actions,
                    shape=(self.n_agents, self.num_actions), # Data shape, e.g. [2, 33]
                    dtype=torch.bool,
                    device=self.device
                )
            }, shape=torch.Size([]), device=self.device), # shape=[] for the "agents" group
        }, shape=torch.Size([]), device=self.device) # shape=[] for the overall observation_spec


        # --- Action Spec ---
        # The action spec now lives in the "agents" group for consistency with observation_spec
        # and so the ActionMask transform works correctly with the key ("agents", "action")
        self.action_spec = CompositeSpec({
            "agents": CompositeSpec({
                "action": DiscreteTensorSpec(
                    n=self.num_actions,
                    shape=(self.n_agents,), # Data shape: one action per agent
                    dtype=torch.int64,
                    device=self.device
                )
            }, shape=torch.Size([]), device=self.device)
        }, shape=torch.Size([]), device=self.device)


        # --- Reward Spec ---
        # The reward spec should also live in the "agents" group if each agent has its own reward
        self.reward_spec = CompositeSpec({
            "agents": CompositeSpec({
                "reward": UnboundedContinuousTensorSpec(
                    shape=(self.n_agents,), # Data shape: one reward per agent
                    device=self.device
                )
            }, shape=torch.Size([]), device=self.device)
        }, shape=torch.Size([]), device=self.device)


        # --- Done, Terminated, Truncated Specs (for the keys at the root level) ---
        # These keys will be returned at the root of the tensordict after step
        self.done_spec = DiscreteTensorSpec(
            n=2, shape=torch.Size([self.n_agents]), dtype=torch.bool, device=self.device
        )
        self.terminated_spec = DiscreteTensorSpec(
            n=2, shape=torch.Size([self.n_agents]), dtype=torch.bool, device=self.device
        )
        self.truncated_spec = DiscreteTensorSpec(
            n=2, shape=torch.Size([self.n_agents]), dtype=torch.bool, device=self.device
        )

        self._max_steps = max_steps
        self.current_episode_steps = 0

    def _get_nasim_obs_and_mask(self, agent_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        """Helper to get raw 2D observation and action mask from NASim for a specific agent."""
        agent_role = self.agent_roles[agent_idx]
        
        # Get observation: NASimEnv's _get_observation returns the raw 2D tensor
        # The internal last_attacker_obs/last_defender_obs are NASimObservation objects.
        # We need the raw tensor.
        if agent_role == "attacker":
            if hasattr(self.nasim_env, 'last_attacker_obs') and self.nasim_env.last_attacker_obs is not None: # type: ignore
                obs_raw_2d_np = self.nasim_env.last_attacker_obs.tensor # type: ignore
            else: # Fallback if not available (e.g. initial state before any attacker step)
                 obs_raw_2d_np, _ = self.nasim_env.reset()
                 current_obs_data = self.nasim_env._get_observation(agent_role) # type: ignore
                 if isinstance(current_obs_data, NASimObservation):
                     obs_raw_2d_np = current_obs_data.tensor
                 elif isinstance(current_obs_data, np.ndarray) and current_obs_data.ndim == 2:
                     obs_raw_2d_np = current_obs_data
                 else:
                     raise ValueError(f"Unexpected observation type from NASimEnv for {agent_role}")

        elif agent_role == "defender":
            if hasattr(self.nasim_env, 'last_defender_obs') and self.nasim_env.last_defender_obs is not None: # type: ignore
                obs_raw_2d_np = self.nasim_env.last_defender_obs.tensor # type: ignore
            else: # Fallback for defender (e.g. after attacker's first move)
                 current_obs_data = self.nasim_env._get_observation(agent_role) # type: ignore
                 if isinstance(current_obs_data, NASimObservation):
                     obs_raw_2d_np = current_obs_data.tensor
                 elif isinstance(current_obs_data, np.ndarray) and current_obs_data.ndim == 2:
                     obs_raw_2d_np = current_obs_data
                 else:
                     raise ValueError(f"Unexpected observation type from NASimEnv for {agent_role}")
        else:
            raise ValueError(f"Unknown agent_idx: {agent_idx}")

        action_mask = self.nasim_env.action_mask(agent_role=agent_role) # type: ignore
        return obs_raw_2d_np.flatten().astype(np.float32), action_mask.astype(bool)

    def _reset(self, tensordict: Optional[TensorDictBase] = None) -> TensorDictBase:
        self.current_episode_steps = 0
        nasim_initial_attacker_obs_2d, info = self.nasim_env.reset(seed=self._get_seed_for_reset()) # type: ignore

        obs_att_flat = nasim_initial_attacker_obs_2d.flatten().astype(np.float32)
        mask_att = self.nasim_env.action_mask(agent_role="attacker").astype(bool) # type: ignore
        
        # Get the observation and action mask for the defender (agent 1)
        # Directly access last_defender_obs, which was set by self.nasim_env.reset()
        defender_initial_obs_obj = self.nasim_env.last_defender_obs
        if not isinstance(defender_initial_obs_obj, NASimObservation):
            raise TypeError(
                "self.nasim_env.last_defender_obs is not a NASimObservation object after reset."
            )
        
        obs_def_flat = defender_initial_obs_obj.tensor.flatten().astype(np.float32)
        mask_def = self.nasim_env.action_mask(agent_role="defender").astype(bool) # type: ignore

        observations_list = [
            torch.tensor(obs_att_flat, dtype=torch.float32, device=self.device),
            torch.tensor(obs_def_flat, dtype=torch.float32, device=self.device)
        ]
        
        action_masks_list = [
            torch.tensor(mask_att, dtype=torch.bool, device=self.device),
            torch.tensor(mask_def, dtype=torch.bool, device=self.device)
        ]
        
        observations = torch.stack(observations_list, dim=0) # Shape: (n_agents, obs_size)
        action_masks = torch.stack(action_masks_list, dim=0) # Shape: (n_agents, num_actions)
        
        # done, terminated, truncated are returned at the root level following the TorchRL convention
        # for a single environment.
        done_episode = torch.tensor([False] * self.n_agents, dtype=torch.bool, device=self.device)
        terminated_episode = torch.tensor([False] * self.n_agents, dtype=torch.bool, device=self.device)
        truncated_episode = torch.tensor([False] * self.n_agents, dtype=torch.bool, device=self.device)

        if DEBUG:
            print_with_highlight(f"\n--- [NASimTorchRLEnv] After RESET (Seed: {self.current_seed if hasattr(self, 'current_seed') else 'N/A'}) ---") # type: ignore
            _print_readable_observation(nasim_initial_attacker_obs_2d, self.nasim_env, "attacker")
            _print_readable_observation(defender_initial_obs_obj.tensor, self.nasim_env, "defender")

        return TensorDict(
            {
                ("agents", "observation"): observations,
                ("agents", "action_mask"): action_masks,
                "done": done_episode,
                "terminated": terminated_episode,
                "truncated": truncated_episode,
            },
            batch_size=[] # This TensorDict represents a single step in a single environment
        )

    def _step(self, tensordict: TensorDictBase) -> TensorDictBase:
        self.current_episode_steps +=1

        # Get the actions for attacker and defender from the input tensordict
        actions_from_policy = tensordict.get(("agents", "action")) # Shape: (n_agents,)
        action_attacker = actions_from_policy[0].item()
        action_defender = actions_from_policy[1].item()

        # Check whether the execute_normal_user_turns method exists in nasim_env
        self.nasim_env.execute_normal_user_turns()

        if DEBUG:
            print_with_highlight(f"\n--- [NASimTorchRLEnv] Attacker's Turn (Step: {self.current_episode_steps}) ---")
            action_obj_att = self.nasim_env.action_space.actions[action_attacker] # type: ignore
            print(f"Attacker received action: {action_obj_att} (ID: {action_attacker})")

        attacker_obs_after_action_tensor, reward_attacker, terminated_att, truncated_att, info_att = \
                self.nasim_env.step(action_attacker, agent_role="attacker", source_ip='10.0.0.5') # type: ignore

        done_after_attacker = terminated_att or truncated_att

        current_obs_att_flat_for_output = attacker_obs_after_action_tensor.flatten().astype(np.float32)
        current_mask_att_for_output = self.nasim_env.action_mask(agent_role="attacker").astype(bool)

        defender_obs_obj_S1 = self.nasim_env.last_defender_obs
        if not isinstance(defender_obs_obj_S1, NASimObservation):
            raise TypeError("self.nasim_env.last_defender_obs is not a NASimObservation object after attacker's step.")
        current_obs_def_flat_for_output = defender_obs_obj_S1.tensor.flatten().astype(np.float32)
        current_mask_def_for_output = self.nasim_env.action_mask(agent_role="defender").astype(bool)

        reward_defender = 0.0

        # Defender bonus for a decoy interaction during the attacker's turn. NASimEnv.generative_step
        # puts "defender_bonus_from_decoy" into info_att when such an interaction occurs.
        if info_att and info_att.get("defender_bonus_from_decoy"):
            bonus = info_att.get("defender_bonus_from_decoy", 0.0)
            reward_defender += bonus
            if DEBUG:
                print(f"Defender received bonus of {bonus} due to attacker's decoy interaction.")

        if DEBUG:
            print(f"Attacker action result: Reward={reward_attacker}, Done={done_after_attacker}")
            if "ids_alert" in info_att and info_att["ids_alert"]: print(f"IDS Alert (Attacker): {info_att['ids_alert']}")
            if not done_after_attacker:
                print_with_highlight(f"--- [NASimTorchRLEnv] Defender's Turn (Observation after Attacker's move) ---")
                _print_readable_observation(defender_obs_obj_S1.tensor, self.nasim_env, "defender")

        if not done_after_attacker:

            if DEBUG:
                action_obj_def = self.nasim_env.action_space.actions[action_defender] # type: ignore
                print(f"Defender received action: {action_obj_def} (ID: {action_defender})")

            defender_obs_after_action_tensor, reward_defender_from_action, terminated_def, truncated_def, info_def = \
                self.nasim_env.step(action_defender, agent_role="defender") # type: ignore #
            
            reward_defender += reward_defender_from_action # Accumulate with defender's own action reward
            
            done_after_defender = terminated_def or truncated_def

            current_obs_def_flat_for_output = defender_obs_after_action_tensor.flatten().astype(np.float32)
            current_mask_def_for_output = self.nasim_env.action_mask(agent_role="defender").astype(bool) # type: ignore

            attacker_obs_obj_S2 = self.nasim_env.last_attacker_obs
            if not isinstance(attacker_obs_obj_S2, NASimObservation):
                raise TypeError("self.nasim_env.last_attacker_obs is not a NASimObservation object after defender's step.")
            current_obs_att_flat_for_output = attacker_obs_obj_S2.tensor.flatten().astype(np.float32)
            current_mask_att_for_output = self.nasim_env.action_mask(agent_role="attacker").astype(bool) # type: ignore

            if DEBUG:
                print(f"Defender action result: Reward={reward_defender}, Done={done_after_defender}")
                if "ids_alert" in info_def and info_def["ids_alert"]: print(f"IDS Alert (Defender): {info_def['ids_alert']}") #
                if not done_after_defender:
                    print_with_highlight(f"--- [NASimTorchRLEnv] Attacker's NEXT Turn (Observation after Defender's move) ---") #
                    _print_readable_observation(attacker_obs_obj_S2.tensor, self.nasim_env, "attacker") #
        else:
            done_after_defender = True

        episode_done = done_after_attacker or done_after_defender
        is_truncated_episode = False

        if self._max_steps is not None and self.current_episode_steps >= self._max_steps:
            if not episode_done:
                is_truncated_episode = True
            episode_done = True
            if DEBUG: print(f"Max steps {self._max_steps} for MARL env reached. Episode done (truncated: {is_truncated_episode}).")

        final_terminated_episode = episode_done and not is_truncated_episode

        next_observations_list = [
            torch.tensor(current_obs_att_flat_for_output, dtype=torch.float32, device=self.device),
            torch.tensor(current_obs_def_flat_for_output, dtype=torch.float32, device=self.device)
        ]
        next_action_masks_list = [
            torch.tensor(current_mask_att_for_output, dtype=torch.bool, device=self.device),
            torch.tensor(current_mask_def_for_output, dtype=torch.bool, device=self.device)
        ]
        next_observations = torch.stack(next_observations_list, dim=0)
        next_action_masks = torch.stack(next_action_masks_list, dim=0)

        rewards_agents = torch.tensor([reward_attacker, reward_defender], dtype=torch.float32, device=self.device)
        
        done_per_agent = torch.tensor([episode_done] * self.n_agents, dtype=torch.bool, device=self.device)
        terminated_per_agent = torch.tensor([final_terminated_episode] * self.n_agents, dtype=torch.bool, device=self.device)
        truncated_per_agent = torch.tensor([is_truncated_episode] * self.n_agents, dtype=torch.bool, device=self.device)

        # S_{t+1} info is returned directly; the collector places it under the "next" key.
        return TensorDict(
            {
                ("agents", "observation"): next_observations,       # Observation for S_{t+1}
                ("agents", "action_mask"): next_action_masks,       # Action mask for S_{t+1}
                ("agents", "reward"): rewards_agents,               # Reward R_{t+1} for transition T -> S_{t+1}
                "done": done_per_agent,
                "terminated": terminated_per_agent,
                "truncated": truncated_per_agent,
            },
            batch_size=self.batch_size # self.batch_size is [] for a single environment
        )

    def _set_seed(self, seed: Optional[int]):
        # This seed is for the EnvBase. The underlying NASimEnv also needs seeding.
        if seed is None:
            seed = torch.empty((), dtype=torch.int64).random_().item() # Generate a random seed if None
        
        torch.manual_seed(seed) # Seed torch for this process
        self.current_seed = seed # Store for reference if needed for reset

    def _get_seed_for_reset(self):
        if hasattr(self, 'current_seed'):
            return self.current_seed
        else:
            # No class seed stored: fall back to a fresh random seed.
            new_seed = torch.empty((), dtype=torch.int64).random_().item()
            return new_seed

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(nasim_env={self.nasim_env}, n_agents={self.n_agents}, device={self.device})"

# ==============================================================================
# Neural Networks for the Actor and Critic
# ==============================================================================

def make_policy_network(env: EnvBase, device: torch.device):
    """
    Create the policy network (actor) for the agents.
    """
    if ("agents", "observation") not in env.observation_spec.keys(True, True): # type: ignore
        raise KeyError("Key ('agents', 'observation') not found in env.observation_spec")
    if ("agents", "action") not in env.action_spec.keys(True, True): # type: ignore
        raise KeyError("Key ('agents', 'action') not found in env.action_spec")

    obs_spec_agents = env.observation_spec[("agents", "observation")] # type: ignore
    action_spec_agents = env.action_spec[("agents", "action")] # type: ignore

    obs_size_per_agent = obs_spec_agents.shape[-1]
    num_actions = action_spec_agents.space.n # type: ignore

    # MultiAgentMLP will directly output logits
    policy_net_module = MultiAgentMLP(
        n_agent_inputs=obs_size_per_agent,
        n_agent_outputs=num_actions,
        n_agents=POLICY_N_AGENTS,
        centralised=False,
        share_params=POLICY_SHARED_PARAMS,
        device=device,
        depth=len(NETWORK_NUM_CELLS),
        num_cells=NETWORK_NUM_CELLS,
        activation_class=ACTIVATION_CLASS,
    )

    policy_module_td = TensorDictModule(
        module=policy_net_module,
        in_keys=[("agents", "observation")],
        out_keys=[("agents", "logits")]
    )

    actor_policy = ProbabilisticActor(
        module=policy_module_td,
        spec=env.action_spec,
        in_keys={"logits": ("agents", "logits"), "mask": ("agents", "action_mask")},
        out_keys=[("agents", "action")],
        distribution_class=MaskedCategorical,
        return_log_prob=True,
    )
    return actor_policy

class SqueezingWrapper(nn.Module):
    def __init__(self, core_module):
        super().__init__()
        self.core_module = core_module

    def forward(self, *args, **kwargs):
        raw_value = self.core_module(*args, **kwargs)
        return raw_value.squeeze(-1)

def make_critic_network(env: EnvBase, device: torch.device):
    """
    Create the value network (critic).
    """
    if ("agents", "observation") not in env.observation_spec.keys(True, True): # type: ignore
        raise KeyError("Key ('agents', 'observation') not found in env.observation_spec for critic")
    obs_spec_agents = env.observation_spec[("agents", "observation")] # type: ignore
    obs_size_per_agent = obs_spec_agents.shape[-1]


    critic_net_module = MultiAgentMLP(
        n_agent_inputs=obs_size_per_agent,
        n_agent_outputs=1,
        n_agents=POLICY_N_AGENTS,
        centralised=CRITIC_CENTRALIZED,
        share_params=CRITIC_SHARED_PARAMS,
        device=device,
        depth=len(NETWORK_NUM_CELLS),
        num_cells=NETWORK_NUM_CELLS,
        activation_class=ACTIVATION_CLASS,
    )
    
    # Wrap the MLP to squeeze the last dimension of its output
    squeezing_critic_module = SqueezingWrapper(critic_net_module)

    # The MultiAgentMLP output will be (batch, n_agents, 1) if centralised=False or centralised=True and share_params=False
    # If centralised=True and share_params=True, the output may be (batch, 1) if it computes a single shared value,
    # or (batch, n_agents) if it has multiple output units.
    # We want ("agents", "state_value") to have shape (batch, n_agents, 1)

    value_module_td = TensorDictModule(
        module=squeezing_critic_module,
        in_keys=[("agents", "observation")], # Or a global state key if CRITIC_CENTRALIZED and a global state exists
        out_keys=[("agents", "state_value")]
    )
    return value_module_td

# Creates one fully transformed NASimTorchRLEnv instance.
def create_single_base_env(
    scenario_name_arg: str,
    service_fp_rates_arg: dict,
    current_penalty_wrong_block: float,
    current_r_max_time: float,
):
    raw_nasim_env = nasim.make_benchmark(
        scenario_name_arg,
        seed=random.randint(0, 1_000_000),
        fully_obs=False,
        flat_actions=True,
        flat_obs=False,
        # These extra kwargs are forwarded to the NASimEnv constructor.
        penalty_defender_blocks_wrongly=current_penalty_wrong_block,
        r_max_penalty_time=current_r_max_time,
        service_fp_rates=service_fp_rates_arg
    )
    # `device` is taken from the enclosing/global scope (defined in test_env).
    torchrl_env_instance = NASimTorchRLEnv(raw_nasim_env, device=device)

    transformed_env = TransformedEnv(torchrl_env_instance)
    transformed_env.append_transform(RewardSum(
        in_keys=[("agents","reward")],
        out_keys=[("agents", "episode_reward")]
    ))
    transformed_env.append_transform(ActionMask(
        action_key=("agents", "action"),
        mask_key=("agents", "action_mask")
    ))
    return transformed_env

# ==============================================================================
# Training Loop
# ==============================================================================
def train_mappo(
    collector: SyncDataCollector,
    loss_module: ClipPPOLoss,
    optimizer: torch.optim.Optimizer,
    replay_buffer: ReplayBuffer,
    device: torch.device,
    progress_bar: Optional[tqdm] = None,
    writer: Optional[SummaryWriter] = None,
    reward_normalizer: Optional[RewardNormalizer] = None,
    policy_model_save_path_base: Optional[str] = None,
    critic_model_save_path_base: Optional[str] = None,
    save_every_n_frames: int = 100_000,
    start_frame: int = 0,  # Frame to start training from
    total_frames: int = TOTAL_FRAMES_TRAINING  # Total frames to train
):
    """Function that runs the MAPPO training loop."""
    collected_frames = start_frame  # Start from resume point
    total_episodes_collected = 0
    all_episode_rewards_sum = 0 # Total reward of all agents across all completed episodes
    all_episode_attacker_rewards_sum = 0.0
    all_episode_defender_rewards_sum = 0.0

    # Counter for the total number of PPO updates (for TensorBoard)
    ppo_update_count = 0
    last_save_frame_milestone = start_frame // save_every_n_frames  # Adjust based on start frame

    # Calculate remaining frames to collect
    remaining_frames = total_frames - start_frame
    if remaining_frames <= 0:
        print(f"Training already completed. Start frame: {start_frame}, Total frames: {total_frames}")
        return collected_frames, total_episodes_collected, all_episode_rewards_sum, 0.0

    print(f"Resuming training from frame {start_frame}. Remaining frames: {remaining_frames}")

    for i, tensordict_data in enumerate(collector):
        current_frames = tensordict_data.numel()
        collected_frames += current_frames
        
        # Check if we've reached the target
        if collected_frames >= total_frames:
            print(f"Target frames reached: {collected_frames}/{total_frames}")
            break
        current_frames = tensordict_data.numel()
        collected_frames += current_frames
        
        tensordict_data = tensordict_data.to(device) # Ensure data is on the correct device

        # Apply reward normalization
        if reward_normalizer is not None:
            # 1) accumulate statistics (in-place operation, returns nothing)
            reward_normalizer.update_reward_stats(tensordict_data)
            # 2) normalize and get back the TensorDict with scaled rewards
            tensordict_data = reward_normalizer.normalize_reward(tensordict_data)

        # Compute GAE
        # Now, when the GAE module reads these keys from tensordict_data it will receive tensors already shaped [B, T, A]
        with torch.no_grad():
            loss_module.value_estimator( 
                tensordict_data,
                params=loss_module.critic_network_params, 
                target_params=loss_module.target_critic_network_params, 
            )
        
        data_view = tensordict_data.reshape(-1) 
        replay_buffer.extend(data_view)
        
        # Variables to store total losses within one data-collection loop
        iter_total_loss = 0.0
        iter_policy_loss = 0.0
        iter_value_loss = 0.0
        iter_entropy_loss = 0.0
        iter_explained_variance = 0.0
        num_ppo_updates_this_iter = 0

        # Training epochs loop
        for epoch_num in range(NUM_EPOCHS_PPO):
            for _ in range(FRAMES_PER_BATCH // MINIBATCH_SIZE_PPO): # Number of minibatch updates
                subdata = replay_buffer.sample() # Get a minibatch

                # Unsqueeze 'advantage' (batch, n_agents) -> (batch, n_agents, 1) for the PPO loss.
                if ("agents", "advantage") in subdata.keys(include_nested=True):
                    advantage_val = subdata.get(("agents", "advantage"))
                    subdata.set(("agents", "advantage"), advantage_val.unsqueeze(-1))
                else:
                    print("Warning: ('agents', 'advantage') key not found in subdata. Skipping unsqueeze.")

                loss_vals_td = loss_module(subdata) # Compute loss

                # Aggregate the loss components
                loss_objective = loss_vals_td.get("loss_objective")
                loss_critic = loss_vals_td.get("loss_critic")
                loss_entropy = loss_vals_td.get("loss_entropy")
                
                if loss_objective is None or loss_critic is None or loss_entropy is None:
                    print("Warning: One or more loss components are None. Skipping backpropagation for this minibatch.")
                    if DEBUG:
                        print(f"Loss TD: {loss_vals_td}")
                    continue

                total_loss = loss_objective + loss_critic + loss_entropy
                
                optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(loss_module.parameters(), MAX_GRAD_NORM_PPO) # type: ignore
                optimizer.step()
                
                # Calculate and accumulate explained variance
                with torch.no_grad():
                    value_targets = subdata.get(("agents", "value_target"))
                    # value_predictions are the 'state_value' in subdata, 
                    # which are the critic's estimates *before* this specific minibatch update,
                    # used for calculating advantage and value_target.
                    value_predictions = subdata.get(("agents", "state_value")) 

                    if value_targets is not None and value_predictions is not None:
                        # Ensure they have the same shape, e.g., (minibatch_size, n_agents)
                        if value_targets.shape == value_predictions.shape:
                            var_y = torch.var(value_targets, dim=0) # Variance of targets per agent
                            var_diff = torch.var(value_targets - value_predictions, dim=0) # Variance of errors per agent
                            
                            # Explained variance per agent
                            # Add a small epsilon to var_y to prevent division by zero if targets are constant
                            explained_variance_per_agent = 1.0 - (var_diff / (var_y + 1e-8))
                            
                            # Average explained variance across agents for a single scalar value
                            mean_explained_variance = explained_variance_per_agent.mean().item()
                            iter_explained_variance += mean_explained_variance
                        else:
                            if DEBUG:
                                print(f"Warning: Shape mismatch for explained variance calculation. Targets: {value_targets.shape}, Preds: {value_predictions.shape}")
                    elif DEBUG:
                        print("Warning: value_targets or value_predictions not found in subdata for explained variance.")

                # Accumulate losses for the current loop
                iter_total_loss += total_loss.item()
                iter_policy_loss += loss_objective.item()
                iter_value_loss += loss_critic.item()
                iter_entropy_loss += loss_entropy.item()
                num_ppo_updates_this_iter += 1
                
                # Log each minibatch's losses to TensorBoard
                if writer:
                    writer.add_scalar("PPO_Minibatch_Loss/TotalLoss", total_loss.item(), ppo_update_count)
                    writer.add_scalar("PPO_Minibatch_Loss/PolicyLoss", loss_objective.item(), ppo_update_count)
                    writer.add_scalar("PPO_Minibatch_Loss/ValueLoss", loss_critic.item(), ppo_update_count)
                    writer.add_scalar("PPO_Minibatch_Loss/EntropyLoss", loss_entropy.item(), ppo_update_count)
                    writer.add_scalar("PPO_Minibatch_Stats/MeanExplainedVariance", mean_explained_variance, ppo_update_count)
                ppo_update_count += 1

        collector.update_policy_weights_() # Update the policy in the collector

        # Compute the average losses for the current data-collection loop
        avg_total_loss_iter = iter_total_loss / num_ppo_updates_this_iter if num_ppo_updates_this_iter > 0 else 0
        avg_policy_loss_iter = iter_policy_loss / num_ppo_updates_this_iter if num_ppo_updates_this_iter > 0 else 0
        avg_value_loss_iter = iter_value_loss / num_ppo_updates_this_iter if num_ppo_updates_this_iter > 0 else 0
        avg_entropy_loss_iter = iter_entropy_loss / num_ppo_updates_this_iter if num_ppo_updates_this_iter > 0 else 0
        avg_explained_variance_iter = iter_explained_variance / num_ppo_updates_this_iter if num_ppo_updates_this_iter > 0 else 0

        # Print the average losses to the console
        print(f"\nIter {i+1}/{TOTAL_FRAMES_TRAINING // FRAMES_PER_BATCH} - Frames: {collected_frames}/{TOTAL_FRAMES_TRAINING}")
        print(f"  Avg Losses (Iter {i+1}): Total={avg_total_loss_iter:.4f}, Policy={avg_policy_loss_iter:.4f}, Value={avg_value_loss_iter:.4f}, Entropy={avg_entropy_loss_iter:.4f}")
        print(f"  Avg Explained Variance (Iter {i+1}): {avg_explained_variance_iter:.4f}")

        # Log the iteration's average losses to TensorBoard (using collected_frames as the step)
        if writer:
            writer.add_scalar("Iteration_Avg_Loss/TotalLoss", avg_total_loss_iter, collected_frames)
            writer.add_scalar("Iteration_Avg_Loss/PolicyLoss", avg_policy_loss_iter, collected_frames)
            writer.add_scalar("Iteration_Avg_Loss/ValueLoss", avg_value_loss_iter, collected_frames)
            writer.add_scalar("Iteration_Avg_Loss/EntropyLoss", avg_entropy_loss_iter, collected_frames)
            writer.add_scalar("Iteration_Stats/AvgExplainedVariance", avg_explained_variance_iter, collected_frames)

        # Episode returns. RewardSum writes ("next", "agents", "episode_reward") at the step
        # where an episode ends (done=True). done has shape (num_envs, rollout_len, n_agents);
        # episode_reward has shape (num_envs, rollout_len, n_agents).
        next_td = tensordict_data["next"]
        episode_done_flags_full_rollout = next_td.get("done")[..., 0]

        completed_episode_rewards_tensor = next_td.get(("agents", "episode_reward"))

        current_batch_episode_rewards_sum_completed = []
        current_batch_attacker_rewards_completed = []
        current_batch_defender_rewards_completed = []

        if completed_episode_rewards_tensor.ndim == 3: # Batch of trajectories (num_envs, rollout_len, n_agents)
            num_envs_in_batch = completed_episode_rewards_tensor.shape[0]
            for env_idx in range(num_envs_in_batch):
                # Find all timestep indices where an episode ended for this environment
                done_indices_for_env = torch.where(episode_done_flags_full_rollout[env_idx])[0]

                if len(done_indices_for_env) > 0:
                    # Iterate over each timestep where an episode ended
                    for done_timestep in done_indices_for_env:
                        # Get the total reward of the completed episode at this timestep
                        episode_rewards_at_completion = completed_episode_rewards_tensor[env_idx, done_timestep, :] # Shape: (n_agents,)

                        # Check whether this is a meaningful reward value
                        if episode_rewards_at_completion.abs().sum() > 1e-6:
                            attacker_reward = episode_rewards_at_completion[0].item()
                            defender_reward = episode_rewards_at_completion[1].item()

                            current_batch_episode_rewards_sum_completed.append(attacker_reward + defender_reward)
                            current_batch_attacker_rewards_completed.append(attacker_reward)
                            current_batch_defender_rewards_completed.append(defender_reward)

                            all_episode_attacker_rewards_sum += attacker_reward
                            all_episode_defender_rewards_sum += defender_reward
                            total_episodes_collected += 1
        else:
            print(f"Warning: Unexpected ndim for episode_rewards_per_agent_full_rollout: {completed_episode_rewards_tensor.ndim}")

        all_episode_rewards_sum = all_episode_attacker_rewards_sum + all_episode_defender_rewards_sum

        if writer and total_episodes_collected > 0:
            writer.add_scalar("Episode_Metrics/AvgAttackerReturn", all_episode_attacker_rewards_sum / total_episodes_collected, collected_frames)
            writer.add_scalar("Episode_Metrics/AvgDefenderReturn", all_episode_defender_rewards_sum / total_episodes_collected, collected_frames)
            writer.add_scalar("Episode_Metrics/AvgTotalReturn", all_episode_rewards_sum / total_episodes_collected, collected_frames)


        if progress_bar:
            desc = f"Frame {collected_frames}/{total_frames}"
            if current_batch_episode_rewards_sum_completed:
                mean_episode_reward_this_batch = np.mean(current_batch_episode_rewards_sum_completed)
                desc += f" | AvgEpR(B): {mean_episode_reward_this_batch:.2f}"
            else:
                desc += " | AvgEpR(B): N/A"
            
            if total_episodes_collected > 0:
                avg_total_reward_overall = all_episode_rewards_sum / total_episodes_collected
                avg_attacker_reward_overall = all_episode_attacker_rewards_sum / total_episodes_collected
                avg_defender_reward_overall = all_episode_defender_rewards_sum / total_episodes_collected
                desc += f" | AvgEpR(T): {avg_total_reward_overall:.2f}"
                desc += f" | AvgAttR(T): {avg_attacker_reward_overall:.2f}"
                desc += f" | AvgDefR(T): {avg_defender_reward_overall:.2f}"
            else:
                desc += " | AvgEpR(T): N/A | AvgAttR(T): N/A | AvgDefR(T): N/A"

            desc += f" | Eps(B): {len(current_batch_episode_rewards_sum_completed)} | Eps(T): {total_episodes_collected}"
            desc += f" | Loss(P/V/E): {avg_policy_loss_iter:.2f}/{avg_value_loss_iter:.2f}/{avg_entropy_loss_iter:.2f}"
            desc += f" | ExpVar: {avg_explained_variance_iter:.2f}"
            progress_bar.set_description(desc)
            progress_bar.update(1)

        # reset reward sum to 0
        all_episode_rewards_sum = 0.0
        all_episode_attacker_rewards_sum = 0.0
        all_episode_defender_rewards_sum = 0.0
        total_episodes_collected = 0

        # Periodically save the policy and critic at frame milestones.
        if policy_model_save_path_base and critic_model_save_path_base and save_every_n_frames > 0:
            current_milestone = collected_frames // save_every_n_frames
            if current_milestone > last_save_frame_milestone:
                save_frame_label = current_milestone * save_every_n_frames
                policy_path = f"{policy_model_save_path_base}_frames_{save_frame_label}.pth"
                critic_path = f"{critic_model_save_path_base}_frames_{save_frame_label}.pth"

                if hasattr(loss_module, 'actor_network') and hasattr(loss_module, 'critic_network'):
                    torch.save(loss_module.actor_network.state_dict(), policy_path)
                    torch.save(loss_module.critic_network.state_dict(), critic_path)
                    print_with_highlight(f"Saved models at {save_frame_label} frames: {policy_path} and {critic_path}", "42") # Green background
                else:
                    print_with_highlight(f"Could not save models: actor_network or critic_network not found in loss_module.", "41") # Red background

                last_save_frame_milestone = current_milestone

        if collected_frames >= TOTAL_FRAMES_TRAINING:
            print(f"\nTraining finished after {collected_frames} frames.")
            break
    
    if progress_bar:
        progress_bar.close()
        
    final_avg_reward = all_episode_rewards_sum / total_episodes_collected if total_episodes_collected > 0 else 0.0
    return collected_frames, total_episodes_collected, all_episode_rewards_sum, final_avg_reward

def test_env(
    # Parameters for the grid search
    penalty_val: float,
    rmax_val: float,
    scenario_name_param: str = DEFAULT_SCENARIO,
    frames_per_batch_param: int = FRAMES_PER_BATCH,
    auto_resume: bool = True,  # Resume from the latest checkpoint without prompting
):
    print(f"Running NASimTorchRLEnv experiment with PenaltyWrongBlock={penalty_val}, RMaxPenaltyTime={rmax_val}")
    global DEBUG, device
    DEBUG = False

    seed = 1337
    seed_everything(seed)

    # Build the model directory and file names
    model_base_dir = "./models_marl_nasim/"  # per-run subdir (P/R) is appended below
    model_run_specific_dir = os.path.join(model_base_dir, f"P{penalty_val}_R{rmax_val}")
    os.makedirs(model_run_specific_dir, exist_ok=True)

    # Path for periodic model saving (inside train_mappo)
    policy_model_save_path_base = os.path.join(model_run_specific_dir, "mappo_nasim_policy")
    critic_model_save_path_base = os.path.join(model_run_specific_dir, "mappo_nasim_critic")
    # Path for saving the final model
    final_policy_model_filename = "mappo_nasim_policy_final.pth"
    final_critic_model_filename = "mappo_nasim_critic_final.pth"
    final_policy_model_saved_path = os.path.join(model_run_specific_dir, final_policy_model_filename)
    final_critic_model_saved_path = os.path.join(model_run_specific_dir, final_critic_model_filename)

    # Check for an existing checkpoint to resume from.
    start_frame = 0
    resume_training = False

    print_checkpoint_info(model_run_specific_dir)
    
    latest_frame, latest_policy_path, latest_critic_path = find_latest_checkpoint(model_run_specific_dir)
    
    if latest_frame > 0:
        print_with_highlight(f"Found existing checkpoint at frame {latest_frame}", "42")  # Green background
        
        if auto_resume:
            start_frame = latest_frame
            resume_training = True
            print_with_highlight(f"Auto-resuming training from frame {start_frame}", "42")
        else:
            user_choice = input(f"Resume training from frame {latest_frame}? (y/n): ").strip().lower()
            if user_choice == 'y' or user_choice == 'yes':
                start_frame = latest_frame
                resume_training = True
                print_with_highlight(f"Resuming training from frame {start_frame}", "42")
            else:
                print_with_highlight("Starting training from scratch", "43")  # Yellow background
    else:
        print_with_highlight("No existing checkpoint found. Starting training from scratch", "43")
    
    # Calculate remaining frames
    remaining_frames = TOTAL_FRAMES_TRAINING - start_frame
    if remaining_frames <= 0:
        print_with_highlight(f"Training already completed for P{penalty_val}_R{rmax_val}!", "42")
        return

    # SSH false-positive rate selects the scenario (default = Scenario 1 here):
    #   SCENARIO=2 -> ssh FP rate 1.0 (Operational Noise); SCENARIO=1 -> 0.0 (Clean Baseline).
    #   SSH_FP_RATE overrides the rate directly if set.
    _ssh_fp = float(_os.environ.get("SSH_FP_RATE", "1.0" if _os.environ.get("SCENARIO") == "2" else "0.0"))
    service_false_positive_rates = { "ssh": _ssh_fp, "http": 0.0, "ftp": 0.0 }


    # Closure that builds one env with this run's fixed parameters.
    def current_run_create_single_base_env():
        return create_single_base_env(
            scenario_name_arg=scenario_name_param,
            service_fp_rates_arg=service_false_positive_rates,
            current_penalty_wrong_block=penalty_val,
            current_r_max_time=rmax_val,
        )

    num_parallel_envs_for_collector = 20 # Can override for a quick test

    if num_parallel_envs_for_collector > 1:
        list_of_env_creation_fns = [current_run_create_single_base_env for _ in range(num_parallel_envs_for_collector)]
        def create_vectorized_env():
            return ParallelEnv(
                num_workers=num_parallel_envs_for_collector,
                create_env_fn=list_of_env_creation_fns,
            )
        actual_create_env_fn_for_collector = create_vectorized_env
    else:
        actual_create_env_fn_for_collector = current_run_create_single_base_env

    sample_env_for_spec = current_run_create_single_base_env()
    # TorchRL inserts 'truncated' fields during rollout transforms, so add those
    # keys to the spec before check_env_specs.
    if hasattr(sample_env_for_spec, "add_truncated_keys"):
        sample_env_for_spec.add_truncated_keys()
    print("\n--- Sample TorchRL Environment Specs (after transforms) ---")
    print("Observation Spec:", sample_env_for_spec.observation_spec)
    print("Action Spec:", sample_env_for_spec.action_spec)
    print("Reward Spec:", sample_env_for_spec.reward_spec)
    print("Done Spec:", sample_env_for_spec.done_spec)
    check_env_specs(sample_env_for_spec)
    print("check_env_specs passed for sample_env_for_spec.")
    
    # --- Create the networks ---
    policy_network = make_policy_network(sample_env_for_spec, device=device)
    critic_network = make_critic_network(sample_env_for_spec, device=device)
    print("\nPolicy network created.")
    print("Critic network created.")

    # Load the checkpoint weights if resuming.
    if resume_training and latest_policy_path and latest_critic_path:
        success = load_model_checkpoint(policy_network, critic_network, latest_policy_path, latest_critic_path)
        if not success:
            print_with_highlight("Failed to load checkpoint. Starting from scratch.", "41")  # Red background
            start_frame = 0
            resume_training = False
        else:
            print_with_highlight(f"Successfully loaded checkpoint from frame {start_frame}", "42")  # Green background

    # --- Set up Collector ---
    # The collector only needs to gather the frames remaining until the target.
    remaining_frames_for_collector = TOTAL_FRAMES_TRAINING - start_frame
    training_collector = SyncDataCollector(
        create_env_fn=actual_create_env_fn_for_collector, # Pass the single callable
        policy=policy_network,
        device=device,
        storing_device=device,
        frames_per_batch=FRAMES_PER_BATCH,
        total_frames=remaining_frames_for_collector,
        max_frames_per_traj=-1
    )
    print(f"\nSyncDataCollector created with remaining frames: {remaining_frames_for_collector}")

    # --- Set up Replay Buffer ---
    # The buffer size equals frames_per_batch because PPO is on-policy,
    # so the buffer is filled and fully consumed after each collection.
    replay_buffer = ReplayBuffer(
        storage=LazyTensorStorage(max_size=FRAMES_PER_BATCH, device=device),
        sampler=SamplerWithoutReplacement(), # Sampling without replacement for PPO
        batch_size=MINIBATCH_SIZE_PPO, # Minibatch size for each PPO update
        prefetch=1 # Can increase prefetch if there is an I/O bottleneck
    )
    print(f"ReplayBuffer created with size {FRAMES_PER_BATCH} and minibatch size {MINIBATCH_SIZE_PPO}.")

    # --- Set up Loss Module and Optimizer ---
    loss_module = ClipPPOLoss(
        actor_network=policy_network,
        critic_network=critic_network,
        clip_epsilon=CLIP_EPSILON_PPO,
        entropy_coef=ENTROPY_COEF_PPO,
        normalize_advantage=True,
        loss_critic_type="smooth_l1", # or "mse"
    )

    # Map the loss module's keys onto the structure produced by NASimTorchRLEnv/collector.
    loss_module.set_keys(
        reward=("agents", "reward"),
        action=("agents", "action"),
        sample_log_prob=("agents", "action_log_prob"),
        value=("agents", "state_value"),
        value_target=("agents", "value_target"), # added by GAE
        advantage=("agents", "advantage"),        # added by GAE
    )

    # Value estimator (GAE)
    loss_module.make_value_estimator(
        ValueEstimators.GAE, gamma=GAMMA_PPO, lmbda=GAE_LAMBDA_PPO
    )
    print("ClipPPOLoss module and GAE value estimator created.")

    # Optimizer for both policy and critic (since loss_module.parameters() includes both)
    optimizer = Adam(loss_module.parameters(), lr=LR_PPO)
    print("Adam optimizer created.")

    # --- Start the training loop ---
    print("\n--- Starting the MAPPO training process ---")

    remaining_frames_for_training = TOTAL_FRAMES_TRAINING - start_frame
    num_major_iterations = remaining_frames_for_training // FRAMES_PER_BATCH
    progress_bar = tqdm(total=num_major_iterations, desc=f"Training MAPPO (from frame {start_frame})")
        
    tb_log_dir_base = os.path.join(DEFAULT_TENSORBOARD_LOG, "tensorboard_logs_mappo_torchrl_gridsearch")
    current_time_str = time.strftime("%Y%m%d-%H%M%S")
    resume_suffix = f"_resume_{start_frame}" if resume_training else ""
    tb_log_path = os.path.join(tb_log_dir_base, f"MAPPO_P{penalty_val}_R{rmax_val}_{current_time_str}{resume_suffix}")
    os.makedirs(tb_log_path, exist_ok=True)
    writer = SummaryWriter(log_dir=tb_log_path)
    print(f"TensorBoard logs will be saved at: {tb_log_path}")

    # Call the training function, passing the dynamic model save paths
    train_mappo(
        collector=training_collector,
        loss_module=loss_module,
        optimizer=optimizer,
        replay_buffer=replay_buffer,
        device=device,
        progress_bar=progress_bar,
        writer=writer,
        policy_model_save_path_base=policy_model_save_path_base,
        critic_model_save_path_base=critic_model_save_path_base,
        save_every_n_frames=100_000,
        start_frame=start_frame,
        total_frames=TOTAL_FRAMES_TRAINING
    )
    writer.close()
    print("\n--- MAPPO training complete ---")

    torch.save(policy_network.state_dict(), final_policy_model_saved_path)
    torch.save(critic_network.state_dict(), final_critic_model_saved_path)
    print(f"Final models saved to '{final_policy_model_saved_path}' and '{final_critic_model_saved_path}'.")

    # Shut down the collector and the sample env.
    if training_collector is not None:
        print("Shutting down training data collector...")
        training_collector.shutdown()
    sample_env_for_spec.close()

# --- Helper Functions for Model Checkpoint Management ---
def find_latest_checkpoint(model_dir: str, policy_base_name: str = "mappo_nasim_policy", critic_base_name: str = "mappo_nasim_critic") -> Tuple[int, str, str]:
    """
    Find the latest checkpoint in the model directory.

    Args:
        model_dir: Directory containing the model checkpoints
        policy_base_name: Base name of the policy model
        critic_base_name: Base name of the critic model

    Returns:
        tuple: (latest_frame, policy_path, critic_path)
               If no checkpoint is found, returns (0, "", "")
    """
    if not os.path.exists(model_dir):
        return 0, "", ""

    # Find all policy checkpoint files
    policy_pattern = os.path.join(model_dir, f"{policy_base_name}_frames_*.pth")
    policy_files = glob.glob(policy_pattern)

    if not policy_files:
        return 0, "", ""

    # Extract frame numbers from the file names
    frame_numbers = []
    for policy_file in policy_files:
        match = re.search(r'frames_(\d+)\.pth$', policy_file)
        if match:
            frame_numbers.append(int(match.group(1)))

    if not frame_numbers:
        return 0, "", ""

    # Find the largest frame number
    latest_frame = max(frame_numbers)

    # Build the paths for the policy and critic checkpoints
    policy_path = os.path.join(model_dir, f"{policy_base_name}_frames_{latest_frame}.pth")
    critic_path = os.path.join(model_dir, f"{critic_base_name}_frames_{latest_frame}.pth")

    # Check whether both files exist
    if os.path.exists(policy_path) and os.path.exists(critic_path):
        return latest_frame, policy_path, critic_path
    else:
        return 0, "", ""

def load_model_checkpoint(policy_network, critic_network, policy_path: str, critic_path: str) -> bool:
    """
    Load model weights from a checkpoint.

    Args:
        policy_network: Policy network to load weights into
        critic_network: Critic network to load weights into
        policy_path: Path to the policy checkpoint
        critic_path: Path to the critic checkpoint

    Returns:
        bool: True if loading succeeded, False if there was an error
    """
    try:
        # Load policy network
        policy_state_dict = torch.load(policy_path, map_location='cpu')
        policy_network.load_state_dict(policy_state_dict)
        
        # Load critic network
        critic_state_dict = torch.load(critic_path, map_location='cpu')
        critic_network.load_state_dict(critic_state_dict)
        
        print(f"Successfully loaded model checkpoints:")
        print(f"  Policy: {policy_path}")
        print(f"  Critic: {critic_path}")
        return True
        
    except Exception as e:
        print(f"Error loading model checkpoints: {e}")
        return False

def calculate_remaining_frames(total_frames: int, completed_frames: int) -> int:
    """
    Compute the number of remaining frames to train.

    Args:
        total_frames: Total number of frames to train
        completed_frames: Number of frames already trained

    Returns:
        int: Number of remaining frames (minimum 0)
    """
    remaining = total_frames - completed_frames
    return max(0, remaining)

def print_checkpoint_info(model_dir: str) -> None:
    """
    Print information about the checkpoints available in the directory.

    Args:
        model_dir: Directory containing the model checkpoints
    """
    if not os.path.exists(model_dir):
        print(f"Model directory does not exist: {model_dir}")
        return

    # Find all checkpoints
    policy_pattern = os.path.join(model_dir, "mappo_nasim_policy_frames_*.pth")
    policy_files = glob.glob(policy_pattern)

    if not policy_files:
        print(f"No checkpoints found in {model_dir}")
        return

    # Extract and sort frame numbers
    frame_numbers = []
    for policy_file in policy_files:
        match = re.search(r'frames_(\d+)\.pth$', policy_file)
        if match:
            frame_numbers.append(int(match.group(1)))
    
    if frame_numbers:
        frame_numbers.sort()
        print(f"Available checkpoints in {model_dir}:")
        for frame_num in frame_numbers:
            print(f"  - Frame {frame_num:,}")
        
        latest_frame = max(frame_numbers)
        progress_percent = (latest_frame / TOTAL_FRAMES_TRAINING) * 100
        print(f"Latest checkpoint: Frame {latest_frame:,} ({progress_percent:.1f}% complete)")
    else:
        print(f"No valid checkpoints found in {model_dir}")

# --- Main Execution ---
if __name__ == "__main__":
    # Keep per-agent log-probs unaggregated (required for the per-agent MaskedCategorical setup).
    try:
        set_composite_lp_aggregate(False).set()
        print("set_composite_lp_aggregate(False) called.")
    except Exception as e:
        print(f"Could not call set_composite_lp_aggregate: {e}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print_with_highlight("Starting training", "45")  # Magenta background
    test_env(
        penalty_val=PENALTY_WRONG_BLOCK,
        rmax_val=R_MAX_PENALTY_TIME,
        auto_resume=True,  # Auto resume without asking user
    )
