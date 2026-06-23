# ==============================================================================
#       NASim Competitive Multi-Agent — evaluation vs. baseline opponents
# ==============================================================================
#
# Evaluates a trained attacker/defender policy against baseline opponents
# (e.g. random / no-op / scripted) on the NASim simulator with TorchRL, reporting
# per-matchup metrics (win rate, blocks, decoy hits, etc.).
#
# ==============================================================================
import torch.multiprocessing as mp
import random
import json
import os
from datetime import datetime
from typing import Optional, Tuple, Union
import numpy as np
import torch
import torch.nn as nn
# Ensure the repo root (parent of scripts/) is importable so `import nasim`
# resolves the vendored simulator regardless of the current working directory.
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import nasim
from nasim.envs.environment import NASimEnv
from nasim.envs.action import (Exploit, ServiceScan, OSScan,
                               ProcessScan, PrivilegeEscalation, SubnetScan,
                               ToggleMonitoring, DecoyServices, IPBlock, ToogleServices,
                               NoOpAttacker, NoOpDefender)
from nasim.envs.host_vector import HostVector # For HostVector attributes
from nasim.envs.observation import Observation as NASimObservation # IMPORTANT
from nasim.envs.utils import AccessLevel # For display_readable_observation

import gymnasium as gym # NASimEnv uses gym; also used in _print_detailed_actions type hints

# --- TorchRL ---
from tensordict import TensorDict, TensorDictBase
from tensordict.nn import TensorDictModule, set_composite_lp_aggregate
from torchrl.data import UnboundedContinuousTensorSpec, BinaryDiscreteTensorSpec, \
                         CompositeSpec, DiscreteTensorSpec
from torchrl.envs import EnvBase
from torchrl.envs.transforms import ActionMask, TransformedEnv, RewardSum
from torchrl.modules import MultiAgentMLP, ProbabilisticActor
from torchrl.modules.distributions import MaskedCategorical

# --- Network architecture (must match the checkpoints being loaded) ---
POLICY_N_AGENTS = 2                  # Number of agents (attacker, defender)
POLICY_SHARED_PARAMS = False         # Share parameters between the two agent policies
CRITIC_CENTRALIZED = False           # Centralized critic (True -> MAPPO, False -> IPPO)
CRITIC_SHARED_PARAMS = False         # Share parameters in the critic
NETWORK_NUM_CELLS = [256, 512, 512, 256]  # Hidden-layer sizes of the MLP
ACTIVATION_CLASS = nn.Tanh           # Activation function

# --- PPO hyperparameters (kept for parity with the training script) ---
FRAMES_PER_BATCH = 2048
NUM_EPOCHS_PPO = 10
MINIBATCH_SIZE_PPO = 64
LR_PPO = 3e-4
MAX_GRAD_NORM_PPO = 1.0
CLIP_EPSILON_PPO = 0.2
GAMMA_PPO = 0.99
GAE_LAMBDA_PPO = 0.95
ENTROPY_COEF_PPO = 0.05
TOTAL_FRAMES_TRAINING = 1_000_000

# --- Environment ---
DEFAULT_SCENARIO = "tiny-small"      # NASim benchmark scenario
N_EVAL_EPISODES = int(os.environ.get("N_EVAL_EPISODES", "1000"))
DEBUG = False
DEBUG_EVAL = False

class RandomAttackerPolicy:
    def __init__(self, num_actions: int, device: torch.device):
        self.num_actions = num_actions
        self.device = device
        # NoOp action index; resolved in select_action from the action mask when needed.
        self.noop_action_index = -1

    def select_action(self, current_td_from_env: TensorDict) -> torch.Tensor:
        action_mask_key_path = ("agents", "action_mask")
        td_to_use = current_td_from_env
        if action_mask_key_path not in td_to_use.keys(include_nested=True):
            if "next" in td_to_use.keys(include_nested=False) and isinstance(td_to_use.get("next"), TensorDictBase):
                td_to_use = td_to_use.get("next") # type: ignore
            if action_mask_key_path not in td_to_use.keys(include_nested=True): # type: ignore
                raise KeyError(f"Could not find key {action_mask_key_path} in tensordict or tensordict['next']")

        attacker_action_mask = td_to_use.get(action_mask_key_path)[0] # type: ignore
        valid_action_indices = torch.where(attacker_action_mask)[0]

        if len(valid_action_indices) == 0:
            # No valid action: return the NoOp index if known, otherwise raise.
            if hasattr(self, 'noop_action_index_from_env') and self.noop_action_index_from_env != -1: # type: ignore
                 return torch.tensor([self.noop_action_index_from_env], dtype=torch.int64, device=self.device) # type: ignore
            raise ValueError("RandomAttacker: no valid action available to select.")
        else:
            random_choice = np.random.choice(valid_action_indices.cpu().numpy())
            return torch.tensor([random_choice], dtype=torch.int64, device=self.device)

class NoOpDefenderPolicy:
    """
    Policy for the defender that always selects the NoOp action (does nothing).
    """
    def __init__(self, nasim_env: NASimEnv, device: torch.device):
        self.device = device
        self.nasim_env = nasim_env
        # Find the NoOp action index from NASim's action space
        self.noop_action_index = self._find_noop_action_index()
        print(f"NoOp action index for defender: {self.noop_action_index}")

    def _find_noop_action_index(self) -> int:
        """Find the index of the NoOp action in the action space."""
        print(f"Total number of actions in the action space: {len(self.nasim_env.action_space.actions)}")

        # Look for NoOpDefender first (preferred for the defender)
        for i, action_obj in enumerate(self.nasim_env.action_space.actions):
            if isinstance(action_obj, NoOpDefender):
                print(f"Found NoOpDefender at index {i}")
                return i

        # If NoOpDefender is not found, look for NoOpAttacker
        for i, action_obj in enumerate(self.nasim_env.action_space.actions):
            if isinstance(action_obj, NoOpAttacker):
                print(f"Found NoOpAttacker at index {i} (fallback for defender)")
                return i

        # Debug: print out some actions to investigate
        print("Could not find NoOp action via isinstance, debugging actions...")
        for i, action_obj in enumerate(self.nasim_env.action_space.actions):
            action_name = getattr(action_obj, 'name', 'Unknown')
            action_type = type(action_obj).__name__
            print(f"Action {i}: {action_type} - {action_name}")

            # Check if the class name contains 'noop'
            if 'noop' in action_type.lower():
                print(f"Found NoOp action at index {i} (type name check)")
                return i

            # Check if the action name contains 'noop'
            if hasattr(action_obj, 'name') and 'noop' in action_name.lower():
                print(f"Found NoOp action at index {i} (name check)")
                return i

        # Look for an action named "NoOp" or similar
        print("Could not find NoOp action by type/name, trying to find by specific name...")
        for i, action_obj in enumerate(self.nasim_env.action_space.actions):
            action_name = getattr(action_obj, 'name', 'Unknown')
            if action_name.lower() in ['noop', 'no-op', 'no_op', 'noopdefender', 'noopattacker']:
                print(f"Found NoOp by name at index {i}: {action_name}")
                return i

        # Find the first action the defender can take
        print("Could not find a clear NoOp action, looking for the first valid action for the defender...")

        # Reset the environment to get the initial action mask
        try:
            obs, _ = self.nasim_env.reset()
            defender_mask = self.nasim_env.action_mask(agent_role="defender")
            valid_actions = [i for i, valid in enumerate(defender_mask) if valid]

            if valid_actions:
                # Scan from the end of the action list to prefer a NoOp-like action
                for action_idx in reversed(valid_actions):
                    action_obj = self.nasim_env.action_space.actions[action_idx]
                    action_name = getattr(action_obj, 'name', 'Unknown')
                    if any(keyword in action_name.lower() for keyword in ['noop', 'no-op', 'no_op', 'wait', 'skip']):
                        print(f"Found likely NoOp action at index {action_idx}: {action_name}")
                        return action_idx

                # If none found, use the first action
                first_valid = valid_actions[0]
                action_obj = self.nasim_env.action_space.actions[first_valid]
                print(f"Using the first valid action for the defender: {first_valid} - {type(action_obj).__name__} - {getattr(action_obj, 'name', 'Unknown')}")
                return first_valid
        except Exception as e:
            print(f"Could not reset the environment to find a valid action: {e}")

        # Fall back to the last action index
        last_action_idx = len(self.nasim_env.action_space.actions) - 1
        print(f"Fallback: Using the last action index: {last_action_idx}")
        return last_action_idx

    def select_action(self, current_td_from_env: TensorDict) -> torch.Tensor:
        """
        Always returns the NoOp action for the defender.
        """
        # Check whether NoOp is valid in the action mask
        action_mask_key_path = ("agents", "action_mask")
        td_to_use = current_td_from_env

        if action_mask_key_path not in td_to_use.keys(include_nested=True):
            if "next" in td_to_use.keys(include_nested=False) and isinstance(td_to_use.get("next"), TensorDictBase):
                td_to_use = td_to_use.get("next")
            if action_mask_key_path not in td_to_use.keys(include_nested=True):
                raise KeyError(f"Could not find key {action_mask_key_path} in tensordict")

        # Get the action mask for the defender (agent index 1)
        defender_action_mask = td_to_use.get(action_mask_key_path)[1]

        # Check whether NoOp is valid
        if defender_action_mask[self.noop_action_index]:
            return torch.tensor([self.noop_action_index], dtype=torch.int64, device=self.device)
        else:
            # If NoOp is not valid, select the first valid action
            valid_action_indices = torch.where(defender_action_mask)[0]
            if len(valid_action_indices) > 0:
                print(f"WARNING: NoOp action {self.noop_action_index} not valid, using first valid action {valid_action_indices[0].item()}")
                return torch.tensor([valid_action_indices[0].item()], dtype=torch.int64, device=self.device)
            else:
                raise ValueError("NoOpDefenderPolicy: No valid action available for the defender")

# --- Helper Functions ---

def print_with_highlight(text, background_color_code="43", text_color_code="30"):
    """
    Prints text with an optional background (highlight) color and text color in the console.
    """
    START_HIGHLIGHT = f"\033[{text_color_code};{background_color_code}m"
    END_HIGHLIGHT = "\033[0m"  # Reset code so the color does not affect subsequent print lines

    print(f"{START_HIGHLIGHT}{text}{END_HIGHLIGHT}")

def _print_readable_observation(obs_tensor: np.ndarray, # This should be the 2D raw tensor
                               env: NASimEnv, # The original NASimEnv to get meta information
                               role: str, # "attacker" or "defender"
                               step_count: Optional[int] = None):
    """Displays the observation tensor in a more readable way, similar to run_interactive."""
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

def _print_detailed_actions(action_space_obj: gym.spaces.Discrete, # NASim's action space
                             action_mask: np.ndarray, # Mask for the current agent
                             env_instance: NASimEnv, # NASimEnv to get action objects
                             role: str): # "attacker" or "defender"
    """Prints valid actions with details, similar to run_interactive."""
    print(f"\nAvailable Actions for {role.upper()}:")
    valid_action_display_count = 0
    # We need the list of action objects from the NASim environment's action space
    nasim_action_space = env_instance.action_space # This should be the raw NASim action space

    for i, is_valid in enumerate(action_mask):
        if is_valid:
            action_obj = nasim_action_space.actions[i] # type: ignore
            action_str = f"{i}. {action_obj.name} ("
            target_str_list = []
            
            # Dynamically add parameters based on action type
            if isinstance(action_obj, IPBlock):
                # For IPBlock, action_obj.target holds the IP Alias string (e.g., "IP1")
                if hasattr(action_obj, 'target') and action_obj.target is not None:
                    target_str_list.append(f"BlockIP: {action_obj.target}")
            elif hasattr(action_obj, 'target') and action_obj.target is not None:
                # For other actions, target is typically a (subnet, host) tuple
                target_str_list.append(f"Target: {action_obj.target}")

            # Common attributes for many actions (excluding target if already handled)
            if hasattr(action_obj, 'service') and action_obj.service is not None:
                target_str_list.append(f"Service: {action_obj.service}")
            if hasattr(action_obj, 'os') and action_obj.os is not None:
                target_str_list.append(f"OS: {action_obj.os}")
            if hasattr(action_obj, 'process') and action_obj.process is not None:
                target_str_list.append(f"Process: {action_obj.process}")

            # Specific attributes for other defender actions
            if isinstance(action_obj, DecoyServices) and hasattr(action_obj, 'service_type') and action_obj.service_type is not None:
                target_str_list.append(f"DecoyType: {action_obj.service_type}")
            if isinstance(action_obj, ToogleServices) and hasattr(action_obj, 'service_name') and action_obj.service_name is not None:
                target_str_list.append(f"ToggleService: {action_obj.service_name}")

            if not target_str_list and isinstance(action_obj, (NoOpAttacker, NoOpDefender)):
                action_str += "No Operation"
            else:
                action_str += ", ".join(target_str_list)
            action_str += ")"
            print(action_str)
            valid_action_display_count +=1

    if valid_action_display_count == 0:
        print("  No valid actions.")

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
        # The action spec now lives inside the "agents" group for consistency with observation_spec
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
        # The reward spec should also live inside the "agents" group if each agent has its own reward
        self.reward_spec = CompositeSpec({
            "agents": CompositeSpec({
                "reward": UnboundedContinuousTensorSpec(
                    shape=(self.n_agents,), # Data shape: one reward per agent
                    device=self.device
                )
            }, shape=torch.Size([]), device=self.device)
        }, shape=torch.Size([]), device=self.device)


        # --- Done, Terminated, Truncated Specs (for the keys at root level) ---
        # These keys are returned at the root of the tensordict after step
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
        # Directly access last_defender_obs that was set by self.nasim_env.reset()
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
        
        # done, terminated, truncated are returned at root level per TorchRL convention
        # for a single environment.
        done_episode = torch.tensor([False] * self.n_agents, dtype=torch.bool, device=self.device)
        terminated_episode = torch.tensor([False] * self.n_agents, dtype=torch.bool, device=self.device)
        truncated_episode = torch.tensor([False] * self.n_agents, dtype=torch.bool, device=self.device)

        if DEBUG:
            print_with_highlight(f"\n--- [NASimTorchRLEnv] After RESET (Seed: {self.current_seed if hasattr(self, 'current_seed') else 'N/A'}) ---") # type: ignore
            _print_readable_observation(nasim_initial_attacker_obs_2d, self.nasim_env, "attacker")
            # _print_detailed_actions(self.nasim_env.action_space, mask_att, self.nasim_env, "attacker")
            _print_readable_observation(defender_initial_obs_obj.tensor, self.nasim_env, "defender")
            # _print_detailed_actions(self.nasim_env.action_space, mask_def, self.nasim_env, "defender")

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

        # Get actions for the attacker and defender from the input tensordict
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
                
        attacker_triggered_decoy_flag = info_att.get("decoy_interaction", False)

        done_after_attacker = terminated_att or truncated_att

        current_obs_att_flat_for_output = attacker_obs_after_action_tensor.flatten().astype(np.float32)
        current_mask_att_for_output = self.nasim_env.action_mask(agent_role="attacker").astype(bool)

        defender_obs_obj_S1 = self.nasim_env.last_defender_obs
        if not isinstance(defender_obs_obj_S1, NASimObservation):
            raise TypeError("self.nasim_env.last_defender_obs is not a NASimObservation object after attacker's step.")
        current_obs_def_flat_for_output = defender_obs_obj_S1.tensor.flatten().astype(np.float32)
        current_mask_def_for_output = self.nasim_env.action_mask(agent_role="defender").astype(bool)

        reward_defender = 0.0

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

            defender_obs_after_action_tensor, reward_defender, terminated_def, truncated_def, info_def = \
                self.nasim_env.step(action_defender, agent_role="defender") # type: ignore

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
                if "ids_alert" in info_def and info_def["ids_alert"]: print(f"IDS Alert (Defender): {info_def['ids_alert']}")
                if not done_after_defender:
                    print_with_highlight(f"--- [NASimTorchRLEnv] Attacker's NEXT Turn (Observation after Defender's move) ---")
                    _print_readable_observation(attacker_obs_obj_S2.tensor, self.nasim_env, "attacker")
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
                ("agents", "attacker_triggered_decoy_in_step"): torch.tensor([attacker_triggered_decoy_flag, False], dtype=torch.bool, device=self.device),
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

def make_policy_network(env: EnvBase, device: str):
    """
    Creates the policy network (actor) for the agents.
    """
    if ("agents", "observation") not in env.observation_spec.keys(True, True): # type: ignore
        raise KeyError("Key ('agents', 'observation') not found in env.observation_spec")
    if ("agents", "action") not in env.action_spec.keys(True, True): # type: ignore
        raise KeyError("Key ('agents', 'action') not found in env.action_spec")

    obs_spec_agents = env.observation_spec[("agents", "observation")] # type: ignore
    action_spec_agents = env.action_spec[("agents", "action")] # type: ignore

    obs_size_per_agent = obs_spec_agents.shape[-1]
    num_actions = action_spec_agents.space.n # type: ignore

    # MultiAgentMLP outputs logits directly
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

def make_critic_network(env: EnvBase, device: str):
    """
    Creates the value network (critic).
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

    # The output of MultiAgentMLP will be (batch, n_agents, 1) if centralised=False or centralised=True and share_params=False
    # If centralised=True and share_params=True, the output may be (batch, 1) if it computes a single shared value,
    # or (batch, n_agents) if it has multiple output units.
    # We want ("agents", "state_value") to have shape (batch, n_agents, 1)

    value_module_td = TensorDictModule(
        module=squeezing_critic_module,
        in_keys=[("agents", "observation")], # Or the global state key if CRITIC_CENTRALIZED and a global state is available
        out_keys=[("agents", "state_value")]
    )
    return value_module_td


def evaluate_policy(
    policy_network_defender: ProbabilisticActor,
    eval_env: EnvBase,
    num_episodes: int,
    device: torch.device,
    max_steps_per_episode: Optional[int] = None,
    random_attacker_policy: Optional[RandomAttackerPolicy] = None, # Policy for the random attacker
    noop_defender_policy: Optional[NoOpDefenderPolicy] = None, # Policy for the defender that always selects NoOp
    action_log_file: Optional[str] = None, # File path to export the detailed action log
):
    print(f"\n--- Starting Evaluation Phase for {num_episodes} episodes ---")
    global DEBUG # Access the global DEBUG flag
    original_debug_state = DEBUG
    DEBUG = DEBUG_EVAL # Use a separate debug flag for evaluation if needed

    # Initialize the list storing detailed action records
    detailed_action_log = []

    # Initialize the metric counters
    defender_total_wins = 0
    defender_total_correct_blocks = 0
    defender_total_wrong_blocks = 0
    defender_total_ip_block_actions = 0
    total_compromised_hosts_in_all_episodes = 0
    # Add other counters later if needed

    # Counters for decoy
    total_attacker_attack_actions_all_episodes = 0
    total_attacker_hits_on_decoys_all_episodes = 0

    total_rewards_all_episodes = 0.0 # Kept if we still want to track total reward
    total_attacker_rewards = 0.0
    total_defender_rewards = 0.0

    nasim_base_env_ref = eval_env.base_env.nasim_env # type: ignore

    if random_attacker_policy is None:
        # If there is no random_attacker_policy, the function runs as before (defender vs defender policy)
        # or an error should be raised if the goal is defender vs random attacker
        print("WARNING: random_attacker_policy was not provided. Evaluation will run with policy_network_defender for both agents.")
        # Or: raise ValueError("RandomAttackerPolicy must be provided for this evaluation mode.")

    for episode_num in range(num_episodes):
        print(f"Running evaluation episode {episode_num + 1}/{num_episodes}")
        td_eval = eval_env.reset() # td_eval initially contains obs and action_mask for both agents
        td_eval = td_eval.to(device)

        episode_reward_sum_agents = 0.0
        episode_attacker_reward = 0.0
        episode_defender_reward = 0.0
        done = False
        current_episode_steps = 0

        is_first_step = True # Keep this variable to handle policy_network(td_eval) vs policy_network(td_eval.get("next"))

        # Decoy counters for each episode
        episode_attacker_attack_actions = 0
        episode_attacker_hits_on_decoys = 0
        num_compromised_this_episode = 0 # Initialized here

        while not done:
            # Prepare the tensordict for the current turn
            # If this is the first step, td_for_current_turn is td_eval from reset
            # Otherwise, td_for_current_turn is td_eval.get("next") from the previous step
            td_for_current_turn = td_eval if is_first_step else td_eval.get("next")

            # Attacker's turn (Random)
            attacker_action_idx_tensor = torch.empty(1, dtype=torch.int64, device=device) # Initialize
            if random_attacker_policy:
                # random_attacker_policy.select_action returns tensor([idx])
                attacker_action_idx_tensor = random_attacker_policy.select_action(td_for_current_turn.clone()) # type: ignore
            else:
                # Run defender vs defender (or another attacker policy if available)
                # Assume policy_network_defender is used for both if random_attacker_policy is None
                with torch.no_grad():
                    # ProbabilisticActor accepts the unbatched td_for_current_turn directly.
                    policy_output_td_att = policy_network_defender(td_for_current_turn.clone()) # type: ignore
                attacker_action_idx_tensor = policy_output_td_att.get(("agents", "action"))[0].unsqueeze(0) # Get action of agent 0 (attacker)

            # Check the attacker's attack action
            attacker_action_id_val = attacker_action_idx_tensor.item()
            attacker_action_obj = nasim_base_env_ref.action_space.actions[attacker_action_id_val] # type: ignore
            if isinstance(attacker_action_obj, Exploit):
                episode_attacker_attack_actions += 1

            # Defender's turn (Trained Policy or NoOp Policy)
            if noop_defender_policy:
                # Use the NoOp Defender Policy
                defender_action_idx_tensor = noop_defender_policy.select_action(td_for_current_turn.clone())
            else:
                # Use the Trained Policy
                with torch.no_grad():
                    policy_output_td_def = policy_network_defender(td_for_current_turn.clone()) # type: ignore
                # The defender's action is policy_output_td_def.get(("agents", "action"))[1]
                defender_action_idx_tensor = policy_output_td_def.get(("agents", "action"))[1].unsqueeze(0) # Get action of agent 1 (defender)

            # Collect detailed information before step
            defender_action_id_val = defender_action_idx_tensor.item()
            defender_action_obj = nasim_base_env_ref.action_space.actions[defender_action_id_val] # type: ignore

            # Create a detailed record for this step
            step_detail = {
                "episode": episode_num + 1,
                "step": current_episode_steps + 1,
                "attacker_action": {
                    "action_index": attacker_action_id_val,
                    "action_type": type(attacker_action_obj).__name__,
                    "action_name": getattr(attacker_action_obj, 'name', 'Unknown'),
                    "action_target": str(getattr(attacker_action_obj, 'target', 'N/A')),
                    "action_description": str(attacker_action_obj),
                    "is_exploit": isinstance(attacker_action_obj, Exploit),
                    "is_scan": isinstance(attacker_action_obj, (ServiceScan, OSScan, ProcessScan, SubnetScan)),
                    "is_privilege_escalation": isinstance(attacker_action_obj, PrivilegeEscalation),
                },
                "defender_action": {
                    "action_index": defender_action_id_val,
                    "action_type": type(defender_action_obj).__name__,
                    "action_name": getattr(defender_action_obj, 'name', 'Unknown'),
                    "action_target": str(getattr(defender_action_obj, 'target', 'N/A')),
                    "action_description": str(defender_action_obj),
                    "is_ip_block": hasattr(defender_action_obj, 'is_block_ip') and defender_action_obj.is_block_ip(), # type: ignore
                    "is_decoy": isinstance(defender_action_obj, DecoyServices),
                    "is_monitoring": isinstance(defender_action_obj, ToggleMonitoring),
                    "is_service_toggle": isinstance(defender_action_obj, ToogleServices),
                },
                "pre_step_state": {
                    "current_episode_steps": current_episode_steps,
                    "episode_attacker_reward": episode_attacker_reward,
                    "episode_defender_reward": episode_defender_reward,
                }
            }

            # Build the actions TensorDict for env.step()
            # The shape of ("agents", "action") in td_step_input must be (N_AGENTS,)
            # attacker_action_idx_tensor and defender_action_idx_tensor are currently (1,)
            # We need to stack them together
            combined_actions = torch.cat([attacker_action_idx_tensor, defender_action_idx_tensor], dim=0)

            td_step_input = TensorDict({("agents", "action"): combined_actions}, batch_size=[]) # batch_size=[] because there is no batch
            td_step_input = td_step_input.to(device)

            # Step the environment
            td_eval = eval_env.step(td_step_input) # td_eval now contains ("next", ...) for obs, reward, done, info


            # Accumulate rewards
            # Rewards are in td_eval.get(("next", "agents", "reward"))
            current_step_rewards = td_eval.get(("next", "agents", "reward"))
            episode_reward_sum_agents += current_step_rewards.sum().item()
            episode_attacker_reward += current_step_rewards[0].item()
            episode_defender_reward += current_step_rewards[1].item()

            # Check decoy activation (the key lives under "next" after step)
            attacker_decoy_tripped_this_step = td_eval.get(("next", "agents", "attacker_triggered_decoy_in_step"))[0].item()
            if attacker_decoy_tripped_this_step:
                episode_attacker_hits_on_decoys += 1
                if DEBUG_EVAL: print_with_highlight(f"Attacker hit a decoy! Action: {attacker_action_obj}", "45")

            # Update detailed information after step
            step_detail["post_step_results"] = {
                "step_attacker_reward": current_step_rewards[0].item(),
                "step_defender_reward": current_step_rewards[1].item(),
                "step_total_reward": current_step_rewards.sum().item(),
                "decoy_triggered": bool(attacker_decoy_tripped_this_step),
                "current_winner": str(getattr(nasim_base_env_ref, 'winner', 'None')),
                "episode_finished": False,  # Will be updated below
            }

            # Add to the detailed log
            if action_log_file is not None:
                detailed_action_log.append(step_detail)

            # Determine the defender's action this turn
            defender_action_id_val = defender_action_idx_tensor.item()
            action_obj_def = nasim_base_env_ref.action_space.actions[defender_action_id_val] # type: ignore

            # Check whether the defender's action is IPBlock
            if action_obj_def and action_obj_def.is_block_ip(): # type: ignore
                defender_total_ip_block_actions += 1

                current_winner_status = nasim_base_env_ref.winner # type: ignore
                is_episode_done_this_step = done # 'done' was computed above for this step

                # Condition for a CORRECT BLOCK per your requirement
                if current_winner_status == "defender":
                    defender_total_correct_blocks += 1

                # Condition for a WRONG BLOCK per your requirement
                # (The action is IPBlock but does not lead to the defender winning)
                elif current_winner_status != "defender":
                    defender_total_wrong_blocks += 1

            # Done flag
            # td_eval.get("next").get("done") has shape (num_agents,)
            done = td_eval.get("next").get("done").any().item() # Episode is done if any agent is done
            current_episode_steps += 1

            is_first_step = False # Mark that the first step has passed

            if max_steps_per_episode and current_episode_steps >= max_steps_per_episode:
                if not done: print(f"Eval Episode {episode_num+1}: Reached max steps {max_steps_per_episode}, truncating.")
                done = True

            if done:
                print(f"Eval Episode {episode_num + 1} finished in {current_episode_steps} steps.")
                print(f"  Total Reward (Attacker + Defender): {episode_reward_sum_agents:.2f}")
                print(f"  Attacker Reward: {episode_attacker_reward:.2f}")
                print(f"  Defender Reward: {episode_defender_reward:.2f}")
                
                # Update episode-end information in the final step
                if action_log_file is not None and detailed_action_log:
                    detailed_action_log[-1]["post_step_results"]["episode_finished"] = True
                    detailed_action_log[-1]["post_step_results"]["final_winner"] = str(getattr(nasim_base_env_ref, 'winner', 'None'))
                    detailed_action_log[-1]["post_step_results"]["episode_total_steps"] = current_episode_steps
                    detailed_action_log[-1]["post_step_results"]["episode_total_attacker_reward"] = episode_attacker_reward
                    detailed_action_log[-1]["post_step_results"]["episode_total_defender_reward"] = episode_defender_reward
                    detailed_action_log[-1]["post_step_results"]["episode_total_reward"] = episode_reward_sum_agents
                
                # Log decoy stats for the episode
                print(f"  Attacker Attack Actions this episode: {episode_attacker_attack_actions}")
                print(f"  Attacker Hits on Decoys this episode: {episode_attacker_hits_on_decoys}")

                if nasim_base_env_ref and nasim_base_env_ref.winner == "defender" or nasim_base_env_ref.winner == None : # type: ignore
                    defender_total_wins += 1

                # Accumulate decoy stats into the totals
                total_attacker_attack_actions_all_episodes += episode_attacker_attack_actions
                total_attacker_hits_on_decoys_all_episodes += episode_attacker_hits_on_decoys

                total_compromised_hosts_in_all_episodes += num_compromised_this_episode

                print(f"  Hosts compromised by attacker this episode: {num_compromised_this_episode}")



            else:
                # Count the number of compromised hosts
                num_compromised_this_episode = 0
                for _host_addr, host_vec_obj in nasim_base_env_ref.current_state.hosts: # type: ignore
                    if host_vec_obj.compromised: # HostVector's .compromised attribute returns int (0 or 1)
                        num_compromised_this_episode += 1
                

        total_rewards_all_episodes += episode_reward_sum_agents
        total_attacker_rewards += episode_attacker_reward
        total_defender_rewards += episode_defender_reward

    print("\n--- Evaluation Summary (Defender vs Random Attacker if configured) ---")
    print(f"  Number of Evaluation Episodes: {num_episodes}")

    # Initialize default values for the metrics to avoid errors if num_episodes = 0
    defender_win_rate_val = 0.0
    avg_compromised_hosts_val = 0.0
    defender_precision_block_val = 0.0
    defender_fp_block_rate_val = 0.0

    if num_episodes > 0:
        defender_win_rate_val = (defender_total_wins / num_episodes) * 100
        avg_compromised_hosts_val = total_compromised_hosts_in_all_episodes / num_episodes
        print(f"  Defender Win-rate: {defender_win_rate_val:.2f}% ({defender_total_wins}/{num_episodes})")
        print(f"  Average Compromised Hosts per Episode: {avg_compromised_hosts_val:.2f}")

        if defender_total_ip_block_actions > 0:
            defender_precision_block_val = (defender_total_correct_blocks / defender_total_ip_block_actions) * 100
            defender_fp_block_rate_val = (defender_total_wrong_blocks / defender_total_ip_block_actions) * 100
            print(f"  Defender IPBlock Actions: {defender_total_ip_block_actions}")
            print(f"    Correct Block Rate (Precision): {defender_precision_block_val:.2f}% ({defender_total_correct_blocks}/{defender_total_ip_block_actions})")
            print(f"    Wrong Block Rate (False Alarm): {defender_fp_block_rate_val:.2f}% ({defender_total_wrong_blocks}/{defender_total_ip_block_actions})")
        else:
            print("  Defender IPBlock Actions: 0")
            
        # Compute and display the decoy rate
        if total_attacker_attack_actions_all_episodes > 0:
            attacker_decoy_hit_rate_val = (total_attacker_hits_on_decoys_all_episodes / total_attacker_attack_actions_all_episodes) * 100
        print(f"  Total Attacker Attack Actions (all episodes): {total_attacker_attack_actions_all_episodes}")
        print(f"  Total Attacker Hits on Decoys (all episodes): {total_attacker_hits_on_decoys_all_episodes}")
        print(f"  Attacker Decoy Hit Rate: {attacker_decoy_hit_rate_val:.2f}%")
        
    else:
        print("  No episodes evaluated.")

    avg_total_reward = total_rewards_all_episodes / num_episodes if num_episodes > 0 else 0
    avg_attacker_reward = total_attacker_rewards / num_episodes if num_episodes > 0 else 0
    avg_defender_reward = total_defender_rewards / num_episodes if num_episodes > 0 else 0
    print(f"  Average Total Reward (Attacker + Defender) per Episode: {avg_total_reward:.2f}")
    print(f"  Average Attacker Reward per Episode: {avg_attacker_reward:.2f}")
    print(f"  Average Defender Reward per Episode: {avg_defender_reward:.2f}")

    DEBUG = original_debug_state

    # Export the action details to a file
    if action_log_file is not None and detailed_action_log:
        # Create the directory if it does not exist
        os.makedirs(os.path.dirname(action_log_file), exist_ok=True)

        # Add metadata at the beginning of the file
        log_data = {
            "metadata": {
                "evaluation_timestamp": datetime.now().isoformat(),
                "num_episodes": num_episodes,
                "total_steps": len(detailed_action_log),
                "scenario": getattr(nasim_base_env_ref, 'scenario_name', 'Unknown'),
                "evaluation_summary": {
                    "avg_total_reward": total_rewards_all_episodes / num_episodes if num_episodes > 0 else 0,
                    "avg_attacker_reward": total_attacker_rewards / num_episodes if num_episodes > 0 else 0,
                    "avg_defender_reward": total_defender_rewards / num_episodes if num_episodes > 0 else 0,
                    "defender_win_rate": (defender_total_wins / num_episodes) * 100 if num_episodes > 0 else 0,
                    "total_attacker_attack_actions": total_attacker_attack_actions_all_episodes,
                    "total_attacker_hits_on_decoys": total_attacker_hits_on_decoys_all_episodes,
                    "attacker_decoy_hit_rate": (total_attacker_hits_on_decoys_all_episodes / total_attacker_attack_actions_all_episodes) * 100 if total_attacker_attack_actions_all_episodes > 0 else 0,
                }
            },
            "detailed_steps": detailed_action_log
        }
        
        try:
            with open(action_log_file, 'w', encoding='utf-8') as f:
                json.dump(log_data, f, indent=2, ensure_ascii=False)
            print(f"\n>>> Detailed action log exported to: {action_log_file}")
            print(f">>> Total steps logged: {len(detailed_action_log)}")
        except Exception as e:
            print(f"\n>>> ERROR: Failed to save action log to {action_log_file}: {e}")
    
    return {
        "avg_total_reward": avg_total_reward,
        "avg_attacker_reward": avg_attacker_reward,
        "avg_defender_reward": avg_defender_reward,
        "defender_win_rate": defender_win_rate_val, # Use the computed variable
        "defender_precision_block": defender_precision_block_val, # Use the computed variable
        "defender_fp_block_rate": defender_fp_block_rate_val, # Use the computed variable
        "avg_compromised_hosts": avg_compromised_hosts_val, # Use the computed variable
        "defender_total_wins" : defender_total_wins,
        "defender_total_correct_blocks" : defender_total_correct_blocks,
        "defender_total_wrong_blocks" : defender_total_wrong_blocks,
        "defender_total_ip_block_actions" : defender_total_ip_block_actions,
        "total_compromised_hosts_in_all_episodes" : total_compromised_hosts_in_all_episodes,
        # Return the decoy stats
        "attacker_total_attack_actions": total_attacker_attack_actions_all_episodes,
        "attacker_total_hits_on_decoys": total_attacker_hits_on_decoys_all_episodes,
        "attacker_decoy_hit_rate": attacker_decoy_hit_rate_val,
    }

def run_evaluation_against_random_attacker(
    trained_defender_policy_base_dir: str, # Directory containing the grid search models
    policy_filename: str, # Final policy file name, e.g. "mappo_nasim_policy_final.pth"
    penalty_val: float, # New parameter
    rmax_val: float, # New parameter
    scenario_name_for_eval: str,
    num_eval_episodes: int,
    device_eval: torch.device, # Renamed to avoid confusion with the global device
    action_log_file: Optional[str] = None, # File path to export the detailed action log
):
    def _create_eval_env_local(
        scenario_name_eval_arg: str,
        service_fp_rates_eval_arg: dict,
        current_penalty_wrong_block: float, # New parameter
        current_r_max_time: float, # New parameter
    ):
        raw_nasim_env = nasim.make_benchmark(
            scenario_name_eval_arg,
            seed=random.randint(0, 1_000_000_000),
            fully_obs=False,
            flat_actions=True,
            flat_obs=False,
            penalty_defender_blocks_wrongly=current_penalty_wrong_block,
            r_max_penalty_time=current_r_max_time,
            service_fp_rates=service_fp_rates_eval_arg
        )
        # device here should be passed into run_evaluation_against_random_attacker
        torchrl_env_instance = NASimTorchRLEnv(raw_nasim_env, device=device_eval) # Assume the eval env runs on CPU

        transformed_env = TransformedEnv(torchrl_env_instance)
        transformed_env.append_transform(RewardSum(
            in_keys=[("agents","reward")],
            out_keys=[("agents", "episode_reward")] # Fix the key
        ))
        transformed_env.append_transform(ActionMask(
            action_key=("agents", "action"),
            mask_key=("agents", "action_mask")
        ))
        return transformed_env

    print(f"\n--- Dedicated Evaluation: P={penalty_val}, R={rmax_val} vs Random Attacker ---")

    # Build the full model path
    model_run_specific_dir = os.path.join(trained_defender_policy_base_dir, f"P{penalty_val}_R{rmax_val}")
    actual_trained_defender_policy_path = os.path.join(model_run_specific_dir, policy_filename)
    print(f"Defender Policy Path: {actual_trained_defender_policy_path}")

    _service_fp_rates_eval = { "ssh": 1.0, "http": 0.0, "ftp": 0.0 }

    eval_env_instance = _create_eval_env_local(
        scenario_name_eval_arg=scenario_name_for_eval,
        service_fp_rates_eval_arg=_service_fp_rates_eval,
        current_penalty_wrong_block=penalty_val,
        current_r_max_time=rmax_val,
    )

    # 2. Load the defender's policy network
    # Need observation_spec from the environment to initialize the policy network structure
    if hasattr(eval_env_instance, "add_truncated_keys"):
        eval_env_instance.add_truncated_keys() # type: ignore

    # Assume make_policy_network has been defined
    defender_policy_network = make_policy_network(eval_env_instance, device=device_eval)
    
    if os.path.exists(actual_trained_defender_policy_path):
        try:
            defender_policy_network.load_state_dict(torch.load(actual_trained_defender_policy_path, map_location=device_eval))
            print(f"Defender policy loaded successfully from {actual_trained_defender_policy_path}.")
        except Exception as e:
            print(f"Error loading defender policy: {e}. Evaluation cannot proceed.")
            eval_env_instance.close() # type: ignore
            return None # Or return an error dictionary
    else:
        print(f"Error: Defender policy file not found at '{actual_trained_defender_policy_path}'.")
        eval_env_instance.close() # type: ignore
        return None

    # 3. Initialize RandomAttackerPolicy (Phase 1 version)
    # Get the original NASimEnv to obtain action_space.n
    nasim_base_env_for_eval = None
    current_env_to_check = eval_env_instance
    nasim_base_env_for_eval = current_env_to_check.nasim_env

    num_total_actions_for_random_policy = nasim_base_env_for_eval.action_space.n # type: ignore

    random_attacker_policy_instance = RandomAttackerPolicy( # Rename the variable to avoid confusion
        num_actions=num_total_actions_for_random_policy,
        device=device_eval
    )

    print("RandomAttackerPolicy (simple version) for evaluation created.")

    evaluation_results = evaluate_policy(
        policy_network_defender=defender_policy_network, # Loaded model
        eval_env=eval_env_instance, # Configured env
        num_episodes=num_eval_episodes,
        device=device_eval,
        random_attacker_policy=random_attacker_policy_instance,
        action_log_file=action_log_file, # Pass the new parameter
    )

    # 5. Cleanup
    eval_env_instance.close() # type: ignore
    print(f"--- Dedicated Evaluation Phase Complete (Simple Random Attacker) ---")
    return evaluation_results

def interactive_test_defender(
    policy_network: ProbabilisticActor, # The trained policy network
    device: torch.device,
    eval_env: EnvBase, # A (potentially separate) evaluation environment
    scenario_name: str,                 # Scenario for NASim
):
    """
    Allows interactive testing of the trained defender policy by manually inputting attacker actions.
    """
    print(f"\n--- Starting Interactive Defender Test for scenario '{scenario_name}' ---")
    global DEBUG # Access the global DEBUG flag for NASimTorchRLEnv
    original_debug_state = DEBUG
    DEBUG = False # Turn off NASimTorchRLEnv's internal prints for cleaner interaction during this test
    
    # Get the underlying NASimEnv for providing detailed action/observation context
    # eval_env (TransformedEnv) -> .base_env (NASimTorchRLEnv) -> .nasim_env (NASimEnv)
    nasim_base_env = eval_env.base_env.nasim_env # type: ignore

    # 2. Reset environment to get the initial state
    td_current = eval_env.reset()
    td_current = td_current.to(device) # Ensure data is on the correct device

    episode_reward_sum_agents = 0.0
    episode_attacker_reward = 0.0
    episode_defender_reward = 0.0
    current_episode_steps = 0
    done = False
    fist_step = True
    while not done:
        print(f"\n--- Interactive Step {current_episode_steps + 1} ---")

        # 3. Display current state (Observations for both agents)
        # Observations from td_current are flattened; reshape them for _print_readable_observation
        # Ensure nasim_base_env.current_state is available for shape; reset should guarantee this.
        if nasim_base_env.current_state is None:
            print("Error: nasim_base_env.current_state is None. Cannot display observations.")
            break 

        print_with_highlight("Attacker's Current Observation:", "44") # Blue background
        _print_readable_observation(nasim_base_env.last_attacker_obs.tensor, nasim_base_env, "attacker", current_episode_steps)
        
        print_with_highlight("Defender's Current Observation:", "46") # Cyan background
        _print_readable_observation(nasim_base_env.last_defender_obs.tensor, nasim_base_env, "defender", current_episode_steps)

        # 4. Attacker's Turn (Manual Input)
        if td_current.get(("agents", "action_mask")) is None:
            attacker_action_mask = td_current.get("next").get("agents").get("action_mask")[0].cpu().numpy()
        else:
            attacker_action_mask = td_current.get(("agents", "action_mask"))[0].cpu().numpy()
        
        print_with_highlight("\nAttacker's Turn - Choose Action:", "43") # Yellow background
        # The _print_detailed_actions function uses the NASim action space and the mask
        _print_detailed_actions(nasim_base_env.action_space, attacker_action_mask, nasim_base_env, "attacker") # type: ignore
        
        manual_attacker_action_idx = -1
        while True:
            try:
                action_input_str = input("Enter Attacker's action index (or 'q' to quit): ")
                if action_input_str.lower() in ['q', 'quit']:
                    print("Exiting interactive test.")
                    DEBUG = original_debug_state
                    eval_env.close()
                    return

                potential_action_idx = int(action_input_str)
                # Check if the chosen index is valid and the action is allowed by the mask
                if 0 <= potential_action_idx < len(attacker_action_mask) and attacker_action_mask[potential_action_idx]:
                    manual_attacker_action_idx = potential_action_idx
                    attacker_action_obj = nasim_base_env.action_space.actions[manual_attacker_action_idx] # type: ignore
                    print(f"Attacker chose: {attacker_action_obj} (Index: {manual_attacker_action_idx})")
                    break
                else:
                    print("Invalid action index or action not allowed by the mask. Try again.")
            except ValueError:
                print("Invalid input. Please enter a number for the action index or 'q' to quit.")
            except Exception as e:
                print(f"An error occurred during input: {e}. Try again or 'q' to quit.")

        # 5. Defender's Turn (Get action from the trained policy)
        # The policy_network expects a TensorDict with the current observations and masks.
        with torch.no_grad(): # Disable gradient calculations for inference
            # td_current already contains obs and masks for both agents.
            # Cloning td_current if policy_network modifies it in-place (some TDModules might).
            if fist_step:
                policy_output_td = policy_network(td_current.clone().to(device)) 
            else:
                policy_output_td = policy_network(td_current.get("next").clone().to(device)) 
        
        # The policy_output_td will contain chosen actions for both agents. We need the defender's.
        defender_action_idx = policy_output_td.get(("agents", "action"))[1].item() # Defender is agent 1
        defender_action_obj = nasim_base_env.action_space.actions[defender_action_idx] # type: ignore
        print_with_highlight(f"Defender (Policy) chose: {defender_action_obj} (Index: {defender_action_idx})", "42") # Green background

        # 6. Prepare combined actions for the environment step
        # NASimTorchRLEnv._step expects actions for both agents
        actions_for_step = torch.tensor([manual_attacker_action_idx, defender_action_idx], dtype=torch.int64, device=device)
        
        # The input to eval_env.step should be a TensorDict containing the actions
        td_step_input = TensorDict({("agents", "action"): actions_for_step}, batch_size=[])
        td_step_input = td_step_input.to(device)
        
        # 7. Step the environment with both actions
        # The result_td from step contains the next state, rewards, done flags, etc.
        result_td = eval_env.step(td_step_input) 
        result_td = result_td.to(device) # Ensure the result is on the correct device

        # 8. Accumulate rewards and update the current TensorDict for the next iteration
        # Rewards are for the transition (s_t, a_t) -> s_{t+1}
        current_step_rewards = result_td.get(("next", "agents", "reward")) 
        
        step_attacker_reward = current_step_rewards[0].item()
        step_defender_reward = current_step_rewards[1].item()

        episode_attacker_reward += step_attacker_reward
        episode_defender_reward += step_defender_reward
        episode_reward_sum_agents += (step_attacker_reward + step_defender_reward)
        
        print(f"Rewards this step: Attacker={step_attacker_reward:.2f}, Defender={step_defender_reward:.2f}")

        # Update td_current to the new state for the next loop iteration
        # The structure returned by NASimTorchRLEnv._step is directly the new state TensorDict
        td_current = result_td

        done = td_current.get("next").get("done").any() # Episode is done if any agent's done flag is true
        current_episode_steps += 1
        fist_step = False

        if done:
            print_with_highlight(f"\n--- Episode Finished in {current_episode_steps} steps ---", "41") # Red background
            
            # Display final observations
            if nasim_base_env.current_state is not None:
                print_with_highlight("Attacker's Final Observation:", "44")
                _print_readable_observation(nasim_base_env.last_attacker_obs.tensor, nasim_base_env, "attacker")
                print_with_highlight("Defender's Final Observation:", "46")
                _print_readable_observation(nasim_base_env.last_defender_obs.tensor, nasim_base_env, "defender")

            if td_current.get("next").get("terminated").any(): # Check for termination
                print("Reason: Episode Terminated (e.g., goal reached, caught).")
            elif td_current.get("next").get("truncated").any(): # Check for truncation
                print("Reason: Episode Truncated (e.g., max steps for MARL env reached).")
            break
        
        # max_steps_per_episode is handled by NASimTorchRLEnv, which sets truncated=True -> done=True

    print("\n--- Interactive Test Summary ---")
    print(f"  Total Steps Taken: {current_episode_steps}")
    print(f"  Total Reward (Sum of Attacker + Defender): {episode_reward_sum_agents:.2f}")
    print(f"  Total Attacker Reward: {episode_attacker_reward:.2f}")
    print(f"  Total Defender Reward: {episode_defender_reward:.2f}")

    DEBUG = original_debug_state # Restore the original DEBUG flag state
    eval_env.close() # Clean up the environment

# --- The rest of the old file (AccumulatedRewardLoggerCallback, OpponentStepEnvWrapper, etc.)
# --- will be removed or heavily refactored for the TorchRL MAPPO pipeline.
# --- The train_agent, run_evaluation, and main functions will be fully rewritten.
def test_env():
    print("Running NASimTorchRLEnv test...")
    global DEBUG # Allow changing DEBUG from within this function
    DEBUG = False # Reduce printing during test_env

    model_saved_path_dir = 'models_torchrl_mappo'
    os.makedirs(model_saved_path_dir, exist_ok=True)

    seed = 1337
    seed_everything(seed)
    # Device: CUDA if available, else CPU; override with the DEVICE environment variable.
    import os as _osd
    device = _osd.environ.get("DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    penalty_values = [40.0]
    rmax_values = [10.0]

    # General information
    scenario_to_eval = DEFAULT_SCENARIO
    num_episodes_to_eval = N_EVAL_EPISODES # configurable via the N_EVAL_EPISODES env var (default 1000)
    # Checkpoint location. The evaluator reads <MODEL_BASE_DIR>/P<p>_R<r>/<POLICY_FILENAME>.
    # Defaults to the IPPO training-run directory; override via env vars (e.g. point at
    # best_models_PR/<scenario> built by link_best_models_for_eval.sh, with POLICY_FILENAME=defender_<N>K_policy.pth).
    model_base_dir_to_load = _os.environ.get(
        "MODEL_BASE_DIR", "./models_torchrl_MAPPO_P40_R10_Senarior_2_3_million_IPPO_improve_decoy/")
    final_policy_filename = _os.environ.get("POLICY_FILENAME", "mappo_nasim_policy_frames_1500000.pth")

    all_results = []

    for p_val in penalty_values:
        for r_val in rmax_values:
            print_with_highlight(f"Starting evaluation for Penalty={p_val}, RMax={r_val}", "46") # Cyan background

            model_run_specific_dir = os.path.join(model_base_dir_to_load, f"P{p_val}_R{r_val}")
            path_to_policy = os.path.join(model_run_specific_dir, final_policy_filename)

            if not os.path.exists(path_to_policy):
                print(f"WARNING: Policy not found for P={p_val}, R={r_val} at {path_to_policy}. Skipping.")
                continue

            # Scenario 1: Evaluate Defender vs. Random Attacker
            print("\n--- Evaluating: Trained Defender vs. Random Attacker ---")

            # Build the action log file path for this scenario
            action_log_file_vs_random = os.path.join(model_run_specific_dir, f"detailed_actions_vs_random_P{p_val}_R{r_val}.json")

            results_vs_random = run_evaluation_against_random_attacker(
                trained_defender_policy_base_dir=model_base_dir_to_load, # Adjusted to only pass the base dir
                policy_filename=final_policy_filename,
                penalty_val=p_val,
                rmax_val=r_val,
                scenario_name_for_eval=scenario_to_eval,
                device_eval=device, # Pass in the device
                num_eval_episodes=num_episodes_to_eval,
                action_log_file=action_log_file_vs_random, # Pass the log file path
            )
            current_run_results = {"penalty": p_val, "rmax": r_val, "vs_random": results_vs_random}

            # Scenario 2: Evaluate Defender vs. Trained Attacker (same policy)
            print("\n--- Evaluating: Trained Defender vs. Trained Attacker (Self-Play Eval) ---")
            _service_fp_rates_eval = { "ssh": 1.0, "http": 0.0, "ftp": 0.0 }

            def create_eval_env_for_self_play(pen_val, r_m_val):
                 raw_nasim_env_sp = nasim.make_benchmark(
                    scenario_to_eval, seed=0, fully_obs=False, flat_actions=True, flat_obs=False,
                    penalty_defender_blocks_wrongly=pen_val, r_max_penalty_time=r_m_val, service_fp_rates=_service_fp_rates_eval
                )
                 torchrl_env_instance_sp = NASimTorchRLEnv(raw_nasim_env_sp, device=device)
                 transformed_env_sp = TransformedEnv(torchrl_env_instance_sp)
                 transformed_env_sp.append_transform(RewardSum(in_keys=[("agents","reward")], out_keys=[("agents", "episode_reward")]))
                 transformed_env_sp.append_transform(ActionMask(action_key=("agents", "action"), mask_key=("agents", "action_mask")))
                 return transformed_env_sp

            eval_env_self_play = create_eval_env_for_self_play(p_val, r_val)

            # Load the policy (only the actor part is needed)
            # make_policy_network needs an env to get the specs, use the env just created
            loaded_policy_network = make_policy_network(eval_env_self_play, device=device) # type: ignore
            loaded_policy_network.load_state_dict(torch.load(path_to_policy, map_location=device)) # type: ignore

            # Build the action log file path for the self-play scenario
            action_log_file_vs_trained = os.path.join(model_run_specific_dir, f"detailed_actions_vs_trained_P{p_val}_R{r_val}.json")

            results_vs_trained = evaluate_policy(
                policy_network_defender=loaded_policy_network, # Loaded model
                eval_env=eval_env_self_play, # Configured env
                num_episodes=num_episodes_to_eval,
                device=device,
                random_attacker_policy=None, # IMPORTANT: To use the attacker from the loaded policy
                action_log_file=action_log_file_vs_trained, # Pass the log file path
            )

            current_run_results["vs_trained"] = results_vs_trained

            # Scenario 3: Evaluate Random Attacker vs NoOp Defender (Baseline)
            print("\n--- Evaluating: Random Attacker vs NoOp Defender (Baseline) ---")

            # Build the action log file path for the NoOp baseline scenario
            action_log_file_vs_noop = os.path.join(model_run_specific_dir, f"detailed_actions_vs_noop_P{p_val}_R{r_val}.json")

            results_vs_noop = run_evaluation_with_noop_defender(
                scenario_name_for_eval=scenario_to_eval,
                num_eval_episodes=num_episodes_to_eval,
                device_eval=device,
                penalty_val=p_val,
                rmax_val=r_val,
                action_log_file=action_log_file_vs_noop,
            )
            
            current_run_results["vs_noop_defender"] = results_vs_noop

            # Scenario 4: Evaluate Trained Attacker vs NoOp Defender
            print("\n--- Evaluating: Trained Attacker vs NoOp Defender ---")

            # Build the action log file path for the trained attacker vs noop scenario
            action_log_file_vs_noop_trained = os.path.join(model_run_specific_dir, f"detailed_actions_trained_attacker_vs_noop_P{p_val}_R{r_val}.json")

            results_trained_vs_noop = run_evaluation_with_trained_attacker_vs_noop_defender(
                trained_attacker_policy_base_dir=model_base_dir_to_load,
                policy_filename=final_policy_filename,
                penalty_val=p_val,
                rmax_val=r_val,
                scenario_name_for_eval=scenario_to_eval,
                num_eval_episodes=num_episodes_to_eval,
                device_eval=device,
                action_log_file=action_log_file_vs_noop_trained,
            )
            
            current_run_results["trained_attacker_vs_noop_defender"] = results_trained_vs_noop
            all_results.append(current_run_results)
            eval_env_self_play.close() # type: ignore

    # Save all_results to a CSV/JSON file
    results_file_path = os.path.join(model_base_dir_to_load, "grid_search_results.json")
    with open(results_file_path, 'w') as f:
        json.dump(all_results, f, indent=4)
    print(f"\nGrid search evaluation results saved to: {results_file_path}")

def run_evaluation_with_noop_defender(
    scenario_name_for_eval: str,
    num_eval_episodes: int,
    device_eval: torch.device,
    penalty_val: float = 40.0,
    rmax_val: float = 10.0,
    action_log_file: Optional[str] = None,
):
    """
    Evaluate the performance of Random Attacker vs NoOp Defender.
    """
    def _create_eval_env_local(
        scenario_name_eval_arg: str,
        service_fp_rates_eval_arg: dict,
        current_penalty_wrong_block: float,
        current_r_max_time: float,
    ):
        raw_nasim_env = nasim.make_benchmark(
            scenario_name_eval_arg,
            seed=0,
            fully_obs=False,
            flat_actions=True,
            flat_obs=False,
            penalty_defender_blocks_wrongly=current_penalty_wrong_block,
            r_max_penalty_time=current_r_max_time,
            service_fp_rates=service_fp_rates_eval_arg
        )
        torchrl_env_instance = NASimTorchRLEnv(raw_nasim_env, device=device_eval)
        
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

    print(f"\n--- Evaluation: Random Attacker vs NoOp Defender ---")
    print(f"Scenario: {scenario_name_for_eval}, Episodes: {num_eval_episodes}")

    _service_fp_rates_eval = { "ssh": 1.0, "http": 0.0, "ftp": 0.0 }

    # Create the evaluation environment
    eval_env_instance = _create_eval_env_local(
        scenario_name_eval_arg=scenario_name_for_eval,
        service_fp_rates_eval_arg=_service_fp_rates_eval,
        current_penalty_wrong_block=penalty_val,
        current_r_max_time=rmax_val,
    )

    if hasattr(eval_env_instance, "add_truncated_keys"):
        eval_env_instance.add_truncated_keys()

    # Get the original NASimEnv to obtain action_space.n
    nasim_base_env_for_eval = eval_env_instance.base_env.nasim_env
    num_total_actions = nasim_base_env_for_eval.action_space.n

    # Create the Random Attacker Policy
    random_attacker_policy_instance = RandomAttackerPolicy(
        num_actions=num_total_actions,
        device=device_eval
    )

    # Create the NoOp Defender Policy
    noop_defender_policy_instance = NoOpDefenderPolicy(
        nasim_env=nasim_base_env_for_eval,
        device=device_eval
    )

    print("RandomAttackerPolicy and NoOpDefenderPolicy created.")

    # Create a dummy policy network (it will not be used because noop_defender_policy is provided)
    dummy_policy_network = make_policy_network(eval_env_instance, device=str(device_eval))

    evaluation_results = evaluate_policy(
        policy_network_defender=dummy_policy_network, # Not used when noop_defender_policy is provided
        eval_env=eval_env_instance,
        num_episodes=num_eval_episodes,
        device=device_eval,
        random_attacker_policy=random_attacker_policy_instance,
        noop_defender_policy=noop_defender_policy_instance, # Use the NoOp Defender
        action_log_file=action_log_file,
    )

    # Cleanup
    eval_env_instance.close()
    print(f"--- Random Attacker vs NoOp Defender Evaluation Complete ---")
    return evaluation_results

def run_evaluation_with_trained_attacker_vs_noop_defender(
    trained_attacker_policy_base_dir: str, # Directory containing the grid search models
    policy_filename: str, # Final policy file name, e.g. "mappo_nasim_policy_final.pth"
    penalty_val: float, # New parameter
    rmax_val: float, # New parameter
    scenario_name_for_eval: str,
    num_eval_episodes: int,
    device_eval: torch.device, # Renamed to avoid confusion with the global device
    action_log_file: Optional[str] = None, # File path to export the detailed action log
):
    """
    Evaluate the performance of Trained Attacker vs NoOp Defender.
    """
    def _create_eval_env_local(
        scenario_name_eval_arg: str,
        service_fp_rates_eval_arg: dict,
        current_penalty_wrong_block: float,
        current_r_max_time: float,
    ):
        raw_nasim_env = nasim.make_benchmark(
            scenario_name_eval_arg,
            seed=0,
            fully_obs=False,
            flat_actions=True,
            flat_obs=False,
            penalty_defender_blocks_wrongly=current_penalty_wrong_block,
            r_max_penalty_time=current_r_max_time,
            service_fp_rates=service_fp_rates_eval_arg
        )
        torchrl_env_instance = NASimTorchRLEnv(raw_nasim_env, device=device_eval)
        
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

    print(f"\n--- Evaluation: Trained Attacker vs NoOp Defender ---")
    print(f"Scenario: {scenario_name_for_eval}, Episodes: {num_eval_episodes}")

    # Build the full model path
    model_run_specific_dir = os.path.join(trained_attacker_policy_base_dir, f"P{penalty_val}_R{rmax_val}")
    actual_trained_attacker_policy_path = os.path.join(model_run_specific_dir, policy_filename)
    print(f"Attacker Policy Path: {actual_trained_attacker_policy_path}")

    _service_fp_rates_eval = { "ssh": 1.0, "http": 0.0, "ftp": 0.0 }

    # Create the evaluation environment
    eval_env_instance = _create_eval_env_local(
        scenario_name_eval_arg=scenario_name_for_eval,
        service_fp_rates_eval_arg=_service_fp_rates_eval,
        current_penalty_wrong_block=penalty_val,
        current_r_max_time=rmax_val,
    )

    if hasattr(eval_env_instance, "add_truncated_keys"):
        eval_env_instance.add_truncated_keys()

    # Get the original NASimEnv to obtain action_space.n
    nasim_base_env_for_eval = eval_env_instance.base_env.nasim_env
    num_total_actions = nasim_base_env_for_eval.action_space.n

    # 2. Load the attacker's policy network
    # Need observation_spec from the environment to initialize the policy network structure
    attacker_policy_network = make_policy_network(eval_env_instance, device=str(device_eval))
    
    if os.path.exists(actual_trained_attacker_policy_path):
        try:
            attacker_policy_network.load_state_dict(torch.load(actual_trained_attacker_policy_path, map_location=device_eval))
            print(f"Attacker policy loaded successfully from {actual_trained_attacker_policy_path}.")
        except Exception as e:
            print(f"Error loading attacker policy: {e}. Evaluation cannot proceed.")
            eval_env_instance.close() # type: ignore
            return None # Or return an error dictionary
    else:
        print(f"Error: Attacker policy file not found at '{actual_trained_attacker_policy_path}'.")
        eval_env_instance.close() # type: ignore
        return None

    # Create the NoOp Defender Policy
    noop_defender_policy_instance = NoOpDefenderPolicy(
        nasim_env=nasim_base_env_for_eval,
        device=device_eval
    )

    print("Trained Attacker Policy and NoOpDefenderPolicy created.")

    # Create a wrapper class to use the trained policy for the attacker
    class TrainedAttackerPolicy:
        def __init__(self, policy_network: ProbabilisticActor, device: torch.device):
            self.policy_network = policy_network
            self.device = device

        def select_action(self, current_td_from_env: TensorDict) -> torch.Tensor:
            with torch.no_grad():
                policy_output_td = self.policy_network(current_td_from_env.clone())
            # Get action of agent 0 (attacker)
            attacker_action_idx = policy_output_td.get(("agents", "action"))[0].unsqueeze(0)
            return attacker_action_idx

    trained_attacker_policy_instance = TrainedAttackerPolicy(attacker_policy_network, device_eval)

    evaluation_results = evaluate_policy(
        policy_network_defender=attacker_policy_network, # Dummy - will not be used
        eval_env=eval_env_instance,
        num_episodes=num_eval_episodes,
        device=device_eval,
        random_attacker_policy=trained_attacker_policy_instance, # Use the Trained Attacker instead of Random
        noop_defender_policy=noop_defender_policy_instance, # Use the NoOp Defender
        action_log_file=action_log_file,
    )

    # Cleanup
    eval_env_instance.close() # type: ignore
    print(f"--- Trained Attacker vs NoOp Defender Evaluation Complete ---")
    return evaluation_results

if __name__ == "__main__":
    try:
        # Set the process start method to 'spawn'
        # This needs to be called before any child process is created
        mp.set_start_method('spawn', force=True)
        print("Multiprocessing start method set to 'spawn'.")
    except RuntimeError:
        # May have already been set or cannot be reset
        print("Multiprocessing start method already set or could not be set to 'spawn'.")
    
    try:
        set_composite_lp_aggregate(False).set()
        print("set_composite_lp_aggregate(False) called.")
    except Exception as e:
        print(f"Could not call set_composite_lp_aggregate: {e}")

    test_env()
