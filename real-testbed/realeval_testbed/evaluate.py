# evaluate.py — load a trained policy and evaluate it on the real KVM testbed

import time
import threading
import queue
import os
import subprocess
import argparse
import random
from typing import Tuple, Optional, Dict, Any
import numpy as np
import nasim

# Import component logger
from utils.component_logger import ComponentLogger, ComponentType

# Import iptables manager for restoring the backup
from utils.iptables_manager import IptablesManager

# Import the project components
from config.simulation_config import (
    NASIM_SCENARIO_NAME,
    NASIM_SEED,
    NASIM_FULLY_OBS,
    NASIM_FLAT_ACTIONS,
    NASIM_FLAT_OBS,
    NASIM_SUBNET_RANGES_MAPPING,
    PENALTY_DEFENDER_BLOCKS_WRONGLY,
    REWARD_FACTOR_DEFENDER_CORRECT_BLOCK,
    ALPHA_PENALTY_TIME,
    BETA_PENALTY_TIME,
    R_MAX_PENALTY_TIME,
    REWARD_DEFENDER_DECOY_TRIGGERED,
    VICTIM_VM_CREDENTIALS,
    VICTIM_VMS_MAPPING,
    ATTACKER_IPS,
    NORMAL_USER_IPS,
)
from tool_executors.attacker_tool_executor import AttackerToolExecutor
from tool_executors.defender_tool_executor import DefenderToolExecutor
import realeval_testbed.nasim as nasim
from realeval_testbed.nasim.envs.environment import NASimEnv, IDSAlertDict
from realeval_testbed.nasim.envs.action import (
    ServiceScan,
    OSScan,
    SubnetScan,
    ProcessScan,
    Exploit,
    PrivilegeEscalation,
    IPBlock,
    DecoyServices,
    ToogleServices,
    ToggleMonitoring,
    NoOpAttacker,
    NoOpDefender,
)

# Import agent classes - use the trained defender agent
from agents.attacker_agent import AttackerAgent

# Import TorchRL modules for action selection, same as run_simulation_MAPPO_evaluate_decoy.py
import torch
import torch.nn as nn
from torchrl.data import CompositeSpec, DiscreteTensorSpec
from torchrl.modules import MultiAgentMLP, ProbabilisticActor
from torchrl.modules.distributions import MaskedCategorical
from tensordict import TensorDict, TensorDictBase
from tensordict.nn import TensorDictModule
from ids_integrator.snort_alert_handler import SnortAlertHandler
from normal_user_simulator.scheduler import NormalUserScheduler

# Helper function to display the observation per host
from utils.observation_helper import _print_readable_observation


# Configuration for unsetting the proxy
def _unset_proxy_env_vars() -> None:
    """Remove HTTP(S) proxy environment variables if present."""
    for var in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        if var in os.environ:
            os.environ.pop(var, None)


_unset_proxy_env_vars()

# Restart the Snort IDS to ensure a clean environment
def restart_snort() -> None:
    """Stop any running Snort process and start a fresh instance."""
    orchestrator_logger.info("Restarting Snort IDS...")
    try:
        subprocess.run(["sudo", "pkill", "-9", "snort"], check=False)
        subprocess.run(
            [
                "sudo",
                "snort",
                "-k",
                "none",
                "-D",
                "-c",
                "/etc/snort/snort.conf",
                "-i",
                "virbr0",
            ],
            check=True,
        )
        orchestrator_logger.info("Snort restarted successfully")
    except Exception as e:
        orchestrator_logger.error(f"Failed to restart Snort: {e}")


# Add the network configuration constants, same as run_simulation_MAPPO_evaluate_decoy.py
POLICY_N_AGENTS = 2  # Number of agents for MultiAgentMLP (attacker, defender)
POLICY_SHARED_PARAMS = False  # Whether to share parameters between the attacker and defender policies
NETWORK_NUM_CELLS = [256, 512, 512, 256]  # Number of units in the hidden layers of the MLP
ACTIVATION_CLASS = nn.Tanh  # Activation function

# Configuration for the trained model
import glob as _glob

# Trained checkpoints ship under best_models/<SCENARIO>/ at the repo root
# (one level above realeval_testbed/). Override via the MODELS_BASE_DIR env var.
MODELS_BASE_DIR = os.environ.get(
    "MODELS_BASE_DIR",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "best_models"),
)

SCENARIOS = ["IPPO_scenario1", "IPPO_scenario2", "MAPPO_scenario1", "MAPPO_scenario2"]
DEFAULT_SCENARIO = os.environ.get("SCENARIO", "IPPO_scenario1")


def get_model_files_for_scenario(scenario: str, models_base_dir: str = MODELS_BASE_DIR) -> dict:
    """Resolve the defender/attacker policy checkpoints for a scenario.

    best_models/<scenario>/ holds defender_<N>K_policy.pth and attacker_<N>K_policy.pth
    (N varies per scenario), so we glob rather than hardcode the step count.
    """
    scen_dir = os.path.join(models_base_dir, scenario)
    def _one(pattern):
        hits = sorted(_glob.glob(os.path.join(scen_dir, pattern)))
        return hits[0] if hits else None
    return {"defender": _one("defender_*_policy.pth"), "attacker": _one("attacker_*_policy.pth")}

DEVICE = "cpu"  # Device to run inference on

ids_alert_queue: queue.Queue[IDSAlertDict] = queue.Queue()
MAX_EPISODE_STEPS = 200

# Initialize the loggers for orchestrator and defender
orchestrator_logger = ComponentLogger.get_orchestrator_logger()
defender_logger = ComponentLogger.get_defender_logger()
attacker_logger = ComponentLogger.get_attacker_logger()
orchestrator_logger.info("Proxy environment variables cleared")


def create_defender_policy_network(nasim_env, device: torch.device, num_actions: int) -> ProbabilisticActor:
    """
    Create the policy network (actor) for the defender, same as in run_simulation_MAPPO_evaluate_decoy.py
    """
    # Compute the observation size from the actual environment
    temp_obs_2d, _ = nasim_env.reset(skip_cleanup=True)
    obs_size = temp_obs_2d.flatten().shape[0]

    # Create the MultiAgentMLP, same as the reference implementation
    policy_net_module = MultiAgentMLP(
        n_agent_inputs=obs_size,
        n_agent_outputs=num_actions,
        n_agents=POLICY_N_AGENTS,
        centralised=False,
        share_params=POLICY_SHARED_PARAMS,
        device=device,
        depth=len(NETWORK_NUM_CELLS),
        num_cells=NETWORK_NUM_CELLS,
        activation_class=ACTIVATION_CLASS,
    )

    # Create the TensorDictModule wrapper, same as the reference
    policy_module_td = TensorDictModule(
        module=policy_net_module,
        in_keys=[("agents", "observation")],
        out_keys=[("agents", "logits")]
    )

    # Create the action spec, same as the reference implementation
    action_spec = CompositeSpec({
        ("agents", "action"): DiscreteTensorSpec(
            n=num_actions,
            shape=torch.Size([POLICY_N_AGENTS]),
            dtype=torch.int64,
            device=device
        )
    }, shape=torch.Size([]), device=device)

    # Create the ProbabilisticActor, same as the reference
    actor_policy = ProbabilisticActor(
        module=policy_module_td,
        spec=action_spec,
        in_keys={"logits": ("agents", "logits"), "mask": ("agents", "action_mask")},
        out_keys=[("agents", "action")],
        distribution_class=MaskedCategorical,
        return_log_prob=True,
    )
    
    return actor_policy


def load_defender_policy_model(policy_network: ProbabilisticActor, model_path: str, device: torch.device):
    """
    Load the model weights from file, same as in run_simulation_MAPPO_evaluate_decoy.py
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    try:
        # Load state dict
        state_dict = torch.load(model_path, map_location=device)
        policy_network.load_state_dict(state_dict)
        policy_network.eval()  # Switch to evaluation mode
        defender_logger.info(f"Model loaded successfully from: {model_path}")

    except Exception as e:
        defender_logger.error(f"Error loading model: {e}")
        raise


def choose_defender_action_torchrl(
    policy_network: ProbabilisticActor,
    observation: np.ndarray,
    action_mask: np.ndarray,
    device: torch.device,
    obs_size: int,
    num_actions: int,
    step_num: int = 0,
    log_file_path: str = None
) -> int:
    """
    Choose an action for the defender using the TorchRL policy network, same as in run_simulation_MAPPO_evaluate_decoy.py
    """
    try:
        with torch.no_grad():
            # Log full observation matrix to file
            if log_file_path:
                with open(log_file_path, 'a') as f:
                    f.write(f"\n{'='*80}\n")
                    f.write(f"DEFENDER - Step {step_num}\n")
                    f.write(f"{'='*80}\n")
                    f.write(f"\n[FULL OBSERVATION MATRIX]\n")
                    f.write(f"Shape: {observation.shape}\n")
                    f.write(f"Full observation (raw 2D):\n")
                    np.savetxt(f, observation, fmt='%.6f')

            # Flatten the observation into a 1D vector if needed
            if observation.ndim == 2:
                obs_flattened = observation.flatten()
            else:
                obs_flattened = observation

            # Ensure the size is correct
            if len(obs_flattened) != obs_size:
                defender_logger.warning(f"Observation size mismatch: expected {obs_size}, got {len(obs_flattened)}")
                if len(obs_flattened) < obs_size:
                    obs_flattened = np.pad(obs_flattened, (0, obs_size - len(obs_flattened)))
                else:
                    obs_flattened = obs_flattened[:obs_size]

            # Create the observation tensor for both agents (no batch dimension)
            # Agent 0: attacker (dummy data), Agent 1: defender (real data)
            agents_obs = torch.zeros(2, obs_size, device=device)
            agents_obs[1] = torch.tensor(obs_flattened, dtype=torch.float32, device=device)

            # Create the action mask for both agents
            agents_mask = torch.zeros(2, num_actions, dtype=torch.bool, device=device)
            agents_mask[1] = torch.tensor(action_mask, dtype=torch.bool, device=device)

            # Create the input TensorDict, same as run_simulation_MAPPO_evaluate_decoy.py
            input_td = TensorDict({
                ("agents", "observation"): agents_obs,
                ("agents", "action_mask"): agents_mask
            }, batch_size=[])
            
            # Inference
            output_td = policy_network(input_td)
            
            # Log action probabilities if available
            if log_file_path and hasattr(output_td, 'get'):
                with open(log_file_path, 'a') as f:
                    f.write(f"\n[ACTION PROBABILITIES]\n")
                    
                    # Try to get logits and compute probabilities
                    if output_td.get(("agents", "logits")) is not None:
                        logits = output_td[("agents", "logits")]  # Shape: [2, num_actions]
                        import torch.nn.functional as F
                        
                        # Convert action mask to tensor first
                        action_mask_tensor = torch.tensor(action_mask, dtype=torch.bool, device=device)
                        
                        # Apply action mask before softmax
                        masked_logits = logits[1].clone()  # Agent 1 is defender
                        masked_logits[~action_mask_tensor] = -float('inf')
                        probs = F.softmax(masked_logits, dim=-1)
                        
                        # Log all valid action probabilities
                        valid_indices = torch.where(action_mask_tensor)[0]
                        f.write(f"Total valid actions: {len(valid_indices)}\n")
                        f.write(f"Valid action indices: {valid_indices.tolist()}\n\n")
                        
                        # Sort by probability for better readability
                        valid_probs = [(idx.item(), probs[idx].item()) for idx in valid_indices]
                        valid_probs.sort(key=lambda x: x[1], reverse=True)
                        
                        f.write("Actions sorted by probability (highest to lowest):\n")
                        for idx, prob in valid_probs:
                            f.write(f"  Action {idx:3d}: {prob:.8f} ({prob*100:7.4f}%)\n")
                    else:
                        f.write("Logits not available for probability calculation\n")
            
            # Get the action for the defender (agent index 1)
            chosen_actions = output_td[("agents", "action")]  # Shape: [2]
            defender_action = chosen_actions[1].item()  # Agent 1 is the defender
            
            # Log selected action
            if log_file_path:
                with open(log_file_path, 'a') as f:
                    f.write(f"\n[SELECTED ACTION]\n")
                    f.write(f"Defender selected action: {defender_action}\n")
            
            # Validate action
            if not action_mask[defender_action]:
                defender_logger.warning(f"Model chose invalid action {defender_action}, fallback to valid action")
                valid_indices = np.where(action_mask)[0]
                if len(valid_indices) > 0:
                    defender_action = valid_indices[0]
                else:
                    # Find a NoOp action if there is no valid action
                    defender_action = 0  # fallback

            return defender_action

    except Exception as e:
        defender_logger.error(f"Error during model inference: {e}")
        # Fallback to random valid action
        valid_indices = np.where(action_mask)[0]
        if len(valid_indices) > 0:
            fallback_action = np.random.choice(valid_indices)
            defender_logger.info(f"Fallback to random action: {fallback_action}")
            return fallback_action
        else:
            defender_logger.warning("No valid action, using action 0")
            return 0


# === TorchRL Helper Functions for the Attacker ===

def create_attacker_policy_network(nasim_env, device: torch.device, num_actions: int) -> ProbabilisticActor:
    """
    Create the attacker policy network, same as the defender but for the attacker (agent index 0).
    """
    try:
        # Get the obs size from the NASim environment
        obs_size = np.prod(nasim_env.observation_space.shape)

        # The hyperparameters, same as the defender
        POLICY_N_AGENTS = 2
        POLICY_SHARED_PARAMS = False
        NETWORK_NUM_CELLS = [256, 512, 512, 256]
        ACTIVATION_CLASS = nn.Tanh

        # Create the MultiAgentMLP
        policy_net_module = MultiAgentMLP(
            n_agent_inputs=obs_size,
            n_agent_outputs=num_actions,
            n_agents=POLICY_N_AGENTS,
            centralised=False,
            share_params=POLICY_SHARED_PARAMS,
            device=device,
            depth=len(NETWORK_NUM_CELLS),
            num_cells=NETWORK_NUM_CELLS,
            activation_class=ACTIVATION_CLASS,
        )
        
        # Create the TensorDictModule wrapper
        policy_module_td = TensorDictModule(
            module=policy_net_module,
            in_keys=[("agents", "observation")],
            out_keys=[("agents", "logits")]
        )

        # Create the action spec, same as the reference implementation (flat structure)
        action_spec = CompositeSpec({
            ("agents", "action"): DiscreteTensorSpec(
                n=num_actions,
                shape=torch.Size([POLICY_N_AGENTS]),
                dtype=torch.int64,
                device=device
            )
        }, shape=torch.Size([]), device=device)

        # Create the ProbabilisticActor
        actor_policy = ProbabilisticActor(
            module=policy_module_td,
            spec=action_spec,
            in_keys={"logits": ("agents", "logits"), "mask": ("agents", "action_mask")},
            out_keys=[("agents", "action")],
            distribution_class=MaskedCategorical,
            return_log_prob=True,
        )
        
        attacker_logger.info(f"Attacker policy network created successfully with obs_size={obs_size}, num_actions={num_actions}")
        return actor_policy

    except Exception as e:
        attacker_logger.error(f"Error creating attacker policy network: {e}")
        raise


def load_attacker_policy_model(policy_network: ProbabilisticActor, model_path: str, device: torch.device):
    """
    Load the weights of the trained attacker model.
    """
    try:
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file does not exist: {model_path}")

        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=device)

        # Check the checkpoint format
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        elif 'policy_state_dict' in checkpoint:
            state_dict = checkpoint['policy_state_dict']
        else:
            state_dict = checkpoint

        # Load state dict
        policy_network.load_state_dict(state_dict, strict=False)
        policy_network.eval()  # Set to evaluation mode

        attacker_logger.info(f"Attacker model loaded successfully from: {model_path}")

    except Exception as e:
        attacker_logger.error(f"Error loading attacker model from {model_path}: {e}")
        raise


def choose_attacker_action_torchrl(
    policy_network: ProbabilisticActor,
    observation: np.ndarray,
    action_mask: np.ndarray,
    device: torch.device,
    obs_size: int,
    num_actions: int,
    step_num: int = 0,
    log_file_path: str = None
) -> int:
    """
    Choose an action for the attacker using the TorchRL policy network (agent index 0).
    """
    try:
        with torch.no_grad():
            # Log full observation matrix to file
            if log_file_path:
                with open(log_file_path, 'a') as f:
                    f.write(f"\n{'='*80}\n")
                    f.write(f"ATTACKER - Step {step_num}\n")
                    f.write(f"{'='*80}\n")
                    f.write(f"\n[FULL OBSERVATION MATRIX]\n")
                    f.write(f"Shape: {observation.shape}\n")
                    f.write(f"Full observation (raw 2D):\n")
                    np.savetxt(f, observation, fmt='%.6f')

            # Flatten the observation into a 1D vector if needed
            if observation.ndim == 2:
                obs_flattened = observation.flatten()
            else:
                obs_flattened = observation

            # Ensure the size is correct
            if len(obs_flattened) != obs_size:
                attacker_logger.warning(f"Observation size mismatch: expected {obs_size}, got {len(obs_flattened)}")
                if len(obs_flattened) < obs_size:
                    obs_flattened = np.pad(obs_flattened, (0, obs_size - len(obs_flattened)))
                else:
                    obs_flattened = obs_flattened[:obs_size]

            # Create the observation tensor for both agents (no batch dimension)
            # Agent 0: attacker (real data), Agent 1: defender (dummy data)
            agents_obs = torch.zeros(2, obs_size, device=device)
            agents_obs[0] = torch.tensor(obs_flattened, dtype=torch.float32, device=device)

            # Create the action mask for both agents
            agents_mask = torch.zeros(2, num_actions, dtype=torch.bool, device=device)
            agents_mask[0] = torch.tensor(action_mask, dtype=torch.bool, device=device)

            # Create the input TensorDict
            input_td = TensorDict({
                ("agents", "observation"): agents_obs,
                ("agents", "action_mask"): agents_mask
            }, batch_size=[])
            
            # Inference
            output_td = policy_network(input_td)
            
            # Log action probabilities if available
            if log_file_path and hasattr(output_td, 'get'):
                with open(log_file_path, 'a') as f:
                    f.write(f"\n[ACTION PROBABILITIES]\n")
                    
                    # Try to get logits and compute probabilities
                    if output_td.get(("agents", "logits")) is not None:
                        logits = output_td[("agents", "logits")]  # Shape: [2, num_actions]
                        import torch.nn.functional as F
                        
                        # Convert action mask to tensor first
                        action_mask_tensor = torch.tensor(action_mask, dtype=torch.bool, device=device)
                        
                        # Apply action mask before softmax
                        masked_logits = logits[0].clone()  # Agent 0 is attacker
                        masked_logits[~action_mask_tensor] = -float('inf')
                        probs = F.softmax(masked_logits, dim=-1)
                        
                        # Log all valid action probabilities
                        valid_indices = torch.where(action_mask_tensor)[0]
                        f.write(f"Total valid actions: {len(valid_indices)}\n")
                        f.write(f"Valid action indices: {valid_indices.tolist()}\n\n")
                        
                        # Sort by probability for better readability
                        valid_probs = [(idx.item(), probs[idx].item()) for idx in valid_indices]
                        valid_probs.sort(key=lambda x: x[1], reverse=True)
                        
                        f.write("Actions sorted by probability (highest to lowest):\n")
                        for idx, prob in valid_probs:
                            f.write(f"  Action {idx:3d}: {prob:.8f} ({prob*100:7.4f}%)\n")
                    else:
                        f.write("Logits not available for probability calculation\n")
            
            # Get the action for the attacker (agent index 0)
            chosen_actions = output_td[("agents", "action")]  # Shape: [2]
            attacker_action = chosen_actions[0].item()  # Agent 0 is the attacker
            
            # Log selected action
            if log_file_path:
                with open(log_file_path, 'a') as f:
                    f.write(f"\n[SELECTED ACTION]\n")
                    f.write(f"Attacker selected action: {attacker_action}\n")
            
            # Validate action
            if not action_mask[attacker_action]:
                attacker_logger.warning(f"Model chose invalid action {attacker_action}, fallback to valid action")
                valid_indices = np.where(action_mask)[0]
                if len(valid_indices) > 0:
                    attacker_action = valid_indices[0]
                else:
                    # Fallback to action 0 if there is no valid action
                    attacker_action = 0

            return attacker_action

    except Exception as e:
        attacker_logger.error(f"Error during attacker model inference: {e}")
        # Fallback to random valid action
        valid_indices = np.where(action_mask)[0]
        if len(valid_indices) > 0:
            fallback_action = np.random.choice(valid_indices)
            attacker_logger.info(f"Fallback to random action: {fallback_action}")
            return fallback_action
        else:
            attacker_logger.warning("No valid action, using action 0")
            return 0


def create_random_attacker_policy(num_actions: int, device: torch.device):
    """
    Create a RandomAttackerPolicy, same as in run_simulation_MAPPO_evaluate_decoy.py
    """
    class RandomAttackerPolicy:
        def __init__(self, num_actions: int, device: torch.device):
            self.num_actions = num_actions
            self.device = device
            self.noop_action_index_from_env = -1  # Will be set later if needed

        def select_action(self, current_td_from_env: TensorDict) -> torch.Tensor:
            action_mask_key_path = ("agents", "action_mask")
            td_to_use = current_td_from_env

            # Find the action mask in the TensorDict
            if action_mask_key_path not in td_to_use.keys(include_nested=True):
                if "next" in td_to_use.keys(include_nested=False) and isinstance(td_to_use.get("next"), TensorDictBase):
                    td_to_use = td_to_use.get("next")
                if action_mask_key_path not in td_to_use.keys(include_nested=True):
                    raise KeyError(f"Could not find key {action_mask_key_path} in tensordict or tensordict['next']")

            # Get the action mask for the attacker (agent index 0)
            attacker_action_mask = td_to_use.get(action_mask_key_path)[0]
            valid_action_indices = torch.where(attacker_action_mask)[0]

            if len(valid_action_indices) == 0:
                # Fallback if there is no valid action
                if hasattr(self, 'noop_action_index_from_env') and self.noop_action_index_from_env != -1:
                    return torch.tensor([self.noop_action_index_from_env], dtype=torch.int64, device=self.device)
                raise ValueError("RandomAttacker: no valid action available to select.")
            else:
                random_choice = np.random.choice(valid_action_indices.cpu().numpy())
                return torch.tensor([random_choice], dtype=torch.int64, device=self.device)

    return RandomAttackerPolicy(num_actions, device)


def list_available_scenarios(models_base_dir: str = MODELS_BASE_DIR) -> list:
    """List the scenario subdirectories available under best_models/."""
    if not os.path.isdir(models_base_dir):
        return []
    return sorted(
        name for name in os.listdir(models_base_dir)
        if os.path.isdir(os.path.join(models_base_dir, name))
    )


def initialize_simulation_components_with_trained_model(
    scenario: str = DEFAULT_SCENARIO,
    models_base_dir: str = MODELS_BASE_DIR,
    use_console: bool = False,
    attacker_type: str = "random",  # "random" or "trained"
) -> Dict[str, Any]:
    """
    Initialize all the components needed for the simulation with the trained defender model.
    """
    orchestrator_logger.info(
        "Starting initialization of simulation components with the trained model..."
    )

    # === RESTORE IPTABLES BACKUP BEFORE STARTING THE SIMULATION ===
    orchestrator_logger.info(
        "=== RESTORE IPTABLES BACKUP BEFORE STARTING THE SIMULATION ==="
    )
    try:
        iptables_manager = IptablesManager()  # Automatically find the latest backup file

        # Validate the backup file before restoring
        is_valid, validation_msg = iptables_manager.validate_backup_file()
        if not is_valid:
            orchestrator_logger.warning(f"Backup file has an issue: {validation_msg}")

        # Restore backup
        success, restore_msg = iptables_manager.restore_from_backup()
        if success:
            orchestrator_logger.info(
                f"iptables backup restored successfully: {restore_msg}"
            )
        else:
            orchestrator_logger.error(f"Error restoring iptables backup: {restore_msg}")

    except Exception as e:
        orchestrator_logger.error(f"Exception during iptables restore: {e}")

    # === INITIALIZE NASIM ENVIRONMENT ===
    orchestrator_logger.info("=== INITIALIZE NASIM ENVIRONMENT ===")
    try:
        # Use the correct initialization as in the reference files
        nasim_env = nasim.make_benchmark(
            scenario_name=NASIM_SCENARIO_NAME,
            seed=NASIM_SEED,
            fully_obs=NASIM_FULLY_OBS,
            flat_actions=NASIM_FLAT_ACTIONS,
            flat_obs=NASIM_FLAT_OBS,
            penalty_defender_blocks_wrongly=PENALTY_DEFENDER_BLOCKS_WRONGLY,
            r_max_penalty_time=R_MAX_PENALTY_TIME,
        )
        orchestrator_logger.info(
            f"NASim environment initialized successfully: {NASIM_SCENARIO_NAME}"
        )

        # Log information about the environment
        orchestrator_logger.info(
            f"Action space size: {len(nasim_env.action_space.actions)}"
        )
        orchestrator_logger.info(
            f"Observation space shape: {nasim_env.observation_space.shape}"
        )

    except Exception as e:
        orchestrator_logger.error(f"Error initializing NASim environment: {e}")
        raise

    # === INITIALIZE TRAINED DEFENDER POLICY NETWORK ===
    orchestrator_logger.info("=== INITIALIZE TRAINED DEFENDER POLICY NETWORK ===")
    try:
        # Set up the device
        device = torch.device(DEVICE)

        # Get the number of actions from the NASim environment
        num_actions = len(nasim_env.action_space.actions) if hasattr(nasim_env.action_space, 'actions') else 0
        if num_actions == 0:
            raise ValueError("Could not determine the number of actions from the environment")

        # Create the policy network
        defender_policy_network = create_defender_policy_network(nasim_env, device, int(num_actions))
        
        # Resolve checkpoints for the chosen scenario from best_models/<scenario>/.
        _model_files = get_model_files_for_scenario(scenario, models_base_dir)
        model_path = _model_files["defender"]
        if model_path is None:
            raise FileNotFoundError(f"No defender_*_policy.pth in {os.path.join(models_base_dir, scenario)}")
        
        # Load model weights
        load_defender_policy_model(defender_policy_network, model_path, device)

        # Compute the observation size for later use
        temp_obs_2d, _ = nasim_env.reset(skip_cleanup=True)
        obs_size = temp_obs_2d.flatten().shape[0]

        orchestrator_logger.info(f"Defender policy network initialized with obs_size={obs_size}, num_actions={num_actions}")

    except Exception as e:
        orchestrator_logger.error(f"Error initializing defender policy network: {e}")
        raise

    # === INITIALIZE ATTACKER AGENT ===
    orchestrator_logger.info(f"=== INITIALIZE ATTACKER AGENT ({attacker_type.upper()}) ===")
    try:
        if attacker_type == "random":
            # Use the random AttackerAgent as before
            attacker_agent = AttackerAgent(nasim_env.action_space)
            attacker_policy_network = None
            attacker_obs_size = None
            attacker_num_actions = None
            orchestrator_logger.info("Attacker agent (random) initialized successfully")
        elif attacker_type == "trained":
            # Use the TorchRL trained attacker policy
            attacker_policy_network = create_attacker_policy_network(nasim_env, device, int(num_actions))

            # Load the model weights for the attacker
            attacker_model_path = _model_files["attacker"] or model_path
            load_attacker_policy_model(attacker_policy_network, attacker_model_path, device)

            attacker_agent = None  # Do not use the AttackerAgent class
            attacker_obs_size = obs_size  # Same obs_size as the defender
            attacker_num_actions = num_actions
            orchestrator_logger.info("Attacker policy network (trained) initialized successfully")
        else:
            raise ValueError(f"Unsupported attacker_type: {attacker_type}")

    except Exception as e:
        orchestrator_logger.error(f"Error initializing attacker agent: {e}")
        raise

    # === INITIALIZE TOOL EXECUTORS ===
    orchestrator_logger.info("=== INITIALIZE TOOL EXECUTORS ===")
    try:
        attacker_tool_executor = AttackerToolExecutor(
            victim_vms_mapping=VICTIM_VMS_MAPPING,
            subnet_ranges_map=NASIM_SUBNET_RANGES_MAPPING,
            use_msf_console=use_console,
        )
        defender_tool_executor = DefenderToolExecutor(
            victim_vms_mapping=VICTIM_VMS_MAPPING,
            victim_vms_credentials=VICTIM_VM_CREDENTIALS,
        )
        orchestrator_logger.info("Tool executors initialized successfully")
    except Exception as e:
        orchestrator_logger.error(f"Error initializing tool executors: {e}")
        raise

    # === INITIALIZE IDS ALERT HANDLER ===
    orchestrator_logger.info("=== INITIALIZE IDS ALERT HANDLER ===")
    try:
        # Create the mapping from victim IPs to NASim addresses
        victim_ips_to_nasim_map = {
            ip: nasim_addr for nasim_addr, ip in VICTIM_VMS_MAPPING.items()
        }

        # Create a callback function to push alerts onto the queue
        def snort_callback_to_queue(alert):
            try:
                ids_alert_queue.put_nowait(alert)
            except queue.Full:
                orchestrator_logger.warning("IDS alert queue full, dropping alert")

        ids_alert_handler = SnortAlertHandler(
            alert_callback=snort_callback_to_queue,
            victim_ips_to_nasim_map=victim_ips_to_nasim_map,
            attacker_ips=ATTACKER_IPS,
            normal_user_ips=NORMAL_USER_IPS,
        )
        orchestrator_logger.info("IDS Alert Handler initialized successfully")
    except Exception as e:
        orchestrator_logger.error(f"Error initializing IDS Alert Handler: {e}")
        raise

    # === INITIALIZE NORMAL USER SCHEDULER ===
    orchestrator_logger.info("=== INITIALIZE NORMAL USER SCHEDULER ===")
    try:
        normal_user_scheduler = NormalUserScheduler(
            action_interval_min_sec=15.0, action_interval_max_sec=45.0
        )
        orchestrator_logger.info("Normal User Scheduler initialized successfully")
    except Exception as e:
        orchestrator_logger.error(f"Error initializing Normal User Scheduler: {e}")
        raise

    orchestrator_logger.info("=== FINISHED INITIALIZING ALL COMPONENTS ===")

    return {
        "nasim_env": nasim_env,
        "attacker_agent": attacker_agent,
        "attacker_policy_network": attacker_policy_network,
        "attacker_obs_size": attacker_obs_size,
        "attacker_num_actions": attacker_num_actions,
        "attacker_type": attacker_type,
        "defender_policy_network": defender_policy_network,
        "device": device,
        "obs_size": obs_size,
        "num_actions": num_actions,
        "attacker_tool_executor": attacker_tool_executor,
        "defender_tool_executor": defender_tool_executor,
        "ids_alert_handler": ids_alert_handler,
        "normal_user_scheduler": normal_user_scheduler,
        "model_config": {
            "scenario": scenario,
            "models_base_dir": models_base_dir,
        },
    }


def run_episode_with_trained_defender(
    components: Dict[str, Any],
    episode_id: int,
    fixed_attacker_action_idx: Optional[int] = None,
    fixed_defender_action_idx: Optional[int] = None,
    obs_file: Optional[str] = None,
    obs_file_handle: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Run a single episode with the trained defender agent.
    """
    orchestrator_logger.info(
        f"=== START EPISODE {episode_id} WITH TRAINED DEFENDER ==="
    )

    # === RESTORE IPTABLES BEFORE EACH EPISODE ===
    orchestrator_logger.info("Restoring iptables backup before starting the episode")
    try:
        iptables_manager = IptablesManager()
        is_valid, validation_msg = iptables_manager.validate_backup_file()
        if not is_valid:
            orchestrator_logger.warning(f"iptables backup file has an issue: {validation_msg}")
        success, restore_msg = iptables_manager.restore_from_backup()
        if success:
            orchestrator_logger.info(f"iptables restored successfully: {restore_msg}")
        else:
            orchestrator_logger.error(f"Error restoring iptables: {restore_msg}")
    except Exception as e:
        orchestrator_logger.error(f"Exception while restoring iptables: {e}")

    # Get the components
    nasim_env = components["nasim_env"]
    attacker_agent = components["attacker_agent"]
    defender_policy_network = components["defender_policy_network"]
    device = components["device"]
    obs_size = components["obs_size"]
    num_actions = components["num_actions"]
    attacker_tool_executor = components["attacker_tool_executor"]
    defender_tool_executor = components["defender_tool_executor"]
    ids_alert_handler = components["ids_alert_handler"]
    normal_user_scheduler = components["normal_user_scheduler"]

    # Reset environment - use the correct NASim API
    obs, info = nasim_env.reset()

    # Reset numpy random seed for each episode to ensure different random behavior
    episode_seed = 42 + episode_id  # Base seed (42) + episode_id for uniqueness
    np.random.seed(episode_seed)
    orchestrator_logger.info(f"Episode {episode_id}: Numpy random seed reset to {episode_seed}")

    step_count = 0
    total_attacker_reward = 0.0
    total_defender_reward = 0.0
    ipblock_total = 0
    ipblock_correct = 0
    decoy_interaction_count = 0
    env_lock = threading.Lock()
    done_event = threading.Event()

    # Episode statistics
    episode_stats = {
        "episode_id": episode_id,
        "total_steps": 0,
        "attacker_actions": [],
        "defender_actions": [],
        "attacker_rewards": [],
        "defender_rewards": [],
        "attacker_session_host_counts": [],
        "final_compromised_hosts": 0,
        "final_attacker_session_hosts": 0,
        "defender_wins": False,
        "ipblock_total": 0,
        "ipblock_correct": 0,
        "decoy_interaction_count": 0,
        "model_config": components["model_config"],
    }

    orchestrator_logger.info(f"Episode {episode_id}: Environment reset complete")

    # Display the initial defender view
    if (
        hasattr(nasim_env, "last_defender_obs")
        and nasim_env.last_defender_obs is not None
    ):
        _print_readable_observation(
            nasim_env.last_defender_obs.tensor,
            nasim_env,
            "defender",
            step_count,
            logger=defender_logger,
            print_to_console=False,
        )

    def _process_ids_alerts() -> None:
        """Process all pending IDS alerts in a thread-safe manner."""
        while not ids_alert_queue.empty():
            alert = ids_alert_queue.get_nowait()
            nasim_env.process_real_ids_alert(alert)

    def attacker_loop() -> None:
        nonlocal obs, step_count, total_attacker_reward, decoy_interaction_count
        while not done_event.is_set():
            with env_lock:
                _process_ids_alerts()
                action_mask = nasim_env.action_mask(agent_role="attacker")
                if fixed_attacker_action_idx is not None:
                    action_idx = fixed_attacker_action_idx
                else:
                    # Choose the action based on the attacker type
                    if components["attacker_type"] == "trained":
                        # Use TorchRL action selection for the trained attacker
                        attacker_policy_network = components["attacker_policy_network"]
                        attacker_obs_size = components["attacker_obs_size"]
                        attacker_num_actions = components["attacker_num_actions"]
                        action_idx = choose_attacker_action_torchrl(
                            attacker_policy_network,
                            obs,
                            action_mask,
                            device,
                            attacker_obs_size,
                            attacker_num_actions
                        )
                    else:
                        # Use the random attacker agent
                        action_idx = attacker_agent.choose_action_index(obs, action_mask)
                action_obj = nasim_env.action_space.get_action(action_idx)
                obs, reward, terminated, truncated, info = nasim_env.step(
                    action_idx, agent_role="attacker"
                )
                step_count += 1
                total_attacker_reward += reward
                episode_stats["attacker_actions"].append(str(action_obj))
                episode_stats["attacker_rewards"].append(reward)
                session_count = nasim_env.attacker_tool_executor.get_session_host_count()
                episode_stats["attacker_session_host_counts"].append(session_count)
                orchestrator_logger.info(
                    f"Attacker action: {action_obj}, reward: {reward}"
                )
                if info.get("defender_bonus_from_decoy") is not None or info.get("decoy_interaction"):
                    decoy_interaction_count += 1
                if (
                    hasattr(nasim_env, "last_defender_obs")
                    and nasim_env.last_defender_obs is not None
                ):
                    _print_readable_observation(
                        nasim_env.last_defender_obs.tensor,
                        nasim_env,
                        "defender",
                        step_count,
                        logger=defender_logger,
                        print_to_console=False,
                    )
                if terminated or truncated or step_count >= MAX_EPISODE_STEPS:
                    done_event.set()
            time.sleep(0.01)

    def defender_loop() -> None:
        nonlocal obs, step_count, total_defender_reward, ipblock_total, ipblock_correct
        while not done_event.is_set():
            with env_lock:
                _process_ids_alerts()
                if not getattr(nasim_env, "last_defender_obs", None):
                    continue
                defender_obs = (
                    nasim_env.last_defender_obs.numpy_flat()
                    if nasim_env.flat_obs
                    else nasim_env.last_defender_obs.numpy()
                )
                action_mask = nasim_env.action_mask(agent_role="defender")
                if fixed_defender_action_idx is not None:
                    action_idx = fixed_defender_action_idx
                else:
                    # Use the TorchRL action selection approach, same as run_simulation_MAPPO_evaluate_decoy.py
                    action_idx = choose_defender_action_torchrl(
                        defender_policy_network,
                        defender_obs,
                        action_mask,
                        device,
                        obs_size,
                        num_actions
                    )
                action_obj = nasim_env.action_space.get_action(action_idx)
                obs, reward, terminated, truncated, info = nasim_env.step(
                    action_idx, agent_role="defender"
                )
                step_count += 1
                total_defender_reward += reward
                episode_stats["defender_actions"].append(str(action_obj))
                episode_stats["defender_rewards"].append(reward)
                if isinstance(action_obj, IPBlock):
                    ipblock_total += 1
                    if info.get("block_status") == "correctly_blocked_attacker":
                        ipblock_correct += 1
                orchestrator_logger.info(
                    f"Defender action: {action_obj}, reward: {reward}"
                )
                if (
                    hasattr(nasim_env, "last_defender_obs")
                    and nasim_env.last_defender_obs is not None
                ):
                    _print_readable_observation(
                        nasim_env.last_defender_obs.tensor,
                        nasim_env,
                        "defender",
                        step_count,
                        logger=defender_logger,
                        print_to_console=False,
                    )
                if terminated or truncated or step_count >= MAX_EPISODE_STEPS:
                    done_event.set()
            time.sleep(0.01)

    attacker_thread = threading.Thread(target=attacker_loop, daemon=True)
    defender_thread = threading.Thread(target=defender_loop, daemon=True)

    attacker_thread.start()
    defender_thread.start()

    attacker_thread.join()
    defender_thread.join()

    # === COMPUTE END-OF-EPISODE STATISTICS ===
    try:
        # Count the number of compromised hosts
        if hasattr(nasim_env, "current_state") and nasim_env.current_state:
            compromised_hosts = sum(
                1
                for _addr, host in nasim_env.current_state.hosts
                if getattr(host, "compromised", False)
            )
            episode_stats["final_compromised_hosts"] = compromised_hosts
        else:
            episode_stats["final_compromised_hosts"] = 0

        episode_stats["final_attacker_session_hosts"] = (
            episode_stats["attacker_session_host_counts"][-1]
            if episode_stats["attacker_session_host_counts"]
            else 0
        )

        episode_stats["ipblock_total"] = ipblock_total
        episode_stats["ipblock_correct"] = ipblock_correct
        episode_stats["ipblock_accuracy"] = (
            ipblock_correct / ipblock_total if ipblock_total > 0 else 0
        )
        episode_stats["decoy_interaction_count"] = decoy_interaction_count

        # Determine the result based on the environment's winner flag
        winner = getattr(nasim_env, "winner", None)
        episode_stats["winner"] = winner
        episode_stats["defender_wins"] = (
            winner == "defender"
            or (winner is None and episode_stats["final_compromised_hosts"] == 0)
        )

    except Exception as e:
        # Also log the stack trace for easier investigation
        orchestrator_logger.exception(f"Error computing end-of-episode stats: {e}")
        episode_stats["final_compromised_hosts"] = 0
        episode_stats["defender_wins"] = False

    # Finalize the statistics
    episode_stats["total_steps"] = step_count
    episode_stats["total_attacker_reward"] = total_attacker_reward
    episode_stats["total_defender_reward"] = total_defender_reward

    # Log the episode result
    orchestrator_logger.info(f"=== END EPISODE {episode_id} ===")
    orchestrator_logger.info(f"Total steps: {step_count}")
    orchestrator_logger.info(f"Attacker total reward: {total_attacker_reward:.2f}")
    orchestrator_logger.info(f"Defender total reward: {total_defender_reward:.2f}")
    orchestrator_logger.info(
        f"Compromised hosts: {episode_stats['final_compromised_hosts']}"
    )
    orchestrator_logger.info(f"Defender wins: {episode_stats['defender_wins']}")

    return episode_stats


def run_multiple_episodes_with_trained_defender(
    num_episodes: int = 5,
    scenario: str = DEFAULT_SCENARIO,
    models_base_dir: str = MODELS_BASE_DIR,
    use_console: bool = False,
    fixed_attacker_action_idx: Optional[int] = None,
    fixed_defender_action_idx: Optional[int] = None,
    attacker_type: str = "random",
) -> Dict[str, Any]:
    """
    Run multiple episodes with the trained defender and aggregate the results.
    """
    orchestrator_logger.info(
        f"=== START RUNNING {num_episodes} EPISODES WITH TRAINED DEFENDER ==="
    )

    # Initialize components
    components = initialize_simulation_components_with_trained_model(
        scenario=scenario,
        models_base_dir=models_base_dir,
        use_console=use_console,
        attacker_type=attacker_type,
    )

    ids_alert_handler = components["ids_alert_handler"]
    normal_user_scheduler = components["normal_user_scheduler"]

    orchestrator_logger.info("Starting SnortAlertHandler thread...")
    snort_thread = threading.Thread(
        target=ids_alert_handler.monitor_log_file, daemon=True
    )
    snort_thread.start()

    orchestrator_logger.info("Starting NormalUserScheduler thread...")
    normal_user_scheduler.start()

    all_episode_stats = []

    try:
        for episode_id in range(1, num_episodes + 1):
            orchestrator_logger.info(f"\n{'='*50}")
            orchestrator_logger.info(f"STARTING EPISODE {episode_id}/{num_episodes}")
            orchestrator_logger.info(f"{'='*50}")

            episode_stats = run_episode_with_trained_defender(
                components,
                episode_id,
                fixed_attacker_action_idx=fixed_attacker_action_idx,
                fixed_defender_action_idx=fixed_defender_action_idx,
                obs_file="observations_main_fixed.txt",
            )
            all_episode_stats.append(episode_stats)

            # Short break between episodes
            time.sleep(1)

    except KeyboardInterrupt:
        orchestrator_logger.info("Simulation stopped by user")
    except Exception as e:
        orchestrator_logger.error(f"Error in simulation: {e}")
    finally:
        # Cleanup
        if "nasim_env" in components:
            components["nasim_env"].close()

    # === AGGREGATE RESULTS ===
    summary_stats = analyze_episode_results(all_episode_stats)

    orchestrator_logger.info(f"\n{'='*50}")
    orchestrator_logger.info("SIMULATION SUMMARY")
    orchestrator_logger.info(f"{'='*50}")
    orchestrator_logger.info(f"Total episodes: {summary_stats['total_episodes']}")
    orchestrator_logger.info(
        f"Defender win rate: {summary_stats['defender_win_rate']:.2%}"
    )
    orchestrator_logger.info(
        f"Average compromised hosts: {summary_stats['avg_compromised_hosts']:.2f}"
    )
    orchestrator_logger.info(
        f"Average defender reward: {summary_stats['avg_defender_reward']:.2f}"
    )
    orchestrator_logger.info(
        f"Average attacker reward: {summary_stats['avg_attacker_reward']:.2f}"
    )
    orchestrator_logger.info(
        f"Average attacker session hosts: {summary_stats['avg_attacker_session_hosts']:.2f}"
    )
    orchestrator_logger.info(
        f"Average IPBlock accuracy: {summary_stats['avg_ipblock_accuracy']:.2%}"
    )
    orchestrator_logger.info(
        f"Total decoy interactions: {summary_stats['total_decoy_interactions']}"
    )

    return {
        "episode_stats": all_episode_stats,
        "summary_stats": summary_stats,
        "model_config": components["model_config"],
    }


def analyze_episode_results(episode_stats_list: list) -> Dict[str, Any]:
    """
    Analyze the results from multiple episodes.
    """
    if not episode_stats_list:
        return {}

    total_episodes = len(episode_stats_list)
    defender_wins = sum(
        1 for stats in episode_stats_list if stats.get("defender_wins", False)
    )
    total_compromised_hosts = sum(
        stats.get("final_compromised_hosts", 0) for stats in episode_stats_list
    )
    total_defender_rewards = sum(
        stats.get("total_defender_reward", 0) for stats in episode_stats_list
    )
    total_attacker_rewards = sum(
        stats.get("total_attacker_reward", 0) for stats in episode_stats_list
    )
    total_session_hosts = sum(
        stats.get("final_attacker_session_hosts", 0) for stats in episode_stats_list
    )
    total_ipblock_total = sum(
        stats.get("ipblock_total", 0) for stats in episode_stats_list
    )
    total_ipblock_correct = sum(
        stats.get("ipblock_correct", 0) for stats in episode_stats_list
    )
    total_decoy_interactions = sum(
        stats.get("decoy_interaction_count", 0) for stats in episode_stats_list
    )

    avg_ipblock_accuracy = (
        total_ipblock_correct / total_ipblock_total if total_ipblock_total > 0 else 0
    )

    return {
        "total_episodes": total_episodes,
        "defender_wins": defender_wins,
        "defender_win_rate": (
            defender_wins / total_episodes if total_episodes > 0 else 0
        ),
        "total_compromised_hosts": total_compromised_hosts,
        "avg_compromised_hosts": (
            total_compromised_hosts / total_episodes if total_episodes > 0 else 0
        ),
        "avg_defender_reward": (
            total_defender_rewards / total_episodes if total_episodes > 0 else 0
        ),
        "avg_attacker_reward": (
            total_attacker_rewards / total_episodes if total_episodes > 0 else 0
        ),
        "avg_attacker_session_hosts": (
            total_session_hosts / total_episodes if total_episodes > 0 else 0
        ),
        "avg_ipblock_accuracy": avg_ipblock_accuracy,
        "total_decoy_interactions": total_decoy_interactions,
    }


def main():
    """
    Main function to run the simulation with the trained defender model.
    """
    orchestrator_logger.info(
        "=== STARTING NASIM KVM SIMULATION WITH TRAINED DEFENDER ==="
    )

    # Make sure a fresh Snort instance is running
    restart_snort()

    # Simulation configuration
    NUM_EPISODES = 3  # Default number of episodes to run if not specified via the CLI

    parser = argparse.ArgumentParser(
        description="Evaluate a trained defender on the real KVM testbed"
    )
    parser.add_argument(
        "--scenario",
        type=str,
        choices=SCENARIOS,
        default=DEFAULT_SCENARIO,
        help="Which trained scenario to evaluate (loads best_models/<scenario>/)",
    )
    parser.add_argument(
        "-c",
        "--console",
        action="store_true",
        help="Execute Metasploit modules via console to capture output",
    )
    parser.add_argument(
        "-e",
        "--episodes",
        type=int,
        default=NUM_EPISODES,
        help="Number of episodes to run",
    )
    parser.add_argument(
        "-o",
        "--output-file",
        type=str,
        default=None,
        help="Path to JSON file for saving results",
    )
    parser.add_argument(
        "--test-attacker-action",
        type=int,
        default=None,
        help="Index of attacker action to test",
    )
    parser.add_argument(
        "--test-defender-action",
        type=int,
        default=None,
        help="Index of defender action to test",
    )
    parser.add_argument(
        "--show-detail-action",
        action="store_true",
        help="Show detail of attacker and defender actions then exit",
    )
    parser.add_argument(
        "--attacker-type",
        type=str,
        choices=["random", "trained"],
        default="random",
        help="Type of attacker agent to use: 'random' or 'trained'",
    )
    args = parser.parse_args()

    use_console = args.console
    num_episodes = args.episodes
    fixed_attacker_action_idx = args.test_attacker_action
    fixed_defender_action_idx = args.test_defender_action
    attacker_type = args.attacker_type
    if args.show_detail_action:
        show_detail_action()
        return
    output_file = (
        args.output_file
        or os.path.join("result", f"kvm_simulation_results_{args.scenario}.json")
    )

    if use_console:
        os.environ["MSF_CONSOLE"] = "1"

    try:
        # Check that the scenario directory exists in best_models/
        scen_dir = os.path.join(MODELS_BASE_DIR, args.scenario)
        if not os.path.isdir(scen_dir):
            orchestrator_logger.error(
                f"Scenario directory does not exist: {scen_dir}. "
                f"Available: {SCENARIOS}"
            )
            return

        # Run the simulation
        results = run_multiple_episodes_with_trained_defender(
            num_episodes=num_episodes,
            scenario=args.scenario,
            models_base_dir=MODELS_BASE_DIR,
            use_console=use_console,
            fixed_attacker_action_idx=fixed_attacker_action_idx,
            fixed_defender_action_idx=fixed_defender_action_idx,
            attacker_type=attacker_type,
        )

        # Save the results (optional)
        import json

        results_file = output_file
        with open(results_file, "w") as f:
            # Convert numpy types to native Python types for JSON serialization
            json_safe_results = convert_to_json_safe(results)
            json.dump(json_safe_results, f, indent=2)

        orchestrator_logger.info(f"Results saved to: {results_file}")

    except Exception as e:
        orchestrator_logger.error(f"Error in main function: {e}")
        raise


def show_detail_action() -> None:
    """Print the list of attacker and defender actions along with their indices."""
    env = nasim.make_benchmark(
        scenario_name=NASIM_SCENARIO_NAME,
        seed=NASIM_SEED,
        fully_obs=NASIM_FULLY_OBS,
        flat_actions=NASIM_FLAT_ACTIONS,
        flat_obs=NASIM_FLAT_OBS,
        penalty_defender_blocks_wrongly=PENALTY_DEFENDER_BLOCKS_WRONGLY,
        r_max_penalty_time=R_MAX_PENALTY_TIME,
    )
    try:
        actions = env.action_space.actions
        attacker_types = (
            ServiceScan,
            OSScan,
            SubnetScan,
            ProcessScan,
            Exploit,
            PrivilegeEscalation,
            NoOpAttacker,
        )
        defender_types = (
            IPBlock,
            DecoyServices,
            ToogleServices,
            ToggleMonitoring,
            NoOpDefender,
        )

        print("=== Attacker Actions ===")
        for idx, act in enumerate(actions):
            if isinstance(act, attacker_types):
                print(f"{idx}: {act}")

        print("\n=== Defender Actions ===")
        for idx, act in enumerate(actions):
            if isinstance(act, defender_types):
                print(f"{idx}: {act}")
    finally:
        env.close()


def convert_to_json_safe(obj):
    """
    Convert numpy types and other non-JSON-serializable types to JSON-safe types.
    """
    if isinstance(obj, dict):
        return {key: convert_to_json_safe(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_json_safe(item) for item in obj]
    elif isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    else:
        return obj


if __name__ == "__main__":
    main()
