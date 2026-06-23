# agents/trained_defender_agent.py

import os
import torch
import numpy as np
from typing import Optional, Union, Dict, Any
from utils.component_logger import ComponentLogger

# Import the necessary modules from TorchRL and PyTorch
from torchrl.data import CompositeSpec, DiscreteTensorSpec, BoundedTensorSpec
from torchrl.modules import MultiAgentMLP, ProbabilisticActor
from torchrl.modules.distributions import MaskedCategorical
from torchrl.envs import EnvBase
from tensordict import TensorDict
from tensordict.nn import TensorDictModule
import torch.nn as nn

class TrainedDefenderAgent:
    """
    Defender agent that uses a model trained with TorchRL MAPPO.
    """
    
    def __init__(self, 
                 nasim_action_space,
                 model_path: str,
                 device: Union[str, torch.device] = "cpu",
                 nasim_env=None):
        """
        Initialize the trained defender agent.

        Args:
            nasim_action_space: Action space from NASimEnv
            model_path: Path to the trained model file (.pth)
            device: Device to run inference on
            nasim_env: NASim environment used to compute obs_size
        """
        self.action_space = nasim_action_space
        self.logger = ComponentLogger.get_defender_logger()
        self.device = torch.device(device)
        
        # Get the number of actions from the action space
        self.num_actions = len(nasim_action_space.actions) if hasattr(nasim_action_space, 'actions') else nasim_action_space.n
        
        # Compute observation size from the actual environment
        if nasim_env is not None:
            # Reset environment to obtain the observation shape
            temp_obs_2d, _ = nasim_env.reset(skip_cleanup=True)
            self.obs_size = temp_obs_2d.flatten().shape[0]
            self.logger.info(f"Computed obs_size from environment: {self.obs_size}")
        else:
            raise ValueError("nasim_env must be provided to compute the observation size")

        # Initialize the policy network following the TorchRL structure
        self.policy_network = self._create_policy_network()

        # Load trained model
        self._load_model(model_path)

        # Find the NoOp action to use as fallback
        self.noop_action_index = self._find_noop_action()

        self.logger.info(f"TrainedDefenderAgent initialized with obs_size={self.obs_size}, num_actions={self.num_actions}")
        
    def _create_policy_network(self) -> ProbabilisticActor:
        """
        Create the policy network just like in the reference implementation.
        """
        # Hyperparameters from the reference file
        POLICY_N_AGENTS = 2
        POLICY_SHARED_PARAMS = False
        NETWORK_NUM_CELLS = [256, 512, 512, 256]
        ACTIVATION_CLASS = nn.Tanh
        
        # Create the MultiAgentMLP
        policy_net_module = MultiAgentMLP(
            n_agent_inputs=self.obs_size,
            n_agent_outputs=self.num_actions,
            n_agents=POLICY_N_AGENTS,
            centralised=False,
            share_params=POLICY_SHARED_PARAMS,
            device=self.device,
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

        # Create the action specs
        action_spec = CompositeSpec({
            "agents": CompositeSpec({
                "action": DiscreteTensorSpec(
                    n=self.num_actions,
                    shape=(POLICY_N_AGENTS,), # type: ignore
                    dtype=torch.int64,
                    device=self.device
                )
            }, shape=torch.Size([]), device=self.device)
        }, shape=torch.Size([]), device=self.device)

        # Create the ProbabilisticActor
        actor_policy = ProbabilisticActor(
            module=policy_module_td,
            spec=action_spec,
            in_keys={"logits": ("agents", "logits"), "mask": ("agents", "action_mask")},
            out_keys=[("agents", "action")],
            distribution_class=MaskedCategorical,
            return_log_prob=True,
        )
        
        return actor_policy
        
    def _find_noop_action(self) -> int:
        """
        Find the index of the NoOp action to use as fallback.
        """
        if hasattr(self.action_space, 'actions'):
            for i, act_obj in enumerate(self.action_space.actions):
                if type(act_obj).__name__ == "NoOpDefender":
                    self.logger.info(f"Found NoOpDefender at index: {i}")
                    return i

        self.logger.warning("NoOpDefender not found, using index 0 as fallback")
        return 0
        
    def _load_model(self, model_path: str):
        """
        Load the model weights from file.
        """
        if not os.path.exists(model_path):
            self.logger.error(f"Model file not found: {model_path}")
            raise FileNotFoundError(f"Model file not found: {model_path}")
            
        try:
            # Load state dict
            state_dict = torch.load(model_path, map_location=self.device)
            self.policy_network.load_state_dict(state_dict)
            self.policy_network.eval()  # Switch to evaluation mode
            self.logger.info(f"Model loaded successfully from: {model_path}")

        except Exception as e:
            self.logger.error(f"Error while loading model: {e}")
            raise
            
    def _prepare_observation_tensor(self, observation: np.ndarray) -> TensorDict:
        """
        Prepare the observation tensor for inference.

        Args:
            observation: Raw observation from the NASim environment (2D array: [num_hosts+1, features_per_host])

        Returns:
            TensorDict containing the observation formatted for the model
        """
        # Flatten the observation into a 1D vector if needed
        if observation.ndim == 2:
            obs_flattened = observation.flatten()
        else:
            obs_flattened = observation

        # Ensure the size is correct
        if len(obs_flattened) != self.obs_size:
            self.logger.warning(f"Observation size mismatch: expected {self.obs_size}, got {len(obs_flattened)}")
            # Pad or truncate if needed
            if len(obs_flattened) < self.obs_size:
                obs_flattened = np.pad(obs_flattened, (0, self.obs_size - len(obs_flattened)))
            else:
                obs_flattened = obs_flattened[:self.obs_size]

        # Convert to tensor and add a batch dimension
        obs_tensor = torch.tensor(obs_flattened, dtype=torch.float32, device=self.device).unsqueeze(0)

        # Create the TensorDict in the format expected by the model
        # Agent index 1 is the defender (index 0 is the attacker)
        agents_obs = torch.zeros(1, 2, self.obs_size, device=self.device)
        agents_obs[0, 1] = obs_tensor[0]  # Only set the observation for the defender (agent 1)
        
        td = TensorDict({
            ("agents", "observation"): agents_obs
        }, batch_size=[1], device=self.device)
        
        return td
        
    def _prepare_action_mask_tensor(self, action_mask: np.ndarray) -> TensorDict:
        """
        Prepare the action mask tensor for inference.

        Args:
            action_mask: Boolean mask for the defender's valid actions

        Returns:
            TensorDict containing the formatted action mask
        """
        # Convert to tensor
        mask_tensor = torch.tensor(action_mask, dtype=torch.bool, device=self.device).unsqueeze(0)

        # Create the mask for both agents (attacker and defender)
        agents_mask = torch.zeros(1, 2, self.num_actions, dtype=torch.bool, device=self.device)
        agents_mask[0, 1] = mask_tensor[0]  # Only set the mask for the defender (agent 1)
        
        action_mask_td = TensorDict({
            ("agents", "action_mask"): agents_mask
        }, batch_size=[1], device=self.device)
        
        return action_mask_td
        
    def choose_action(self, observation: np.ndarray, action_mask: np.ndarray) -> int:
        """
        Choose an action based on the observation and action mask.

        Args:
            observation: Raw observation from the NASim environment (2D array)
            action_mask: Boolean mask for the defender's valid actions

        Returns:
            Index of the chosen action
        """
        try:
            with torch.no_grad():
                # DEBUG: Print raw observation
                self.logger.info("="*60)
                self.logger.info("DEFENDER DECISION DEBUG INFO")
                self.logger.info("="*60)
                self.logger.info(f"Raw observation shape: {observation.shape}")
                self.logger.info(f"Raw observation (first 10 elements): {observation.flatten()[:10].tolist()}")
                
                # Flatten the observation into a 1D vector
                if observation.ndim == 2:
                    obs_flattened = observation.flatten()
                else:
                    obs_flattened = observation

                # Ensure the size is correct
                if len(obs_flattened) != self.obs_size:
                    self.logger.warning(f"Observation size mismatch: expected {self.obs_size}, got {len(obs_flattened)}")
                    if len(obs_flattened) < self.obs_size:
                        obs_flattened = np.pad(obs_flattened, (0, self.obs_size - len(obs_flattened)))
                    else:
                        obs_flattened = obs_flattened[:self.obs_size]
                
                # Create the observation tensor for both agents
                # Agent 0: attacker (dummy data), Agent 1: defender (real data)
                agents_obs = torch.zeros(2, self.obs_size, device=self.device)
                agents_obs[1] = torch.tensor(obs_flattened, dtype=torch.float32, device=self.device)

                # Create the action mask for both agents
                agents_mask = torch.zeros(2, self.num_actions, dtype=torch.bool, device=self.device)
                agents_mask[1] = torch.tensor(action_mask, dtype=torch.bool, device=self.device)

                # Create the input TensorDict
                input_td = TensorDict({
                    ("agents", "observation"): agents_obs.unsqueeze(0),  # Add batch dimension
                    ("agents", "action_mask"): agents_mask.unsqueeze(0)
                }, batch_size=[1])
                
                # Inference
                output_td = self.policy_network(input_td)

                # DEBUG: Print action probabilities
                try:
                    # Print what we have
                    self.logger.info("="*50)
                    self.logger.info(f"DEBUG: output_td type = {type(output_td)}")
                    self.logger.info(f"DEBUG: output_td keys = {list(output_td.keys())}")
                    
                    # Get the action that was chosen
                    if ("agents", "action") in output_td.keys():
                        actions = output_td[("agents", "action")]
                        self.logger.info(f"DEBUG: Actions shape = {actions.shape}")
                        self.logger.info(f"DEBUG: Defender action = {actions[0, 1].item()}")
                    
                    # Try to get probabilities if available
                    if ("agents", "action_log_prob") in output_td.keys():
                        log_probs = output_td[("agents", "action_log_prob")]
                        self.logger.info(f"DEBUG: Log probs available, shape = {log_probs.shape}")
                    
                    self.logger.info("="*50)
                except Exception as e:
                    self.logger.info(f"DEBUG ERROR: {e}")
                
                # Check for logits and compute probabilities
                if True and hasattr(output_td, 'get') and ("agents", "logits") in output_td.keys():
                    logits = output_td[("agents", "logits")]  # Shape: [1, 2, num_actions]
                    import torch.nn.functional as F
                    
                    # Apply action mask before softmax
                    masked_logits = logits[0, 1].clone()  # Agent 1 is defender
                    masked_logits[~action_mask] = -float('inf')
                    probs = F.softmax(masked_logits, dim=-1)
                    
                    # Get all valid actions sorted by probability
                    valid_probs = probs[action_mask]
                    valid_indices = torch.where(action_mask)[0]
                    sorted_indices = torch.argsort(valid_probs, descending=True)
                    
                    self.logger.info("-" * 60)
                    self.logger.info("DEFENDER ACTION PROBABILITIES (All Valid Actions):")
                    self.logger.info(f"Total valid actions: {len(valid_indices)}")
                    
                    # Show top 10 or all if less than 10
                    num_to_show = min(10, len(sorted_indices))
                    for idx in range(num_to_show):
                        action_idx = valid_indices[sorted_indices[idx]].item()
                        prob = valid_probs[sorted_indices[idx]].item()
                        if hasattr(self.action_space, 'actions'):
                            action_obj = self.action_space.actions[action_idx]
                            action_name = type(action_obj).__name__
                            self.logger.info(f"  {idx+1:2d}. Action {action_idx:3d} ({action_name:20s}): {prob:.5f} ({prob*100:6.2f}%)")
                        else:
                            self.logger.info(f"  {idx+1:2d}. Action {action_idx:3d}: {prob:.5f} ({prob*100:6.2f}%)")
                    
                    if len(sorted_indices) > num_to_show:
                        self.logger.info(f"  ... and {len(sorted_indices) - num_to_show} more valid actions")
                    
                    self.logger.info(f"\nDistribution entropy: {-(probs * torch.log(probs + 1e-8)).sum().item():.3f}")
                    self.logger.info("-" * 60)
                
                # Get the action for the defender (agent index 1)
                chosen_actions = output_td[("agents", "action")]  # Shape: [1, 2]
                defender_action = chosen_actions[0, 1].item()  # Agent 1 is the defender
                self.logger.info(f"DEBUG: Defender chose action {defender_action}")
                
                # Validate action
                if not action_mask[defender_action]:
                    self.logger.warning(f"Model chose invalid action {defender_action}, fallback to valid action")
                    valid_indices = np.where(action_mask)[0]
                    if len(valid_indices) > 0:
                        defender_action = valid_indices[0]
                    else:
                        defender_action = self.noop_action_index
                
                # Log action
                if hasattr(self.action_space, 'actions'):
                    action_obj = self.action_space.actions[defender_action]
                    self.logger.info(f"Defender chose action: {action_obj} (index: {defender_action})")
                else:
                    self.logger.info(f"Defender chose action index: {defender_action}")
                
                return defender_action
                
        except Exception as e:
            self.logger.error(f"Error during model inference: {e}")
            # Fallback to random valid action
            valid_indices = np.where(action_mask)[0]
            if len(valid_indices) > 0:
                fallback_action = np.random.choice(valid_indices)
                self.logger.info(f"Fallback to random action: {fallback_action}")
                return fallback_action
            else:
                self.logger.warning("No valid action available, using NoOp")
                return self.noop_action_index


class TrainedDefenderAgentLoader:
    """
    Utility class to load a model from grid search results.
    """
    
    @staticmethod
    def load_best_model(models_base_dir: str, 
                       penalty_val: float, 
                       rmax_val: float,
                       nasim_action_space,
                       nasim_env,
                       device: Union[str, torch.device] = "cpu") -> TrainedDefenderAgent:
        """
        Load a model from grid search results.

        Args:
            models_base_dir: Directory containing the grid search results
            penalty_val: Value of the penalty parameter
            rmax_val: Value of the rmax parameter
            nasim_action_space: Action space from NASim
            nasim_env: NASim environment used to compute obs_size
            device: Device to run inference on

        Returns:
            TrainedDefenderAgent instance with the loaded model
        """
        model_dir = os.path.join(models_base_dir, f"P{penalty_val}_R{rmax_val}")
        model_path = os.path.join(model_dir, "mappo_nasim_policy_final.pth")
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found at: {model_path}")
            
        return TrainedDefenderAgent(
            nasim_action_space=nasim_action_space,
            model_path=model_path,
            device=device,
            nasim_env=nasim_env
        )
        
    @staticmethod
    def list_available_models(models_base_dir: str) -> list:
        """
        List the available models in the grid search directory.

        Returns:
            List of (penalty_val, rmax_val) tuples that have a model
        """
        available_models = []
        
        if not os.path.exists(models_base_dir):
            return available_models
            
        for item in os.listdir(models_base_dir):
            item_path = os.path.join(models_base_dir, item)
            if os.path.isdir(item_path) and item.startswith("P") and "_R" in item:
                try:
                    # Parse P30.0_R60.0 format
                    parts = item.split("_R")
                    penalty_val = float(parts[0][1:])  # Remove 'P' prefix
                    rmax_val = float(parts[1])
                    
                    # Check whether a model file exists
                    model_path = os.path.join(item_path, "mappo_nasim_policy_final.pth")
                    if os.path.exists(model_path):
                        available_models.append((penalty_val, rmax_val))
                        
                except (ValueError, IndexError):
                    continue
                    
        return sorted(available_models)
