# ==============================================================================
#       NASim Competitive Multi-Agent — IPPO checkpoint cross-evaluation
# ==============================================================================
#
# Cross-evaluates saved IPPO checkpoints (attacker vs. defender across frames) on
# the NASim simulator with TorchRL, replaying each matchup and reporting
# per-matchup metrics.
#
# ==============================================================================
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
                               ToggleMonitoring, DecoyServices, ToogleServices)
from nasim.envs.observation import Observation as NASimObservation # IMPORTANT

import argparse

# --- TorchRL ---
from tensordict import TensorDict, TensorDictBase
from tensordict.nn import TensorDictModule
from torchrl.data import UnboundedContinuousTensorSpec, BinaryDiscreteTensorSpec, \
                         CompositeSpec, DiscreteTensorSpec
from torchrl.envs import EnvBase
from torchrl.envs.transforms import ActionMask, TransformedEnv, RewardSum
from torchrl.modules import MultiAgentMLP, ProbabilisticActor
from torchrl.modules.distributions import MaskedCategorical

# --- Network architecture (must match the checkpoints being loaded) ---
POLICY_N_AGENTS = 2                  # Number of agents (attacker, defender)
POLICY_SHARED_PARAMS = False         # Share parameters between the two agent policies
CRITIC_CENTRALIZED = True            # Centralized critic (True -> MAPPO, False -> IPPO)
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

# --- Helper Functions ---
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

# --- TorchRL Multi-Agent Environment for NASim ---
class NASimTorchRLEnv(EnvBase):
    # Metadata for TorchRL
    # default_interaction_mode = "round_robin" # or "simultaneous" if _step handles it
    # Above might not be needed / handled by MA-PPO logic directly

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
        # The action spec now lives inside the "agents" group to be consistent with observation_spec
        # and so that the ActionMask transform works correctly with the key ("agents", "action")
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
        # Directly access last_defender_obs which was set by self.nasim_env.reset()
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
        
        # done, terminated, truncated are returned at root level per the TorchRL convention
        # for a single environment.
        done_episode = torch.tensor([False] * self.n_agents, dtype=torch.bool, device=self.device)
        terminated_episode = torch.tensor([False] * self.n_agents, dtype=torch.bool, device=self.device)
        truncated_episode = torch.tensor([False] * self.n_agents, dtype=torch.bool, device=self.device)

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

        if not done_after_attacker:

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

        else:
            done_after_defender = True

        episode_done = done_after_attacker or done_after_defender
        is_truncated_episode = False

        if self._max_steps is not None and self.current_episode_steps >= self._max_steps:
            if not episode_done:
                is_truncated_episode = True
            episode_done = True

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

# ============== RANDOM POLICY CLASS ==============
class RandomPolicy:
    """
    Random policy that selects actions uniformly from valid actions (based on action mask).
    This replaces neural network based initial policies for true random baseline.
    """
    def __init__(self, device: torch.device):
        self.device = device
        
    def __call__(self, tensordict: TensorDictBase) -> TensorDictBase:
        """
        Select random actions for all agents based on their action masks.
        """
        # Get action masks for all agents
        action_masks = tensordict.get(("agents", "action_mask"))  # Shape: (n_agents, n_actions)
        n_agents, n_actions = action_masks.shape
        
        # Generate random actions for each agent
        random_actions = []
        for agent_idx in range(n_agents):
            # Get valid actions for this agent
            valid_actions = torch.where(action_masks[agent_idx])[0]  # Indices of True values
            
            if len(valid_actions) > 0:
                # Randomly select one of the valid actions
                selected_action_idx = torch.randint(0, len(valid_actions), (1,), device=self.device)
                selected_action = valid_actions[selected_action_idx]
            else:
                # No valid action available: fall back to action 0
                selected_action = torch.tensor([0], device=self.device)
                
            random_actions.append(selected_action)
        
        # Stack actions for all agents
        actions_tensor = torch.cat(random_actions, dim=0)  # Shape: (n_agents,)
        
        # Create output tensordict
        output_td = tensordict.clone()
        output_td.set(("agents", "action"), actions_tensor)
        
        return output_td

# ==============================================================================
# Neural Networks for the Actor and Critic
# ==============================================================================

def make_policy_network(env: EnvBase, device: str):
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

    # MultiAgentMLP will output logits directly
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

    # The output of MultiAgentMLP will be (batch, n_agents, 1) if centralised=False or centralised=True and share_params=False
    # If centralised=True and share_params=True, the output may be (batch, 1) if it computes a single shared value,
    # or (batch, n_agents) if it has multiple output units.
    # We want ("agents", "state_value") to have shape (batch, n_agents, 1)

    value_module_td = TensorDictModule(
        module=squeezing_critic_module,
        in_keys=[("agents", "observation")], # Or a global state key if CRITIC_CENTRALIZED and a global state exists
        out_keys=[("agents", "state_value")]
    )
    return value_module_td

def evaluate_policy(
    policy_network_defender: ProbabilisticActor,
    policy_network_attacker: ProbabilisticActor,
    eval_env: EnvBase,
    num_episodes: int,
    device: torch.device,
    max_steps_per_episode: Optional[int] = None,
    action_log_file: Optional[str] = None, # File path to export the detailed action log
):
    print(f"\n--- Starting Evaluation Phase for {num_episodes} episodes ---")

    # Initialize the list storing the action details
    detailed_action_log = []

    # Initialize the metric counters
    defender_total_wins = 0
    defender_total_correct_blocks = 0
    defender_total_wrong_blocks = 0
    defender_total_ip_block_actions = 0
    total_compromised_hosts_in_all_episodes = 0

    # Counters for decoy
    total_attacker_attack_actions_all_episodes = 0
    total_attacker_hits_on_decoys_all_episodes = 0

    total_rewards_all_episodes = 0.0
    total_attacker_rewards = 0.0
    total_defender_rewards = 0.0
    
    nasim_base_env_ref = eval_env.base_env.nasim_env # type: ignore

    for episode_num in range(num_episodes):
        print(f"Running evaluation episode {episode_num + 1}/{num_episodes}")
        td_eval = eval_env.reset() # td_eval initially contains obs and action_mask for both
        td_eval = td_eval.to(device)

        episode_reward_sum_agents = 0.0
        episode_attacker_reward = 0.0
        episode_defender_reward = 0.0
        done = False
        current_episode_steps = 0
        
        is_first_step = True # Keep this variable to handle policy_network(td_eval) vs policy_network(td_eval.get("next"))

        # Decoy counters per episode
        episode_attacker_attack_actions = 0
        episode_attacker_hits_on_decoys = 0
        num_compromised_this_episode = 0 # Initialized here

        while not done:
            # Prepare the tensordict for the current turn
            td_for_current_turn = td_eval if is_first_step else td_eval.get("next")

            # Get the action from the policies (neural network or random)
            with torch.no_grad():
                # Policy network for the defender
                if isinstance(policy_network_defender, RandomPolicy):
                    defender_policy_output = policy_network_defender(td_for_current_turn.clone())
                    defender_action_idx_tensor = defender_policy_output.get(("agents", "action"))[1].unsqueeze(0)
                else:
                    defender_policy_output = policy_network_defender(td_for_current_turn.clone())
                    defender_action_idx_tensor = defender_policy_output.get(("agents", "action"))[1].unsqueeze(0)

                # Policy network for the attacker
                if isinstance(policy_network_attacker, RandomPolicy):
                    attacker_policy_output = policy_network_attacker(td_for_current_turn.clone())
                    attacker_action_idx_tensor = attacker_policy_output.get(("agents", "action"))[0].unsqueeze(0)
                else:
                    attacker_policy_output = policy_network_attacker(td_for_current_turn.clone())
                    attacker_action_idx_tensor = attacker_policy_output.get(("agents", "action"))[0].unsqueeze(0)

            # Collect detailed information before the step
            attacker_action_id_val = attacker_action_idx_tensor.item()
            defender_action_id_val = defender_action_idx_tensor.item()
            attacker_action_obj = nasim_base_env_ref.action_space.actions[attacker_action_id_val]
            defender_action_obj = nasim_base_env_ref.action_space.actions[defender_action_id_val]

            # Check the attacker's attack action
            if isinstance(attacker_action_obj, Exploit):
                episode_attacker_attack_actions += 1

            # Build the detailed record for this step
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
            
            # Check decoy activation (the key lives in "next" after step)
            attacker_decoy_tripped_this_step = td_eval.get(("next", "agents", "attacker_triggered_decoy_in_step"))[0].item()
            if attacker_decoy_tripped_this_step:
                episode_attacker_hits_on_decoys += 1

            # Update the detailed information after step
            step_detail["post_step_results"] = {
                "step_attacker_reward": current_step_rewards[0].item(),
                "step_defender_reward": current_step_rewards[1].item(),
                "step_total_reward": current_step_rewards.sum().item(),
                "decoy_triggered": bool(attacker_decoy_tripped_this_step),
                "current_winner": str(getattr(nasim_base_env_ref, 'winner', 'None')),
                "episode_finished": False,  # Will be updated below
            }

            # Append to the detailed log
            if action_log_file is not None:
                detailed_action_log.append(step_detail)

            # Determine the defender's action in this turn
            defender_action_id_val = defender_action_idx_tensor.item()
            action_obj_def = nasim_base_env_ref.action_space.actions[defender_action_id_val] # type: ignore

            # Check if the defender's action is IPBlock
            if action_obj_def and action_obj_def.is_block_ip(): # type: ignore
                defender_total_ip_block_actions += 1

                current_winner_status = nasim_base_env_ref.winner # type: ignore
                is_episode_done_this_step = done # 'done' was computed above for this step

                # Condition for a CORRECT BLOCK per your requirement
                if current_winner_status == "defender":
                    defender_total_correct_blocks += 1

                # Condition for a WRONG BLOCK per your requirement
                # (The action is IPBlock but does not lead to a defender win)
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
                
                # Update the episode-finished information in the last step
                if action_log_file is not None and detailed_action_log:
                    detailed_action_log[-1]["post_step_results"]["episode_finished"] = True
                    detailed_action_log[-1]["post_step_results"]["final_winner"] = str(getattr(nasim_base_env_ref, 'winner', 'None'))
                    detailed_action_log[-1]["post_step_results"]["episode_total_steps"] = current_episode_steps
                    detailed_action_log[-1]["post_step_results"]["episode_total_attacker_reward"] = episode_attacker_reward
                    detailed_action_log[-1]["post_step_results"]["episode_total_defender_reward"] = episode_defender_reward
                    detailed_action_log[-1]["post_step_results"]["episode_total_reward"] = episode_reward_sum_agents
                
                # Log decoy for the episode
                print(f"  Attacker Attack Actions this episode: {episode_attacker_attack_actions}")
                print(f"  Attacker Hits on Decoys this episode: {episode_attacker_hits_on_decoys}")
              
                if nasim_base_env_ref and nasim_base_env_ref.winner == "defender" or nasim_base_env_ref.winner == None : # type: ignore
                    defender_total_wins += 1
                    
                # Accumulate the decoy metrics into the totals
                total_attacker_attack_actions_all_episodes += episode_attacker_attack_actions
                total_attacker_hits_on_decoys_all_episodes += episode_attacker_hits_on_decoys
                    
                total_compromised_hosts_in_all_episodes += num_compromised_this_episode
                
                print(f"  Hosts compromised by attacker this episode: {num_compromised_this_episode}")
                
                
                
            else:
                # Count the number of compromised hosts
                num_compromised_this_episode = 0
                for _host_addr, host_vec_obj in nasim_base_env_ref.current_state.hosts: # type: ignore
                    if host_vec_obj.compromised: # The .compromised attribute of HostVector returns an int (0 or 1)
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
    attacker_decoy_hit_rate_val = 0.0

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
        attacker_decoy_hit_rate_val = 0.0  # Initialize with default value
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
    
    # Export the action details to a file
    if action_log_file is not None and detailed_action_log:
        # Create the directory if it does not exist
        os.makedirs(os.path.dirname(action_log_file), exist_ok=True)

        # Add metadata at the start of the file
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
        # Return the decoy metrics
        "attacker_total_attack_actions": total_attacker_attack_actions_all_episodes,
        "attacker_total_hits_on_decoys": total_attacker_hits_on_decoys_all_episodes,
        "attacker_decoy_hit_rate": attacker_decoy_hit_rate_val,
    }

def test_env(test_initial_defender: bool = False, test_initial_attacker: bool = False, 
             model_dir: Optional[str] = None, output_file: Optional[str] = None):
    """
    Cross-evaluation of the trained defender models against the trained attacker models.
    Each defender model (at the different checkpoints) is evaluated against each attacker model.

    Args:
        test_initial_defender: If True, only test the initial (frame 0) defender against all trained attackers
        test_initial_attacker: If True, only test the initial (frame 0) attacker against all trained defenders
    """
    if test_initial_defender and test_initial_attacker:
        raise ValueError("Cannot test both the initial defender and the initial attacker at the same time!")

    if test_initial_defender:
        print("Starting evaluation: RANDOM DEFENDER vs TRAINED ATTACKERS...")
    elif test_initial_attacker:
        print("Starting evaluation: TRAINED DEFENDERS vs RANDOM ATTACKER...")
    else:
        print("Starting cross-evaluation between the trained defender and attacker models...")
    global DEBUG
    DEBUG = False  # Disable debug to make the evaluation process easier to follow

    # Basic configuration
    seed = 1337
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Evaluation parameters
    scenario_to_eval = DEFAULT_SCENARIO
    num_episodes_per_match = 50  # Number of episodes for each defender vs attacker pair
    penalty_val = 40.0
    rmax_val = 10.0
    
    # Directory containing the models. Fall back to MODEL_BASE_DIR (+ P{p}_R{r}) when --model_dir
    # is not given, so the shipped best_models_PR layout also works.
    if model_dir:
        model_run_dir = model_dir
    else:
        _base = os.environ.get("MODEL_BASE_DIR", ".")
        model_run_dir = os.path.join(_base, f"P{penalty_val}_R{rmax_val}")
        if not os.path.isdir(model_run_dir):
            model_run_dir = _base  # base may already be the directory of checkpoints

    if not os.path.exists(model_run_dir):
        print(f"ERROR: Model directory not found: {model_run_dir}")
        return

    print(f"Searching for models in: {model_run_dir}")

    # Accept both training-style names (mappo_nasim_policy_frames_<N>.pth) and the
    # released best_models names (defender_<N>K_policy.pth / attacker_<N>K_policy.pth).
    import re as _re
    model_files = []
    for filename in os.listdir(model_run_dir):
        if not filename.endswith(".pth") or "critic" in filename:
            continue
        frames = None
        try:
            if filename.startswith("mappo_nasim_policy_frames_"):
                frames = int(filename.replace("mappo_nasim_policy_frames_", "").replace(".pth", ""))
            elif filename.endswith("_policy.pth"):
                m = _re.search(r"_(\d+)K_policy\.pth$", filename)
                if m:
                    frames = int(m.group(1)) * 1000
        except ValueError:
            frames = None
        if frames is not None and frames < 5000000:
            model_files.append({
                "filename": filename,
                "frames": frames,
                "path": os.path.join(model_run_dir, filename),
            })
        # Skip the final.pth file because the exact number of frames cannot be determined

    # Sort by the number of frames
    model_files.sort(key=lambda x: x["frames"])

    print(f"Found {len(model_files)} model files:")
    for model_info in model_files:
        frames_in_k = model_info["frames"] / 1000
        if frames_in_k >= 1000:
            frames_label = f"{frames_in_k/1000:.1f}M"
        else:
            frames_label = f"{frames_in_k:.0f}K"
        print(f"  - {model_info['filename']} ({frames_label} frames)")
    
    if len(model_files) == 0:
        print("ERROR: No model files found!")
        return

    # Create the evaluation environment
    def create_eval_env():
        # Operational Noise scenario: SSH alerts carry false positives (rate 1.0).
        # For the Clean Baseline scenario, set the ssh rate to 0.0.
        _service_fp_rates_eval = {"ssh": 1.0, "http": 0.0, "ftp": 0.0}
        
        raw_nasim_env = nasim.make_benchmark(
            scenario_to_eval,
            seed=0,
            fully_obs=False,
            flat_actions=True,
            flat_obs=False,
            penalty_defender_blocks_wrongly=penalty_val,
            r_max_penalty_time=rmax_val,
            service_fp_rates=_service_fp_rates_eval
        )
        
        torchrl_env_instance = NASimTorchRLEnv(raw_nasim_env, device=device)
        
        transformed_env = TransformedEnv(torchrl_env_instance)
        transformed_env.append_transform(RewardSum(
            in_keys=[("agents", "reward")],
            out_keys=[("agents", "episode_reward")]
        ))
        transformed_env.append_transform(ActionMask(
            action_key=("agents", "action"),
            mask_key=("agents", "action_mask")
        ))
        return transformed_env
    
    # Initialize the cross-evaluation results
    if test_initial_defender:
        # For the test-initial-defender case
        cross_eval_results = {
            "metadata": {
                "evaluation_timestamp": datetime.now().isoformat(),
                "evaluation_type": "random_defender_vs_trained_attackers",
                "scenario": scenario_to_eval,
                "num_episodes_per_match": num_episodes_per_match,
                "penalty_val": penalty_val,
                "rmax_val": rmax_val,
                "model_base_dir": model_run_dir,
                "total_attacker_models": len(model_files),
                "total_matches": len(model_files)  # Only 1 defender (initial) vs many attackers
            },
            "model_info": {
                "defender_model": {
                    "type": "random",
                    "frames": 0,
                    "frames_label": "0K (Random)",
                    "description": "Truly random defender policy (uniform selection from valid actions)"
                },
                "attacker_models": [
                    {
                        "index": i,
                        "filename": model["filename"],
                        "frames": model["frames"],
                        "frames_label": f"{model['frames']/1000000:.1f}M" if model["frames"] >= 1000000 else f"{model['frames']/1000:.0f}K"
                    }
                    for i, model in enumerate(model_files)
                ]
            },
            "evaluation_matrix": []
        }
    elif test_initial_attacker:
        # For the test-initial-attacker case
        cross_eval_results = {
            "metadata": {
                "evaluation_timestamp": datetime.now().isoformat(),
                "evaluation_type": "trained_defenders_vs_random_attacker",
                "scenario": scenario_to_eval,
                "num_episodes_per_match": num_episodes_per_match,
                "penalty_val": penalty_val,
                "rmax_val": rmax_val,
                "model_base_dir": model_run_dir,
                "total_defender_models": len(model_files),
                "total_matches": len(model_files)  # Many defenders vs 1 attacker (initial)
            },
            "model_info": {
                "defender_models": [
                    {
                        "index": i,
                        "filename": model["filename"],
                        "frames": model["frames"],
                        "frames_label": f"{model['frames']/1000000:.1f}M" if model["frames"] >= 1000000 else f"{model['frames']/1000:.0f}K"
                    }
                    for i, model in enumerate(model_files)
                ],
                "attacker_model": {
                    "type": "random",
                    "frames": 0,
                    "frames_label": "0K (Random)",
                    "description": "Truly random attacker policy (uniform selection from valid actions)"
                }
            },
            "evaluation_matrix": []
        }
    else:
        # For the regular cross-evaluation case
        cross_eval_results = {
            "metadata": {
                "evaluation_timestamp": datetime.now().isoformat(),
                "evaluation_type": "trained_defenders_vs_trained_attackers",
                "scenario": scenario_to_eval,
                "num_episodes_per_match": num_episodes_per_match,
                "penalty_val": penalty_val,
                "rmax_val": rmax_val,
                "model_base_dir": model_run_dir,
                "total_defender_models": len(model_files),
                "total_attacker_models": len(model_files),
                "total_matches": len(model_files) * len(model_files)
            },
            "model_info": {
                "defender_models": [
                    {
                        "index": i,
                        "filename": model["filename"],
                        "frames": model["frames"],
                        "frames_label": f"{model['frames']/1000000:.1f}M" if model["frames"] >= 1000000 else f"{model['frames']/1000:.0f}K"
                    }
                    for i, model in enumerate(model_files)
                ],
                "attacker_models": [
                    {
                        "index": i,
                        "filename": model["filename"],
                        "frames": model["frames"],
                        "frames_label": f"{model['frames']/1000000:.1f}M" if model["frames"] >= 1000000 else f"{model['frames']/1000:.0f}K"
                    }
                    for i, model in enumerate(model_files)
                ]
            },
            "evaluation_matrix": []
        }
    
    if test_initial_defender:
        print(f"\nStarting evaluation: INITIAL DEFENDER vs {len(model_files)} trained attackers")
        print(f"Total matches: {len(model_files)}")
        print(f"Each match: {num_episodes_per_match} episodes")
        print(f"Total episodes: {len(model_files) * num_episodes_per_match}")
    elif test_initial_attacker:
        print(f"\nStarting evaluation: {len(model_files)} trained defenders vs INITIAL ATTACKER")
        print(f"Total matches: {len(model_files)}")
        print(f"Each match: {num_episodes_per_match} episodes")
        print(f"Total episodes: {len(model_files) * num_episodes_per_match}")
    else:
        print(f"\nStarting cross-evaluation: {len(model_files)} defenders vs {len(model_files)} attackers")
        print(f"Total matches: {len(model_files) * len(model_files)}")
        print(f"Each match: {num_episodes_per_match} episodes")
        print(f"Total episodes: {len(model_files) * len(model_files) * num_episodes_per_match}")

    # Create the evaluation environment
    eval_env = create_eval_env()
    if hasattr(eval_env, "add_truncated_keys"):
        eval_env.add_truncated_keys()
    
    match_count = 0
    
    if test_initial_defender:
        # === TEST INITIAL DEFENDER VS TRAINED ATTACKERS ===
        total_matches = len(model_files)
        
        print(f"\n=== RANDOM DEFENDER vs TRAINED ATTACKERS ===")

        # Create a random defender policy (truly random)
        initial_defender_policy = RandomPolicy(device=device)
        print(f"✓ Created random defender policy")
        
        for att_idx, attacker_model in enumerate(model_files):
            match_count += 1
            
            att_frames_label = f"{attacker_model['frames']/1000000:.1f}M" if attacker_model['frames'] >= 1000000 else f"{attacker_model['frames']/1000:.0f}K"
            
            print(f"\n--- Match {match_count}/{total_matches}: Random Defender vs Attacker {att_frames_label} ---")
            
            # Load attacker policy
            attacker_policy = make_policy_network(eval_env, device=str(device))
            try:
                attacker_policy.load_state_dict(torch.load(attacker_model["path"], map_location=device))
                print(f"✓ Loaded attacker policy: {attacker_model['filename']}")
            except Exception as e:
                print(f"✗ Error loading attacker policy {attacker_model['filename']}: {e}")
                continue
            
            # Create the log file for this match
            log_filename = f"match_initial_def_vs_att{att_idx}_{att_frames_label}.json"
            action_log_file = os.path.join(model_run_dir, "initial_defender_eval_logs", log_filename)

            # Run the evaluation
            match_results = evaluate_policy(
                policy_network_defender=initial_defender_policy,
                policy_network_attacker=attacker_policy,
                eval_env=eval_env,
                num_episodes=num_episodes_per_match,
                device=device,
                action_log_file=action_log_file
            )
            
            # Append the result to the matrix
            match_result = {
                "match_id": match_count,
                "defender_model": {
                    "type": "random",
                    "frames": 0,
                    "frames_label": "0K (Random)"
                },
                "attacker_model_index": att_idx,
                "attacker_model": {
                    "filename": attacker_model["filename"],
                    "frames": attacker_model["frames"],
                    "frames_label": att_frames_label
                },
                "results": match_results,
                "action_log_file": action_log_file
            }
            
            cross_eval_results["evaluation_matrix"].append(match_result)
            
            # Print a brief result summary
            print(f"✓ Match completed:")
            print(f"  Defender win rate: {match_results.get('defender_win_rate', 0):.1f}%")
            print(f"  Avg defender reward: {match_results.get('avg_defender_reward', 0):.2f}")
            print(f"  Avg attacker reward: {match_results.get('avg_attacker_reward', 0):.2f}")
        
    elif test_initial_attacker:
        # === TEST TRAINED DEFENDERS VS INITIAL ATTACKER ===
        total_matches = len(model_files)
        
        print(f"\n=== TRAINED DEFENDERS vs RANDOM ATTACKER ===")
        
        # Create a random attacker policy (truly random)
        initial_attacker_policy = RandomPolicy(device=device)
        print(f"✓ Created random attacker policy")
        
        for def_idx, defender_model in enumerate(model_files):
            match_count += 1
            
            def_frames_label = f"{defender_model['frames']/1000000:.1f}M" if defender_model['frames'] >= 1000000 else f"{defender_model['frames']/1000:.0f}K"
            
            print(f"\n--- Match {match_count}/{total_matches}: Defender {def_frames_label} vs Random Attacker ---")
            
            # Reset seed to the same value for each defender model to ensure consistent random attacker behavior
            seed_everything(1337)
            print(f"✓ Reset seed to 1337 for consistent random attacker behavior")
            
            # Load defender policy
            defender_policy = make_policy_network(eval_env, device=str(device))
            try:
                defender_policy.load_state_dict(torch.load(defender_model["path"], map_location=device))
                print(f"✓ Loaded defender policy: {defender_model['filename']}")
            except Exception as e:
                print(f"✗ Error loading defender policy {defender_model['filename']}: {e}")
                continue
            
            # Create the log file for this match
            log_filename = f"match_def{def_idx}_{def_frames_label}_vs_initial_att.json"
            action_log_file = os.path.join(model_run_dir, "initial_attacker_eval_logs", log_filename)

            # Run the evaluation
            match_results = evaluate_policy(
                policy_network_defender=defender_policy,
                policy_network_attacker=initial_attacker_policy,
                eval_env=eval_env,
                num_episodes=num_episodes_per_match,
                device=device,
                action_log_file=action_log_file
            )
            
            # Append the result to the matrix
            match_result = {
                "match_id": match_count,
                "defender_model_index": def_idx,
                "defender_model": {
                    "filename": defender_model["filename"],
                    "frames": defender_model["frames"],
                    "frames_label": def_frames_label
                },
                "attacker_model": {
                    "type": "random",
                    "frames": 0,
                    "frames_label": "0K (Random)"
                },
                "results": match_results,
                "action_log_file": action_log_file
            }
            
            cross_eval_results["evaluation_matrix"].append(match_result)
            
            # Print a brief result summary
            print(f"✓ Match completed:")
            print(f"  Defender win rate: {match_results.get('defender_win_rate', 0):.1f}%")
            print(f"  Avg defender reward: {match_results.get('avg_defender_reward', 0):.2f}")
            print(f"  Avg attacker reward: {match_results.get('avg_attacker_reward', 0):.2f}")
        
    else:
        # === REGULAR CROSS-EVALUATION ===
        total_matches = len(model_files) * len(model_files)
        
        # Cross-evaluation: each defender vs each attacker
        for def_idx, defender_model in enumerate(model_files):
            print(f"\n=== DEFENDER MODEL {def_idx+1}/{len(model_files)}: {defender_model['filename']} ===")
            
            # Load defender policy
            defender_policy = make_policy_network(eval_env, device=str(device))
            try:
                defender_policy.load_state_dict(torch.load(defender_model["path"], map_location=device))
                print(f"✓ Loaded defender policy: {defender_model['filename']}")
            except Exception as e:
                print(f"✗ Error loading defender policy {defender_model['filename']}: {e}")
                continue
            
            for att_idx, attacker_model in enumerate(model_files):
                match_count += 1
                
                def_frames_label = f"{defender_model['frames']/1000000:.1f}M" if defender_model['frames'] >= 1000000 else f"{defender_model['frames']/1000:.0f}K"
                att_frames_label = f"{attacker_model['frames']/1000000:.1f}M" if attacker_model['frames'] >= 1000000 else f"{attacker_model['frames']/1000:.0f}K"
                
                print(f"\n--- Match {match_count}/{total_matches}: Defender {def_frames_label} vs Attacker {att_frames_label} ---")
                
                # Load attacker policy
                attacker_policy = make_policy_network(eval_env, device=str(device))
                try:
                    attacker_policy.load_state_dict(torch.load(attacker_model["path"], map_location=device))
                    print(f"✓ Loaded attacker policy: {attacker_model['filename']}")
                except Exception as e:
                    print(f"✗ Error loading attacker policy {attacker_model['filename']}: {e}")
                    continue
                
                # Create the log file for this match
                log_filename = f"match_def{def_idx}_att{att_idx}_{def_frames_label}v{att_frames_label}.json"
                action_log_file = os.path.join(model_run_dir, "cross_eval_logs", log_filename)

                # Run the evaluation
                match_results = evaluate_policy(
                    policy_network_defender=defender_policy,
                    policy_network_attacker=attacker_policy,
                    eval_env=eval_env,
                    num_episodes=num_episodes_per_match,
                    device=device,
                    action_log_file=action_log_file
                )
                
                # Append the result to the matrix
                match_result = {
                    "match_id": match_count,
                    "defender_model_index": def_idx,
                    "attacker_model_index": att_idx,
                    "defender_model": {
                        "filename": defender_model["filename"],
                        "frames": defender_model["frames"],
                        "frames_label": def_frames_label
                    },
                    "attacker_model": {
                        "filename": attacker_model["filename"],
                        "frames": attacker_model["frames"],
                        "frames_label": att_frames_label
                    },
                    "results": match_results,
                    "action_log_file": action_log_file
                }
                
                cross_eval_results["evaluation_matrix"].append(match_result)
                
                # Print a brief result summary
                print(f"✓ Match completed:")
                print(f"  Defender win rate: {match_results.get('defender_win_rate', 0):.1f}%")
                print(f"  Avg defender reward: {match_results.get('avg_defender_reward', 0):.2f}")
                print(f"  Avg attacker reward: {match_results.get('avg_attacker_reward', 0):.2f}")
    
    # Close the environment
    eval_env.close()

    # Save the results
    if output_file:
        results_file_path = output_file
    else:
        if test_initial_defender:
            results_file_path = os.path.join(model_run_dir, "initial_defender_evaluation_results.json")
        elif test_initial_attacker:
            results_file_path = os.path.join(model_run_dir, "initial_attacker_evaluation_results.json")
        else:
            results_file_path = os.path.join(model_run_dir, "cross_evaluation_results.json")
    
    os.makedirs(os.path.dirname(results_file_path), exist_ok=True)
    
    try:
        with open(results_file_path, 'w') as f:
            json.dump(cross_eval_results, f, indent=2)
        if test_initial_defender:
            print(f"\n✓ Initial defender evaluation results saved to: {results_file_path}")
        elif test_initial_attacker:
            print(f"\n✓ Initial attacker evaluation results saved to: {results_file_path}")
        else:
            print(f"\n✓ Cross-evaluation results saved to: {results_file_path}")
    except Exception as e:
        print(f"✗ Error saving results: {e}")
    
    # Print a summary of the results
    if test_initial_defender:
        print("\n=== INITIAL DEFENDER EVALUATION SUMMARY ===")
        print(f"Total matches completed: {len([r for r in cross_eval_results['evaluation_matrix'] if 'error' not in r])}/{total_matches}")
        print(f"Total episodes evaluated: {len([r for r in cross_eval_results['evaluation_matrix'] if 'error' not in r]) * num_episodes_per_match}")
        
        # Compute the average performance of the initial defender
        total_defender_rewards = []
        total_win_rates = []
        for result in cross_eval_results["evaluation_matrix"]:
            if "error" not in result and "results" in result:
                total_defender_rewards.append(result["results"].get("avg_defender_reward", 0))
                total_win_rates.append(result["results"].get("defender_win_rate", 0))
        
        if total_defender_rewards:
            avg_defender_reward = sum(total_defender_rewards) / len(total_defender_rewards)
            avg_win_rate = sum(total_win_rates) / len(total_win_rates)
            min_reward = min(total_defender_rewards)
            max_reward = max(total_defender_rewards)
            
            print(f"\nInitial Defender Performance Summary:")
            print(f"  Average Defender Reward: {avg_defender_reward:.2f}")
            print(f"  Average Win Rate: {avg_win_rate:.1f}%")
            print(f"  Worst Performance (Min Reward): {min_reward:.2f}")
            print(f"  Best Performance (Max Reward): {max_reward:.2f}")
            
            # Find the strongest attacker (the one that hurts the initial defender the most)
            worst_match = min(cross_eval_results["evaluation_matrix"],
                            key=lambda x: x["results"].get("avg_defender_reward", 0) if "results" in x else float('inf'))
            if "results" in worst_match:            print(f"  Strongest Attacker: {worst_match['attacker_model']['frames_label']} frames")
            print(f"    Defender reward against this attacker: {worst_match['results']['avg_defender_reward']:.2f}")
    elif test_initial_attacker:
        print("\n=== INITIAL ATTACKER EVALUATION SUMMARY ===")
        print(f"Total matches completed: {len([r for r in cross_eval_results['evaluation_matrix'] if 'error' not in r])}/{total_matches}")
        print(f"Total episodes evaluated: {len([r for r in cross_eval_results['evaluation_matrix'] if 'error' not in r]) * num_episodes_per_match}")
        
        # Compute the average performance of the defenders when facing the initial attacker
        total_defender_rewards = []
        total_attacker_rewards = []
        total_win_rates = []
        for result in cross_eval_results["evaluation_matrix"]:
            if "error" not in result and "results" in result:
                total_defender_rewards.append(result["results"].get("avg_defender_reward", 0))
                total_attacker_rewards.append(result["results"].get("avg_attacker_reward", 0))
                total_win_rates.append(result["results"].get("defender_win_rate", 0))
        
        if total_defender_rewards:
            avg_defender_reward = sum(total_defender_rewards) / len(total_defender_rewards)
            avg_attacker_reward = sum(total_attacker_rewards) / len(total_attacker_rewards)
            avg_win_rate = sum(total_win_rates) / len(total_win_rates)
            min_defender_reward = min(total_defender_rewards)
            max_defender_reward = max(total_defender_rewards)
            
            print(f"\nPerformance Against Initial Attacker Summary:")
            print(f"  Average Defender Reward: {avg_defender_reward:.2f}")
            print(f"  Average Attacker Reward: {avg_attacker_reward:.2f}")
            print(f"  Average Defender Win Rate: {avg_win_rate:.1f}%")
            print(f"  Worst Defender Performance: {min_defender_reward:.2f}")
            print(f"  Best Defender Performance: {max_defender_reward:.2f}")
            
            # Find the strongest defender (the one that beats the initial attacker the most)
            best_match = max(cross_eval_results["evaluation_matrix"],
                           key=lambda x: x["results"].get("avg_defender_reward", -float('inf')) if "results" in x else -float('inf'))
            if "results" in best_match:
                print(f"  Strongest Defender: {best_match['defender_model']['frames_label']} frames")
                print(f"    Defender reward: {best_match['results']['avg_defender_reward']:.2f}")
                print(f"    Win rate against initial attacker: {best_match['results']['defender_win_rate']:.1f}%")
            
            # Find the weakest defender
            worst_match = min(cross_eval_results["evaluation_matrix"],
                            key=lambda x: x["results"].get("avg_defender_reward", float('inf')) if "results" in x else float('inf'))
            if "results" in worst_match:
                print(f"  Weakest Defender: {worst_match['defender_model']['frames_label']} frames")
                print(f"    Defender reward: {worst_match['results']['avg_defender_reward']:.2f}")
                print(f"    Win rate against initial attacker: {worst_match['results']['defender_win_rate']:.1f}%")
    else:
        print("\n=== CROSS-EVALUATION SUMMARY ===")
        print(f"Total matches completed: {len([r for r in cross_eval_results['evaluation_matrix'] if 'error' not in r])}/{total_matches}")
        print(f"Total episodes evaluated: {len([r for r in cross_eval_results['evaluation_matrix'] if 'error' not in r]) * num_episodes_per_match}")
        
        # Compute the average defender win rate per defender model
        defender_avg_winrates = {}
        for result in cross_eval_results["evaluation_matrix"]:
            if "error" not in result and "results" in result:
                def_idx = result["defender_model_index"]
                winrate = result["results"].get("defender_win_rate", 0)
                if def_idx not in defender_avg_winrates:
                    defender_avg_winrates[def_idx] = []
                defender_avg_winrates[def_idx].append(winrate)
        
        print("\nAverage Defender Win Rates (across all attacker opponents):")
        for def_idx in sorted(defender_avg_winrates.keys()):
            avg_winrate = sum(defender_avg_winrates[def_idx]) / len(defender_avg_winrates[def_idx])
            model_info = cross_eval_results["model_info"]["defender_models"][def_idx]
            print(f"  {model_info['frames_label']} frames: {avg_winrate:.1f}%")
    
    print(f"\nDetailed results saved to: {results_file_path}")

# ============== MAIN SECTION FOR CROSS-EVALUATION ==============
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cross-evaluation of MAPPO defender and attacker models")
    parser.add_argument("--test_initial_defender", action="store_true",
                       help="Test initial (untrained) defender against all trained attackers")
    parser.add_argument("--test_initial_attacker", action="store_true",
                       help="Test all trained defenders against initial (untrained) attacker")
    parser.add_argument("--model_dir", type=str, default=os.environ.get("MODEL_BASE_DIR"),
                       help="Directory containing trained defender models (default: $MODEL_BASE_DIR)")
    parser.add_argument("--output_file", type=str,
                       help="Output file path for evaluation results")
    args = parser.parse_args()
    
    if args.test_initial_defender and args.test_initial_attacker:
        print("ERROR: Cannot test both initial defender and initial attacker at the same time!")
        print("Please choose only one option.")
        exit(1)
    
    if args.test_initial_defender:
        print("=== EVALUATION: INITIAL DEFENDER vs TRAINED ATTACKERS ===")
    elif args.test_initial_attacker:
        print("=== EVALUATION: TRAINED DEFENDERS vs INITIAL ATTACKER ===")
    else:
        print("=== CROSS-EVALUATION: TRAINED DEFENDERS vs TRAINED ATTACKERS ===")
    
    # Main configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Evaluation parameters
    num_episodes_per_match = 50  # Each defender-attacker pair is evaluated for 50 episodes
    scenario_name = "tiny-small"
    penalty_val = 40.0
    rmax_val = 10.0

    # Run the evaluation
    test_env(test_initial_defender=args.test_initial_defender,
             test_initial_attacker=args.test_initial_attacker,
             model_dir=args.model_dir,
             output_file=args.output_file)
    
    if args.test_initial_defender:
        print("=== INITIAL DEFENDER EVALUATION COMPLETED ===")
    elif args.test_initial_attacker:
        print("=== INITIAL ATTACKER EVALUATION COMPLETED ===")
    else:
        print("=== CROSS-EVALUATION COMPLETED ===")
