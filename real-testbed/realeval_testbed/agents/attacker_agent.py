# agents/attacker_agent.py
import numpy as np
from utils.component_logger import ComponentLogger

class AttackerAgent:
    def __init__(self, nasim_action_space): # Action space of KVMHookAttackerEnv
        self.action_space = nasim_action_space
        self.logger = ComponentLogger.get_attacker_logger()
        self.noop_action_index = -1
        # Create dedicated random number generator for this attacker agent
        self.rng = np.random.RandomState()
        # Track RNG usage for debugging
        self.rng_call_count = 0
        
        if hasattr(self.action_space, 'actions'):
            for i, act_obj in enumerate(self.action_space.actions):
                # Compare the class name because the object may not be type(NoOpAttacker)
                if type(act_obj).__name__ == "NoOpAttacker":
                    self.noop_action_index = i
                    break
    
    def set_seed(self, seed: int):
        """Set seed for the attacker agent's random number generator."""
        self.rng.seed(seed)
        self.rng_call_count = 0  # Reset RNG call count when seed is set
        self.logger.info(f"Attacker agent RNG seed set to: {seed}")
    
    def get_rng_debug_info(self):
        """Get current RNG debug information."""
        return {
            "rng_call_count": self.rng_call_count,
            "current_rng_position": self.rng_call_count
        }

    def choose_action_index(self, observation: np.ndarray, action_mask: np.ndarray) -> int:
        # Get valid actions
        valid_action_indices = np.where(action_mask)[0]
        
        if len(valid_action_indices) > 0:
            # Increment RNG call count before using RNG
            self.rng_call_count += 1
            
            # Select random action using dedicated RNG
            chosen_action_idx = self.rng.choice(valid_action_indices)
            action_obj = self.action_space.get_action(chosen_action_idx)
            
            # Log detailed information in the requested format
            attacker_debug_info = {
                "attacker_valid_actions": valid_action_indices.tolist(),
                "attacker_rng_debug": {
                    "rng_call_count": self.rng_call_count,
                    "current_rng_position": self.rng_call_count
                }
            }
            
            self.logger.info(f"Attacker action selection:")
            self.logger.info(f'"attacker_valid_actions": {valid_action_indices.tolist()}')
            self.logger.info(f'"attacker_rng_debug": {{"rng_call_count": {self.rng_call_count}, "current_rng_position": {self.rng_call_count}}}')
            self.logger.info(f"SELECTED ACTION: {chosen_action_idx} ({type(action_obj).__name__})")
            
            return chosen_action_idx

        self.logger.warning("No valid action available! Choosing NoOp.")
        return self.noop_action_index if self.noop_action_index != -1 else 0
