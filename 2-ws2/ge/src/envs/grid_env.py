from typing import Tuple
import numpy as np
from aamaslib.ge.base_env import BaseGridEnvironment, Action, Observation, Info



class GridEnvironment(BaseGridEnvironment):
    """
    Concrete grid environment implementation with slip dynamics.
    
    This class extends BaseGridEnvironment to add stochastic movement
    based on the slip probability of the current cell. It demonstrates
    how to create specific environment behaviours whilst maintaining
    the clean separation of concerns.
    
    Features:
    - Slip-based stochastic actions
    - Cell-specific movement probabilities
    - Maintains all base functionality
    """
    
    def step(self, action: Action) -> Tuple[Observation, float, bool, bool, Info]:
        """
        Execute environment step with slip dynamics.
        
        The agent may slip and perform a random action instead of the intended
        one, based on the slip probability of their current cell.
        
        Args:
            action: Intended action index
            
        Returns:
            Tuple of (observation, reward, terminated, truncated, info)
        """
        # Get current cell and its slip probability
        current_symbol = self.grid[self.agent_pos[1]][self.agent_pos[0]]
        slip_prob = self.get_slip_probability(current_symbol)
        
        # Apply stochastic dynamics (agent slipping)
        if np.random.random() < slip_prob:
            action = np.random.randint(len(self.ACTION_DELTAS))
        
        # Delegate to base implementation for actual movement
        return super().step(action)