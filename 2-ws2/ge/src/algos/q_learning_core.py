"""
Q-Learning Reinforcement Learning Algorithm
====

This module implements the Q-learning algorithm. It is a model-free reinforcement learning
method that learns the optimal action-value function Q*(s,a) through temporal difference
learning. Q-learning is an off-policy algorithm that can learn the optimal policy
regardless of the policy being followed during training.

Algorithm Overview:
Q-learning updates the Q-table using the Bellman equation:
Q(s,a) ← Q(s,a) + α[r + γ max Q(s',a') - Q(s,a)]

Where:
- α (alpha): Learning rate controlling update step size
- γ (gamma): Discount factor for future rewards
- ε (epsilon): Exploration rate for ε-greedy action selection

"""

import numpy as np
from aamaslib.ge.base_algo import BaseAlgo


class QLearningAgent(BaseAlgo):
    """
    Q-learning reinforcement learning agent implementation.
    
    This class implements the classic Q-learning algorithm using a tabular
    representation of the Q-function. The agent learns through interaction
    with the environment, updating Q-values based on observed rewards and
    using ε-greedy exploration to balance exploration and exploitation.
    
    Attributes:
    q_table (np.ndarray): Q-value table of shape (state_size, action_size)
    learning_rate (float): Step size for Q-value updates (α)
    discount_factor (float): Discount factor for future rewards (γ)
    epsilon (float): Current exploration rate for ε-greedy policy
    epsilon_decay (float): Decay rate for exploration
    epsilon_min (float): Minimum exploration rate
    action_size (int): Number of possible actions
    
    """
    
    def __init__(self, state_size, action_size, learning_rate: float = 0.1, discount_factor: float = 0.99,
    epsilon: float = 0.1, epsilon_decay: float = 0.995,
    epsilon_min: float = 0.01):
        """
        Initialise the Q-learning agent with specified parameters.
        
        Args:
        state_size (int): Number of possible states in the environment
        action_size (int): Number of possible actions
        learning_rate (float): Learning rate α for Q-value updates
        Controls how much new information overrides old
        discount_factor (float): Discount factor γ for future rewards
        Determines importance of future vs immediate rewards
        epsilon (float): Initial exploration rate for ε-greedy policy
        Probability of taking random action vs greedy action
        epsilon_decay (float): Decay rate for epsilon after each update
        Gradually reduces exploration over time
        epsilon_min (float): Minimum value for epsilon
        Ensures some exploration is always maintained
        
        """
        
        # TODO 1: Initialise Q-table and hyperparameters 
        pass

    def get_action(self, state: int, training: bool = True, action_mask=None) -> int:
        """
        Select an action using ε-greedy policy.
        
        The ε-greedy policy balances exploration and exploitation:
        - With probability ε: select random action (exploration)
        - With probability 1-ε: select action with highest Q-value (exploitation)
        
        During inference (training=False), the agent acts greedily to demonstrate
        its learned policy without exploration.
        
        Args:
        state (int): Current state index
        training (bool): Whether agent is in training mode
        - True: Use ε-greedy exploration
        - False: Use greedy policy (no exploration)
        action_mask (np.ndarray, optional): Boolean array indicating valid actions.
        
        Returns:
        int: Selected action index
        
        """
        # TODO 2: Implement ε-greedy action selection with action masking 
        pass
    
    

    def update(self, state: int, action: int, reward: float, 
    next_state: int, done: bool, action_mask_next=None) -> None:
        """
        Update Q-value using the Q-learning update rule.
        
        This method implements the core Q-learning update:
        Q(s,a) ← Q(s,a) + α[r + γ max Q(s',a') - Q(s,a)]
        
        The update combines:
        1. Current Q-value estimate Q(s,a)
        2. Observed reward r
        3. Discounted maximum future value γ max Q(s',a')
        4. Learning rate α to control update magnitude
        
        Args:
        state (int): Previous state index
        action (int): Action taken in previous state
        reward (float): Reward received for the transition
        next_state (int): New state index after taking action
        done (bool): Whether the episode has terminated
        If True, there are no future rewards to consider
        action_mask_next (np.ndarray, optional): Valid actions in next state    
        
        """
        # TODO 3: Compute Q-learning target value 
        pass
    
        # TODO 4: Apply TD update to Q-table (
        pass
    
        # TODO 5: Decay epsilon with lower bound 
        pass

    def get_state(self) -> dict:
        """
        Retrieve the current state of the Q-learning agent for serialisation.
        
        This method packages the agent's learned parameters and current state
        into a dictionary that can be saved to disk and later restored.
        
        Returns:
        dict: Dictionary containing:
        - 'q_table': Copy of the current Q-value table
        - 'epsilon': Current exploration rate
        
        """
        # TODO 6: Serialise agent state for saving 
        pass

    def set_state(self, state: dict) -> None:
        """
        Restore the agent's state from a serialised representation.
        
        This method allows loading a previously trained Q-learning agent
        from saved parameters. 
        
        Args:
        state (dict): Dictionary containing agent state with keys:
        - 'q_table': Q-value table to restore
        - 'epsilon': Exploration rate to restore
        
        Raises:
        KeyError: If required keys are missing from state dictionary
        ValueError: If Q-table dimensions don't match current agent configuration
        
        """
        # TODO 7: Restore agent state from saved dict 
        pass
    
    def preprocess_observation(self, state_obs, env):
        return env.position_to_state(state_obs["position"])