"""
Reinforcement Learning Training Script
====

This script demonstrates how to train a RL agent in the grid environment
using the unified agent framework.

"""

import numpy as np
import pickle
from envs.grid_env import GridEnvironment
from aamaslib.ge.agent import Agent
from algos.q_learning_core import QLearningAgent
from aamaslib.ge.plot_rl import plot_rewards, plot_smoothed_rewards, plot_trained_policy

def train_agent(agent: Agent, 
                environment: GridEnvironment,
                episodes: int = 5000,
                report_interval: int = 50) -> dict:
    """
    Training function for agent algorithms in the grid environment.
    
    This function implements a complete training pipeline that works with any agent that follows the unified Agent interface:
    
    Args:
    agent (Agent): Agent instance to train (any algorithm)
    environment (GridEnvironment): Environment for training
    episodes (int): Number of training episodes to run
    report_interval (int): Frequency of progress reports (in episodes)
    
    Returns:
    dict: Training statistics containing:
    - episode_returns: List of returns per episode
    - episode_steps: List of steps per episode
    - success_episodes: List of boolean success indicators
    - training_time: Total training time
    
    Training Process:
    Each episode consists of:
    1. Environment reset to initial state
    2. Action selection using agent's policy
    3. Environment step and reward observation
    4. Agent update (if applicable)
    5. Repeat until episode termination
    """
    import time
    
    print(f"Starting generic agent training for {episodes} episodes...")
    print(f"Agent type: {type(agent).__name__}")
    print(f"Environment: {environment.w}x{environment.h} grid")
    print(f"Progress will be reported every {report_interval} episodes")
    
    # Initialize training statistics
    episode_returns = []
    episode_steps = []
    success_episodes = []
    start_time = time.time()
    
    # Training loop
    for episode in range(episodes):
        # Reset environment for new episode
        state_observation, info = environment.reset()
        action_mask = info.get("action_mask", None)
        done = False
        episode_return = 0.0
        step_count = 0
        
        # TODO 9: From observation to action
        
        current_state = environment.position_to_state(state_observation["position"])
        
        # Run episode until termination
        while not done:
            # Select action using agent's policy (training mode)
            action = agent.get_action(current_state, training=True, action_mask=action_mask)
            
            # Execute action in environment
            next_state_observation, reward, terminated, truncated, info = environment.step(action)
            done = terminated or truncated
            next_state = environment.position_to_state(next_state_observation["position"])
            action_mask_next = info.get("action_mask", None)
            
            # TODO 10: Update from transition and advance loop state
            
            if hasattr(agent, 'update'):
                agent.update(current_state, action, reward, next_state, done, 
                           action_mask_next=action_mask_next)
            
            # Update episode statistics
            state_observation = next_state_observation
            episode_return += reward
            action_mask = action_mask_next
            step_count += 1
            current_state = next_state
        
        # Record episode statistics
        episode_returns.append(episode_return)
        episode_steps.append(step_count)
        success_episodes.append(state_observation["position"] in environment.goal_positions)
        
        # Report training progress periodically
        if (episode + 1) % report_interval == 0:
            recent_returns = episode_returns[-report_interval:]
            avg_return = np.mean(recent_returns)
            success_rate = np.mean(success_episodes[-report_interval:])
            
            # Try to get exploration parameter if available
            exploration_param = ""
            if hasattr(agent.get_state(), 'epsilon'):
                exploration_param = f", ε = {agent.get_state['epsilon']:.3f}"
            
            
            print(f"Episode {episode + 1:4d}: Avg Return = {avg_return:6.2f}, "
                  f"Success Rate = {success_rate:.1%}, Steps = {step_count:3d}{exploration_param}")
    
    training_time = time.time() - start_time
    print(f"\nTraining completed after {episodes} episodes in {training_time:.1f}s")
    
    # Return comprehensive training statistics
    return {
        'episode_returns': episode_returns,
        'episode_steps': episode_steps,
        'success_episodes': success_episodes,
        'training_time': training_time,
        'mean_return': np.mean(episode_returns),
        'final_success_rate': np.mean(success_episodes[-100:]) if len(success_episodes) >= 100 else np.mean(success_episodes)
    }

def main():
    print("Generic Agent Training Script")
    print("=" * 50)
    
    # Example 1: Train Q-learning agent using generic function
    env = GridEnvironment("config/environment.yaml")
    q_algo = QLearningAgent(env.get_observation_space_size(), env.get_action_space_size())
    q_agent = Agent(q_algo)
    
    print("Training Q-learning agent...")
    q_results = train_agent(q_agent, env, episodes=10000, report_interval=50)
    
    # Where to save the trained model
    policy_filename = "q_policy.pkl"

    # Save trained model
    with open(policy_filename, "wb") as f:
        pickle.dump(q_agent.get_state(), f)
    print(f"Trained Q-learning model saved to '{policy_filename}'")


    # Plot learning curves
    plot_rewards(q_results['episode_returns'], "Q-Learning Training Progress")
    plot_smoothed_rewards(q_results['episode_returns'], window=100)
    

    # Show learned policy
    plot_trained_policy(env, q_agent, title="Q-Learning Policy")



if __name__ == "__main__":
    main()