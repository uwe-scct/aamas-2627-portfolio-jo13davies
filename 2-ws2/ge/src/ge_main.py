"""
Q-Learning Training Script
====

This script demonstrates how to train a Q-learning agent in the grid environment
using the unified agent framework.

"""

import numpy as np
import pickle
from envs.grid_env import GridEnvironment
from aamaslib.ge.agent import Agent
from algos.q_learning_core import QLearningAgent
from algos.a_star_core import AStarAgent  # Placeholder for A* agent
from aamaslib.ge.algos_ge import RandomAgent  # Simple random action agent    
from aamaslib.ge.render_ge import visualise_single_agent, visualise_multiple_agents


def evaluate_agents(agents, environment: GridEnvironment, 
                   episodes: int = 1, 
                   max_steps: int = 200) -> dict:
    """
    Evaluation function for agent(s) - RL or search algorithms.
    
    Evaluates agent(s) and returns detailed trajectories/actions for analysis.
    
    
    Args:
        agents: dict of agents such as {"AgentName": agent_object} 
        environment (GridEnvironment): Environment for evaluation
        episodes (int): Number of episodes to run per agent
        max_steps (int): Maximum steps per episode
    
    Returns:
        dict: Comprehensive evaluation results containing:
            - trajectories: Full state/action/reward sequences per agent per episode
            - statistics: Performance metrics (returns, steps, success rates)
            - agent_names: Names/identifiers for each agent
    
    Example Usage:
        
        agents_dict = {"Q-Learning": q_agent, "A*": astar_agent}
        results = evaluate_agents(agents_dict, env, episodes=10)
    """
    
    # Normalise agents input to dictionary format
    
    
    print(f"Evaluating {len(agents)} agent(s) over {episodes} episode(s)...")
    
    results = {}
    
    for agent_name, agent in agents.items():
        print(f"\nEvaluating {agent_name}...")
        
        agent_trajectories = []
        episode_returns = []
        episode_steps = []
        success_episodes = []
        
        for episode in range(episodes):
            # Reset environment
            state_obs, info = environment.reset()
            done = False
            step_count = 0
            episode_return = 0.0
            
            # Track full trajectory
            trajectory = {
                'states': [state_obs["position"]],
                'actions': [],
                'rewards': [],
                'observations': [state_obs],
                'infos': [info]
            }
            
            while not done and step_count < max_steps:
                # Get current state for agent
                current_state = agent.preprocess_observation(state_obs, environment)
                action_mask = info.get("action_mask", None)
                
                # Agent selects action (evaluation mode - no exploration)
                action = agent.get_action(current_state, training=False, action_mask=action_mask)
                
                # Execute action
                next_obs, reward, terminated, truncated, info = environment.step(action)
                done = terminated or truncated
                
                # Record step in trajectory
                trajectory['actions'].append(action)
                trajectory['rewards'].append(reward)
                trajectory['observations'].append(next_obs)
                trajectory['infos'].append(info)
                trajectory['states'].append(next_obs["position"])
                
                # Update episode stats
                state_obs = next_obs
                episode_return += reward
                step_count += 1
            
            # Store episode results
            agent_trajectories.append(trajectory)
            episode_returns.append(episode_return)
            episode_steps.append(step_count)
            success_episodes.append(state_obs["position"] in environment.goal_positions)
        
        # Calculate agent statistics
        agent_stats = {
            'mean_return': np.mean(episode_returns),
            'std_return': np.std(episode_returns),
            'mean_steps': np.mean(episode_steps),
            'std_steps': np.std(episode_steps),
            'success_rate': np.mean(success_episodes),
            'episode_returns': episode_returns,
            'episode_steps': episode_steps,
            'success_episodes': success_episodes
        }
        
        # Store results
        results[agent_name] ={'trajectory': agent_trajectories,
        'statistics' : agent_stats}
        
        print(f"  {agent_name}: {agent_stats['mean_return']:.2f}±{agent_stats['std_return']:.2f} return, "
              f"{agent_stats['mean_steps']:.1f}±{agent_stats['std_steps']:.1f} steps, "
              f"{agent_stats['success_rate']:.1%} success")
    
    return results


def main():
        
        # Trained agent file path
        model_path = "q_policy.pkl"
        env = GridEnvironment("config/environment.yaml")
        # Create Q-learning algorithm with environment-appropriate dimensions
        q_learning_algorithm = QLearningAgent(
            state_size=env.get_observation_space_size(),
            action_size=env.get_action_space_size()
        )
        
        # Wrap in unified agent interface
        ql_agent = Agent(q_learning_algorithm)
        
        # Load trained policy parameters
        # with open(model_path, "rb") as file:
        #     saved_state = pickle.load(file)
        #     ql_agent.set_state(saved_state)
        
        rnd_agent = Agent(RandomAgent(env.get_action_space_size(), seed=42))
        
        as_agent = Agent(AStarAgent(env, heuristic='manhattan'))  # Placeholder for A* agent

        agents = {
            # "Q-Learning": ql_agent,
            # "Random": rnd_agent,
            "A_star": as_agent  
        }

        results = evaluate_agents(agents, env, episodes=10)
        
        # Visualise results for each agent
        
        # visualise_single_agent(env, "A*",results["A*"], output_dir="visualisations/Astar",
        #                         create_gif=True,
        #                         create_stats=True,
        #                         create_summary=True)

        visualise_multiple_agents(env, results, output_dir="visualisations",
                                   create_individual_gifs=True,
                                   create_individual_stats=False,
                                   create_combined_stats=True,
                                   create_individual_summaries=True)
        


if __name__ == "__main__":
    main()
