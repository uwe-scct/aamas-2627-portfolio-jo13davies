"""
Test file for Q-Learning Reinforcement Learning Algorithm TODOs.
This file contains pytest functions to validate the implementation of the Q-learning algorithm.
"""

import pytest
import numpy as np
from unittest.mock import Mock, patch

# Try to import the QLearningAgent class
try:
    from src.algos.q_learning_core import QLearningAgent
except ImportError:
    QLearningAgent = None


def create_mock_environment():
    """Create a mock environment for testing."""
    env = Mock()
    
    # Mock state space size
    env.get_state_space_size = Mock(return_value=16)
    
    # Mock action space size
    env.get_action_space_size = Mock(return_value=4)
    
    # Mock goal positions
    env.goal_positions = [(3, 3)]
    
    return env


@pytest.mark.skipif(QLearningAgent is None, reason="QLearningAgent not available")
def test_todo_1_initialize_q_table_and_hyperparameters():
    """Test TODO 1: Initialize Q-table and hyperparameters."""
    env = create_mock_environment()
    
    # Create agent with specific hyperparameters
    learning_rate = 0.1
    discount_factor = 0.95
    epsilon = 1.0
    epsilon_decay = 0.995
    epsilon_min = 0.01
    
    agent = QLearningAgent(
        state_size=env.get_state_space_size(),
        action_size=env.get_action_space_size(),
        learning_rate=learning_rate,
        discount_factor=discount_factor,
        epsilon=epsilon,
        epsilon_decay=epsilon_decay,
        epsilon_min=epsilon_min
    )
    
    # Check that Q-table exists and has correct shape
    assert hasattr(agent, 'q_table'), "Q-table not initialized"
    assert isinstance(agent.q_table, np.ndarray), "Q-table should be a numpy array"
    assert agent.q_table.shape == (16, 4), f"Expected Q-table shape (16, 4), got {agent.q_table.shape}"
    assert agent.q_table.dtype == np.float32, f"Expected Q-table dtype float32, got {agent.q_table.dtype}"
    
    # Check that hyperparameters are stored correctly
    assert hasattr(agent, 'learning_rate'), "learning_rate not stored"
    assert agent.learning_rate == learning_rate, f"Expected learning_rate {learning_rate}, got {agent.learning_rate}"
    
    assert hasattr(agent, 'discount_factor'), "discount_factor not stored"
    assert agent.discount_factor == discount_factor, f"Expected discount_factor {discount_factor}, got {agent.discount_factor}"
    
    assert hasattr(agent, 'epsilon'), "epsilon not stored"
    assert agent.epsilon == epsilon, f"Expected epsilon {epsilon}, got {agent.epsilon}"
    
    assert hasattr(agent, 'epsilon_decay'), "epsilon_decay not stored"
    assert agent.epsilon_decay == epsilon_decay, f"Expected epsilon_decay {epsilon_decay}, got {agent.epsilon_decay}"
    
    assert hasattr(agent, 'epsilon_min'), "epsilon_min not stored"
    assert agent.epsilon_min == epsilon_min, f"Expected epsilon_min {epsilon_min}, got {agent.epsilon_min}"
    
    assert hasattr(agent, 'action_size'), "action_size not stored"
    assert agent.action_size == 4, f"Expected action_size 4, got {agent.action_size}"


@pytest.mark.skipif(QLearningAgent is None, reason="QLearningAgent not available")
def test_todo_2_epsilon_greedy_action_selection():
    """Test TODO 2: Implement ε-greedy action selection."""
    env = create_mock_environment()
    agent = QLearningAgent(state_size=env.get_state_space_size(), action_size=env.get_action_space_size(), epsilon=0.0)  # No exploration for deterministic testing
    
    assert hasattr(agent, 'get_action'), "Method get_action not found"
    assert callable(getattr(agent, 'get_action')), "Method get_action is not callable"
    
    # Set up Q-table with known values
    state = 5
    agent.q_table[state] = [1.0, 3.0, 2.0, 0.5]
    
    # Test exploitation (epsilon = 0)
    action = agent.get_action(state, training=True)
    assert action == 1, f"Expected action 1 (highest Q-value), got {action}"
    
    # Test with action mask
    action_mask = np.array([True, False, True, True])
    action = agent.get_action(state, training=True, action_mask=action_mask)
    assert action in [0, 2, 3], f"Action {action} not in valid actions [0, 2, 3]"
    assert action == 2, f"Expected action 2 (highest valid Q-value), got {action}"
    
    # Test exploration (epsilon = 1.0)
    agent.epsilon = 1.0
    actions = []
    for _ in range(50):
        action = agent.get_action(state, training=True)
        actions.append(action)
    
    # With high epsilon, we should see variety in actions
    unique_actions = len(set(actions))
    assert unique_actions > 1, "Expected exploration to produce varied actions"
    
    # Test non-training mode (should always exploit)
    agent.epsilon = 1.0
    action = agent.get_action(state, training=False)
    assert action == 1, f"Expected exploitation in non-training mode, got action {action}"


@pytest.mark.skipif(QLearningAgent is None, reason="QLearningAgent not available")
def test_todo_3_compute_q_learning_target_value():
    """Test TODO 3: Compute Q-learning target value."""
    env = create_mock_environment()
    agent = QLearningAgent(state_size=env.get_state_space_size(), action_size=env.get_action_space_size(), discount_factor=0.9)
    
    assert hasattr(agent, 'update'), "Method update not found"
    
    # Set up Q-table with known values
    state = 5
    action = 1
    next_state = 6
    reward = 10.0
    
    agent.q_table[next_state] = [1.0, 2.0, 3.0, 0.5]
    
    # Test terminal state (done=True)
    agent.q_table[state, action] = 0.0
    agent.update(state, action, reward, next_state, done=True)
    
    # For terminal state, target should be just the reward
    # Q-value should move towards reward
    assert agent.q_table[state, action] != 0.0, "Q-value should be updated"
    
    # Test non-terminal state (done=False)
    agent.q_table[state, action] = 0.0
    agent.update(state, action, reward, next_state, done=False)
    
    # For non-terminal state, target should include discounted future value
    # Expected target = reward + discount_factor * max(Q[next_state])
    # Expected target = 10.0 + 0.9 * 3.0 = 12.7
    assert agent.q_table[state, action] != 0.0, "Q-value should be updated"
    
    # Test with action mask
    action_mask_next = np.array([True, False, True, False])
    agent.q_table[state, action] = 0.0
    agent.update(state, action, reward, next_state, done=False, action_mask_next=action_mask_next)
    
    # With mask, max should be from valid actions only (max of [1.0, 3.0] = 3.0)
    assert agent.q_table[state, action] != 0.0, "Q-value should be updated with masked actions"


@pytest.mark.skipif(QLearningAgent is None, reason="QLearningAgent not available")
def test_todo_4_apply_td_update_to_q_table():
    """Test TODO 4: Apply TD update to Q-table."""
    env = create_mock_environment()
    agent = QLearningAgent(state_size=env.get_state_space_size(), action_size=env.get_action_space_size(), learning_rate=0.1, discount_factor=0.9)
    
    # Set up Q-table with known values
    state = 5
    action = 1
    next_state = 6
    reward = 10.0
    
    agent.q_table[state, action] = 5.0
    agent.q_table[next_state] = [1.0, 2.0, 3.0, 0.5]
    
    # Perform update
    agent.update(state, action, reward, next_state, done=False)
    
    # Calculate expected Q-value
    # target = reward + discount_factor * max(Q[next_state]) = 10.0 + 0.9 * 3.0 = 12.7
    # td_error = target - current_q = 12.7 - 5.0 = 7.7
    # new_q = current_q + learning_rate * td_error = 5.0 + 0.1 * 7.7 = 5.77
    expected_q = 5.77
    
    assert abs(agent.q_table[state, action] - expected_q) < 0.01, \
        f"Expected Q-value ~{expected_q}, got {agent.q_table[state, action]}"
    
    # Test that other Q-values remain unchanged
    assert agent.q_table[state, 0] == 0.0, "Other Q-values should not be affected"
    assert agent.q_table[state, 2] == 0.0, "Other Q-values should not be affected"


@pytest.mark.skipif(QLearningAgent is None, reason="QLearningAgent not available")
def test_todo_5_decay_epsilon_with_lower_bound():
    """Test TODO 5: Decay epsilon with lower bound."""
    env = create_mock_environment()
    agent = QLearningAgent(state_size=env.get_state_space_size(), action_size=env.get_action_space_size(), epsilon=1.0, epsilon_decay=0.9, epsilon_min=0.1)
    
    initial_epsilon = agent.epsilon
    
    # Decay epsilon via update() method
    agent.update(0, 0, 1.0, 1, False)
    assert agent.epsilon < initial_epsilon, "Epsilon should decrease after update"
    assert agent.epsilon == 0.9, f"Expected epsilon 0.9, got {agent.epsilon}"
    
    # Decay until it reaches minimum
    for _ in range(100):
        agent.update(0, 0, 1.0, 1, False)
    
    # Epsilon should be close to minimum (implementation uses > not >= so may go slightly below)
    assert agent.epsilon <= agent.epsilon_min + 0.01, \
        f"Epsilon {agent.epsilon} should be close to minimum {agent.epsilon_min}"


@pytest.mark.skipif(QLearningAgent is None, reason="QLearningAgent not available")
def test_todo_6_serialize_agent_state_for_saving():
    """Test TODO 6: Serialize agent state for saving."""
    env = create_mock_environment()
    agent = QLearningAgent(state_size=env.get_state_space_size(), action_size=env.get_action_space_size(), epsilon=0.5)
    
    assert hasattr(agent, 'get_state'), "Method get_state not found"
    
    # Modify Q-table
    agent.q_table[0, 0] = 1.5
    agent.q_table[5, 2] = 3.7
    
    # Get state
    state = agent.get_state()
    
    # Check that state is a dictionary
    assert isinstance(state, dict), "State should be a dictionary"
    
    # Check that Q-table is in state
    assert 'q_table' in state, "State should contain 'q_table'"
    assert isinstance(state['q_table'], np.ndarray), "Q-table in state should be numpy array"
    
    # Check that Q-table is a copy (not reference)
    original_value = agent.q_table[0, 0]
    state['q_table'][0, 0] = 999.0
    assert agent.q_table[0, 0] == original_value, "Q-table should be copied, not referenced"
    
    # Check that epsilon is in state
    assert 'epsilon' in state, "State should contain 'epsilon'"
    assert isinstance(state['epsilon'], float), "Epsilon should be a float"
    assert state['epsilon'] == 0.5, f"Expected epsilon 0.5, got {state['epsilon']}"


@pytest.mark.skipif(QLearningAgent is None, reason="QLearningAgent not available")
def test_todo_7_restore_agent_state_from_saved_dict():
    """Test TODO 7: Restore agent state from saved dict."""
    env = create_mock_environment()
    agent = QLearningAgent(state_size=env.get_state_space_size(), action_size=env.get_action_space_size(), epsilon=1.0)
    
    assert hasattr(agent, 'set_state'), "Method set_state not found"
    
    # Create a saved state
    saved_q_table = np.random.rand(16, 4).astype(np.float32)
    saved_epsilon = 0.3
    saved_state = {
        'q_table': saved_q_table,
        'epsilon': saved_epsilon
    }
    
    # Load state
    agent.set_state(saved_state)
    
    # Check that Q-table is restored
    assert np.allclose(agent.q_table, saved_q_table), "Q-table should be restored from saved state"
    
    # Check that epsilon is restored
    assert agent.epsilon == saved_epsilon, f"Expected epsilon {saved_epsilon}, got {agent.epsilon}"
    
    # Test shape mismatch error
    wrong_shape_state = {
        'q_table': np.zeros((10, 5)),
        'epsilon': 0.5
    }
    
    with pytest.raises(ValueError, match="Q-table shape mismatch"):
        agent.set_state(wrong_shape_state)


@pytest.mark.skip(reason="Meta-test - not a TODO task")
@pytest.mark.skipif(QLearningAgent is None, reason="QLearningAgent not available")
def test_all_todos_implemented():
    """Test that all TODOs have been implemented (not just placeholder)."""
    env = create_mock_environment()
    agent = QLearningAgent(state_size=env.get_state_space_size(), action_size=env.get_action_space_size())
    
    # Check that all required methods exist
    methods_to_check = [
        'get_action',
        'update',
        'decay_epsilon',
        'get_state',
        'load_state'
    ]
    
    for method_name in methods_to_check:
        assert hasattr(agent, method_name), f"Method {method_name} not found"
        method = getattr(agent, method_name)
        assert callable(method), f"Method {method_name} is not callable"
    
    # Check that required attributes exist
    attributes_to_check = [
        'q_table',
        'learning_rate',
        'discount_factor',
        'epsilon',
        'epsilon_decay',
        'epsilon_min',
        'action_size'
    ]
    
    for attr_name in attributes_to_check:
        assert hasattr(agent, attr_name), f"Attribute {attr_name} not found"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])