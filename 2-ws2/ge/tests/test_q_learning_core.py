import pytest
import numpy as np
from unittest.mock import Mock, patch
from src.algos.q_learning_core import QLearningAgent
from src.rl_training import train_agent


class TestQLearningAgent:
    """Test suite for the QLearningAgent class."""

    @pytest.fixture
    def q_agent(self):
        return QLearningAgent(state_size=10, action_size=4)

    def test_initialization(self):
        agent = QLearningAgent(
            state_size=5,
            action_size=3,
            learning_rate=0.5,
            discount_factor=0.8,
            epsilon=0.3,
            epsilon_decay=0.9,
            epsilon_min=0.05
        )

        assert agent.q_table.shape == (5, 3)
        assert np.all(agent.q_table == 0)
        assert agent.learning_rate == 0.5
        assert agent.discount_factor == 0.8
        assert agent.epsilon == 0.3
        assert agent.epsilon_decay == 0.9
        assert agent.epsilon_min == 0.05
        assert agent.action_size == 3

    def test_get_action_training_explore(self, q_agent):
        q_agent.epsilon = 1.0
        with patch('numpy.random.rand', return_value=0.5):
            with patch('numpy.random.randint', return_value=2):
                action = q_agent.get_action(state=0, training=True)
                assert action == 2

    def test_get_action_training_exploit(self, q_agent):
        q_agent.q_table[0, 1] = 10.0
        q_agent.epsilon = 0.0
        action = q_agent.get_action(state=0, training=True)
        assert action == 1

    def test_get_action_inference(self, q_agent):
        q_agent.q_table[0, 3] = 15.0
        action = q_agent.get_action(state=0, training=False)
        assert action == 3

    def test_get_action_with_action_mask(self, q_agent):
        q_agent.q_table[0, 0] = 5.0
        q_agent.q_table[0, 1] = 10.0
        q_agent.q_table[0, 2] = 3.0
        q_agent.q_table[0, 3] = 7.0

        action_mask = np.array([True, False, True, False])
        action = q_agent.get_action(state=0, training=False, action_mask=action_mask)
        assert action == 0

    def test_get_action_with_action_mask_explore(self, q_agent):
        action_mask = np.array([False, True, False, True])
        q_agent.epsilon = 1.0
        with patch('numpy.random.rand', return_value=0.5):
            with patch('numpy.random.choice', return_value=3):
                action = q_agent.get_action(state=0, training=True, action_mask=action_mask)
                assert action == 3

    def test_update_terminal_state(self, q_agent):
        q_agent.q_table[0, 1] = 5.0
        q_agent.update(state=0, action=1, reward=10.0, next_state=2, done=True)
        expected = 5.0 + 0.1 * (10.0 - 5.0)
        assert abs(q_agent.q_table[0, 1] - expected) < 1e-6

    def test_update_non_terminal_state(self, q_agent):
        q_agent.q_table[0, 1] = 5.0
        q_agent.q_table[2, 0] = 8.0
        q_agent.q_table[2, 1] = 12.0
        q_agent.q_table[2, 2] = 3.0
        q_agent.q_table[2, 3] = 7.0

        q_agent.update(state=0, action=1, reward=10.0, next_state=2, done=False)
        expected = 5.0 + 0.1 * (10.0 + 0.99 * 12.0 - 5.0)
        assert abs(q_agent.q_table[0, 1] - expected) < 1e-6

    def test_update_with_action_mask_next(self, q_agent):
        q_agent.q_table[0, 1] = 5.0
        q_agent.q_table[2, 0] = 8.0
        q_agent.q_table[2, 1] = 12.0
        q_agent.q_table[2, 2] = 15.0
        q_agent.q_table[2, 3] = 7.0

        action_mask_next = np.array([True, False, True, False])
        q_agent.update(state=0, action=1, reward=10.0, next_state=2, done=False, action_mask_next=action_mask_next)
        expected = 5.0 + 0.1 * (10.0 + 0.99 * 15.0 - 5.0)
        assert abs(q_agent.q_table[0, 1] - expected) < 1e-6

    def test_epsilon_decay(self, q_agent):
        initial_epsilon = q_agent.epsilon
        q_agent.epsilon_decay = 0.9
        q_agent.epsilon_min = 0.01
        q_agent.update(state=0, action=1, reward=1.0, next_state=2, done=False)
        expected = initial_epsilon * 0.9
        assert q_agent.epsilon == expected

    def test_epsilon_min_clamping(self, q_agent):
        q_agent.epsilon = 0.02
        q_agent.epsilon_decay = 0.5
        q_agent.epsilon_min = 0.01
        q_agent.update(state=0, action=1, reward=1.0, next_state=2, done=False)
        assert q_agent.epsilon == 0.01

    def test_get_state(self, q_agent):
        q_agent.q_table[0, 1] = 5.5
        q_agent.epsilon = 0.25
        state = q_agent.get_state()
        assert 'q_table' in state
        assert 'epsilon' in state
        assert np.array_equal(state['q_table'], q_agent.q_table)
        assert state['epsilon'] == 0.25

    def test_set_state(self, q_agent):
        new_q_table = np.ones((10, 4)) * 2.5
        state = {'q_table': new_q_table, 'epsilon': 0.15}
        q_agent.set_state(state)
        assert np.array_equal(q_agent.q_table, new_q_table)
        assert q_agent.epsilon == 0.15

    def test_set_state_shape_mismatch(self, q_agent):
        wrong_q_table = np.ones((5, 3))
        state = {'q_table': wrong_q_table, 'epsilon': 0.15}
        with pytest.raises(ValueError):
            q_agent.set_state(state)

    @pytest.mark.skip(reason="Pre-implemented code - no marks awarded")
    def test_preprocess_observation(self, q_agent):
        mock_env = Mock()
        mock_env.position_to_state.return_value = 7
        state_obs = {"position": (2, 3)}
        result = q_agent.preprocess_observation(state_obs, mock_env)
        assert result == 7
        mock_env.position_to_state.assert_called_once_with((2, 3))


@pytest.mark.skip(reason="Pre-implemented code - no marks awarded")
class TestTrainAgent:
    """Test suite for the train_agent function."""

    @pytest.fixture
    def mock_environment(self):
        env = Mock()
        env.w = 5
        env.h = 5
        env.goal_positions = [(4, 4)]
        env.reset.return_value = ({"position": (0, 0)}, {"action_mask": None})
        env.position_to_state.side_effect = lambda pos: pos[0] * 5 + pos[1]

        step_count = {'count': 0}

        def mock_step(action):
            step_count['count'] += 1
            if step_count['count'] >= 3:
                return ({"position": (4, 4)}, 100.0, True, False, {})
            else:
                return ({"position": (step_count['count'], 0)}, -1.0, False, False, {})

        env.step.side_effect = mock_step
        return env

    @pytest.fixture
    def mock_agent(self):
        agent = Mock()
        agent.get_action.return_value = 1
        agent.get_state.return_value = {'epsilon': 0.1}
        agent.update.return_value = None
        return agent

    def test_train_agent_basic(self, mock_agent, mock_environment):
        with patch('numpy.mean', side_effect=lambda x: sum(x)/len(x) if x else 0), \
             patch('time.time', side_effect=[0, 10]):
            results = train_agent(mock_agent, mock_environment, episodes=2, report_interval=1)

            assert 'episode_returns' in results
            assert 'episode_steps' in results
            assert 'success_episodes' in results
            assert 'training_time' in results
            assert 'mean_return' in results
            assert 'final_success_rate' in results

            assert mock_environment.reset.call_count == 2
            assert mock_agent.get_action.call_count > 0

    def test_train_agent_with_update(self, mock_environment):
        agent = Mock()
        agent.get_action.return_value = 1
        agent.get_state.return_value = {'epsilon': 0.1}
        agent.update.return_value = None

        with patch('numpy.mean', side_effect=lambda x: sum(x)/len(x) if x else 0), \
             patch('time.time', side_effect=[0, 5]):
            results = train_agent(agent, mock_environment, episodes=1, report_interval=1)
            assert agent.update.call_count > 0

    def test_train_agent_success_detection(self, mock_agent, mock_environment):
        mock_environment.reset.return_value = ({"position": (4, 3)}, {"action_mask": None})
        mock_environment.step.return_value = ({"position": (4, 4)}, 100.0, True, False, {})
        mock_environment.goal_positions = [(4, 4)]

        with patch('numpy.mean', side_effect=lambda x: sum(x)/len(x) if x else 0), \
             patch('time.time', side_effect=[0, 2]):
            results = train_agent(mock_agent, mock_environment, episodes=1, report_interval=1)
            assert results['success_episodes'][-1] is True

    def test_train_agent_progress_reporting(self, mock_agent, mock_environment, capsys):
        with patch('numpy.mean', side_effect=lambda x: sum(x)/len(x) if x else 0), \
             patch('time.time', side_effect=[0, 15]):
            train_agent(mock_agent, mock_environment, episodes=2, report_interval=1)
            captured = capsys.readouterr()
            assert "Episode" in captured.out
            assert "Avg Return" in captured.out
            assert "Success Rate" in captured.out


@pytest.mark.skip(reason="Pre-implemented code - no marks awarded")
class TestQLearningIntegration:
    """Integration tests for Q-learning with training loop."""

    def test_q_learning_training_loop(self):
        env = Mock()
        env.w = 3
        env.h = 3
        env.goal_positions = [(2, 2)]
        env.position_to_state.side_effect = lambda pos: pos[0] * 3 + pos[1]
        env.reset.return_value = ({"position": (0, 0)}, {"action_mask": None})

        step_count = {'count': 0}

        def mock_step(action):
            step_count['count'] += 1
            if step_count['count'] >= 4:
                return ({"position": (2, 2)}, 10.0, True, False, {})
            else:
                return ({"position": (min(step_count['count'], 2), min(step_count['count'], 2))},
                        -0.1, False, False, {})

        env.step.side_effect = mock_step

        q_algo = QLearningAgent(state_size=9, action_size=4, learning_rate=0.5, epsilon=0.5)
        agent = Mock()
        # Wire the mock agent to call the real algorithm methods
        agent.get_action.side_effect = lambda state, training=True, action_mask=None: q_algo.get_action(state, training=training, action_mask=action_mask)
        agent.update.side_effect = lambda s, a, r, ns, done, action_mask_next=None: q_algo.update(s, a, r, ns, done, action_mask_next=action_mask_next)
        agent.get_state.return_value = q_algo.get_state()

        with patch('numpy.mean', side_effect=lambda x: sum(x)/len(x) if x else 0), \
             patch('time.time', side_effect=[0, 8]):
            results = train_agent(agent, env, episodes=2, report_interval=1)
            assert len(results['episode_returns']) > 0
            assert len(results['episode_steps']) > 0