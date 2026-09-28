import pytest
import numpy as np
from unittest.mock import Mock, MagicMock
from src.algos.a_star_core import AStarAgent


class TestAStarAgent:
    """Test suite for the AStarAgent class."""
    
    @pytest.fixture
    def mock_env(self):
        """Create a mock environment for testing."""
        env = Mock()
        # Mock grid with simple structure
        env.grid = [
            ['.', '.', '.'],
            ['.', '#', '.'],
            ['.', '.', '.']
        ]
        env.ACTION_DELTAS = [(0, -1), (1, 0), (0, 1), (-1, 0)]  # up, right, down, left
        env.get_action_space_size.return_value = 4
        env.goal_positions = [(2, 2)]
        
        # Mock methods
        def get_neighbours(pos):
            x, y = pos
            neighbours = []
            for dx, dy in [(0, -1), (1, 0), (0, 1), (-1, 0)]:
                nx, ny = x + dx, y + dy
                if 0 <= ny < len(env.grid) and 0 <= nx < len(env.grid[0]) and env.grid[ny][nx] != '#':
                    neighbours.append((nx, ny))
            return neighbours
            
        def get_symbol_attribute(symbol, attr, default):
            if symbol == '.':
                return {'reward': -0.1}.get(attr, default)
            elif symbol == '#':
                return {'reward': -10.0}.get(attr, default)
            return default
            
        env.get_neighbours = get_neighbours
        env.get_symbol_attribute = get_symbol_attribute
        return env

    @pytest.fixture
    def astar_agent(self, mock_env):
        """Create an AStarAgent instance for testing."""
        return AStarAgent(mock_env, heuristic='manhattan')

    @pytest.mark.skip(reason="Pre-implemented code - no marks awarded")
    def test_initialization(self, mock_env):
        """Test AStarAgent initialization."""
        agent = AStarAgent(mock_env, heuristic='euclidean')
        assert agent.env == mock_env
        assert agent.heuristic == 'euclidean'
        assert agent.path == []
        assert agent.path_index == 0

    def test_calculate_step_cost(self, astar_agent):
        """Test step cost calculation."""
        # Test normal cell
        cost = astar_agent._calculate_step_cost((0, 0))
        assert cost == 1.0 - (-0.1)  # 1.0 - reward
        
        # Test wall cell
        cost = astar_agent._calculate_step_cost((1, 1))
        assert cost == 1.0 - (-10.0)  # 1.0 - reward

    def test_heuristic_distance_manhattan(self, astar_agent):
        """Test Manhattan distance calculation."""
        pos_a = (0, 0)
        pos_b = (2, 2)
        distance = astar_agent._heuristic_distance(pos_a, pos_b)
        assert distance == 4  # |2-0| + |2-0| = 4

    def test_heuristic_distance_euclidean(self, mock_env):
        """Test Euclidean distance calculation."""
        agent = AStarAgent(mock_env, heuristic='euclidean')
        pos_a = (0, 0)
        pos_b = (2, 2)
        distance = agent._heuristic_distance(pos_a, pos_b)
        expected = np.hypot(2, 2)  # sqrt(2^2 + 2^2) = sqrt(8) ≈ 2.83
        assert abs(distance - expected) < 0.01

    def test_find_path_simple(self, astar_agent):
        """Test pathfinding in a simple grid."""
        start = (0, 0)
        goal = (2, 2)
        path = astar_agent._find_path(start, goal)
        assert len(path) > 0
        assert path[0] == start
        assert path[-1] == goal

    def test_find_path_no_path(self, astar_agent, mock_env):
        """Test pathfinding when no path exists."""
        # Modify grid to block all paths
        mock_env.grid = [
            ['.', '#', '.'],
            ['#', '#', '#'],
            ['.', '#', '.']
        ]
        start = (0, 0)
        goal = (2, 2)
        path = astar_agent._find_path(start, goal)
        assert path == []

    def test_get_action_no_goals(self, astar_agent, mock_env):
        """Test action selection when no goals exist."""
        mock_env.goal_positions = []
        action = astar_agent.get_action((0, 0))
        assert 0 <= action < 4  # Should return a random action

    def test_get_action_with_path(self, astar_agent):
        """Test action selection when a path exists."""
        # Pre-set a simple path
        astar_agent.path = [(0, 0), (1, 0), (2, 0)]
        astar_agent.path_index = 0
        
        action = astar_agent.get_action((0, 0))
        # Should move right (action 1) to go from (0,0) to (1,0)
        assert action == 1

    def test_preprocess_observation(self, astar_agent):
        """Test observation preprocessing."""
        state_obs = {"position": (1, 2)}
        result = astar_agent.preprocess_observation(state_obs, None)
        assert result == (1, 2)