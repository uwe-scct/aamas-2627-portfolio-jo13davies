"""
A* Pathfinding Algorithm Implementation
====

This module implements the A* (A-star) pathfinding algorithm as a concrete implementation
of the BaseAlgo interface. A* is a classical search algorithm that finds the optimal path
from a start position to a goal position using a heuristic function to guide the search.

Algorithm Overview:
A* maintains a priority queue of nodes to explore, prioritised by f(n) = g(n) + h(n), where:
- g(n): Actual cost from start to node n
- h(n): Heuristic estimate of cost from node n to goal
- f(n): Estimated total cost of path through node n

"""

import heapq
import numpy as np
from aamaslib.ge.base_algo import BaseAlgo


class AStarAgent(BaseAlgo):
    """
    A* pathfinding algorithm implementation.
    
    This class implements the A* search algorithm for finding optimal paths in grid
    environments. The algorithm maintains a planned path and provides actions to
    follow that path, replanning when necessary.
    
    Attributes:
    env: Reference to the grid environment for neighbour queries
    heuristic (str): Type of heuristic function to use
    path (List[Tuple[int, int]]): Current planned path from start to goal
    path_index (int): Current position along the planned path
    
    Supported Heuristics:
    - 'manhattan': Manhattan distance (L1 norm) - admissible for 4-connected grids
    - 'euclidean': Euclidean distance (L2 norm) - may overestimate in grid worlds
    """
    
    def __init__(self, env, heuristic: str = 'manhattan'):
        """
        Initialise the A* pathfinding agent.
        
        Args:
        env: Grid environment instance providing get_neighbors() method
        heuristic (str): Heuristic function type ('manhattan' or 'euclidean')
        Default is 'manhattan' which is admissible for grid worlds
        """
        self.env = env
        self.heuristic = heuristic
        self.path = []  # Current planned path as list of positions
        self.path_index = 0  # Current position along the path

    def _calculate_step_cost(self, position: tuple) -> float:
        """
        Calculate the cost of moving into a given position.
        
        Args:
        position (tuple): The (x, y) coordinates of the position to move into.
        
        Returns:
        float: The calculated step cost.
        """
        # TODO 1: Implement step cost calculation 
        cell_symbol = self.env.grid[position[1]][position[0]]
        reward = self.env.get_symbol_attribute(cell_symbol, "reward", 0.0)
        return 1.0 - reward
   
    pass
    
    def _heuristic_distance(self, position_a: tuple, position_b: tuple) -> float:
        """
        Calculate heuristic distance between two positions.
        
        The heuristic function estimates the cost to reach the goal from a given
        position. For A* to guarantee optimality, the heuristic must be admissible
        (never overestimate the true cost).
        
        Args:
        position_a (tuple): Starting position (x, y)
        position_b (tuple): Target position (x, y)
        
        Returns:
        float: Estimated distance between the positions
        
        """
        # TODO 2: Implement heuristic distance calculation 
        dx = abs(position_a[0] - position_b[0])
        dy = abs(position_a[1] - position_b[1])
        if self.heuristic == "manhattan":
            return dx + dy
        return np.hypot(dx, dy)
   
    pass

    def _find_path(self, start: tuple, goal: tuple) -> list:
        """
        Execute A* search to find optimal path from start to goal.
        
        This method implements the core A* algorithm using a priority queue
        to explore nodes in order of their estimated total cost f(n) = g(n) + h(n).
        
        Algorithm Steps:
        1. Initialise open set (priority queue) with start node
        2. While open set is not empty:
        a. Remove node with lowest f-score
        b. If node is goal, reconstruct and return path
        c. Add node to closed set
        d. For each neighbour of current node:
        - Calculate tentative g-score
        - If better path found, update and add to open set
        
        Args:
        start (tuple): Starting position coordinates (x, y)
        goal (tuple): Goal position coordinates (x, y)
        
        Returns:
        list: Optimal path as list of position tuples, or empty list if no path exists
        """
        # TODO 3: Implement the core A* search algorithm
        open_queue = [(0, 0, start, [start])]
        closed_set = set()
        g_scores = {start: 0}
        while open_queue:
            f_score, g_current, current_pos, path_to_current = heapq.heappop(open_queue)
            if current_pos in closed_set:
                continue
            if current_pos == goal:
                return path_to_current
            closed_set.add(current_pos)
            for neighbour_pos in self.env.get_neighbours(current_pos):
                step_cost = self._calculate_step_cost(neighbour_pos)
                tentative_g = g_current + step_cost
                if neighbour_pos not in g_scores or tentative_g < g_scores[neighbour_pos]:
                    g_scores[neighbour_pos] = tentative_g
                    h_score = self._heuristic_distance(neighbour_pos, goal)
                    f_score = tentative_g + h_score
                    new_path = path_to_current + [neighbour_pos]
                    heapq.heappush(open_queue, (f_score, tentative_g, neighbour_pos, new_path))
        return []
       
    pass

    def get_action(self, position: tuple, training: bool = False, action_mask=None) -> int:
        """
        Get the next action to take from the current position.
        
        This method implements the action selection logic for the A* agent:
        1. Select the closest goal if multiple goals exist
        2. Check if current path is valid and agent is on track
        3. Replan path if necessary (first call, agent deviated, or path completed)
        4. Return action corresponding to next step in path
        5. Fall back to random action if pathfinding fails
        
        Args:
        position (tuple): Current agent position (x, y)
        training (bool): Ignored for A* (deterministic algorithm)
        Included for interface compatibility
        action_mask (np.ndarray, optional): Ignored for A* (deterministic algorithm)
        
        Returns:
        int: Action index (0=up, 1=right, 2=down, 3=left)
        Returns random action if pathfinding fails    
        """
        # TODO 4: Implement action selection and replanning logic
        if not self.env.goal_positions:
            return np.random.randint(4)
        closest_goal = min(self.env.goal_positions, key=lambda goal: self._heuristic_distance(position, goal))
        needs_replanning = (not self.path or self.path_index >= len(self.path) - 1 or position != self.path[self.path_index])
        if needs_replanning:
            self.path = self._find_path(position, closest_goal)
            self.path_index = 0
        if self.path and self.path_index + 1 < len(self.path):
            next_position = self.path[self.path_index + 1]
            self.path_index += 1
            dx = next_position[0] - position[0]
            dy = next_position[1] - position[1]
            for action_idx, (delta_x, delta_y) in enumerate(self.env.ACTION_DELTAS):
                if (dx, dy) == (delta_x, delta_y):
                    return action_idx
        return np.random.randint(self.env.get_action_space_size())
        
        pass 
        
    def preprocess_observation(self, state_obs, env):
        """
        Convert the environment observation into the internal position representation expected by A*.
        
        Args:
        state_obs: The observation from the environment (dict-like)
        env: The environment instance
        
        Returns:
        tuple: The (x, y) position of the agent
        """
        # TODO 5: Implement observation preprocessing 
        return state_obs["position"]
    pass