# ws2 - A* Pathfinding Algorithm - TODO List (5 Tasks)


Read the following brief description of each TODO and implement them in the corresponding a_star_core.py file. Each TODO is designed to help you understand key concepts in pathfinding using the A* algorithm.

Once completed all TODOs, you should be able to run the simulation from ge folder with:

```python
python ge_main.py
```

Just leave the agent that uses A* (AStarAgent) active.

Likewise, tests can be run from root folder with:

```python
python -m pytest -v
```

The resulting simulation should generate a pathfinding agent that can navigate to goals while avoiding obstacles.

## File: a_star_core.py (A* Implementation)

### TODO 1: Implement Step Cost Calculation

In pathfinding, not all steps are equal—some paths are more costly than others. Calculate the cost of moving into a cell based on its reward value, where higher rewards mean lower costs.

```python
cell_symbol = self.env.grid[position[1]][position[0]]
reward = self.env.get_symbol_attribute(cell_symbol, "reward", 0.0)
return 1.0 - reward
```

### TODO 2: Implement Heuristic Distance Calculation

Good pathfinding requires intelligent guessing. Calculate the estimated distance between two points using either Manhattan (L1) or Euclidean (L2) distance to guide the search efficiently.

```python
dx = abs(position_a[0] - position_b[0])
dy = abs(position_a[1] - position_b[1])
if self.heuristic == "manhattan":
    return dx + dy
return np.hypot(dx, dy)
```

## TODO 3: Implement Core A* Search Algorithm

The heart of pathfinding—implement the A* search algorithm that finds optimal paths by balancing actual costs and heuristic estimates. This is where intelligence meets efficiency.

```python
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
```


### TODO 4: Implement Action Selection and Replanning Logic

An intelligent agent must adapt to changing conditions. Select actions based on the planned path and replan when necessary, ensuring the agent can navigate dynamic environments.

```python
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
```


### TODO 5: Implement Observation Preprocessing

Agents need to interpret their environment correctly. Convert the raw environment observation into the internal position representation that the A* algorithm expects.

```python
return state_obs["position"]
```

