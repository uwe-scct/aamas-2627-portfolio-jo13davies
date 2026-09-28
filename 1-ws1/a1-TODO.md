### ws1 - a1 - Cellular Automaton Exercise - TODO List (10 Tasks)

Read the following brief description of each TODO and implement them in the corresponding files in the `src` folder. Each TODO is designed to help you understand key concepts in agent-based modelling using Cellular Automata.

Once completed all TODOs, you should be able to run the simulation from ``ca`` folder with:

```python
python src/ca_main.py
```

Likewise, tests can be run from root folder with:

```python
python -m pytest -v
```

The resulting simulation should generate something like this:

![](img/ref-simulation.gif)



## File: ca_main.py (Simulation Control)

### TODO 1: Register Conway rule in RULE_REGISTRY

A rule determines how an agent will behave in the simulation. Before your simulation can use a rule, it must be discoverable. Register your ConwayRule instance in the global rule registry (``aamaslib.ca.algos.RULE_REGISTRY``) so the framework knows it exists. 

```python
RULE_REGISTRY['Conway_B3_S23'] = ConwayRule()
```

### TODO 2: Extract and Log Simulation Metrics
Data is fundamental for analysis and decision-making, let's make the system observant. Log the iteration and number of live cells so you can monitor the "health" of your simulation the way scientists track experimental outcomes.
```python
iteration = info['iteration']
live_cells = info['live_cells']
logger.info(f"Step {step}: Iteration {iteration}, Live cells: {live_cells}")
```

---

## File: conway.py (Agent Behaviour)

### TODO 3: Initialise Conway Rule Parameters
Agents need clear survival and reproduction conditions—just like organisms in nature. Define the rules, in this case a "B3/S23" that govern who survives and who is born in your tiny artificial world.
```python
self.survival_rules = {2, 3}
self.birth_rules = {3}
```

### TODO 4: Implement State Transition Logic
Now breathe life into your agents. Write the "choice" logic: should a cell persist, die, or be born? This is where local interactions create global patterns.
```python
if grid[row, col] == 1:
    return 1 if neighbours in self.survival_rules else 0
else:
    return 1 if neighbours in self.birth_rules else 0
```

---

## File: cellular_env.py (Environment Dynamics)

### TODO 5: Implement Termination Condition
Every simulation has a natural lifespan. Make sure your system knows when to stop—much like real-world experiments have endpoints.
```python
truncated = self.iteration >= self.max_iterations
```

### TODO 6: Double Buffering for Synchronous Updates
The environment must be fair—everyone updates together, not one after another. Use a separate buffer so no cell "cheats" by updating too early.
```python
new_grid = np.zeros_like(self.grid)
```

### TODO 7: Spatial Iteration + Rule Application
Now let's determine what this artificial world (environment and agents on it) will do in each iteration. Walk across the grid, count neighbours, and let rules decide fates. This is the heartbeat of emergence.
```python
for i in range(self.height):
    for j in range(self.width):
        neighbours = self._count_neighbours(i, j)
        new_grid[i, j] = self.update_rule(self.grid, i, j, neighbours)
```

### TODO 8: Update Environment State + Termination

End one cycle, begin another. Commit your updates, move time forwards, and check if the story ends or continues.
```python
self.grid = new_grid
self.iteration += 1
terminated = self._is_terminated()
```

---

## File: test_conway_rule.py (Test-Driven Validation)

### TODO 9: Validate Rule Properties Against YAML Spec

Trustworthy AI research depends on reproducibility. Write assertions to prove that your rules match the external specification—linking your implementation with documented scientific standards.
```python
assert conway_rule.name == properties['name']
assert conway_rule.survival_rules == set(properties['survival_rules'])
assert conway_rule.birth_rules == set(properties['birth_rules'])
```

### TODO 10: Implement Pattern Evolution Test Logic

The ultimate check of intelligence: can your system reproduce known phenomena? Simulate classic Life patterns (blinker, block, glider) and confirm your environment evolves exactly as expected.
```python
for i in range(height):
    for j in range(width):
        neighbours = 0
        for di in [-1, 0, 1]:
            for dj in [-1, 0, 1]:
                if di == 0 and dj == 0:
                    continue
                ni, nj = i + di, j + dj
                if 0 <= ni < height and 0 <= nj < width:
                    neighbours += initial[ni, nj]

        new_grid[i, j] = conway_rule(initial, i, j, neighbours)
```

---
