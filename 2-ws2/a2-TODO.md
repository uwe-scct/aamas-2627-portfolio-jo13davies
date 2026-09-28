# ws2 - Q-Learning Reinforcement Learning Algorithm - TODO List (7 Tasks)

Read the following brief description of each TODO and implement them in the corresponding q_learning_core.py file. Each TODO is designed to help you understand key concepts in reinforcement learning using the Q-learning algorithm.

Once completed all TODOs, you should be able to run the training from ge folder with:

```python
python rl_training.py
python ge_main.py
````
Make sure to leave the agent that uses Q-learning (QLearningAgent) active.


Likewise, tests can be run from root folder with:

```python
python -m pytest -v
```

The resulting training should generate a Q-learning agent that can learn to navigate to goals while avoiding obstacles through trial and error.

## File: q_learning_core.py (Q-Learning Implementation)

### TODO 1: Initialise Q-table and Hyperparameters

Before learning can begin, the agent needs its memory (Q-table) and learning settings. Initialize the Q-value table and store hyperparameters like learning rate and discount factor.

```python
self.q_table = np.zeros((state_size, action_size), dtype=np.float32)
self.learning_rate = learning_rate
self.discount_factor = discount_factor
self.epsilon = epsilon
self.epsilon_decay = epsilon_decay
self.epsilon_min = epsilon_min
self.action_size = action_size
```

### TODO 2: Implement ε-greedy Action Selection

Intelligent agents must balance exploration and exploitation. Implement ε-greedy action selection that sometimes explores randomly and sometimes exploits learned knowledge.

```python
if action_mask is not None:
    masked_q_values = self.q_table[state].copy()
    masked_q_values[~action_mask] = -np.inf
    if training and np.random.rand() < self.epsilon:
        valid_actions = np.where(action_mask)[0]
        if len(valid_actions) > 0:
            return np.random.choice(valid_actions)
        else:
            return np.random.randint(self.action_size)
    else:
        return int(np.argmax(masked_q_values))
else:
    if training and np.random.rand() < self.epsilon:
        return np.random.randint(self.action_size)
    else:
        return int(np.argmax(self.q_table[state]))
````


### TODO 3: Compute Q-learning Target Value

Learning from experience requires comparing expectations with reality. Compute the target Q-value using the Bellman equation that combines immediate reward with discounted future value.

```python
if done:
    target_value = reward
else:
    if action_mask_next is not None:
        masked_q_next = self.q_table[next_state].copy()
        masked_q_next[~action_mask_next] = -np.inf
        target_value = reward + self.discount_factor * np.max(masked_q_next)
    else:
        target_value = reward + self.discount_factor * np.max(self.q_table[next_state])
```

### TODO 4: Apply TD Update to Q-table

Adjust beliefs based on new evidence. Update the Q-value using temporal difference learning, where the learning rate controls how quickly new information overrides old beliefs.

```python
current_q_value = self.q_table[state, action]
td_error = target_value - current_q_value
self.q_table[state, action] += self.learning_rate * td_error
```

### TODO 5: Decay Epsilon with Lower Bound

As learning progresses, exploration should gradually decrease. Decay the exploration rate but ensure it never falls below a minimum threshold to maintain some exploration.

```python
if self.epsilon > self.epsilon_min:
    self.epsilon *= self.epsilon_decay
```

### TODO 6: Serialize Agent State for Saving

Preserve learned knowledge for future use. Package the Q-table and exploration rate into a dictionary that can be saved to disk.

```python
return {
    'q_table': self.q_table.copy(),
    'epsilon': float(self.epsilon)
}
```


### TODO 7: Restore Agent State from Saved Dict

Continue learning from where you left off. Restore the Q-table and exploration rate from a saved dictionary, ensuring compatibility with current agent configuration.

```python

loaded_q_table = state["q_table"]
if loaded_q_table.shape != self.q_table.shape:
    raise ValueError(f"Q-table shape mismatch: expected {self.q_table.shape}, got {loaded_q_table.shape}")
self.q_table[...] = loaded_q_table
self.epsilon = float(state["epsilon"])
```