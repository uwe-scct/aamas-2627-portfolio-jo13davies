# Worksheet 2 – Pathfinding and Reinforcement Learning in Grid Navigation

**Objective**: Learn and practise fundamental concepts of pathfinding and reinforcement learning, with applications in navigation and decision-making for autonomous agents.

## Overview

Autonomous agents operating within complex environments need to move efficiently and make intelligent decisions. Two important approaches widely used in artificial intelligence and robotics for this purpose are:

- **A*** Pathfinding: A heuristic search algorithm that efficiently computes the shortest path between two locations in a grid or graph-based environment.
- **Reinforcement Learning (Q-learning)**: A trial-and-error based learning method that enables agents to discover optimal strategies through interaction with their environment and rewards.

Both techniques are particularly valuable in **grid navigation problems**, where an agent (such as a robot) must move from one point to another while avoiding obstacles and minimising cost (e.g. distance or time).

In real-world applications, these methods underpin many modern systems, one example is  **Amazon’s warehouse robots**, which navigate aisles and shelves with high efficiency. See [video](https://www.youtube.com/watch?v=AmmEbYkYfHY).

In this worksheet, we will study how these techniques work on a grid, comparing deterministic pathfinding with adaptive learning. Whilst A* uses knowledge of the environment combined with heuristics to guarantee the shortest path, Q-learning demonstrates how agents can *learn* optimal behaviours over time, even when the environment is not fully known at the outset.

By experimenting with both, you will gain an appreciation of how autonomous systems can combine rule-based search with learning to operate in real and dynamic scenarios.

## Pathfinding and Learning in Grids

We will use simple two-dimensional grid worlds to illustrate these ideas. Each cell represents a possible location for the agent, and movements are constrained by obstacles, boundaries, and cost functions.

- **A*** will show us how an informed search expands nodes towards the goal, guided by a heuristic (such as Euclidean or Manhattan distance).
- **Q-learning** will illustrate how an agent can learn an action policy by exploring the grid repeatedly, receiving positive or negative rewards based on outcomes.

Together, these methods form a foundation for understanding more advanced planning and learning systems in artificial intelligence.
