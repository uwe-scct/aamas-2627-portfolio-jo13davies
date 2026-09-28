# Worksheet 1 - Cellular Automata and Agent-Based Modelling

**Objective**: Learn and practice basic aspects of agent-based modelling as a tool for simulation and design of autonomous agents and multiagent systems.

## Overview

Agent-based modelling (ABM) is a technique that enable to design models and simulations with three main components:

* **Environment**: Where agents live and interact
* **Agents**: Autonomous entities able to make decisions and take actions
* **Interactions**: Different relationships of communication, cooperation, competition, among agents.

Although ABM is used for different purposes, such as modelling of human behaviours, public health policies, among others, it has gained more attention of the AI community as it enables design and evaluation of different decision-making and learning approaches.

We will use **Cellular Automata (CA)** as a simple form of ABM to understand the basic concepts and components of agent-based systems.

## Conway's Game of Life (GoL)

Invented by British mathematician *John Conway* (1937 - 2020). 

![James Conway](img/john-conway.png)

The game is defined as a **zero-player game**, meaning that is a game able to play itself as time passes, with no input from a (human) player. It is also regarded as a **cellular automaton**, consisting of a regular grid of cells, each in one of a finite number of states, such as on and off. Conway's GoL is usually regarded as one of the first agent-based models. 


See this [video](https://www.youtube.com/watch?v=CgOcEZinQ2I) for brief introduction.

The game takes place in a grid, where cells are the main characters, so: 

* Cells have a **state** which could be *ALIVE* or *DEAD*

* Cells **behave** following three main rules:
   
     1. If a cell is *ALIVE* and 2 or 3 of its *neighbour* are too, then the cell survives the next time step.
        
     2. If a cell is *DEAD*, but 3 of its *neighbour* are *ALIVE*, then the cell becomes *ALIVE* the next time step.
        
     3. All other *ALIVE* cells die and those already *DEAD*, remain *DEAD*.