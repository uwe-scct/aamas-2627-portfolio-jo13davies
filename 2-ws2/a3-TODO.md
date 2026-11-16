# WS2 - Activity 3 - Comparison and Analysis

Compare the overall system behaviour of both approaches (A* and Q-learning).  You can use visualisations, statistics or any other method to illustrate the differences and similarities between both approaches. Analyse behaviour and patterns, which approach works better when? Share your findings with your tutor during the checkpoint.


**TODO**
Seeing as I can't get anything to run properly, where either some things that haven't been altered just won't work. And that means I can't test if the original or the changed version from a1 and a2 even work. I'll just have to cover what the difference of both search types are, and how one might be better than the other. And I had to use Claude to understand it and "run" it itself, seeing as I cannot make it run.

A* is a best first search algorithm, meaning that is tries to find the path to the intended goal with the least cost possible. In terms of if it were a maze, it extends a a spread of paths by one edge at a time until the goal is reached.

Q-Learning is a reinforcement training algorithm, and assigns values to its actions so that with each repeat or new puzzle, it "learns" what it should and shouldn't do. In terms of a maze, if you give it a set value to try and score points on or below, it would require a couple variations before it learns when to take a turn and which way to take a turn, so it improves over time.

Key differences is that A* is given the map and plans the cheapest path, it requires no prior learning or training, and if it goes of course it replans.
Q-Learning intends to start without knowing anything about the environment, and tries to repeat itself over and over until it scores under a certain number, that being the "perfect" route.
Both algorithms can have different outcomes, as again, one learns, one finds the quickest path it can. In terms of actual search engines, it's the difference between quantity over quality.
A* can find exactly what your looking for, but without any variation or closely related outcomes
Q-Learning can find variations but is a lot slower when it is in its learning phase.

![AI Rendition](image.png)
I repeat again, this was only done because I could not do the code properly.

I believe due to the manhattan heuristic, being that it can only move in cardinal directions, but it would normally ignore walls. It sees the the goal to the left would be closer, so it tries to go for that first, but that makes it 4 more steps than the other goal would be.
Q-Learning would've chosen the other goal because it learns not to go for the path that takes more points. But because A* star thinks the left goal is closer, it will normally choose that one.

