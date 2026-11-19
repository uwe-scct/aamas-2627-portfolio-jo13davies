# WS2 - Activity 3 - Comparison and Analysis

Compare the overall system behaviour of both approaches (A* and Q-learning).  You can use visualisations, statistics or any other method to illustrate the differences and similarities between both approaches. Analyse behaviour and patterns, which approach works better when? Share your findings with your tutor during the checkpoint.


**TODO**
Seeing as I can't get anything to run properly, where either some things that haven't been altered just won't work. And that means I can't test if the original or the changed version from a1 and a2 even work. I'll just have to cover what the difference of both search types are, and how one might be better than the other. And I had to use Claude to understand it and "run" it itself, seeing as I cannot make it run.

A* is a best first search algorithm, meaning that is tries to find the path to the intended goal with the least cost possible. In terms of if it were a maze, it extends a a spread of paths by one edge at a time until the goal is reached.

Q-Learning is a reinforcement training algorithm, and assigns values to its actions so that with each repeat or new puzzle, it "learns" what it should and shouldn't do. In terms of a maze, if you give it a set value to try and score points on or below, it would require a couple variations before it learns when to take a turn and which way to take a turn, so it improves over time.

Key differences is that A* is given the map and plans the cheapest path, it requires no prior learning or training, and if it goes of course it replans.
Q-Learning intends to start without knowing anything about the environment, and tries to repeat itself over and over trying to score as high of a reward it can. Typically it runs a set number of episodes and updates values with their corresponding actions, so that it essentially overwrites previously learned steps so that it finds the most efficient and rewarding outcomes.
Both algorithms can have different outcomes, as again, one learns, one finds the quickest path it can.
A* can find exactly what your looking for, but it needs a known "Map" as well as its fixed cost.
Q-Learning can find variations but it learns from experience but it can also pick up unintended problems such as slipping.

As for slipping, A* treats those cells as cheaper but ignores the chance of slipping. While Q-Learning avoids them entirely after learning it.

![AI Rendition](image.png)
I repeat again, this was only done because I could not do the code properly.

I believe due to the manhattan heuristic, being that it can only move in cardinal directions, but it would normally ignore walls. It sees the the goal to the left would be closer, so it tries to go for that first, but that makes it 4 more steps than the other goal would be.
Q-Learning would've chosen the other goal because it learns not to go for the path that takes more points but that's all as hypothetical, without properly being able to test it, logically because longer routes are more likely to incur step penalties and give a lower return. But because A* star thinks the left goal is closer, it will normally choose that one.

Despite all that, I believe that Q-Learning is objectively better due to the fact that its purpose is to learn, and reinforce that learning over time. Arguably it would be a bad choice for people that don't know exactly what the goal of what they are doing looks like, or if they are running on a set budget of sorts. But when it comes specifically to making a more permanent and reliable model, this would be more ideal.

![AstarLeaks](image-1.png)
![AstarVQlearn](image-2.png)