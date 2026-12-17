## Experiment 1: 500 random jobs in the 3-lane warehouse

* jobs where the independent A* plans conflict: **235/500** (47%)
* naive A* would crash in all 235 of them
* unresolved deadlocks (either negotiation mode): 0

Over the 235 conflicting jobs that both negotiation modes solved:

| policy | mean weighted delay | mean total delay (ticks) | mean makespan |
|---|---|---|---|
| fixed priority (Bot 1 first) | 4.32 | 2.19 | 23.27 |
| Vickrey auction | 2.26 | 1.57 | 22.84 |

Auction strictly better than fixed priority in **75** jobs, strictly worse in **0**, equal in the rest.

## Experiment 2: repeated head-on encounters, equal priority (credits persist)

| episode | right-of-way winner | decided by | credits after |
|---|---|---|---|
| 1 | Bot 1 | id | Bot 1: 7, Bot 2: 13 |
| 2 | Bot 2 | credits | Bot 1: 10, Bot 2: 10 |
| 3 | Bot 1 | id | Bot 1: 7, Bot 2: 13 |
| 4 | Bot 2 | credits | Bot 1: 10, Bot 2: 10 |
| 5 | Bot 1 | id | Bot 1: 7, Bot 2: 13 |
| 6 | Bot 2 | credits | Bot 1: 10, Bot 2: 10 |
| 7 | Bot 1 | id | Bot 1: 7, Bot 2: 13 |
| 8 | Bot 2 | credits | Bot 1: 10, Bot 2: 10 |
