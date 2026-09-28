import numpy as np
from aamaslib.ca.algos import UpdateRule


# ==== CLASSIC CELLULAR AUTOMATON RULES ====

class ConwayRule(UpdateRule):
    """Classic Conway's Game of Life rules (B3/S23)."""

    def __init__(self):
        # TODO 3: Initialize the rule parameters for Conway's Game of Life
        
        pass  # REPLACE THIS BLOCK

    def __call__(self, grid: np.ndarray, row: int, col: int, neighbours: int) -> int:
        # TODO 4: Implement the complete state transition logic
        pass  # REPLACE THIS BLOCK

    @property
    def name(self) -> str:
        return "Conway_B3_S23"
