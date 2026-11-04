import numpy as np
from aamaslib.ca.envs import BaseCellularEnvironment
from typing import Tuple, Dict


class CellularEnvironment(BaseCellularEnvironment):
    """
    A concrete implementation of the base class.
    Implements the step logic by applying the update rule 
    to every cell in the grid for one iteration.
    """

    def step(self) -> Tuple[np.ndarray, bool, bool, Dict]:
        # TODO 5: Implement termination condition checking
        
        truncated = self.iteration >= self.max_iterations

        if truncated:
            return self.grid.copy(), False, truncated, {"reason": "max_iterations"}

        # TODO 6: Create a buffer grid for synchronous updates
        
        new_grid = np.zeros_like(self.grid)

        # TODO 7: Implement the spatial iteration and rule application
        
        for i in range(self.height):
            for j in range(self.width):
                neighbours = self._count_neighbours(i, j)
                new_grid[i, j] = self.update_rule(self.grid, i, j, neighbours)

        # TODO 8: Update environment state and compute termination status
        
        pass  # REPLACE THIS BLOCK
        self.grid = new_grid
        self.iteration += 1
        terminated = self._is_terminated()


        return self.grid.copy(), terminated, truncated, self.get_state()
