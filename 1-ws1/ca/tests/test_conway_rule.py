import pytest
import numpy as np
from src.algos.conway import ConwayRule


class TestConwayRule:
    """Data-driven tests for Conway's Game of Life rule (B3/S23)."""

    def test_rule_initialisation(self, conway_rule, conway_test_data, get_test_cases):
        """Test ConwayRule initialisation with expected properties."""
        properties = get_test_cases(conway_test_data, "rule_properties")

        # TODO 9: Validate rule properties against YAML spec
        assert conway_rule.name == properties['name']
        assert conway_rule.survival_rules == set(properties['survival_rules'])
        assert conway_rule.birth_rules == set(properties['birth_rules'])

    def test_rule_name_property(self, conway_rule, conway_test_data, get_test_cases):
        """Test that the name property returns correct value."""
        properties = get_test_cases(conway_test_data, "rule_properties")

        assert isinstance(conway_rule.name, str)
        assert conway_rule.name == properties['name']

    def test_rule_logic_truth_table(self, conway_rule, conway_test_data, get_test_cases, 
                                     parse_rule_logic, dummy_grid):
        """
        Data-driven test using truth table format.
        Tests all combinations of cell states and neighbour counts.
        """
        rule_logic = get_test_cases(conway_test_data, "rule_logic")
        test_cases = parse_rule_logic(rule_logic)

        for case in test_cases:
            grid = dummy_grid.copy()
            grid[1, 1] = case['cell_state']

            result = conway_rule(grid, 1, 1, case['neighbours'])

            assert result == case['expected'], (
                f"Rule logic failed for cell_state={case['cell_state']}, "
                f"neighbours={case['neighbours']}: expected {case['expected']}, got {result}"
            )

    @pytest.mark.parametrize("cell_state,neighbours,expected", [
        # Survival tests (alive cells)
        (1, 0, 0),  # Underpopulation
        (1, 1, 0),  # Underpopulation
        (1, 2, 1),  # Survival
        (1, 3, 1),  # Survival
        (1, 4, 0),  # Overpopulation
        (1, 5, 0),  # Overpopulation
        (1, 6, 0),  # Overpopulation
        (1, 7, 0),  # Overpopulation
        (1, 8, 0),  # Overpopulation
        # Birth tests (dead cells)
        (0, 0, 0),  # Stays dead
        (0, 1, 0),  # Stays dead
        (0, 2, 0),  # Stays dead
        (0, 3, 1),  # Birth
        (0, 4, 0),  # Stays dead
        (0, 5, 0),  # Stays dead
        (0, 6, 0),  # Stays dead
        (0, 7, 0),  # Stays dead
        (0, 8, 0),  # Stays dead
    ])
    def test_rule_logic_parametrised(self, conway_rule, dummy_grid, 
                                      cell_state, neighbours, expected):
        """
        Parametrised test for all rule combinations.
        Alternative to data-driven approach using pytest.mark.parametrize.
        """
        grid = dummy_grid.copy()
        grid[1, 1] = cell_state

        result = conway_rule(grid, 1, 1, neighbours)

        assert result == expected, (
            f"Failed for cell_state={cell_state}, neighbours={neighbours}"
        )

    def test_survival_rules_only(self, conway_rule, conway_test_data, get_test_cases, 
                                  parse_rule_logic, dummy_grid):
        """Test only survival rules (alive cells)."""
        rule_logic = get_test_cases(conway_test_data, "rule_logic")
        test_cases = parse_rule_logic(rule_logic)

        # Filter for alive cells only
        survival_cases = [case for case in test_cases if case['cell_state'] == 1]

        for case in survival_cases:
            grid = dummy_grid.copy()
            grid[1, 1] = 1

            result = conway_rule(grid, 1, 1, case['neighbours'])

            assert result == case['expected'], (
                f"Survival rule failed for {case['neighbours']} neighbours: "
                f"expected {case['expected']}, got {result}"
            )

    def test_birth_rules_only(self, conway_rule, conway_test_data, get_test_cases, 
                               parse_rule_logic, dummy_grid):
        """Test only birth rules (dead cells)."""
        rule_logic = get_test_cases(conway_test_data, "rule_logic")
        test_cases = parse_rule_logic(rule_logic)

        # Filter for dead cells only
        birth_cases = [case for case in test_cases if case['cell_state'] == 0]

        for case in birth_cases:
            grid = dummy_grid.copy()
            grid[1, 1] = 0

            result = conway_rule(grid, 1, 1, case['neighbours'])

            assert result == case['expected'], (
                f"Birth rule failed for {case['neighbours']} neighbours: "
                f"expected {case['expected']}, got {result}"
            )

    def test_pattern_evolution(self, conway_rule, conway_test_data, get_test_cases, create_grid):
        """Test known Conway patterns (blinker, block, glider, etc.)."""
        pattern_tests = get_test_cases(conway_test_data, "pattern_tests")

        for pattern in pattern_tests:
            initial = create_grid(pattern['initial_grid'])
            expected = create_grid(pattern['expected_grid'])

            height, width = initial.shape
            new_grid = np.zeros_like(initial)

            # TODO 10: Implement pattern evolution logic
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

            assert np.array_equal(new_grid, expected), (
                f"Pattern test '{pattern['name']}' failed: {pattern['description']}\n"
                f"Expected:\n{expected}\n"
                f"Got:\n{new_grid}"
            )

    def test_rule_callable_interface(self, conway_rule, dummy_grid):
        """Test that the rule is callable."""
        result = conway_rule(dummy_grid, 1, 1, 0)
        assert isinstance(result, (int, np.integer))

    def test_rule_returns_valid_states(self, conway_rule, dummy_grid):
        """Test that rule only returns 0 or 1."""
        for neighbours in range(9):
            for cell_state in [0, 1]:
                grid = dummy_grid.copy()
                grid[1, 1] = cell_state
                result = conway_rule(grid, 1, 1, neighbours)
                assert result in [0, 1], (
                    f"Invalid state {result} for cell_state={cell_state}, "
                    f"neighbours={neighbours}"
                )

    def test_rule_with_different_grid_sizes(self, conway_rule):
        """Test rule works with different grid sizes."""
        grid_sizes = [(3, 3), (5, 5), (10, 10), (3, 5), (7, 4)]

        for height, width in grid_sizes:
            grid = np.random.randint(0, 2, size=(height, width), dtype=np.int8)

            # Test centre cell
            centre_i, centre_j = height // 2, width // 2
            result = conway_rule(grid, centre_i, centre_j, neighbours=3)

            assert result in [0, 1], f"Failed for grid size {height}x{width}"

    def test_rule_with_edge_positions(self, conway_rule):
        """Test rule works correctly at different grid positions."""
        grid = np.array([
            [1, 1, 0, 0],
            [1, 0, 0, 0],
            [0, 0, 1, 1],
            [0, 0, 1, 0]
        ], dtype=np.int8)

        # Top-left corner (alive, 2 neighbours)
        assert conway_rule(grid, 0, 0, neighbours=2) == 1

        # Centre (dead, 3 neighbours)
        assert conway_rule(grid, 1, 1, neighbours=3) == 1

        # Bottom-right area (alive, 2 neighbours)
        assert conway_rule(grid, 2, 2, neighbours=2) == 1
