import pytest
import yaml
import numpy as np
from pathlib import Path
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

@pytest.fixture(scope="session")
def test_data_dir():
    """Return the path to the test data directory."""
    return Path(__file__).parent / "data"


@pytest.fixture(scope="session")
def load_yaml_data(test_data_dir):
    """
    Factory fixture to load YAML test data files.
    Returns a function that loads a specific YAML file.
    """
    def _load_yaml(filename: str) -> dict:
        """Load YAML file from test_data directory."""
        file_path = test_data_dir / filename
        if not file_path.exists():
            raise FileNotFoundError(f"Test data file not found: {file_path}")
        
        with open(file_path, 'r') as f:
            return yaml.safe_load(f)
    
    return _load_yaml


@pytest.fixture(scope="session")
def conway_test_data(load_yaml_data):
    """Load Conway rule test data."""
    return load_yaml_data("conway_rule_tests.yaml")


@pytest.fixture(scope="session")
def get_test_cases():
    """
    Factory fixture to extract specific test cases from test data.
    Returns a function that retrieves test cases by category.
    """
    def _get_cases(test_data: dict, category: str) -> list:
        """
        Extract test cases from loaded test data.
        
        Args:
            test_data: Loaded YAML test data
            category: Category key to extract (e.g., 'rule_logic', 'pattern_tests')
            
        Returns:
            List of test case dictionaries or tuples
        """
        # Handle nested structure (e.g., conway_test_data['conway_rule_tests']['rule_logic'])
        if isinstance(test_data, dict):
            # Try direct access first
            if category in test_data:
                return test_data[category]
            
            # Try nested access (look in first-level values)
            for key, value in test_data.items():
                if isinstance(value, dict) and category in value:
                    return value[category]
        
        raise KeyError(f"Category '{category}' not found in test data")
    
    return _get_cases


@pytest.fixture
def create_grid():
    """
    Factory fixture to create numpy grids from list representations.
    Useful for converting YAML grid data to numpy arrays.
    """
    def _create_grid(grid_data: list) -> np.ndarray:
        """
        Convert list representation to numpy array.
        
        Args:
            grid_data: List of lists representing the grid
            
        Returns:
            numpy array with dtype int8
        """
        return np.array(grid_data, dtype=np.int8)
    
    return _create_grid


@pytest.fixture
def conway_rule():
    """Fixture providing a ConwayRule instance."""
    from ca.src.algos.conway import ConwayRule
    return ConwayRule()


@pytest.fixture
def dummy_grid():
    """Fixture providing a simple 3x3 grid for testing."""
    return np.zeros((3, 3), dtype=np.int8)


@pytest.fixture
def parse_rule_logic():
    """
    Factory fixture to parse truth table format rule logic.
    Converts [cell_state, neighbours, expected] tuples into named dictionaries.
    """
    def _parse(rule_logic_list: list) -> list:
        """
        Parse truth table format into structured test cases.
        
        Args:
            rule_logic_list: List of [cell_state, neighbours, expected] tuples
            
        Returns:
            List of dictionaries with 'cell_state', 'neighbours', 'expected' keys
        """
        return [
            {
                'cell_state': case[0],
                'neighbours': case[1],
                'expected': case[2]
            }
            for case in rule_logic_list
        ]
    
    return _parse