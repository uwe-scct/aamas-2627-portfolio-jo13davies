"""
Comprehensive pytest suite for Cellular Automaton exercise (10 TODOs).
Each TODO has a semantic validator that checks for correct implementation.
"""

import ast
from dataclasses import dataclass
from typing import Callable
from pathlib import Path
import pytest


STUDENT_FILES = {
    "main": "src/ca_main.py",
    "conway": "src/algos/conway.py",
    "env": "src/envs/cellular_env.py",
    "test": "tests/test_conway_rule.py"
}


@pytest.fixture(scope="session")
def student_files():
    """Load all student files into memory."""
    files = {}
    for key, filename in STUDENT_FILES.items():
        p = Path(filename)
        if not p.exists():
            pytest.skip(f"Student file not found: {filename}")
        files[key] = p.read_text(encoding="utf-8")
    return files


@pytest.fixture(scope="session")
def student_asts(student_files):
    """Parse all student files into ASTs."""
    return {key: ast.parse(code) for key, code in student_files.items()}


# ================= Validators =================

@dataclass
class TodoSpec:
    todo_id: int
    file_key: str
    description: str
    validator: Callable


def validate_todo1(asts: dict, files: dict) -> bool:
    """TODO 1: Register Conway rule in RULE_REGISTRY."""
    code = files["main"]
    # Check for RULE_REGISTRY assignment with Conway_B3_S23 key
    has_registry = "RULE_REGISTRY" in code
    has_conway_key = "Conway_B3_S23" in code or "'Conway_B3_S23'" in code or '"Conway_B3_S23"' in code
    has_conway_rule = "ConwayRule()" in code
    has_assignment = "RULE_REGISTRY[" in code and "]" in code and "=" in code
    return has_registry and has_conway_key and has_conway_rule and has_assignment


def validate_todo2(asts: dict, files: dict) -> bool:
    """TODO 2: Extract and log simulation metrics."""
    code = files["main"]
    # Check for info extraction and logging
    has_info_iteration = "info['iteration']" in code or 'info["iteration"]' in code
    has_info_live_cells = "info['live_cells']" in code or 'info["live_cells"]' in code
    has_logger = "logger.info" in code
    return has_info_iteration and has_info_live_cells and has_logger


def validate_todo3(asts: dict, files: dict) -> bool:
    """TODO 3: Initialize Conway rule parameters (survival & birth rules)."""
    code = files["conway"]
    tree = asts["conway"]

    # Find ConwayRule.__init__
    init_method = None
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "ConwayRule":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                    init_method = item
                    break

    if not init_method:
        return False

    # Check for survival_rules and birth_rules assignment
    has_survival = "self.survival_rules" in code
    has_birth = "self.birth_rules" in code
    # Check for the actual values {2, 3} and {3}
    has_survival_values = "2" in code and "3" in code
    has_birth_value = "3" in code

    return has_survival and has_birth and has_survival_values and has_birth_value


def validate_todo4(asts: dict, files: dict) -> bool:
    """TODO 4: Implement complete state transition logic (survival/birth)."""
    tree = asts["conway"]
    code = files["conway"]

    # Find ConwayRule.__call__
    call_method = None
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "ConwayRule":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "__call__":
                    call_method = item
                    break

    if not call_method:
        return False

    # Check that method uses both survival_rules and birth_rules
    uses_survival = "survival_rules" in code
    uses_birth = "birth_rules" in code

    # Check that method references the grid
    uses_grid = "grid" in code

    # Check for return statements
    has_return = any(isinstance(node, ast.Return) for node in ast.walk(call_method))

    # Check for conditional logic (if statement)
    has_if = any(isinstance(node, ast.If) for node in ast.walk(call_method))

    return uses_survival and uses_birth and uses_grid and has_return and has_if


def validate_todo5(asts: dict, files: dict) -> bool:
    """TODO 5: Implement termination condition (max_iterations check)."""
    code = files["env"]
    tree = asts["env"]

    # Find step method
    step_method = None
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and "Env" in node.name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "step":
                    step_method = item
                    break

    if not step_method:
        return False

    # Check for max_iterations comparison
    has_max_iterations = "max_iterations" in code
    has_iteration_check = "self.iteration" in code
    has_comparison = ">=" in code or ">" in code or "==" in code

    return has_max_iterations and has_iteration_check and has_comparison


def validate_todo6(asts: dict, files: dict) -> bool:
    """TODO 6: Double buffering for synchronous updates."""
    code = files["env"]
    tree = asts["env"]

    # Find step method
    step_method = None
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and "Env" in node.name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "step":
                    step_method = item
                    break

    if not step_method:
        return False

    # Check for new_grid creation using zeros_like or similar
    has_new_grid = "new_grid" in code
    has_zeros_like = "zeros_like" in code or "np.zeros_like" in code
    has_grid_ref = "self.grid" in code

    return has_new_grid and has_zeros_like and has_grid_ref


def validate_todo7(asts: dict, files: dict) -> bool:
    """TODO 7: Spatial iteration and rule application."""
    code = files["env"]
    tree = asts["env"]

    # Find step method
    step_method = None
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and "Env" in node.name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "step":
                    step_method = item
                    break

    if not step_method:
        return False

    # Check for nested loops (spatial iteration)
    has_for_loop = any(isinstance(node, ast.For) for node in ast.walk(step_method))

    # Check for neighbour counting
    has_count_neighbours = "count_neighbours" in code

    # Check for rule application
    has_update_rule = "update_rule" in code or "self.update_rule" in code

    return has_for_loop and has_count_neighbours and has_update_rule


def validate_todo8(asts: dict, files: dict) -> bool:
    """TODO 8: Update environment state and compute termination."""
    code = files["env"]
    tree = asts["env"]

    # Find step method
    step_method = None
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and "Env" in node.name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "step":
                    step_method = item
                    break

    if not step_method:
        return False

    # Check for grid update (self.grid = new_grid)
    has_grid_update = "self.grid = new_grid" in code or "self.grid=new_grid" in code

    # Check for iteration increment
    has_iteration_increment = "self.iteration +=" in code or "self.iteration+=" in code

    # Check for terminated computation
    has_terminated = "terminated" in code

    return has_grid_update and has_iteration_increment and has_terminated


def validate_todo9(asts: dict, files: dict) -> bool:
    """TODO 9: Validate rule properties against YAML spec in test."""
    code = files["test"]
    tree = asts["test"]

    # Find test_rule_initialisation method
    test_method = None
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and "TestConwayRule" in node.name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "test_rule_initialisation":
                    test_method = item
                    break

    if not test_method:
        return False

    # Check for assertions on name, survival_rules, birth_rules
    has_name_assert = "assert" in code and "name" in code and "properties['name']" in code
    has_survival_assert = "assert" in code and "survival_rules" in code and "properties['survival_rules']" in code
    has_birth_assert = "assert" in code and "birth_rules" in code and "properties['birth_rules']" in code

    # Check that pass statement is removed (student added real code)
    has_only_pass = code.count("pass") > 0 and not (has_name_assert or has_survival_assert or has_birth_assert)

    return has_name_assert and has_survival_assert and has_birth_assert and not has_only_pass


def validate_todo10(asts: dict, files: dict) -> bool:
    """TODO 10: Implement pattern evolution test logic."""
    code = files["test"]
    tree = asts["test"]

    # Find test_pattern_evolution method
    test_method = None
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and "TestConwayRule" in node.name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "test_pattern_evolution":
                    test_method = item
                    break

    if not test_method:
        return False

    # Check for nested loops (spatial iteration over grid)
    has_nested_loops = code.count("for i in range") > 0 and code.count("for j in range") > 0

    # Check for neighbour counting logic
    has_neighbour_loop = "for di in" in code and "for dj in" in code
    has_skip_center = "di == 0 and dj == 0" in code or "di==0 and dj==0" in code
    has_bounds_check = "0 <= ni" in code or "0<=ni" in code

    # Check for rule application
    has_rule_call = "conway_rule(initial" in code or "conway_rule( initial" in code

    return has_nested_loops and has_neighbour_loop and has_skip_center and has_bounds_check and has_rule_call


# ================= TODO Specifications =================

TODO_SPECS = [
    TodoSpec(1, "main", "Register Conway rule in RULE_REGISTRY", validate_todo1),
    TodoSpec(2, "main", "Log simulation metrics", validate_todo2),
    TodoSpec(3, "conway", "Initialise Conway parameters", validate_todo3),
    TodoSpec(4, "conway", "State transition logic", validate_todo4),
    TodoSpec(5, "env", "Termination condition", validate_todo5),
    TodoSpec(6, "env", "Double buffering", validate_todo6),
    TodoSpec(7, "env", "Spatial iteration + rule application", validate_todo7),
    TodoSpec(8, "env", "Update state + termination", validate_todo8),
    TodoSpec(9, "test", "Validate rule properties in test", validate_todo9),
    TodoSpec(10, "test", "Implement pattern evolution test", validate_todo10),
]


# ================= Tests =================

@pytest.mark.parametrize(
    "todo_id,file_key,description,validator",
    [(s.todo_id, s.file_key, s.description, s.validator) for s in TODO_SPECS],
    ids=[f"TODO_{s.todo_id}" for s in TODO_SPECS]
)
def test_todo(todo_id, file_key, description, validator, student_asts, student_files):
    """Parametrized test for all TODOs."""
    result = validator(student_asts, student_files)
    assert result, (
        f"\n{'='*70}\n"
        f"TODO {todo_id} INCOMPLETE\n"
        f"{'='*70}\n"
        f"File: {STUDENT_FILES[file_key]}\n"
        f"Task: {description}\n"
        f"{'='*70}\n"
        f"Refer to TODO.md for detailed implementation guidance.\n"
    )
