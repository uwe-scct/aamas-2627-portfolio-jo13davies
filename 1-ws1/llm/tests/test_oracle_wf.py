"""Minimal unit tests for Oracle Workflow"""

import pytest
from unittest.mock import Mock, patch, MagicMock
from src.oracle_wf_main import (
    llm_caller,
    llm_evaluator,
    route_task,
    create_oracle_workflow
)


# Test data
TEST_CASES = [
    {
        "name": "simple_question_correct",
        "state": {"question": "What is 2+2?", "output": "", "feedback": "", "correct": ""},
        "expected_output": "4",
        "expected_grade": "Correct"
    },
    {
        "name": "question_with_feedback",
        "state": {"question": "What is 2+2?", "output": "5", "feedback": "Wrong answer", "correct": "Incorrect"},
        "expected_output": "4",
        "expected_grade": "Correct"
    }
]


@pytest.fixture
def mock_llm():
    """Mock LLM for testing"""
    with patch('oracle_wf_main.llm') as mock:
        yield mock


@pytest.fixture
def mock_evaluator():
    """Mock evaluator for testing"""
    with patch('oracle_wf_main.evaluator') as mock:
        yield mock


class TestLLMEvaluator:
    """Test llm_evaluator function"""
    
    def test_evaluator_returns_correct_grade(self, mock_evaluator):
        """Test that evaluator returns grade and feedback"""
        mock_feedback = Mock()
        mock_feedback.grade = "Correct"
        mock_feedback.explanation = "Answer is correct"
        mock_evaluator.invoke.return_value = mock_feedback
        
        state = {"output": "4", "question": "What is 2+2?"}
        result = llm_evaluator(state)
        
        assert "correct" in result
        assert "feedback" in result
        assert result["correct"] == "Correct"
        


class TestRouteTask:
    """Test route_task function"""
    
    @pytest.mark.parametrize("grade,expected_route", [
        ("Correct", "Accepted"),
        ("Incorrect", "Rejected + Feedback")
    ])
    def test_route_task_returns_correct_route(self, grade, expected_route):
        """Test that route_task returns correct route based on grade"""
        state = {"correct": grade}
        result = route_task(state)
        
        assert result == expected_route


class TestWorkflowCreation:
    """Test workflow creation"""
    
    def test_create_oracle_workflow_returns_compiled_graph(self):
        """Test that create_oracle_workflow returns a compiled graph"""
        workflow = create_oracle_workflow()
        
        assert workflow is not None
        assert hasattr(workflow, 'invoke')