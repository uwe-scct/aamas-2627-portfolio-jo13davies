"""Minimal unit tests for Bridge Assessment Workflow"""

import pytest
from unittest.mock import Mock, patch, MagicMock
from bridge_condition_wf_main import (
    doc_screening_officer,
    screening_checker,
    route_screening_task,
    orchestrator,
    assign_specialists,
    create_bridge_assessment_workflow,
    ClassifiedCondition,
    ClassifiedConditionList
)


# Test data
TEST_DOCS = """
Document: bridge_report.md
Bridge ID: BR-001
Structural condition: Good
Drainage condition: Poor
Surface condition: Fair
"""

TEST_CASES = [
    {
        "name": "strong_insights",
        "state": {
            "docs": TEST_DOCS,
            "task": "Assess bridge condition",
            "insights": "Structural: Good, Drainage: Poor, Surface: Fair",
            "result": "",
            "rationale": ""
        },
        "expected_result": "Strong"
    },
    {
        "name": "weak_insights",
        "state": {
            "docs": TEST_DOCS,
            "task": "Assess bridge condition",
            "insights": "Bridge looks okay",
            "result": "",
            "rationale": ""
        },
        "expected_result": "Weak"
    }
]


@pytest.fixture
def mock_llm():
    """Mock LLM for testing"""
    with patch('bridge_condition_wf_main.llm') as mock:
        yield mock


@pytest.fixture
def mock_evaluator():
    """Mock insight evaluator for testing"""
    with patch('bridge_condition_wf_main.insight_evaluator') as mock:
        yield mock


@pytest.fixture
def mock_splitter():
    """Mock splitter for testing"""
    with patch('bridge_condition_wf_main.splitter') as mock:
        yield mock


class TestDocScreeningOfficer:
    """Test doc_screening_officer function"""
    
    def test_screening_officer_returns_insights(self, mock_llm):
        """Test that doc_screening_officer returns insights"""
        mock_response = Mock()
        mock_response.content = "Extracted insights"
        mock_llm.invoke.return_value = mock_response
        
        state = {"docs": TEST_DOCS, "task": "Assess bridge"}
        result = doc_screening_officer(state)
        
        assert "insights" in result
        assert result["insights"] == "Extracted insights"
        mock_llm.invoke.assert_called_once()


class TestScreeningChecker:
    """Test screening_checker function"""
    
    @pytest.mark.parametrize("test_case", TEST_CASES, ids=[tc["name"] for tc in TEST_CASES])
    def test_screening_checker_returns_result(self, mock_evaluator, test_case):
        """Test that screening_checker returns result and rationale"""
        mock_assessment = Mock()
        mock_assessment.result = test_case["expected_result"]
        mock_assessment.rationale = "Test rationale"
        mock_evaluator.invoke.return_value = mock_assessment
        
        result = screening_checker(test_case["state"])
        
        assert "result" in result
        assert "rationale" in result
        assert result["result"] == test_case["expected_result"]


class TestRouteScreeningTask:
    """Test route_screening_task function"""
    
    @pytest.mark.parametrize("result,expected_route", [
        ("Strong", "Accepted"),
        ("Weak", "Rejected + Feedback")
    ])
    def test_route_screening_task_returns_correct_route(self, result, expected_route):
        """Test that route_screening_task returns correct route"""
        state = {"result": result}
        route = route_screening_task(state)
        
        assert route == expected_route


class TestOrchestrator:
    """Test orchestrator function"""
    
    def test_orchestrator_returns_classified_conditions(self, mock_splitter):
        """Test that orchestrator returns classified condition list"""
        mock_conditions = [
            ClassifiedCondition(
                condition_details="Poor drainage",
                perspective="drainage",
                section="main deck"
            ),
            ClassifiedCondition(
                condition_details="Good structure",
                perspective="structural",
                section="span 1"
            )
        ]
        mock_result = Mock()
        mock_result.classified_condition_list = mock_conditions
        mock_splitter.invoke.return_value = mock_result
        
        state = {"insights": "Test insights"}
        result = orchestrator(state)
        
        assert "classified_condition_list" in result
        assert len(result["classified_condition_list"]) == 2


class TestAssignSpecialists:
    """Test assign_specialists function"""
    
    def test_assign_specialists_creates_sends(self):
        """Test that assign_specialists creates Send objects for each perspective"""
        classified_conditions = [
            ClassifiedCondition(
                condition_details="Poor drainage",
                perspective="drainage",
                section="main deck"
            ),
            ClassifiedCondition(
                condition_details="Good structure",
                perspective="structural",
                section="span 1"
            )
        ]
        
        state = {"classified_condition_list": classified_conditions}
        sends = assign_specialists(state)
        
        assert len(sends) == 2
        assert all(hasattr(send, '__class__') for send in sends)


class TestWorkflowCreation:
    """Test workflow creation"""
    
    def test_create_bridge_assessment_workflow_returns_compiled_graph(self):
        """Test that create_bridge_assessment_workflow returns a compiled graph"""
        workflow = create_bridge_assessment_workflow()
        
        assert workflow is not None
        assert hasattr(workflow, 'invoke')