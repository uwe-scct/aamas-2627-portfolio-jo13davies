"""
Test file for Bridge Condition Assessment Workflow TODOs.
This file contains pytest functions to validate the implementation of the bridge assessment workflow.
"""

import pytest
import ast
from pathlib import Path
from unittest.mock import Mock, MagicMock, patch
from typing import List

# Try to import the workflow components
try:
    from src.bridge_condition_wf_main import (
        assign_specialists,
        synthesiser,
        create_bridge_assessment_workflow,
        BridgeAssessmentState,
        ClassifiedCondition,
        ClassifiedConditionList,
        Condition,
        ConditionState,
        InsightFeedback,
        doc_screening_officer,
        orchestrator
    )
    IMPORTS_AVAILABLE = True
except ImportError:
    try:
        from bridge_condition_wf_main import (
            assign_specialists,
            synthesiser,
            create_bridge_assessment_workflow,
            BridgeAssessmentState,
            ClassifiedCondition,
            ClassifiedConditionList,
            Condition,
            ConditionState,
            InsightFeedback,
            doc_screening_officer,
            orchestrator
        )
        IMPORTS_AVAILABLE = True
    except ImportError:
        IMPORTS_AVAILABLE = False


SOLUTION_FILE = "llm/src/bridge_condition_wf_main.py"


@pytest.fixture(scope="session")
def solution_code():
    """Load solution code for AST analysis."""
    # Try multiple possible paths depending on where pytest is run from
    possible_paths = [
        Path(SOLUTION_FILE),                          # From project root
        Path("src/bridge_condition_wf_main.py"),     # From llm directory
        Path("bridge_condition_wf_main.py"),          # Direct
        Path("../src/bridge_condition_wf_main.py")   # From tests directory
    ]
    
    for p in possible_paths:
        if p.exists():
            return p.read_text(encoding="utf-8")
    
    pytest.skip(f"solution file not found. Tried: {[str(p) for p in possible_paths]}")
    return ""  # Never reached but keeps type checker happy


@pytest.fixture(scope="session")
def solution_ast(solution_code):
    """Parse solution code into AST."""
    return ast.parse(solution_code)


def create_mock_classified_conditions():
    """Create mock classified conditions for testing."""
    mock_condition_1 = Mock(spec=ClassifiedCondition)
    mock_condition_1.perspective = "Surface"
    mock_condition_1.condition_details = "Surface deterioration on main span"
    mock_condition_1.section = "Main Span"
    
    mock_condition_2 = Mock(spec=ClassifiedCondition)
    mock_condition_2.perspective = "Surface"
    mock_condition_2.condition_details = "Cracks on side span 1"
    mock_condition_2.section = "Side Span 1"
    
    mock_condition_3 = Mock(spec=ClassifiedCondition)
    mock_condition_3.perspective = "Drainage"
    mock_condition_3.condition_details = "Blocked drainage on side span 2"
    mock_condition_3.section = "Side Span 2"
    
    return [mock_condition_1, mock_condition_2, mock_condition_3]


@pytest.mark.skipif(not IMPORTS_AVAILABLE, reason="Bridge workflow modules not available")
def test_todo_1_state_definitions(solution_code):
    """Test TODO 1: State definitions are properly implemented."""
    def assert_model_fields(model, required_fields, model_name):
        assert hasattr(model, 'model_fields'), f"{model_name} should be a Pydantic model"
        for field in required_fields:
            assert field in model.model_fields, f"{model_name} should have '{field}' field"

    models_to_fields = [
        (ClassifiedCondition, ['condition_details', 'perspective', 'section']),
        (ClassifiedConditionList, ['classified_condition_list']),
        (ConditionState, ['condition', 'perspective']),
        (Condition, ['summary_condition', 'perspective', 'rating_condition']),
        (InsightFeedback, ['result', 'rationale']),
    ]

    for model, fields in models_to_fields:
        assert_model_fields(model, fields, model.__name__)
    
    # Check BridgeAssessmentState exists
    assert BridgeAssessmentState is not None, "BridgeAssessmentState should be defined"


@pytest.mark.skipif(not IMPORTS_AVAILABLE, reason="Bridge workflow modules not available")
def test_todo_2_define_key_agents(solution_code):
    """Test TODO 2: Key agents are properly defined."""
    # Check doc_screening_officer exists and is callable
    assert callable(doc_screening_officer), "doc_screening_officer should be a callable function"
    
    # Check orchestrator exists and is callable
    assert callable(orchestrator), "orchestrator should be a callable function"
    
    # Check synthesiser exists and is callable
    assert callable(synthesiser), "synthesiser should be a callable function"
    
    # Test doc_screening_officer with mock state
    with patch('src.bridge_condition_wf_main.llm') as mock_llm:
        mock_response = Mock()
        mock_response.content = "Test insights extracted"
        mock_llm.invoke.return_value = mock_response
        
        state = {
            "docs": "Test documents",
            "task": "Extract bridge conditions",
            "insights": "",
            "rationale": ""
        }
        
        result = doc_screening_officer(state)
        assert "insights" in result, "doc_screening_officer should return insights"
        assert result["insights"] == "Test insights extracted"
    
    # Test synthesiser concatenates conditions
    mock_condition_1 = Mock(spec=Condition)
    mock_condition_1.perspective = "Surface"
    mock_condition_1.rating_condition = "2"
    
    mock_condition_2 = Mock(spec=Condition)
    mock_condition_2.perspective = "Drainage"
    mock_condition_2.rating_condition = "1"
    
    state_synth = {
        "condition": [mock_condition_1, mock_condition_2],
        "docs": "Test",
        "task": "Test",
        "insights": "Test"
    }
    
    with patch('src.bridge_condition_wf_main.llm') as mock_llm:
        mock_response = Mock()
        mock_response.content = "Maintenance required in 6 months"
        mock_llm.invoke.return_value = mock_response
        
        result = synthesiser(state_synth)
        assert "final_report" in result, "synthesiser should return final_report"
        
        # Check that conditions were concatenated
        call_args = mock_llm.invoke.call_args[0][0]
        assert "Surface" in call_args and "2" in call_args, \
            "synthesiser should concatenate perspective and rating"


@pytest.mark.skipif(not IMPORTS_AVAILABLE, reason="Bridge workflow modules not available")
def test_todo_3_add_nodes_to_workflow(solution_code):
    """Test TODO 3: Add nodes to the workflow."""
    # Check that add_node is called for all required nodes
    required_nodes = [
        "doc_screening_officer",
        "screening_checker",
        "assess_condition",
        "orchestrator",
        "synthesiser"
    ]
    
    for node in required_nodes:
        assert f'add_node("{node}"' in solution_code or f"add_node('{node}'" in solution_code, \
            f"Node '{node}' should be added to workflow"
    
    # Test workflow creation
    workflow = create_bridge_assessment_workflow()
    assert workflow is not None, "Workflow should be created"
    
    graph = workflow.get_graph()
    node_names = [node.name for node in graph.nodes.values()]
    
    for node in required_nodes:
        assert node in node_names, f"Node '{node}' should be in the workflow graph"


@pytest.mark.skipif(not IMPORTS_AVAILABLE, reason="Bridge workflow modules not available")
def test_todo_4_add_simple_edges_to_workflow(solution_code):
    """Test TODO 4: Add simple edges to the workflow."""
    # Check that add_edge is called for required edges
    assert 'add_edge(START, "doc_screening_officer")' in solution_code or \
           "add_edge(START, 'doc_screening_officer')" in solution_code, \
           "Should have edge from START to doc_screening_officer"
    
    assert 'add_edge("doc_screening_officer", "screening_checker")' in solution_code or \
           "add_edge('doc_screening_officer', 'screening_checker')" in solution_code, \
           "Should have edge from doc_screening_officer to screening_checker"
    
    assert 'add_edge("assess_condition", "synthesiser")' in solution_code or \
           "add_edge('assess_condition', 'synthesiser')" in solution_code, \
           "Should have edge from assess_condition to synthesiser"
    
    assert 'add_edge("synthesiser", END)' in solution_code or \
           "add_edge('synthesiser', END)" in solution_code, \
           "Should have edge from synthesiser to END"
    
    # Test workflow edges
    workflow = create_bridge_assessment_workflow()
    graph = workflow.get_graph()
    edges = [(edge.source, edge.target) for edge in graph.edges]
    
    assert ("__start__", "doc_screening_officer") in edges, \
        "Should have edge from START to doc_screening_officer"
    assert ("doc_screening_officer", "screening_checker") in edges, \
        "Should have edge from doc_screening_officer to screening_checker"
    assert ("assess_condition", "synthesiser") in edges, \
        "Should have edge from assess_condition to synthesiser"
    assert ("synthesiser", "__end__") in edges, \
        "Should have edge from synthesiser to END"


@pytest.mark.skipif(not IMPORTS_AVAILABLE, reason="Bridge workflow modules not available")
def test_todo_5_add_conditional_edges(solution_code):
    """Test TODO 5: Add conditional edges."""
    # Check that add_conditional_edges is called
    assert "add_conditional_edges" in solution_code, \
        "Should use add_conditional_edges for conditional routing"
    
    # Check for screening_checker conditional edge
    assert '"screening_checker"' in solution_code or "'screening_checker'" in solution_code, \
        "Should have conditional edge from screening_checker"
    
    # Check for orchestrator conditional edge
    assert '"orchestrator"' in solution_code or "'orchestrator'" in solution_code, \
        "Should have conditional edge from orchestrator"
    
    # Test workflow conditional edges
    workflow = create_bridge_assessment_workflow()
    graph = workflow.get_graph()
    edges = [(edge.source, edge.target) for edge in graph.edges]
    
    # Check screening_checker has multiple outgoing edges (conditional)
    screening_edges = [e for e in edges if e[0] == "screening_checker"]
    assert len(screening_edges) >= 2, \
        "screening_checker should have at least 2 outgoing edges (conditional)"
    
    screening_targets = [e[1] for e in screening_edges]
    assert "orchestrator" in screening_targets, \
        "screening_checker should route to orchestrator (accepted)"
    assert "doc_screening_officer" in screening_targets, \
        "screening_checker should route back to doc_screening_officer (rejected)"
    
    # Check orchestrator routes to assess_condition
    orchestrator_edges = [e for e in edges if e[0] == "orchestrator"]
    assert len(orchestrator_edges) > 0, "orchestrator should have outgoing edges"
    orchestrator_targets = [e[1] for e in orchestrator_edges]
    assert "assess_condition" in orchestrator_targets, \
        "orchestrator should route to assess_condition"
    
    # Test assign_specialists function (required for orchestrator conditional edge)
    state = {
        "classified_condition_list": create_mock_classified_conditions(),
        "condition": [],
        "docs": "Test documents",
        "task": "Assess bridge",
        "insights": "Test insights"
    }
    
    result = assign_specialists(state)
    
    # Check result is a list of Send objects
    assert isinstance(result, list), "assign_specialists should return a list"
    assert len(result) == 2, "Should have 2 perspectives (Surface and Drainage)"
    
    from langgraph.types import Send
    for item in result:
        assert isinstance(item, Send), "Each item should be a Send object"
        assert item.node == "assess_condition", "Send should target assess_condition"
        assert "condition" in item.arg, "Send arg should contain condition"
        assert "perspective" in item.arg, "Send arg should contain perspective"
    
    # Verify grouping
    perspectives_dict = {item.arg["perspective"]: item.arg["condition"] for item in result}
    assert "Surface" in perspectives_dict, "Surface perspective should be present"
    assert "Drainage" in perspectives_dict, "Drainage perspective should be present"
    assert len(perspectives_dict["Surface"]) == 2, "Surface should have 2 conditions"
    assert len(perspectives_dict["Drainage"]) == 1, "Drainage should have 1 condition"


@pytest.mark.skipif(not IMPORTS_AVAILABLE, reason="Bridge workflow modules not available")
def test_todo_6_load_inspection_reports(solution_code):
    """Test TODO 6: Load inspection reports from documents folder."""
    # Check that read_docs is imported and used
    assert "read_docs" in solution_code, "Should import read_docs utility function"
    
    # Check that docs_path is loaded from config
    assert "docs_path" in solution_code, "Should define docs_path variable"
    assert "config['paths']['docs_folder']" in solution_code or \
           'config["paths"]["docs_folder"]' in solution_code, \
           "Should load docs_path from config"
    
    # Check that read_docs is called with docs_path
    assert "read_docs(docs_path)" in solution_code, \
        "Should call read_docs with docs_path"
    
    # Check that docs variable is assigned
    assert "docs = read_docs" in solution_code, \
        "Should assign result of read_docs to docs variable"


@pytest.mark.skipif(not IMPORTS_AVAILABLE, reason="Bridge workflow modules not available")
def test_todo_7_run_workflow(solution_code):
    """Test TODO 7: Run workflow with proper invocation."""
    # First verify the complete workflow structure is in place (prerequisite for running)
    workflow = create_bridge_assessment_workflow()
    assert workflow is not None, "Workflow must be created before it can be run"
    
    graph = workflow.get_graph()
    node_names = [node.name for node in graph.nodes.values()]
    edges = [(edge.source, edge.target) for edge in graph.edges]
    
    # Verify all required nodes exist
    required_nodes = [
        "doc_screening_officer",
        "screening_checker",
        "orchestrator",
        "assess_condition",
        "synthesiser"
    ]
    
    for node in required_nodes:
        assert node in node_names, f"Node '{node}' must exist in workflow to run it"
    
    # Verify START and END
    assert "__start__" in node_names, "Workflow should have START"
    assert "__end__" in node_names, "Workflow should have END"
    
    # Verify feedback loop exists
    assert ("screening_checker", "doc_screening_officer") in edges, \
        "Should have feedback loop from screening_checker to doc_screening_officer"
    
    # Verify parallel processing exists
    assert ("orchestrator", "assess_condition") in edges, \
        "Should have parallel processing from orchestrator to assess_condition"
    
    # Now check the workflow invocation code
    assert ".invoke(" in solution_code, "Should invoke the workflow"
    
    # Check that invoke is called with docs and task
    assert '"docs"' in solution_code or "'docs'" in solution_code, \
        "Should pass 'docs' to workflow"
    assert '"task"' in solution_code or "'task'" in solution_code, \
        "Should pass 'task' to workflow"
    
    # Check that state is assigned from workflow result
    assert "state = " in solution_code and ".invoke(" in solution_code, \
        "Should assign workflow result to state variable"
    
    # Check that docs_content is used
    assert "docs_content" in solution_code, \
        "Should use docs_content variable for concatenated documents"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])