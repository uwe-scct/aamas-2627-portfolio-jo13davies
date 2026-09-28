# Required imports
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from typing import Annotated, List, Literal
from typing_extensions import TypedDict
from pydantic import BaseModel, Field
import os
import operator

# Import utility functions
from wf_utils import load_config, get_format, print_panel, save_png, print_rule, console, read_docs


# Load configuration
config = load_config("bridge_config.yaml")

# Initialize API
os.environ['GOOGLE_API_KEY'] = config['api']['api_key']
llm = ChatGoogleGenerativeAI(model=config['api']['model'])


# Pydantic models. Pydantic is a data validation library that uses Python type annotations. It works by defining classes that inherit from BaseModel. Then you can create instances of these classes and Pydantic will validate the data types and structure based on the type annotations.



# TODO 1: state definition 






# Initialize structured output models
insight_evaluator = llm.with_structured_output(InsightFeedback)
splitter = llm.with_structured_output(ClassifiedConditionList)


# TODO 2: define key agents - doc screening officer

def screening_checker(state: BridgeAssessmentState):
    """Evaluate the insights extracted from documents"""
    requirements = config['workflow']['screening']['requirements']
    assessment = insight_evaluator.invoke(
        f"Check the insights: {state['insights']} are {requirements} "
        f"for {state['task']} and concisely explain why"
    )
    
    format_key = 'evaluation_accepted' if assessment.result == "Strong" else 'evaluation_rejected'
    fmt = get_format(config, format_key)
    print_panel(f"{fmt['icon']} Result: {assessment.result}\n\n{assessment.rationale}", config, format_key)
    
    return {"result": assessment.result, "rationale": assessment.rationale}


def route_screening_task(state: BridgeAssessmentState):
    """Route task based on screening evaluation"""
    routes = config['workflow']['routes']
    return routes['accepted'] if state.get("result") == "Strong" else routes['rejected']


# TODO 2: define key agents - orchestrator


def assign_specialists(state: BridgeAssessmentState):
    """Assign specialists to each perspective"""
    # Group classified conditions by perspective
    grouped_conditions = {}
    

    # TODO 1: Group classified conditions by perspective

    for classified_condition in state["classified_condition_list"]:
        perspective = classified_condition.perspective
        if perspective not in grouped_conditions:
            grouped_conditions[perspective] = []
        grouped_conditions[perspective].append(classified_condition.condition_details)
    
    # Assign specialist to each perspective using Send for parallel processing
    return [
        Send("assess_condition", {"condition": grouped_conditions[perspective], "perspective": perspective})
        for perspective in grouped_conditions.keys()
    ]


def assess_condition(state: ConditionState):
    """Assess condition from specific perspective"""
    condition_details = state["condition"]
    condition_details_str = "\n".join([f"- {cd}" for cd in condition_details])
    
    response = llm.with_structured_output(Condition).invoke([
        SystemMessage(
            content=f"Assess the condition of the entire bridge from condition_details: {condition_details_str}."
        ),
        HumanMessage(
            content=f"From the perspective of {state['perspective']}"
        ),
    ])
    
    print_panel(
        f"Perspective: {response.perspective}\nRating: {response.rating_condition}\n\n{response.summary_condition}",
        config,
        'specialist',
        use_markdown=True
    )
    
    return {"condition": [response]}

# TODO 2: define key agents - synthesiser


def create_bridge_assessment_workflow():
    """Create bridge assessment workflow"""
    mas_workflow = StateGraph(BridgeAssessmentState)
    routes = config['workflow']['routes']
    

    

    # TODO 3: Add nodes to the workflow
 
    
    # TODO 4: Add simple edges to the workflow
  
    
    # TODO 5: Add conditional edges
    
    
    return mas_workflow.compile()


def main():
    """Run bridge assessment workflow"""
    bridge_wf = create_bridge_assessment_workflow()
    
    # Save workflow diagram
    save_png(bridge_wf, filename="bridge_assessment_workflow.png")
    
    # Load example configuration
    scenario = config['scenarios']['maintenance_assessment']
    print_rule(scenario['title'], scenario['color'])
    
    
    # TODO 6: Load documents
   
    
    
    # Display loaded documents
    doc_summary = f"Loaded {len(docs)} documents:\n" + "\n".join([f"- {name}" for name, _ in docs])
    print_panel(doc_summary, config, 'docs_loaded')
    console.print()
    
    # Concatenate all docs for processing
    docs_content = "\n\n".join([f"Document: {name}\n{content}" for name, content in docs])
    
    # TODO 7: Run workflow

    
    # Display final result
    console.print("\n")
    print_panel(f"Final Report:\n\n{state['final_report']}", config, 'workflow_complete', use_markdown=True)
    
    return state


if __name__ == "__main__":
    main()