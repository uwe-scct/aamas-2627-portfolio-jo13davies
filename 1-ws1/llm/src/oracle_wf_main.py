# Required imports
from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI
from typing import Literal
from typing_extensions import TypedDict
from pydantic import BaseModel, Field
import os
from pathlib import Path

# Import utility functions
from wf_utils import get_format, print_panel, save_png, run_wf, console, load_config



config = load_config()

# Initialize API
os.environ['GOOGLE_API_KEY'] = config['api']['api_key']
llm = ChatGoogleGenerativeAI(model=config['api']['model'])

# Global context variable
context = ""


def set_context(ctx: str):
    """Set the global context variable"""
    global context
    context = ctx


# State definition
class State(TypedDict):
    """Simple state for oracle workflow example"""
    question: str
    output: str
    feedback: str
    correct: str


def llm_caller(state: State):
    """Call LLM with task and optional feedback"""
    if state.get("feedback"):
        prompt = f"Complete the task: {state['question']} taking into account the feedback: {state['feedback']}"
        print_panel(f"Retrying with feedback:\n{state['feedback']}", config, 'oracle_feedback')
    else:
        prompt = f"Complete the task: {state['question']}"
        fmt = get_format(config, 'user_question')
        print_panel(f"{fmt['icon']} {state['question']}", config, 'user_question')
    
    msg = llm.invoke(prompt)
    print_panel(msg.content, config, 'llm_response', use_markdown=True)
    
    return {"output": msg.content}


class Feedback(BaseModel):
    """Feedback structure for evaluation"""
    grade: Literal["Correct", "Incorrect"] = Field(description="The grade of the answer")
    explanation: str = Field(description="An explanation for the grade")


evaluator = llm.with_structured_output(Feedback)


def llm_evaluator(state: State):
    """Evaluate the output of the language model"""
    criteria = config['workflow']['evaluation']['criteria']
    grade = evaluator.invoke(
        f"Grade the answer: {state['output']} on the basis that {criteria} "
        f"considering context {context} and explain grade"
    )
    
    format_key = 'evaluation_correct' if grade.grade == "Correct" else 'evaluation_incorrect'
    fmt = get_format(config, format_key)
    print_panel(f"{fmt['icon']} Grade: {grade.grade}\n\n{grade.explanation}", config, format_key)
    
    return {"correct": grade.grade, "feedback": grade.explanation}


def route_task(state: State):
    """Route task based on evaluation result"""
    routes = config['workflow']['routes']
    return routes['accepted'] if state.get("correct") == "Correct" else routes['rejected']


def create_oracle_workflow():
    """Create simple oracle workflow"""
    oracle_graph = StateGraph(State)
    routes = config['workflow']['routes']
    
    oracle_graph.add_node("llm_caller", llm_caller)
    oracle_graph.add_node("llm_evaluator", llm_evaluator)
    
    oracle_graph.add_edge(START, "llm_caller")
    oracle_graph.add_edge("llm_caller", "llm_evaluator")
    oracle_graph.add_conditional_edges(
        "llm_evaluator", 
        route_task,
        {routes['accepted']: END, routes['rejected']: "llm_caller"}
    )
    
    return oracle_graph.compile()


def main():
    """Run oracle workflow example"""
    oracle_wf = create_oracle_workflow()
    
    # Save workflow diagram
    save_png(oracle_wf, filename="oracle_workflow.png")
    
    # Example without context
    run_wf(oracle_wf, config, config['examples']['without_context'], context_setter=set_context)
    
    # Example with context
    console.print("\n")
    run_wf(
        oracle_wf, 
        config,
        config['examples']['with_context'],
        context_text=config['examples']['with_context']['context'],
        context_setter=set_context
    )


if __name__ == "__main__":
    main()