## ws1 - a4 - Case Study: Maintenance of City Road Infrastructures

You have been tasked with the development a LLM MAS for automation of the process to determine when the *Clifton Bridge* requires maintenance.

![](llm/img/bridge.png)

The maintenance timeframe is based on the condition of the bridge from different perspectives. Although, the bridge is a complex structure, we will focus this study in the **surface** and the **drainage system**. 

Expert companies are responsible of regularly inspecting the condition of the bridge. At the end of their work, they submit inspection reports indicating their observations. 

You will build a LLM MAS that will leverage the capabilities of LLMs to process these documents, organise and extract the relevant information that will allow you to recommend a timeframe for bridge maintenance.



### Inspection Reports

The reports produced by the inspection companies have been stored in the [``llm/data``](llm/data) folder. The reports are as follows:



| Company| Section Inspected| Perspective Inspected | Date|
|-----------------------------------------|---------------------------------------------|----------------------|------------------|
| Systematic Inspection  Solutions Ltd.   | Main span (section)                         | Drainage and Surface  | 15-March-2025    |
| AquaFlow Public  Drainage Services Ltd. | Side span (section) 1 Side span (section) 2 | Drainage system       | 10-February-2025 |
| Urban Infrastructure  Care Ltd.         | Side span (section) 1 Side span (section) 2 | Surface               | 05-January-2025  |


### Workflow Requirements

You need define the workflow that agents will use to complete the required task. This workflow must include agents that carry out the following tasks:

1) Extract the key insights from the documents for the task
2) Evaluate the insights extracted from the documents for the task. If the insights meet the a set of *attributes_requirements* then the workflow can continue, otherwise it needs to go back to extraction.
3) Once the insights are **Accepted**, an orchestrator will organise the insights, related to the condition of the bridge by section and according to the two perspectives of interest ``surface`` and ``drainage``. This will generate a list of ``ClassifiedCondition`` objects for every section and perspective.  Apart from the orchestrator agent, a decision point is required to assign specialist agents for each perspective of interest. This assignment requires a function that traverse the list of ``ClassifiedCondition`` objects and put them in a dictionary, where the key is the perspective of interest and the value is the list of ``ClassifiedCondition`` objects.
4) For each perspective, the assess condition agent will use the condition of all the sections of the bridge from a single perspective and will generate the summary condition of the bridge by engineering perspective.
5) Once the condition of the bridge is consolidated by perspective, a ``synthesiser`` agent will use the condition of the surface and the drainage to provide a maintenance timeframe.


The final workflow should look like this:

![](llm/img/bridge_assessment_workflow.png)



### TODO 1: State Definitions 

From the description above we identify the following states that need to be created:

States to store intermediate condition assessments by specialists:
```python
class ClassifiedCondition(BaseModel):
    """Condition details classified by engineering perspective"""
    condition_details: str = Field(
        description="Condition Details of the bridge classified by engineering perspective"
    )
    perspective: str = Field(
        description="The specialist linked to the perspective of bridge condition (e.g., drainage, structural)"
    )
    section: str = Field(
        description="The section or component the condition refers to (e.g., main deck, span 1)"
    )


    class ClassifiedConditionList(BaseModel):
    """List of classified conditions"""
    classified_condition_list: List[ClassifiedCondition] = Field(
        description="Condition Details of the bridge classified by engineering perspective"
    )
```

States for consolidating final condition:

```python
class ConditionState(BaseModel):
    """Local state for condition assessment agents"""
    condition: str = Field(
        description="Summary condition of the bridge by engineering perspective"
    )
    perspective: str = Field(
        description="Engineering perspective"
    )


class Condition(BaseModel):
    """Final condition assessment with rating"""
    summary_condition: str = Field(
        description="Summary condition of the bridge by engineering perspective"
    )
    perspective: str = Field(
        description="Engineering perspective"
    )
    rating_condition: str = Field(
        description="Rating of condition in scale 0 to 2"
    )

```

States for storing feedback from assessments:

```python
class InsightFeedback(BaseModel):
    """Feedback for insight evaluation"""
    result: Literal["Strong", "Weak"] = Field(
        description="Assessment that insights extracted for the task are meeting requirements"
    )
    rationale: str = Field(
        description="The rationale for the assessment"
    )


class BridgeAssessmentState(TypedDict):
    """Main state for bridge assessment workflow"""
    docs: str
    task: str
    insights: str
    result: str
    rationale: str
    classified_condition_list: ClassifiedConditionList
    condition: Annotated[list, operator.add]
    final_report: str
```

### TODO 2: Define key agents

#### Document Screening Officer

```python
def doc_screening_officer(state: BridgeAssessmentState):
    """Extract key insights from documents for the task"""
    if state.get("rationale"):
        prompt = f"Concise but complete answer, no introduction. Extract key insights from: {state['docs']} to {state['task']} taking into account the feedback: {state['rationale']}"
        print_panel(f"Retrying with feedback:\n{state['rationale']}", config, 'screening_feedback')
    else:
        prompt = f"Concise but complete answer, no introduction. Extract key insights from: {state['docs']} to {state['task']}"
        fmt = get_format(config, 'user_task')
        print_panel(f"{fmt['icon']} {state['task']}", config, 'user_task')
    
    msg = llm.invoke(prompt)
    print_panel(msg.content, config, 'screening_officer', use_markdown=True)
    
    return {"insights": msg.content}
```

#### Orchestrator

```python
def orchestrator(state: BridgeAssessmentState):
    """Organise insights by perspective and section"""
    orchestrator_prompt = (
        f"Extract condition details per section of the bridge from the insights {state['insights']} "
        f"and organise into unique engineering perspectives. Multiple condition details can be "
        f"assigned to the same perspective. There is a specialist type of engineer related to each perspective."
    )
    result = splitter.invoke(orchestrator_prompt)
    
    # Format output for display
    perspectives = set(c.perspective for c in result.classified_condition_list)
    output = f"Assigned {len(result.classified_condition_list)} conditions to {len(perspectives)} perspectives:\n"
    output += ", ".join(perspectives)
    
    print_panel(output, config, 'orchestrator')
    
    return {"classified_condition_list": result.classified_condition_list}
```


#### Synthesiser

```python
def synthesiser(state: BridgeAssessmentState):
    """Synthesise overall condition and determine maintenance timeframe"""
    condition = state["condition"]
    
    # Concatenate condition by perspective
    output = ""
    
 
    for c in condition:
        output += f"{c.perspective}: {c.rating_condition} "
    


    prompt = f"Given evidence of drainage and surface, determine a concise maintenance timeframe given the state: {output}"
    result = llm.invoke(prompt)
    
    print_panel(result.content, config, 'synthesiser', use_markdown=True)
    
    return {"final_report": result.content}

```

### TODO 3: Add nodes to the workflow

```python
    mas_workflow.add_node("doc_screening_officer", doc_screening_officer)
    mas_workflow.add_node("screening_checker", screening_checker)
    mas_workflow.add_node("assess_condition", assess_condition)
    mas_workflow.add_node("orchestrator", orchestrator)
    mas_workflow.add_node("synthesiser", synthesiser)
```

### TODO 4: Add simple edges to the workflow

```python
    mas_workflow.add_edge(START, "doc_screening_officer")
    mas_workflow.add_edge("doc_screening_officer", "screening_checker")
    mas_workflow.add_edge("assess_condition", "synthesiser")
    mas_workflow.add_edge("synthesiser", END)
```

### TODO 5: Add conditional edges

```python
    mas_workflow.add_conditional_edges(
        "screening_checker", 
        route_screening_task,
        {
            routes['accepted']: "orchestrator",
            routes['rejected']: "doc_screening_officer"
        }
    )
    mas_workflow.add_conditional_edges(
        "orchestrator", 
        assign_specialists, 
        ["assess_condition"]
    )
```


### TODO 6: Load Inspection Reports (documents)

You will feed the workflow with the inspection reports, so you need systematically load these reports from the ``llm/data`` folder. A utility function is provided in the ``wf_utils.py``, the code snippet should look like this:

```python
    
    docs_path = config['paths']['docs_folder']
    docs = read_docs(docs_path)

```

### TODO 7: Run workflow

```python
    state = bridge_wf.invoke({"docs": docs_content, "task": scenario['task']})
```



Once you have completed the TODOs you should be able to run the workflow from ``llm`` folder with:

```bash
python src/bridge_condition_wf_main.py
```

Likewise, from ``llm`` folder you can run the tests with:

```bash

python -m pytest -v

```
