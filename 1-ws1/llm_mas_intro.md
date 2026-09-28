# Worksheet 1 - Multi-agent System LLM Workflow Introduction

## MAS Workflow Introduction

This activity takes you to the development of a simple Large Language Model (LLM) multi-agent system that will enable you to complete a given task with minimal intervention. 

The approach chosen in this activity is based on **pre-defined workflows** that will enable you to keep control of the way LLMs are used by defining the specific data exchanges and interactions between agents, hence limiting the possibility of uncertain behaviours. [Alternative approaches](https://react-lm.github.io/) exist where more autonomy is given to the LLM agents, however more uncertain behaviours could emerge and hence these approaches are still experimental.

The library used is [langgraph](https://langchain-ai.github.io/langgraph/), which is one of the most robust frameworks for development of LLM agent workflows. 

In our module sessions we have discussed the importance of agent architectures and covered some classical agent architectures. However, the irruption of LLMs has given a new perspective and new agent architectures have emerged. See for example the architectures described by Langgraph in [here](https://docs.langchain.com/oss/python/langgraph/workflows-agents). Note that although Langgraph teams distinguish between workflows and agents, this is not always clear cut and workflows are also seen as multi-agent systems where each node is an agent. Remember Langraph is just one of the many frameworks available for LLM multi-agent systems, other examples are [Agent Development Kit](https://google.github.io/adk-docs/agents/), [CrewAI](https://docs.crewai.com/en/concepts/agents), [AutoGen](https://www.microsoft.com/en-us/research/project/autogen/) and [Camel AI](https://www.camel-ai.org/), among others.


LangGraph supports the most popular LLM API services, in this case we will use **Google Gemini** which offers a free tier API that is enough for this activity. You need to get your API from [here](https://aistudio.google.com/app/apikey), there is no need to enter any credit card information, just a google account will be enough. Once you have your API key, you need to set it in the configuration files [`llm/config/oracle_config.yaml`](llm/config/oracle_config.yaml) and [`llm/config/bridge_config.yaml`](llm/config/oracle_config.yaml). 

**IMPORTANT** DO NOT COMMIT AND PUSH YOUR API_KEY TO YOUR GITHUB REPOSITORY OR YOU WILL NEED TO CREATE ANOTHER API_KEY. THE API_KEY IS STRICTLY PRIVATE AND YOU MUST NOT UPLOAD IT TO GITHUB, EVEN IN PRIVATE REPOSITORIES. 


## Library Installation

The libraries required for this activity are listed in the `llm/requirements.txt` file. You can install them using pip:

```bash
pip install -r llm/requirements.txt
```

## MAS Workflow Example

For exploring and understanding better how LLM MAS work you are given a simple 'oracle' workflow that enables the user to ask questions and get them answered by the LLM agents. Instead of the simle back and forth exchange between user and LLM agent another 'feedback' agent will help to evaluate the initial answers from the LLM and so the final answer is more refined and effective. The workflow is shown below:

![Oracle Workflow](llm/img/oracle_workflow.png)

This workflow has two agents: ``llm_caller`` which is responsible for getting the initial answer from the LLM, and the ``llm_evaluator`` which evaluates the answer and provide feedback if needed. The workflow also has two possible routes: `Accepted` when the answer is satisfactory, and `Rejected + Feedback` when the answer needs improvement.

To run this workflow, execute the following command:

```bash
python llm/src/oracle_wf_main.py
```

### Configuration 

Once you have configured your API key, you need to indicate which model you want to use in the configuration file [`llm/config/oracle_config.yaml`](llm/config/oracle_config.yaml). We are using `gemini-2.0-flash` in this case, but you can choose other models supported by Google Gemini or other providers supported by Langgraph.

### State definition

You need to define a **State** structure, in this case a class, that will be used to store the state of the MAS along the workflow. Note that most of the attributes are strings that are the input and output of every agent in the workflow.

```python
class State(TypedDict):
    question: str # used to store the question that will be asked to the LLM 
    output: str # it will store the initial answer given by the LLM caller
    feedback: str # it will store the feedback given by the evaluator
    correct: str # it will store whether the answer is correct or not, from the perspective of the evaluator

```

### Agents

For every agent you need to create functions that, in most of the cases, will invoke the LLM using a given prompt and then will do some processing with the result of the LLM. 

#### LLM Caller Agent

The ``llm_caller`` function will call the LLM using the task as part of the prompt and if it has received previous feedback it will use it as well to refine the request and hopefully get a more precise answer. Note that our agents are **stateful** meaning they are keeping the state as we pass through the workflow, they do so by receiving the state as an argument to the function that define the agents.

```python
def llm_caller(state: State) :
    """run a task with the language model"""
    
    if state.get("feedback"):
        msg = llm.invoke(
            f"Complete the task: {state['question']} taking into account the feedback: {state['feedback']}"
        )
    else:
        msg = llm.invoke(f"Complete the task: {state['question']}")
    print("response from llm: ", msg)
    return { "output": msg.content }
```

An ``llm_evaluator`` agent will evaluate the initial response by the ``llm_caller`` agent providing a grade and a rationale for the grade given. In this example, the grade will simply determine if the answer is correct according to the context given.

#### Feedback 

Apart from the agent function, a ``Feedback`` class will enable definition of the structure of the response of the ``llm_evaluator`` agent, so every time the llm is invoked within the ``llm_evaluator`` with tell the llm to fit its response to the structure we want in this case, the ``Feedback`` class. We do so, by invoking the llm in two steps, first we configure the structure we want our response to be with the method: ``with_structured_output`` and passing the required structure as argument, we store the configured llm in an ``evaluator`` variable; and second, within the ``llm_evaluator``, we invoke the llm using the configured ``evaluator``.

We will use a ``context`` variable to define the context of our prompt in the ``llm_evaluator``, for the time being, this will be empty.


```python
class Feedback(BaseModel):
    """Class determining how we want the feedback from the LLM evaluator to be structured"""

   # There is a grade with a categorical variable to indicate whether the answer given initially by the LLM caller agent is correct or incorrect
    
    grade: Literal["Correct", "Incorrect"] = Field(
        description="The grade of the answer",
    )

    # The explanation is a string that will be used to explain the grade given by the evaluator
    # It is a free text field, so it is meant to capture the raw feedback rationale by LLM evaluator
    explanation: str = Field(
        description="An explanation for the grade",
    )


evaluator = llm.with_structured_output(Feedback)

context = ""

def llm_evaluator(state:State):
    """evaluate the output of the language model"""
    
    
    grade = evaluator.invoke(f"Grade the answer: {state['output']} on the basis that a concrete answer is given considering context {context} and explain grade")
    
    return { "correct": grade.grade, "feedback": grade.explanation }
```

### Decision Point 

Apart from the agent functions we need to define a function that will enable our MAS workflow to direct the flow to one or another agent, depending on the output of the ``llm_evaluator``. We call that function ``route_task`` and simply return the flow to the ``llm_caller`` if its answer was not correct or move on to the next activity and agent in the workflow if the answer is accepted.

```python
def route_task(state: State):
    """route the task to the appropriate function"""
    result = state.get("correct")
    output = "Rejected + Feedback"
    
    if result == "Correct":
        output =  "Accepted"
    
    return output
```

### Workflow Graph Definition

Now that we have all the functions required for our MAS workflow we need to define the graph for our overall workflow. For doing so, we create a ``StateGraph``, this is basically a workflow that will pass a state from start to end, every agent will use the state received, will complete its part of the job and then will pass the state on to the next one.


In this particular workflow, we create a graph ``oracle_graph`` starting with the ``llm_caller``, continuing with the ``llm_evaluator`` and returning to the ``llm_caller`` if the response is not accepted. We use the keywords ``START`` and ``END`` to define start and end of the workflow. For adding simple node agents we use ``add_node`` functions and for adding edges ``add_edge``. For decision points we use ``add_conditional edge``. Additional documentation available in the official [langgraph docs](https://langchain-ai.github.io/langgraph/tutorials/workflows/#routing).

Once the graph is completed we can compile it to make it ready to run.

At the end of the graph definition we can use a [mermaid](https://mermaid.js.org/intro/getting-started.html)-based utility to draw the workflow graph.


```python
    oracle_graph = StateGraph(State)

    oracle_graph.add_node("llm_caller",llm_caller)
    oracle_graph.add_node("llm_evaluator", llm_evaluator)

    oracle_graph.add_edge(START, "llm_caller")
    oracle_graph.add_edge("llm_caller", "llm_evaluator")
    oracle_graph.add_conditional_edges("llm_evaluator", route_task, 
                                    {
                                        "Accepted": END,
                                        "Rejected + Feedback": "llm_caller"
                                    },
                                    )

    oracle_wf = oracle_graph.compile()
```

### Running the MAS workflow

Its time to run our workflow, we just need to define the prompt that we will use and pass it to our ``oracle_wf``. Remember our ``state`` includes an attribute for the question we want to ask, so we will pass our question in a dictionary and ``langgraph`` will create the ``state`` for us. 

To see the difference of asking questions with and without context, we pass no context first, invoke the workflow and then change the context to observe the difference.

No context:
```python
messages = [("human","Where is Morgan from?")]

state = oracle_wf.invoke({"question": messages})
```

With context:
```python
context = "Pirates of the 17th Century"

messages = [("human","Where is Morgan from?")]

state = oracle_wf.invoke({"question": messages})
```


