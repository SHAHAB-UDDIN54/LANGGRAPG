# Developer Guide: LangGraph Workflows & AI Agent Pipelines

Welcome to the **LangGraph Development Guide**. This document explains in simple, clear English everything we have built, how the agent workflows work step-by-step, how to set up the environment, and how common errors were solved.

---

## 1. Project Overview

In this repository, we build stateful AI workflows using **LangGraph**. A workflow in LangGraph acts like an assembly line or flowchart where:
1. **State**: A shared memory dictionary that carries information from start to finish.
2. **Nodes**: Python functions that perform a specific task (e.g., calculate numbers, call an LLM, evaluate data) and update the state.
3. **Edges**: Directions that tell LangGraph which node to run next.
4. **Workflow (`graph.compile()`)**: The runnable pipeline that accepts input and returns the final result.

---

## 2. Environment Setup

### Prerequisites
- Python 3.10+ (Virtual environment: `myenv`)
- Required libraries:
  ```bash
  pip install langgraph langchain-groq langchain-openai pydantic python-dotenv
  ```

### API Keys Configuration (`.env`)
The `.env` file stores sensitive API credentials:
```env
# Groq API Key (Free, fast inference for open LLMs)
GROQ_API_KEY="your_groq_api_key_here"

# OpenAI API Key (Optional, paid credits)
# OPENAI_API_KEY="your_openai_api_key_here"
```

> **Important**: Whenever you edit `.env`, always run `load_dotenv(override=True)` or restart your Jupyter kernel so Python loads the latest values.

---

## 3. Workflow 1: Batsman Performance Calculator (`5_batsman_workflow.ipynb`)

This workflow calculates cricket statistics for a batsman in a sequential pipeline.

### Step 1: Define the Shared State Schema
The state holds the input data and stores each calculation as nodes execute:
```python
from typing import TypedDict

class BatsmanState(TypedDict, total=False):
    runs: int
    run: int
    balls: int
    fours: int
    sixes: int
    sr: float               # Strike Rate
    bpb: float              # Balls Per Boundary
    boundary_percent: float # % of runs from boundaries
```

### Step 2: Define Node Functions
Each function takes the `state`, reads values safely using `.get()`, performs a calculation, and returns a dictionary to update the state:

1. **Calculate Strike Rate (`calculate_sr`)**:
   $$\text{Strike Rate} = \left(\frac{\text{Runs}}{\text{Balls}}\right) \times 100$$
   ```python
   def calculate_sr(state: BatsmanState):
       runs = state.get('runs', state.get('run', 0))
       balls = state.get('balls', 0)
       sr = (runs / balls * 100) if balls > 0 else 0.0
       return {'sr': round(sr, 2)}
   ```

2. **Calculate Balls Per Boundary (`calculate_bpb`)**:
   $$\text{BPB} = \frac{\text{Balls}}{\text{Fours} + \text{Sixes}}$$
   ```python
   def calculate_bpb(state: BatsmanState):
       balls = state.get('balls', 0)
       boundaries = state.get('fours', 0) + state.get('sixes', 0)
       bpb = (balls / boundaries) if boundaries > 0 else 0.0
       return {'bpb': round(bpb, 2)}
   ```

3. **Calculate Boundary Percentage (`calculate_boundary_pct`)**:
   $$\text{Boundary \%} = \left(\frac{(\text{Fours} \times 4) + (\text{Sixes} \times 6)}{\text{Runs}}\right) \times 100$$
   ```python
   def calculate_boundary_pct(state: BatsmanState):
       runs = state.get('runs', state.get('run', 0))
       fours = state.get('fours', 0)
       sixes = state.get('sixes', 0)
       boundary_runs = (fours * 4) + (sixes * 6)
       pct = (boundary_runs / runs * 100) if runs > 0 else 0.0
       return {'boundary_percent': round(pct, 2)}
   ```

### Step 3: Connect Graph & Compile Workflow
```python
from langgraph.graph import StateGraph, START, END

graph = StateGraph(BatsmanState)

# Add nodes
graph.add_node('calculate_sr', calculate_sr)
graph.add_node('calculate_bpb', calculate_bpb)
graph.add_node('calculate_boundary_pct', calculate_boundary_pct)

# Add edges to connect nodes in sequence
graph.add_edge(START, 'calculate_sr')
graph.add_edge('calculate_sr', 'calculate_bpb')
graph.add_edge('calculate_bpb', 'calculate_boundary_pct')
graph.add_edge('calculate_boundary_pct', END)

# Compile into runnable application
workflow = graph.compile()
```

### Step 4: Run the Workflow
```python
intial_state = {
    'runs': 82,
    'balls': 53,
    'fours': 6,
    'sixes': 4,
}

result = workflow.invoke(intial_state)
print(result)
```

**Expected Output:**
```json
{
  "runs": 82,
  "balls": 53,
  "fours": 6,
  "sixes": 4,
  "sr": 154.72,
  "bpb": 5.3,
  "boundary_percent": 58.54
}
```

---

## 4. Workflow 2: UPSC Essay Evaluator Agent (`6_UPSC_essat_workflow.ipynb`)

This workflow uses an LLM (via Groq) to evaluate essays written for UPSC competitive exams.

### Architecture
1. **User Input**: Essay Topic and Essay Text.
2. **Evaluation Criteria**:
   - Content relevance & depth
   - Structure & flow (Introduction, Body, Conclusion)
   - Language & clarity
   - Suggestions for improvement
   - Final score out of 100.
3. **Structured Output (Pydantic)**: Uses `BaseModel` to guarantee the model outputs neat, structured data.

### Sample Code Structure
```python
from dotenv import load_dotenv
from typing import TypedDict
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END

load_dotenv(override=True)

# 1. Pydantic Model for Structured Feedback
class EssayScore(BaseModel):
    clarity_score: int = Field(description="Score for language and clarity from 0 to 25")
    structure_score: int = Field(description="Score for essay structure from 0 to 25")
    content_score: int = Field(description="Score for knowledge and depth from 0 to 50")
    total_score: int = Field(description="Total score out of 100")
    feedback: str = Field(description="Constructive suggestions for improvement")

# 2. Graph State
class EssayState(TypedDict, total=False):
    topic: str
    essay_text: str
    evaluation: dict

# 3. Model setup using Groq (Fast & Free)
model = ChatGroq(model="openai/gpt-oss-20b")
structured_model = model.with_structured_output(EssayScore)

# 4. Evaluation Node
def evaluate_essay(state: EssayState):
    prompt = f"""
    Evaluate the following UPSC essay on the topic: '{state['topic']}'
    
    Essay:
    {state['essay_text']}
    """
    result = structured_model.invoke(prompt)
    return {"evaluation": result.model_dump()}

# 5. Build Graph
graph = StateGraph(EssayState)
graph.add_node("evaluate_essay", evaluate_essay)
graph.add_edge(START, "evaluate_essay")
graph.add_edge("evaluate_essay", END)

essay_workflow = graph.compile()
```

---

## 5. Troubleshooting & Lessons Learned

| Error Encountered | Why It Happened | How It Was Fixed |
| :--- | :--- | :--- |
| **`KeyError: 'balls'`** | Node `calculate_bpb` tried `state['balls']`, but `'balls'` was missing from input dictionary. | Added `'balls'` to `intial_state` and used `state.get('balls', 0)`. |
| **`KeyError: 'run'`** | Code had `state['run']` (singular), while input had `'runs'` (plural). | Changed to `state.get('runs', state.get('run', 0))` to accept both. |
| **`NameError: name 'workflow' is not defined`** | Notebook kernel was restarted (`Cell In[1]`), wiping memory before earlier cells were run. | Ran notebook cells sequentially from top to bottom (Run All). |
| **`ImportError: cannot import name 'BaseMidel' from 'pydantic'`** | Spelling typo: `BaseMidel` instead of `BaseModel`. | Fixed typo to `from pydantic import BaseModel, Field`. |
| **`OpenAIRateLimitError: 429 credit_balance_exhausted`** | OpenAI account ran out of paid credits ($0 balance). | Switched to **Groq** (`ChatGroq`) which is 100% free and very fast. |
| **`GroqError: API Key missing`** | `.env` was saved after Jupyter started, so old environment variables were cached. | Created `.env` in root and `myenv`, and called `load_dotenv(override=True)`. |

---

## 6. Best Practices for LangGraph Development

1. **Always use `.get()` with default values**:
   Avoid `state['key']`. Always use `state.get('key', default_value)` to prevent unexpected crashes if a key is missing.
2. **Use `total=False` in `TypedDict`**:
   `class MyState(TypedDict, total=False)` allows your nodes to return only the keys they update, rather than needing to return the whole state.
3. **Keep Node Functions Pure & Focused**:
   Each node should do one specific task and return a dictionary with only the updated keys.
4. **Use Structured Outputs for LLMs**:
   When using LLMs, pair them with Pydantic `BaseModel` (`model.with_structured_output(Schema)`) so the response is always clean, structured JSON rather than unstructured text.
