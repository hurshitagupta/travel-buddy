
# Travel Buddy (Evaluator-Driven AI Agent)

A stateful AI application built using LangGraph that
generates personalised travel itineraries, evaluates
generated outputs against user requirements, and
iteratively refines them based on structured feedback.

The project explores how evaluator-driven agentic
workflows can improve the reliability, consistency,
and relevance of LLM-generated content.

## Engineering Highlights

| Capability | Implementation |
|---|---|
| Workflow orchestration | LangGraph StateGraph |
| Requirement extraction | 4 core trip parameters |
| Personalisation | Travel pace and group preferences |
| Output validation | LLM-based evaluation |
| Corrective refinement | Up to 2 revision cycles |
| Conversation state | Checkpointed memory |
| Structured outputs | Pydantic |
| Execution control | Conditional routing and termination |

## Problem Statement

LLM-generated content may appear convincing while
failing to satisfy the user's actual requirements.

A travel itinerary, for example, may overlook budget
constraints, repeat activities, ignore travel
preferences, or produce an unsuitable schedule.

Instead of returning the first generated response,
Travel Buddy introduces an evaluation and feedback
mechanism that reviews the draft before presenting
the final output.

## System Architecture

```mermaid
flowchart TD
    A[User Request] --> B[Structured Requirement Extraction]
    B --> C{Required Details Available?}
    C -->|No| D[Request Missing Information]
    D --> A
    C -->|Yes| E[Collect Travel Preferences]
    E --> F[Generate Structured Itinerary]
    F --> G[Evaluate Draft]
    G --> H{Approved or Revision Limit Reached?}
    H -->|No| I[Return Evaluation Feedback]
    I --> F
    H -->|Yes| J[Return Final Itinerary]
```

## Core Engineering Features

### 1. Structured Requirement Extraction

The agent extracts four primary trip requirements
from natural-language user input:

- Destination
- Trip duration
- Budget
- Travel month

Pydantic schemas enforce structured extraction and
consistent data types.

Missing information is represented explicitly rather
than being assumed by the language model.

Previously collected values are preserved when the
user provides additional information.

### 2. Stateful Conversation Management

The application uses LangGraph's checkpointing
mechanism to preserve conversation state.

This enables the agent to:

- Retain previously collected trip information.
- Ask targeted follow-up questions.
- Interpret short responses using conversational context.
- Avoid repeatedly requesting available information.
- Maintain generated itineraries and evaluation feedback
  throughout the workflow.

The current implementation uses in-memory checkpointing.

### 3. Conditional Workflow Orchestration

LangGraph conditional edges determine the next action
based on the current application state.

The workflow proceeds to itinerary generation only
after the required information and travel preferences
have been collected.

This separates information collection, generation,
evaluation, and corrective refinement into distinct
execution stages.

### 4. Structured Content Generation

The generator creates a day-by-day travel itinerary
using the collected requirements and preferences.

The generated content includes:

- Daily itinerary overview.
- Activities.
- Places to visit.

Structured generation provides a consistent response
format that can be consumed by downstream components.

### 5. LLM-Based Evaluation

A dedicated reviewer stage assesses the generated
itinerary against the original user requirements.

The review considers factors such as:

| Evaluation Criterion | Purpose |
|---|---|
| Budget alignment | Assess suitability for the stated budget |
| Travel pace | Match relaxed or tightly packed preferences |
| Activity balance | Assess the suitability of planned activities |
| Repetition | Identify unnecessarily repeated activities |
| Requirement alignment | Check consistency with collected trip details |

The evaluator returns an approval decision or
actionable feedback describing issues in the draft.

This is an implementation of an LLM-as-a-reviewer
pattern within an agentic workflow.

### 6. Evaluator-Driven Refinement

When an itinerary is not approved, the evaluation
feedback is passed back to the generator.

The generator uses this feedback to revise the
previous draft.

The workflow supports a maximum of two corrective
revision cycles.

This execution limit prevents uncontrolled
generation-review loops and bounds the number
of refinement iterations.

### 7. Controlled Termination

The workflow terminates when:

- The evaluator approves the generated itinerary; or
- The maximum revision limit is reached.

Reaching the revision limit does not guarantee that
all evaluation criteria have been satisfied.

## Technology Stack

| Category | Technology |
|---|---|
| Programming | Python |
| Agent orchestration | LangGraph |
| LLM integration | LangChain, ChatOpenAI |
| Model provider | OpenRouter |
| Structured outputs | Pydantic |
| Conversation memory | LangGraph MemorySaver |
| Development environment | VS Code, Jupyter Notebook |

## Project Structure

```text
travel-buddy/
|
|-- main.py
|-- requirements.txt
|-- .env.example
|-- .gitignore
|
|-- notebooks/
|   |-- 01_state_extraction_and_checkpointing.ipynb
|   |-- 02_preferences_and_itinerary_draft.ipynb
|   |-- 03_reflection_loop.ipynb
|
|-- demo-screenshot1.png
|-- demo-screenshot2.png
|-- demo-screenshot3.png
|-- README.md
```

## Development Approach

The application was developed progressively through
three implementation stages.

| Stage | Focus |
|---|---|
| 1 | Structured extraction and checkpointed memory |
| 2 | Preference collection and itinerary generation |
| 3 | Evaluation feedback and iterative refinement |

The notebooks preserve the development process,
while `main.py` contains the consolidated workflow.

## Example Interaction

```text
User: Plan my trip to Paris.

Assistant: Could you provide your budget, travel
month, and trip duration?

User: 7 days, 1 lakh budget, July.

Assistant: Who are you travelling with, and do you
prefer a relaxed or packed schedule?

User: Family, relaxed pace.

System: Generate itinerary.
System: Evaluate itinerary against requirements.
System: Revise if necessary.
System: Return final itinerary.
```

The interaction illustrates the workflow rather
than a measured evaluation result.

## Demo

### Application Demonstration 1

![Travel Buddy Demo 1](demo-screenshot1.png)

### Application Demonstration 2

![Travel Buddy Demo 2](demo-screenshot2.png)

### Application Demonstration 3

![Travel Buddy Demo 3](demo-screenshot3.png)

## Installation and Setup

### Prerequisites

- Python
- Git
- OpenRouter API key
- pip or uv

### Clone the Repository

```bash
git clone https://github.com/hurshitagupta/travel-buddy.git
cd travel-buddy
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment on Windows CMD:

```cmd
.venv\Scripts\activate
```

For macOS or Linux:

```bash
source .venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Configure Environment Variables

Create a `.env` file using `.env.example`.

```env
OPENROUTER_API_KEY=your_api_key_here
```

Keep API credentials private.

### Run the Application

```bash
python main.py
```

Running the application invokes an external LLM
API and may consume API credits.

## Evaluation Scope and Limitations

The application demonstrates evaluation-driven
generation and corrective refinement.

However, the current reviewer is LLM-based, and
its approval is not independent proof of factual
accuracy or complete constraint compliance.

Current limitations include:

- No independently benchmarked before-and-after
  output quality results.
- No real-time verification of travel prices,
  opening hours, or availability.
- Budget assessment is LLM-based rather than
  independently calculated.
- In-memory rather than persistent checkpointing.
- No dedicated automated regression test suite.

## Future Enhancements

- Build an independently labelled evaluation dataset.
- Compare initial and refined outputs using
  deterministic and rubric-based evaluators.
- Introduce programmatic budget validation.
- Measure output quality, latency, and token usage.
- Add automated workflow and regression tests.
- Implement persistent conversation state.

## Engineering Takeaways

This project demonstrates a reusable agentic pattern:

1. Extract and validate user requirements.
2. Maintain structured application state.
3. Generate an initial response.
4. Evaluate the response against defined criteria.
5. Convert evaluation feedback into corrective action.
6. Bound refinement and terminate execution.

The same pattern can be adapted to AI applications
involving content generation, document processing,
automated decision support, and output validation.

## Author

**Hurshita Gupta**

AI Engineer | Agentic AI | LLM Evaluation

[GitHub](https://github.com/hurshitagupta)
