# Travel Buddy

An AI travel planning assistant built with LangGraph. It collects trip details through natural conversation, asks for travel preferences, drafts a day-by-day itinerary, and then **reviews and refines its own draft** before presenting the final plan.

## What it does
- **Extracts trip details** (destination, days, budget, month) from a free-text request, and asks only for whatever's missing — remembering earlier answers across turns via LangGraph's checkpointed memory.
- **Asks travel preferences** — pace (relaxed/tight) and travel group (family, friends, couple, etc).
- **Drafts a day-by-day itinerary** with a structured overview, activities, and places for each day.
- **Reflects on its own work** — a reviewer step evaluates the draft against the original requirements (budget, pace, balance, repetition) and either approves it or sends back specific feedback.
- **Revises up to 2 times** based on that feedback before returning the final itinerary.

## How it works
A LangGraph state machine routes between nodes:
```
extract_trip_info → (missing details? ask) → travel_preferences
                                                    ↓
                                             draft_itinerary
                                                    ↓
                                            improve_itinerary  ← reflection step
                                                    ↓
                                    approved OR 2 revisions? → END
                                    not yet? → back to draft_itinerary
```
## Travel Buddy Graph
![Travel Buddy Graph](travel_buddy_graph.png)


## Tech stack
Python, LangGraph, LangChain, structured outputs, OpenRouter LLM API

## Project structure
```
travel-buddy/
├── main.py                              # the agent (run this)
├── requirements.txt
├── .env.example
└── notebooks/                           # development journey, in order
    ├── 01_state_extraction_and_checkpointing.ipynb
    ├── 02_preferences_and_itinerary_draft.ipynb
    └── 03_reflection_loop.ipynb
```
`notebooks/` documents how this was built up in three stages — from basic detail extraction with memory, to itinerary generation, to the final self-reflecting agent. `main.py` is the clean, corrected version of stage 3.

## Setup

```bash
git clone <this-repo-url>
cd travel-buddy
uv venv
.venv\Scripts\activate      # Windows — use `source .venv/bin/activate` on Mac/Linux
uv pip install -r requirements.txt
```

Create a `.env` file (copy `.env.example`) and add your own key:
```
OPENROUTER_API_KEY=your_key_here
```

Run it:
```bash
python main.py
```

## Example conversation
```
You: plan my trip to paris
Assistant: Could you let me know your budget, the month you're travelling, and how many days?

You: 7 days, 1 lakh budget, july
Assistant: Who are you travelling with, and do you prefer a relaxed or packed schedule?

You: family, relaxed pace
Your itinerary draft is ready — reviewing it now...

==================================================
Day 1
==================================================
Arrive in Paris and ease into the city with a relaxed walk along the Seine...

Activities:
  - Evening river cruise
  - Casual stroll through Le Marais

Places to visit:
  - Eiffel Tower
  - Notre-Dame Cathedral
```


## Demo
![Demo conversation](demo-screenshot1.png)
![Demo conversation](demo-screenshot2.png)
![Demo conversation](demo-screenshot3.png)
