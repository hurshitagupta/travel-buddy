"""
Travel Buddy
-------------
A LangGraph-based AI travel planning assistant.

The agent:
1. Extracts trip details (destination, days, budget, month) from a free-text
   request, and asks follow-up questions for anything missing — remembering
   answers across turns using LangGraph's checkpointed memory.
2. Asks the user's travel preferences (pace and travel group).
3. Drafts a day-by-day itinerary using structured output.
4. Reviews its own draft against the trip requirements (a "reflection" step)
   and, if the review finds meaningful issues, redrafts the itinerary
   incorporating that feedback — up to 2 revision cycles — before returning
   the final plan.

This is a portfolio/demo project.
"""

import os
from dotenv import load_dotenv
from typing import TypedDict, Dict, List, Literal
from pprint import pprint

from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver


# ---------------------------------------------------------------------------
# 1. Load environment variables and initialize the LLM
# ---------------------------------------------------------------------------
load_dotenv()

llm = ChatOpenAI(
    model="gpt-oss-120b",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)


# ---------------------------------------------------------------------------
# 2. Graph state
# ---------------------------------------------------------------------------
class TravelState(TypedDict):
    user_query: str
    destination: str
    days: int
    budget: int
    month: str
    missed_trip_details: list
    assistant_trip_msg: str
    ask_travel_preference: bool
    travel_pace: str
    travel_group: str
    itinerary: dict | None
    review_feedback: list | None
    approved: bool | None
    iteration: int


# ---------------------------------------------------------------------------
# 3. Node: extract trip info from the user's free-text message
# ---------------------------------------------------------------------------
class TripDetails(BaseModel):
    destination: None | str = Field(description="The city/state the user wants to visit")
    days: None | int = Field(
        description="Return only the total number of days as an integer. e.g. '1 week' -> 7."
    )
    budget: None | int = Field(description="The total amount the user wants to spend")
    month: None | str = Field(description="The month the user plans to travel")


def extract_trip_info(state: TravelState):
    """Pulls destination/days/budget/month out of the user's message, leaving
    any field the user didn't mention out of the returned dict entirely
    (so it doesn't overwrite an already-known value with None).

    FIX: passes the assistant's previous question as context alongside the
    new reply. Without this, a short answer like "5" in response to "how
    many days?" has nothing to anchor it to a specific field — the
    extractor can't tell whether "5" means days, budget, or nothing at
    all — which is what caused repeated re-asking for the same field.
    """
    user_query = state["user_query"]
    previous_question = state.get("assistant_trip_msg", "")

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You are an information extractor who knows how to extract correct
                information from the given user query for the fields that are asked.
                You need not assume any details from your side; if any information is
                missing, fill that field value with None.

                You will also be given the previous question asked to the user, if any.
                Use it to correctly interpret short or ambiguous replies (e.g. if the
                previous question asked for the number of days and the user just replies
                "5", that "5" refers to days).""",
            ),
            (
                "human",
                "Previous question asked to the user (if any): {previous_question}\n"
                "User's reply: {user_query}",
            ),
        ]
    )

    chain = prompt | llm.with_structured_output(TripDetails)
    response = chain.invoke({"user_query": user_query, "previous_question": previous_question})
    values = response.model_dump()

    # Only keep fields the user actually provided
    return {k: v for k, v in values.items() if v is not None}


REQUIRED_TRIP_FIELDS = ["destination", "days", "budget", "month"]


def reqd_trip_info_available(state: TravelState):
    """Routes to ask for missing details, or on to preferences once everything
    required has been collected."""
    missed_details = [f for f in REQUIRED_TRIP_FIELDS if f not in state]
    return "ask_missing_trip_details" if missed_details else "travel_preferences"


def ask_missing_trip_details(state: TravelState):
    missed_details = [f for f in REQUIRED_TRIP_FIELDS if f not in state]

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You are a travel planner. Politely ask the user for only the
                missing information. Do not ask for any additional details.""",
            ),
            ("user", "The following information is missing: {missed_details}"),
        ]
    )

    chain = prompt | llm
    response = chain.invoke({"missed_details": missed_details})

    return {"missed_trip_details": missed_details, "assistant_trip_msg": response.content}


# ---------------------------------------------------------------------------
# 4. Node: ask travel preferences (pace + group)
# ---------------------------------------------------------------------------
def travel_preferences(state: TravelState):
    ask_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a travel planner and you have to ask the travel preferences from the user politely.",
            ),
            (
                "user",
                """You need to ask the user about two things:
                1. travel pace: do they want the trip tightly packed or relaxed
                2. travel group: who they are travelling with, e.g. family, friends, siblings""",
            ),
        ]
    )
    question = (ask_prompt | llm).invoke({})
    user_response = input(question.content)

    class TravelPref(BaseModel):
        travel_group: str = Field(description="e.g. couple, family, friends etc")
        travel_pace: Literal["relaxed", "tight"] = Field(description="the trip's schedule density")

    extract_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are an expert detail extractor. Analyse the user response and fetch the details needed.",
            ),
            ("user", "Fetch the required details from the given user_response: {user_response}"),
        ]
    )
    answer = (extract_prompt | llm.with_structured_output(TravelPref)).invoke(
        {"user_response": user_response}
    )

    return {"ask_travel_preference": True, **answer.model_dump()}


# ---------------------------------------------------------------------------
# 5. Node: draft (or redraft) the itinerary
# ---------------------------------------------------------------------------
class DayPlan(BaseModel):
    overview: str = Field(description="Short overview of the intent behind the day's plan")
    places: List[str] = Field(description="Attractions, sightseeing spots, restaurants etc for the day")
    activities: List[str] = Field(description="Major activities/experiences planned for the day")


class Itinerary(BaseModel):
    days: Dict[str, DayPlan] = Field(description="Keys like 'day_1', 'day_2' mapped to each day's plan")


def draft_itinerary(state: TravelState):
    """Generates a fresh itinerary, or — if review_feedback exists from a
    previous reflection pass — revises the existing itinerary to address it."""
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You are an expert travel planner.

                Your responsibility is to create high-quality, practical, and enjoyable travel itineraries.

                When generating an itinerary, ensure that it:
                - Matches the user's travel requirements.
                - Respects the trip duration.
                - Reflects the user's budget.
                - Matches the user's travel pace.
                - Considers the travel group.
                - Distributes activities realistically across the trip.
                - Avoids unnecessarily repetitive activities.
                - Provides a balanced and enjoyable travel experience.

                If an existing itinerary and reviewer feedback are provided, improve the
                itinerary by addressing every reviewer comment while preserving the
                strengths of the existing plan. Do NOT ignore reviewer feedback.

                For every day: write a short overview, list key places, and list any
                major activities/experiences.

                Return ONLY the itinerary in the required structured format.""",
            ),
            (
                "user",
                """Create a {days}-day travel itinerary using the following trip details.

                Destination: {destination}
                Month of Travel: {month}
                Budget: {budget}
                Travel Group: {travel_group}
                Travel Pace: {travel_pace}

                If you are improving an existing itinerary instead, the user originally
                requested a trip to {destination} for {days} days in {month} with a
                {budget} budget, travelling with {travel_group}, wanting a {travel_pace}
                itinerary.

                Current Itinerary (if any):
                {itinerary}

                If a review has been done, improve it using ALL of the following reviewer
                feedback while preserving everything that is already good.

                Reviewer Feedback (if any):
                {review_feedback}

                Return the (possibly improved) itinerary in the required structured format.""",
            ),
        ]
    )

    chain = prompt | llm.with_structured_output(Itinerary)
    response = chain.invoke(
        {
            "days": state["days"],
            "destination": state["destination"],
            "month": state["month"],
            "budget": state["budget"],
            "travel_group": state["travel_group"],
            "travel_pace": state["travel_pace"],
            "review_feedback": state.get("review_feedback"),
            "itinerary": state.get("itinerary"),
        }
    )

    print("Your itinerary draft is ready — reviewing it now...")
    return {"itinerary": response.model_dump()}


# ---------------------------------------------------------------------------
# 6. Node: reflection — the agent reviews its own draft
# ---------------------------------------------------------------------------
class Evaluator(TypedDict):
    approved: bool
    feedback: None | list


def improve_itinerary(state: TravelState):
    """Reviews the current itinerary draft against the trip requirements.
    Approves it, or returns specific feedback for another draft pass.

    NOTE: `iteration` is only initialized once here (via .get with a default)
    rather than being reset to 0 on every call — otherwise the "stop after
    2 revision cycles" safety check below could never trigger.
    """
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You are an experienced senior travel consultant responsible for
                reviewing travel itineraries.

                Your job is NOT to rewrite the itinerary. Your responsibility is only
                to evaluate its quality.

                Review the itinerary using the following criteria:
                - Does it satisfy the user's original request?
                - Is the itinerary balanced across all days?
                - Is the travel pace appropriate?
                - Does it respect the user's budget?
                - Are attractions unnecessarily repetitive?
                - Is the order of activities logical?
                - Does each day feel realistic and enjoyable?

                If the itinerary is good enough to present to a customer, approve it.
                Otherwise, reject it and provide clear, specific, actionable feedback.
                Do NOT suggest vague improvements — describe exactly what should change.
                Approve only if no significant improvements are required.
                Return ONLY the required structured output.""",
            ),
            (
                "user",
                """User Request: a trip to {destination} for {days} days in {month} with
                a {budget} budget, travelling with {travel_group}, wanting a
                {travel_pace} itinerary.

                Generated Itinerary:
                {itinerary}

                Evaluate this itinerary. If it's good enough for a customer, approve it.
                Otherwise, provide specific improvement feedback.""",
            ),
        ]
    )

    chain = prompt | llm.with_structured_output(Evaluator)
    response = chain.invoke(
        {
            "days": state["days"],
            "destination": state["destination"],
            "month": state["month"],
            "budget": state["budget"],
            "travel_group": state["travel_group"],
            "travel_pace": state["travel_pace"],
            "itinerary": state["itinerary"],
        }
    )

    result = dict(response)
    result["iteration"] = state.get("iteration", 0) + 1
    return result


def approve_itinerary(state: TravelState):
    """Routing function for the reflection loop.

    FIX: the original version had no `return` statements here, so this
    always produced None and the graph had nowhere valid to route to.
    Also capped at 2 review cycles so the agent can't loop forever if the
    reviewer keeps rejecting the draft.
    """
    if state["approved"]:
        return "END"
    elif state["iteration"] >= 2:
        return "END"
    else:
        return "draft_itinerary"


# ---------------------------------------------------------------------------
# 7. Build the graph
# ---------------------------------------------------------------------------
memory = MemorySaver()
graph = StateGraph(TravelState)

graph.add_node("extract_trip_info", extract_trip_info)
graph.add_node("travel_preferences", travel_preferences)
graph.add_node("ask_missing_trip_details", ask_missing_trip_details)
graph.add_node("draft_itinerary", draft_itinerary)
graph.add_node("improve_itinerary", improve_itinerary)

graph.add_edge(START, "extract_trip_info")
graph.add_conditional_edges(
    "extract_trip_info",
    path=reqd_trip_info_available,
    path_map={
        "travel_preferences": "travel_preferences",
        "ask_missing_trip_details": "ask_missing_trip_details",
    },
)
graph.add_edge("ask_missing_trip_details", END)
graph.add_edge("travel_preferences", "draft_itinerary")
graph.add_edge("draft_itinerary", "improve_itinerary")
graph.add_conditional_edges(
    "improve_itinerary",
    path=approve_itinerary,
    path_map={"draft_itinerary": "draft_itinerary", "END": END},
)

travel_graph = graph.compile(checkpointer=memory)


# ---------------------------------------------------------------------------
# 8. Pretty-print the final itinerary
# ---------------------------------------------------------------------------
def format_itinerary(itinerary: dict) -> str:
    """Turns the raw nested itinerary dict into readable, day-by-day text
    instead of a dumped Python dict."""
    lines = []
    for day_key, day in itinerary.get("days", {}).items():
        day_label = day_key.replace("_", " ").title()
        lines.append(f"\n{'=' * 50}")
        lines.append(f"{day_label}")
        lines.append("=" * 50)
        lines.append(day.get("overview", ""))

        activities = day.get("activities", [])
        if activities:
            lines.append("\nActivities:")
            lines.extend(f"  - {a}" for a in activities)

        places = day.get("places", [])
        if places:
            lines.append("\nPlaces to visit:")
            lines.extend(f"  - {p}" for p in places)

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 9. Simple command-line chat loop (for demo purposes)
# ---------------------------------------------------------------------------
def run_chat():
    print("Travel Buddy — tell me about the trip you're planning\n")
    configure = {"configurable": {"thread_id": "t_001"}}

    while True:
        user_query = input("You: ")
        result = travel_graph.invoke(
            {"user_query": user_query, "review_feedback": None, "itinerary": None},
            config=configure,
        )
        print("Assistant:", result.get("assistant_trip_msg", ""), "\n")

        if result.get("ask_travel_preference") is True:
            print("\nHere's your finished itinerary:")
            print(format_itinerary(result["itinerary"]))
            break


if __name__ == "__main__":
    run_chat()
