"""
Debate Arena - Adversarial Multi-Agent Debate with a Judge (LangGraph)

A new agent pattern for this course. The others collaborate (supervisor,
handoffs, parallel, map-reduce, research). This one makes agents DISAGREE on
purpose, then has a third agent decide who was more convincing.

Three roles:
  - PRO   agent: argues FOR the motion
  - CON   agent: argues AGAINST the motion
  - JUDGE agent: scores both sides and declares a winner

Flow (a LangGraph loop, N rounds, then one judge node):

      START -> pro -> con -> (another round? -> pro ...) -> judge -> END

Each debater sees the full transcript so far, so round 2+ is real rebuttal,
not two monologues. Shared state (the transcript) is how they "hear" each other.

Run:
    python debate_arena.py                             # default motion
    python debate_arena.py "AI will replace most jobs within 20 years"
    python debate_arena.py "Remote work is better than office work" 3

Needs OPENAI_API_KEY in a .env file in this folder.
"""

import sys
from typing import Literal
from typing_extensions import TypedDict

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END

load_dotenv()

# Two "personalities": debaters are fiery (higher temperature), the judge is cool.
debater_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.8)
judge_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)


# --------------------------------------------------------------------------- #
# Shared state - every node reads and writes this one dict                     #
# --------------------------------------------------------------------------- #
class DebateState(TypedDict):
    motion: str                 # the statement being debated
    total_rounds: int           # how many back-and-forth rounds
    round: int                  # current round (1-based)
    transcript: list[dict]      # [{"speaker": "PRO"/"CON", "round": 1, "text": ...}]
    verdict: str                # the judge's final ruling (filled at the end)


def _format_transcript(transcript: list[dict]) -> str:
    """Turn the transcript into plain text the LLMs can read."""
    if not transcript:
        return "(no arguments yet - you are opening the debate)"
    return "\n\n".join(
        f"[Round {t['round']}] {t['speaker']}: {t['text']}" for t in transcript
    )


def _speak(side: str, state: DebateState) -> dict:
    """Shared logic for the PRO and CON agents."""
    stance = "IN FAVOUR OF" if side == "PRO" else "AGAINST"
    opponent = "CON" if side == "PRO" else "PRO"

    system = SystemMessage(content=(
        f"You are a sharp, persuasive debater arguing {stance} this motion:\n"
        f'  "{state["motion"]}"\n\n'
        f"Rules:\n"
        f"- Make your case in 3-5 punchy sentences. No fluff.\n"
        f"- From round 2 on, directly REBUT the {opponent} side's latest point "
        f"before adding a new one.\n"
        f"- Use concrete reasoning or examples, not vague claims.\n"
        f"- Never concede the debate - you are here to win.\n"
        f"- IMPORTANT: Write your ENTIRE argument in the SAME LANGUAGE as the "
        f"motion above. If the motion is in Georgian, answer in Georgian; "
        f"if it is in English, answer in English."
    ))
    user = HumanMessage(content=(
        f"Debate so far:\n{_format_transcript(state['transcript'])}\n\n"
        f"It is round {state['round']}. Give the {side} argument now."
    ))

    reply = debater_llm.invoke([system, user]).content.strip()
    print(f"\n[Round {state['round']}]  {side} argues:\n{reply}")

    entry = {"speaker": side, "round": state["round"], "text": reply}
    return {"transcript": state["transcript"] + [entry]}


def pro_node(state: DebateState) -> dict:
    return _speak("PRO", state)


def con_node(state: DebateState) -> dict:
    """CON speaks, then the round is over -> advance the round counter."""
    update = _speak("CON", state)
    update["round"] = state["round"] + 1
    return update


def judge_node(state: DebateState) -> dict:
    """The judge reads the whole debate and rules on it."""
    system = SystemMessage(content=(
        "You are an impartial debate judge. You did not take a side.\n"
        "Score each debater from 1-10 on: argument strength, rebuttal, and clarity.\n"
        "Then declare the winner based ONLY on how well they argued, not your own\n"
        "opinion of the motion. Be concise.\n\n"
        "Reply in exactly this format:\n"
        "PRO score: X/10 - one-line reason\n"
        "CON score: Y/10 - one-line reason\n"
        "WINNER: PRO or CON\n"
        "WHY: one or two sentences.\n\n"
        "Keep the labels (PRO score, CON score, WINNER, WHY) and the words "
        "PRO/CON in English, but write the reasons and the WHY line in the "
        "SAME LANGUAGE as the motion (Georgian motion -> Georgian reasons)."
    ))
    user = HumanMessage(content=(
        f'Motion: "{state["motion"]}"\n\n'
        f"Full debate:\n{_format_transcript(state['transcript'])}"
    ))
    verdict = judge_llm.invoke([system, user]).content.strip()
    return {"verdict": verdict}


def route_after_con(state: DebateState) -> Literal["pro", "judge"]:
    """Loop back for another round, or send it to the judge when rounds run out."""
    if state["round"] <= state["total_rounds"]:
        return "pro"
    return "judge"


def build_debate_graph():
    graph = StateGraph(DebateState)

    graph.add_node("pro", pro_node)
    graph.add_node("con", con_node)
    graph.add_node("judge", judge_node)

    graph.add_edge(START, "pro")
    graph.add_edge("pro", "con")                       # PRO then CON each round
    graph.add_conditional_edges(                       # loop or finish
        "con", route_after_con, {"pro": "pro", "judge": "judge"}
    )
    graph.add_edge("judge", END)

    return graph.compile()


def run_debate(motion: str, rounds: int = 2):
    arena = build_debate_graph()

    # Save the graph picture, like the other examples (needs internet; optional).
    try:
        with open("debate_graph.png", "wb") as f:
            f.write(arena.get_graph().draw_mermaid_png())
        print("Graph saved to debate_graph.png")
    except Exception as e:
        print(f"(Could not draw graph image: {e})")

    print("\n" + "=" * 70)
    print(f"  DEBATE ARENA")
    print(f"  Motion: {motion}")
    print(f"  Rounds: {rounds}")
    print("=" * 70)

    final = arena.invoke({
        "motion": motion,
        "total_rounds": rounds,
        "round": 1,
        "transcript": [],
        "verdict": "",
    })

    print("\n" + "=" * 70)
    print("  JUDGE'S VERDICT")
    print("=" * 70)
    print(final["verdict"])
    print("=" * 70)


if __name__ == "__main__":
    # Two ways to set the topic:
    #  1) pass it on the command line:  python debate_arena.py "topic" 2
    #  2) just run the script and type it when asked (interactive).
    if len(sys.argv) > 1:
        motion = sys.argv[1]
        rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    else:
        motion = input("\nEnter the debate topic / debatis tema: ").strip()
        if not motion:
            motion = "Social media has done more harm than good to society"
        r = input("How many rounds / ramdeni raundi? [default 2]: ").strip()
        rounds = int(r) if r.isdigit() and int(r) > 0 else 2
    run_debate(motion, rounds)
