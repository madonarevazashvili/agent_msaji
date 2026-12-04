"""
Debate Arena - LOCAL (Ollama) variant.

Same agent as debate_arena.py, but runs on a LOCAL model via Ollama instead of
OpenAI - so it needs no API key and costs nothing. Requires Ollama installed and
the model pulled:  ollama pull gemma3:4b

Run:
    python debate_arena_ollama.py
    python debate_arena_ollama.py "AI will replace most jobs within 20 years"
    python debate_arena_ollama.py "Remote work is better than office work" 3
"""

import os
import sys
from typing import Literal
from typing_extensions import TypedDict

from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END

# llama3.2 does NOT support Georgian well (garbled words). gemma3:4b supports
# 140+ languages incl. Georgian. Override with env var DEBATE_MODEL if needed.
MODEL = os.environ.get("DEBATE_MODEL", "gemma3:4b")

# Debaters are fiery (higher temperature), the judge is cool.
# Lower temperature keeps small models from drifting into other languages.
debater_llm = ChatOllama(model=MODEL, temperature=0.3, repeat_penalty=1.1)
judge_llm = ChatOllama(model=MODEL, temperature=0.0)


class DebateState(TypedDict):
    motion: str
    total_rounds: int
    round: int
    transcript: list[dict]
    verdict: str


def _format_transcript(transcript: list[dict]) -> str:
    if not transcript:
        return "(no arguments yet - you are opening the debate)"
    return "\n\n".join(
        f"[Round {t['round']}] {t['speaker']}: {t['text']}" for t in transcript
    )


def _speak(side: str, state: DebateState) -> dict:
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
        f"if it is in English, answer in English. Use correct, natural Georgian "
        f"spelling and grammar (Mkhedruli script); do not invent words."
    ))
    user = HumanMessage(content=(
        f"Debate so far:\n{_format_transcript(state['transcript'])}\n\n"
        f"It is round {state['round']}. Give the {side} argument now.\n"
        f"Answer ONLY in the language of the motion. Do not mix in English, "
        f"Spanish or any other language - not even single words."
    ))

    reply = debater_llm.invoke([system, user]).content.strip()
    print(f"\n[Round {state['round']}]  {side} argues:\n{reply}")

    entry = {"speaker": side, "round": state["round"], "text": reply}
    return {"transcript": state["transcript"] + [entry]}


def pro_node(state: DebateState) -> dict:
    return _speak("PRO", state)


def con_node(state: DebateState) -> dict:
    update = _speak("CON", state)
    update["round"] = state["round"] + 1
    return update


def judge_node(state: DebateState) -> dict:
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
        f"Full debate:\n{_format_transcript(state['transcript'])}\n\n"
        f"Write the reasons and the WHY line in the same language as the motion."
    ))
    verdict = judge_llm.invoke([system, user]).content.strip()
    return {"verdict": verdict}


def route_after_con(state: DebateState) -> Literal["pro", "judge"]:
    if state["round"] <= state["total_rounds"]:
        return "pro"
    return "judge"


def build_debate_graph():
    graph = StateGraph(DebateState)
    graph.add_node("pro", pro_node)
    graph.add_node("con", con_node)
    graph.add_node("judge", judge_node)
    graph.add_edge(START, "pro")
    graph.add_edge("pro", "con")
    graph.add_conditional_edges("con", route_after_con, {"pro": "pro", "judge": "judge"})
    graph.add_edge("judge", END)
    return graph.compile()


def run_debate(motion: str, rounds: int = 2):
    arena = build_debate_graph()

    print("\n" + "=" * 70)
    print(f"  DEBATE ARENA (local / Ollama: {MODEL})")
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
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stdin.reconfigure(encoding="utf-8")
    except Exception:
        pass
    # Two ways to set the topic:
    #  1) pass it on the command line:  python debate_arena_ollama.py "topic" 2
    #  2) just run the script and type it when asked (interactive).
    if len(sys.argv) > 1:
        motion = sys.argv[1]
        rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    else:
        motion = input("\nEnter the debate topic / debatis tema: ").strip()
        if not motion:
            motion = "Social media has done more harm than good to society"
        r = input("How many rounds / ramdeni raundi? [default 1]: ").strip()
        rounds = int(r) if r.isdigit() and int(r) > 0 else 1
    run_debate(motion, rounds)
