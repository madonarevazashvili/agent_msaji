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


def _turn_instruction(side: str, state: DebateState) -> str:
    """Tell the debater exactly which opposing argument it must answer."""
    opponent = "CON" if side == "PRO" else "PRO"
    last = next((t for t in reversed(state["transcript"]) if t["speaker"] == opponent), None)
    if last is None:
        return (f"It is round {state['round']}. You open the debate: give the "
                f"{side} side's strongest argument (claim -> reason -> evidence).")
    return (f"It is round {state['round']}. The {opponent} side just argued:\n"
            f'"{last["text"]}"\n\n'
            f"First REBUT this argument point by point with counter-arguments, "
            f"then add one new {side} argument.")


def _speak(side: str, state: DebateState) -> dict:
    """Shared logic for the PRO and CON agents."""
    stance = ("IN FAVOUR (if it is a question, you answer YES)" if side == "PRO"
              else "AGAINST (if it is a question, you answer NO)")
    opponent = "CON" if side == "PRO" else "PRO"

    system = SystemMessage(content=(
        f"You are a sharp, persuasive debater. The user's question or statement is:\n"
        f'  "{state["motion"]}"\n\n'
        f"You argue {stance}.\n\n"
        f"Rules:\n"
        f"- This is a real back-and-forth argument with the {opponent} side.\n"
        f"- If the {opponent} side has already spoken, START by attacking their "
        f"latest argument: restate it in one line, then show why it is wrong - "
        f"a flaw in its logic, a false or unsupported fact, or a missing "
        f"consideration. Support your rebuttal with reasoning, facts or a "
        f"concrete example.\n"
        f"- THEN add one new argument of your own: claim -> reason -> evidence/example.\n"
        f"- Do not repeat points already made. Keep it to 4-6 sentences, no fluff.\n"
        f"- Use concrete reasoning or examples, not vague claims.\n"
        f"- Never concede the debate - you are here to win.\n"
        f"- IMPORTANT: Write your ENTIRE argument in the SAME LANGUAGE as the "
        f"motion above. If the motion is in Georgian, answer in Georgian; "
        f"if it is in English, answer in English."
    ))
    user = HumanMessage(content=(
        f"Debate so far:\n{_format_transcript(state['transcript'])}\n\n"
        f"{_turn_instruction(side, state)}"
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
    """The judge summarises both sides' logic, checks it, scores, and concludes."""
    system = SystemMessage(content=(
        "You are an impartial debate judge and logic analyst. You did not take a side.\n"
        "Read the whole debate, then do four things:\n"
        "1. SUMMARISE the logic of each side: its 2-3 main arguments, as a short chain\n"
        "   (premise -> reasoning -> conclusion).\n"
        "2. CHECK THE LOGIC: for each side name its strongest point and any weak spot -\n"
        "   a logical fallacy (straw man, false dilemma, hasty generalisation, appeal to\n"
        "   emotion, circular reasoning...), an unsupported claim, or a factual error.\n"
        "   Say plainly if a claim is false or doubtful.\n"
        "3. SCORE each debater 1-10 on argument strength, rebuttal and clarity, and name\n"
        "   the WINNER (PRO or CON) based ONLY on how well they argued.\n"
        "4. CONCLUSION: separately from who won, give a direct, reasoned ANSWER to the\n"
        "   user's question (or verdict on the statement), using only well-supported arguments from both\n"
        "   sides. Say which points are solid, which stay uncertain, and give a balanced,\n"
        "   evidence-based answer.\n\n"
        "Reply in exactly this structure:\n"
        "PRO LOGIC: ...\n"
        "CON LOGIC: ...\n"
        "LOGIC CHECK: PRO - strongest point / weak spot; CON - strongest point / weak spot\n"
        "PRO score: X/10 - one-line reason\n"
        "CON score: Y/10 - one-line reason\n"
        "WINNER: PRO or CON\n"
        "CONCLUSION: 3-5 sentences.\n\n"
        "Write EVERYTHING (the text after each label) in the SAME LANGUAGE as the motion "
        "(Georgian motion -> Georgian text). Keep the labels and the words PRO/CON as shown."
    ))
    user = HumanMessage(content=(
        f'User\'s question / statement: "{state["motion"]}"\n\n'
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
    print(f"  Question: {motion}")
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
    print("  JUDGE: LOGIC SUMMARY, VERDICT & CONCLUSION")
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
        motion = input("\nშეიყვანე შენი კითხვა ან თემა / Enter your question: ").strip()
        if not motion:
            motion = "Social media has done more harm than good to society"
        r = input("რამდენი რაუნდი? / Rounds [2]: ").strip()
        rounds = int(r) if r.isdigit() and int(r) > 0 else 2
    run_debate(motion, rounds)
