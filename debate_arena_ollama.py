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
import re
import sys
import threading
from typing import Literal
from typing_extensions import TypedDict

from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, START, END

# llama3.2 does NOT support Georgian well (garbled words). gemma3:4b supports
# 140+ languages incl. Georgian. Override with env var DEBATE_MODEL if needed.
MODEL = os.environ.get("DEBATE_MODEL", "gemma3:4b")

# Debaters are fiery (higher temperature), the judge is cool.
# Lower temperature keeps small models from drifting into other languages.
# num_ctx: a long debate (Georgian text uses many tokens) must fit in the model's
# memory, otherwise early rounds get cut off and later answers lose the thread.
CTX = 8192
debater_llm = ChatOllama(model=MODEL, temperature=0.3, repeat_penalty=1.1, num_ctx=CTX)
judge_llm = ChatOllama(model=MODEL, temperature=0.0, num_ctx=CTX)

# Every model call checks a stop flag while streaming. A worker thread can install
# its own flag (use_stop_event), so stopping one GUI task never affects the next.
STOP = threading.Event()
_local = threading.local()


def use_stop_event(event: threading.Event):
    _local.stop = event


class Stopped(Exception):
    """Raised when the stop flag is set in the middle of a model call."""


def _ask(llm, messages) -> str:
    """Call the model token by token so a stop request takes effect right away."""
    stop = getattr(_local, "stop", STOP)
    parts = []
    for chunk in llm.stream(messages):
        if stop.is_set():
            raise Stopped()
        parts.append(chunk.content)
    return "".join(parts).strip()


def is_georgian(text: str) -> bool:
    return bool(re.search(r"[Ⴀ-ჿ]", text))


def _lang(text: str) -> str:
    return "Georgian" if is_georgian(text) else "English"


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
        f"[{'After user feedback' if t.get('revised') else 'Round ' + str(t['round'])}] "
        f"{t['speaker']}: {t['text']}" for t in transcript
    )


def _turn_instruction(side: str, state: DebateState) -> str:
    """Tell the debater which opposing argument to answer and, depending on how far
    the debate has gone, how deep to go: every round has to be more rigorous than
    the one before, and the last round closes the case instead of opening new fronts."""
    opponent = "CON" if side == "PRO" else "PRO"
    rnd, total = state["round"], state["total_rounds"]
    last = next((t for t in reversed(state["transcript"]) if t["speaker"] == opponent), None)
    if last is None:
        return (f"It is round {rnd} of {total}. You open the debate: give the "
                f"{side} side's strongest argument (claim -> reason -> evidence).")
    head = (f"It is round {rnd} of {total}. The {opponent} side just argued:\n"
            f'"{last["text"]}"\n\n')
    if rnd == total and total > 1:
        return head + (
            "This is the FINAL round. Do not open new topics. "
            "1) Rebut the opponent's strongest argument that is still standing. "
            "2) Defend any of your own points they attacked and you have not yet defended. "
            f"3) Close: explain in 2 sentences why the {side} arguments that survived "
            f"the debate outweigh the {opponent} ones.")
    if rnd == 1:
        return head + (f"First REBUT this argument point by point with counter-arguments, "
                       f"then add one new {side} argument.")
    return head + (
        f"Go DEEPER than in earlier rounds:\n"
        f"1) Rebut this argument precisely: name the exact step in its logic that fails "
        f"(a hidden assumption, a missing link, a counter-example, or a doubtful fact).\n"
        f"2) If the {opponent} side found a weakness in one of your earlier points, fix "
        f"or defend it - do not just ignore it.\n"
        f"3) Add one new {side} argument that is more specific than your previous ones "
        f"(a concrete mechanism, number, study or real-world example).")


def _speak(side: str, state: DebateState) -> dict:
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
        f"- Each round must be MORE logical than the last: tighter reasoning, more "
        f"specific evidence, and no claim you cannot back up.\n"
        f"- IMPORTANT: Write your ENTIRE argument in the SAME LANGUAGE as the "
        f"motion above. If the motion is in Georgian, answer in Georgian; "
        f"if it is in English, answer in English. Use correct, natural Georgian "
        f"spelling and grammar (Mkhedruli script); do not invent words."
    ))
    user = HumanMessage(content=(
        f"Debate so far:\n{_format_transcript(state['transcript'])}\n\n"
        f"{_turn_instruction(side, state)}\n"
        f"Answer ONLY in the language of the motion. Do not mix in English, "
        f"Spanish or any other language - not even single words."
    ))

    reply = _ask(debater_llm, [system, user])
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
        "   In a multi-round debate, judge how the arguments held up OVER the rounds:\n"
        "   an argument that was refuted and never defended counts little; one that\n"
        "   survived every rebuttal counts most. Reward a side whose logic got sharper.\n"
        "4. CONCLUSION: separately from who won, give a direct, reasoned ANSWER to the\n"
        "   user's question (or verdict on the statement), using only the arguments from both\n"
        "   sides that SURVIVED the debate (were not refuted),\n"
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
        f"Full debate:\n{_format_transcript(state['transcript'])}\n\n"
        f"Write the reasons and the WHY line in the same language as the motion."
    ))
    verdict = _ask(judge_llm, [system, user])
    return {"verdict": verdict}


# ---- talking to one agent directly (used by the GUI) ------------------------

TRANSLATE_WORDS = ("თარგმ", "translat")


def wants_translation(message: str) -> bool:
    low = message.lower()
    return any(w in low for w in TRANSLATE_WORDS)


def translate(text: str, target: str | None = None) -> str:
    """Translate into `target` ("Georgian" or "English"). Without a target:
    Georgian -> English, anything else -> Georgian."""
    target = target or ("English" if is_georgian(text) else "Georgian")
    system = SystemMessage(content=(
        f"You are a professional translator. Translate the user's text into {target}. "
        f"Output ONLY the translation - no notes, no quotes, nothing added. Keep the "
        f"meaning and line breaks. If the text contains labels like 'PRO score:' or "
        f"'WINNER:', leave those labels untranslated."
        + (" Use correct, natural Georgian (Mkhedruli script) ONLY - no Thai, Latin or other letters inside words; do not invent words."
           if target == "Georgian" else "")
    ))
    return _ask(judge_llm, [system, HumanMessage(content=text)])


def chat_with(agent: str, message: str, motion: str, transcript: list[dict],
              verdict: str, history: list[tuple[str, str]]) -> str:
    """The user talks to PRO, CON or JUDGE. The agent follows the user's
    instructions (change, strengthen, re-score...) and answers in the language
    of the user's message. `history` holds earlier (user, reply) pairs."""
    lang = _lang(message)
    if agent in ("PRO", "CON"):
        stance = "IN FAVOUR of" if agent == "PRO" else "AGAINST"
        system = SystemMessage(content=(
            f'You are the {agent} debater. You argue {stance} this question or statement:\n'
            f'  "{motion}"\n\n'
            f"The user who runs the debate is now talking to you directly.\n"
            f"- If they tell you to change, correct, strengthen, shorten or refocus your "
            f"argument, do exactly that and give your UPDATED argument (4-6 sentences).\n"
            f"- If they ask a question, answer it from your side's point of view.\n"
            f"- Keep following their earlier instructions too.\n"
            f"- Write ONLY in {lang}."
            + (" Use correct, natural Georgian (Mkhedruli script) ONLY - no Thai, Latin or other letters inside words; do not invent words."
               if lang == "Georgian" else "")
        ))
    else:
        system = SystemMessage(content=(
            f'You are the judge of a debate on: "{motion}".\n\n'
            f"The user who runs the debate is now talking to you directly.\n"
            f"- If they ask you to re-evaluate, take something into account, change scores "
            f"or explain your decision, do it.\n"
            f"- If your verdict changes, give the FULL updated verdict in the same structure "
            f"(PRO LOGIC / CON LOGIC / LOGIC CHECK / PRO score / CON score / WINNER / "
            f"CONCLUSION), keeping those labels in English.\n"
            f"- Write ONLY in {lang}."
            + (" Use correct, natural Georgian (Mkhedruli script) ONLY - no Thai, Latin or other letters inside words; do not invent words."
               if lang == "Georgian" else "")
        ))
    context = (f"Debate so far:\n{_format_transcript(transcript)}"
               + (f"\n\nYour current verdict:\n{verdict}" if agent == "JUDGE" and verdict else ""))
    messages = [system, HumanMessage(content=context),
                AIMessage(content="Understood. What would you like me to do?")]
    for user_msg, reply in history:
        messages += [HumanMessage(content=user_msg), AIMessage(content=reply)]
    messages.append(HumanMessage(content=f"{message}\n\n(Answer only in {lang}.)"))
    llm = judge_llm if agent == "JUDGE" else debater_llm
    return _ask(llm, messages)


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
        motion = input("\nშეიყვანე შენი კითხვა ან თემა / Enter your question: ").strip()
        if not motion:
            motion = "Social media has done more harm than good to society"
        r = input("რამდენი რაუნდი? / Rounds [2]: ").strip()
        rounds = int(r) if r.isdigit() and int(r) > 0 else 2
    run_debate(motion, rounds)
