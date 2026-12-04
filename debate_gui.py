"""
Debate Arena - simple window (GUI) for the local Ollama version.

Type your question or topic in the box, press "დაწყება" (Start), and watch the
two agents argue it out round by round. At the end the judge summarises both
sides' logic and gives the most reasoned answer.

Run:  python debate_gui.py      (or double-click run_debate.bat)
"""

import queue
import threading
import tkinter as tk
from tkinter import scrolledtext, messagebox

from debate_arena_ollama import build_debate_graph, MODEL

FONT = ("Sylfaen", 11)          # Windows font with good Georgian glyphs
FONT_BOLD = ("Sylfaen", 11, "bold")


class DebateApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.events: "queue.Queue[tuple[str, str]]" = queue.Queue()
        self.running = False

        root.title(f"Debate Arena — {MODEL}")
        root.geometry("900x700")

        top = tk.Frame(root, padx=10, pady=10)
        top.pack(fill="x")

        tk.Label(top, text="შენი კითხვა ან თემა:", font=FONT_BOLD).pack(anchor="w")
        self.question = tk.Entry(top, font=("Sylfaen", 13))
        self.question.pack(fill="x", pady=(4, 8), ipady=4)
        self.question.focus_set()
        self.question.bind("<Return>", lambda _e: self.start())

        row = tk.Frame(top)
        row.pack(fill="x")
        tk.Label(row, text="რაუნდები:", font=FONT).pack(side="left")
        self.rounds = tk.Spinbox(row, from_=1, to=5, width=4, font=FONT)
        self.rounds.delete(0, "end")
        self.rounds.insert(0, "2")
        self.rounds.pack(side="left", padx=(6, 16))
        self.button = tk.Button(row, text="დაწყება ▶", font=FONT_BOLD,
                                bg="#2e7d32", fg="white", padx=14, command=self.start)
        self.button.pack(side="left")
        self.status = tk.Label(row, text="", font=FONT, fg="#555")
        self.status.pack(side="left", padx=12)

        self.out = scrolledtext.ScrolledText(root, wrap="word", font=FONT, padx=10, pady=10)
        self.out.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        self.out.tag_config("PRO", foreground="#1565c0", font=FONT_BOLD)
        self.out.tag_config("CON", foreground="#c62828", font=FONT_BOLD)
        self.out.tag_config("JUDGE", foreground="#6a1b9a", font=FONT_BOLD)
        self.out.tag_config("ERR", foreground="#b00020")
        self.out.configure(state="disabled")

        root.after(200, self.poll)

    # ---- output helpers -------------------------------------------------
    def write(self, text: str, tag: str | None = None):
        self.out.configure(state="normal")
        self.out.insert("end", text, tag)
        self.out.see("end")
        self.out.configure(state="disabled")

    # ---- run ------------------------------------------------------------
    def start(self):
        if self.running:
            return
        q = self.question.get().strip()
        if not q:
            messagebox.showinfo("Debate Arena", "ჯერ ჩაწერე კითხვა ან თემა.")
            return
        try:
            rounds = max(1, min(5, int(self.rounds.get())))
        except ValueError:
            rounds = 2

        self.running = True
        self.button.configure(state="disabled")
        self.out.configure(state="normal")
        self.out.delete("1.0", "end")
        self.out.configure(state="disabled")
        self.write(f"კითხვა: {q}\nრაუნდები: {rounds}\n\n", "JUDGE")
        self.status.configure(text="⏳ PRO ფიქრობს...")
        threading.Thread(target=self.run_debate, args=(q, rounds), daemon=True).start()

    def run_debate(self, q: str, rounds: int):
        try:
            arena = build_debate_graph()
            state = {"motion": q, "total_rounds": rounds, "round": 1,
                     "transcript": [], "verdict": ""}
            for update in arena.stream(state, stream_mode="updates"):
                for node, data in update.items():
                    if node in ("pro", "con") and data.get("transcript"):
                        t = data["transcript"][-1]
                        self.events.put(("turn", t["speaker"], t["round"], t["text"]))
                    elif node == "judge":
                        self.events.put(("verdict", data.get("verdict", "")))
            self.events.put(("done",))
        except Exception as exc:  # e.g. Ollama not running
            self.events.put(("error", f"{type(exc).__name__}: {exc}"))

    def poll(self):
        try:
            while True:
                ev = self.events.get_nowait()
                kind = ev[0]
                if kind == "turn":
                    _, speaker, rnd, text = ev
                    label = "PRO (დიახ / მომხრე)" if speaker == "PRO" else "CON (არა / მოწინააღმდეგე)"
                    self.write(f"[რაუნდი {rnd}]  {label}\n", speaker)
                    self.write(text + "\n\n")
                    nxt = "CON" if speaker == "PRO" else "PRO / მსაჯი"
                    self.status.configure(text=f"⏳ {nxt} ფიქრობს...")
                elif kind == "verdict":
                    self.write("═" * 40 + "\nმსაჯი: ლოგიკის შეჯამება, ქულები და დასკვნა\n"
                               + "═" * 40 + "\n", "JUDGE")
                    self.write(ev[1] + "\n")
                elif kind == "done":
                    self.finish("✅ დასრულდა")
                elif kind == "error":
                    self.write("\nშეცდომა: " + ev[1] + "\n"
                               "შეამოწმე, რომ Ollama ჩართულია (run_debate.bat ჩართავს).\n", "ERR")
                    self.finish("❌ შეცდომა")
        except queue.Empty:
            pass
        self.root.after(200, self.poll)

    def finish(self, msg: str):
        self.running = False
        self.button.configure(state="normal")
        self.status.configure(text=msg)


if __name__ == "__main__":
    root = tk.Tk()
    DebateApp(root)
    root.mainloop()
