"""
Debate Arena - simple window (GUI) for the local Ollama version.

Type your question or topic in the box, press "დაწყება" (Start), and watch the
two agents argue it out round by round. At the end the judge summarises both
sides' logic and gives the most reasoned answer.

Run:  python debate_gui.py      (or double-click run_debate.bat)
"""

import ctypes
import queue
import sys
import threading
import tkinter as tk
from tkinter import scrolledtext, messagebox

from debate_arena_ollama import (build_debate_graph, chat_with, translate,
                                 MODEL, Stopped, use_stop_event)

AGENT_NAMES = {"PRO": "PRO", "CON": "CON", "JUDGE": "მსაჯი"}
# Each worker thread puts its events on the queue of the task that started it, so
# after "stop" a late event from the old task lands in a queue nobody reads.
_task = threading.local()

DIRECTIONS = {"ქართული → English": "English", "English → ქართული": "Georgian"}

FONT = ("Sylfaen", 11)          # Windows font with good Georgian glyphs
FONT_BOLD = ("Sylfaen", 11, "bold")


def fix_georgian_input(widget: tk.Widget):
    """Tk on Windows turns keys typed with the Georgian keyboard layout into '?'
    (Georgian has no ANSI code page). Ask Windows for the real character of the
    pressed key instead. Also make Ctrl+V/C/X/A work while that layout is on."""
    if sys.platform != "win32":
        return
    user32 = ctypes.WinDLL("user32")
    user32.GetKeyboardLayout.restype = ctypes.c_void_p
    user32.MapVirtualKeyExW.argtypes = [ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p]
    user32.ToUnicodeEx.argtypes = [ctypes.c_uint, ctypes.c_uint, ctypes.c_char_p,
                                   ctypes.c_wchar_p, ctypes.c_int, ctypes.c_uint,
                                   ctypes.c_void_p]

    def real_char(event) -> str:
        hkl = user32.GetKeyboardLayout(0)
        keys = (ctypes.c_ubyte * 256)()
        if event.state & 0x1:           # Shift
            keys[0x10] = 0x80
        if event.state & 0x2:           # Caps Lock
            keys[0x14] = 0x01
        buf = ctypes.create_unicode_buffer(8)
        scan = user32.MapVirtualKeyExW(event.keycode, 0, hkl)
        # flag 0x4: don't disturb Windows' own dead-key state
        n = user32.ToUnicodeEx(event.keycode, scan, bytes(keys), buf, 8, 0x4, hkl)
        return buf.value[:n] if n > 0 else ""

    def on_key(event):
        if event.char == "?" and not event.state & 0x4:   # 0x4 = Ctrl
            ch = real_char(event)
            if ch and ch != "?":
                if widget.selection_present():
                    widget.delete("sel.first", "sel.last")
                widget.insert("insert", ch)
                return "break"

    shortcuts = {86: "<<Paste>>", 67: "<<Copy>>", 88: "<<Cut>>", 65: "<<SelectAll>>"}

    def on_ctrl(event):
        # With a non-Latin layout the keysym isn't 'v'/'c'/..., so Tk's own bindings miss it.
        if event.keycode in shortcuts and event.keysym.lower() not in "vcxa":
            widget.event_generate(shortcuts[event.keycode])
            return "break"

    widget.bind("<KeyPress>", on_key, add="+")
    widget.bind("<Control-KeyPress>", on_ctrl, add="+")


class DebateApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.events: "queue.Queue[tuple[str, str]]" = queue.Queue()
        self.running = False
        self.stop_event = threading.Event()
        # What the agents have said so far - the direct chat builds on it.
        self.motion = ""
        self.transcript: list[dict] = []
        self.verdict = ""
        self.last = {"PRO": "", "CON": "", "JUDGE": ""}       # last reply of each agent
        self.history = {"PRO": [], "CON": [], "JUDGE": []}    # (user, reply) pairs

        root.title(f"Debate Arena — {MODEL}")
        root.geometry("900x700")

        top = tk.Frame(root, padx=10, pady=10)
        top.pack(fill="x")

        tk.Label(top, text="შენი კითხვა ან თემა:", font=FONT_BOLD).pack(anchor="w")
        self.question = tk.Entry(top, font=("Sylfaen", 13))
        self.question.pack(fill="x", pady=(4, 8), ipady=4)
        self.question.focus_set()
        fix_georgian_input(self.question)
        self.question.bind("<Return>", lambda _e: self.start())

        row = tk.Frame(top)
        row.pack(fill="x")
        tk.Label(row, text="რაუნდები:", font=FONT).pack(side="left")
        self.rounds = tk.Spinbox(row, from_=1, to=10, width=4, font=FONT)
        self.rounds.delete(0, "end")
        self.rounds.insert(0, "2")
        self.rounds.pack(side="left", padx=(6, 16))
        self.button = tk.Button(row, text="დაწყება ▶", font=FONT_BOLD,
                                bg="#2e7d32", fg="white", padx=14, command=self.start)
        self.button.pack(side="left")
        self.stop_button = tk.Button(row, text="⏹ შეწყვეტა", font=FONT_BOLD, bg="#b71c1c",
                                     fg="white", padx=10, state="disabled", command=self.stop)
        self.stop_button.pack(side="left", padx=(8, 0))
        self.clear_button = tk.Button(row, text="🧹 გასუფთავება", font=FONT_BOLD, bg="#757575",
                                      fg="white", padx=10, command=self.clear)
        self.clear_button.pack(side="left", padx=(8, 0))
        self.status = tk.Label(row, text="", font=FONT, fg="#555")
        self.status.pack(side="left", padx=12)

        # Translate: the text you select in the output, else what is typed in the chat
        # box, else the chosen agent's last reply.
        trow = tk.Frame(top)
        trow.pack(fill="x", pady=(8, 0))
        tk.Label(trow, text="თარგმანი:", font=FONT).pack(side="left")
        self.direction = tk.StringVar(value=next(iter(DIRECTIONS)))
        menu = tk.OptionMenu(trow, self.direction, *DIRECTIONS)
        menu.configure(font=FONT, width=18)
        menu["menu"].configure(font=FONT)
        menu.pack(side="left", padx=(6, 8))
        self.translate_button = tk.Button(trow, text="🌐 თარგმნა", font=FONT_BOLD, bg="#00838f",
                                          fg="white", padx=10, command=self.translate_click)
        self.translate_button.pack(side="left")
        tk.Label(trow, text="(მონიშნული ტექსტი ან არჩეული აგენტის ბოლო პასუხი)",
                 font=("Sylfaen", 9), fg="#777").pack(side="left", padx=8)

        # Direct chat with one agent - packed before the output so it stays visible.
        chat = tk.LabelFrame(root, text=" მიწერე აგენტს (ქართულად ან ინგლისურად) ",
                             font=FONT, padx=8, pady=6)
        chat.pack(side="bottom", fill="x", padx=10, pady=(0, 10))
        self.target = tk.StringVar(value="PRO")
        for key, color in (("PRO", "#1565c0"), ("CON", "#c62828"), ("JUDGE", "#6a1b9a")):
            tk.Radiobutton(chat, text=AGENT_NAMES[key], variable=self.target, value=key,
                           font=FONT_BOLD, fg=color).pack(side="left")
        self.chat_button = tk.Button(chat, text="გაგზავნა ✉", font=FONT_BOLD, bg="#1565c0",
                                     fg="white", padx=10, state="disabled", command=self.send)
        self.chat_button.pack(side="right")
        # "Send" is only clickable while the chat box has text in it.
        self.chat_text = tk.StringVar()
        self.chat_text.trace_add("write", lambda *_: self.update_send_button())
        self.chat_entry = tk.Entry(chat, font=("Sylfaen", 12), textvariable=self.chat_text)
        self.chat_entry.pack(side="left", fill="x", expand=True, padx=8, ipady=3)
        self.chat_entry.bind("<Return>", lambda _e: self.send())
        fix_georgian_input(self.chat_entry)

        self.out = scrolledtext.ScrolledText(root, wrap="word", font=FONT, padx=10, pady=10)
        self.out.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        self.out.tag_config("PRO", foreground="#1565c0", font=FONT_BOLD)
        self.out.tag_config("CON", foreground="#c62828", font=FONT_BOLD)
        self.out.tag_config("JUDGE", foreground="#6a1b9a", font=FONT_BOLD)
        self.out.tag_config("USER", foreground="#2e7d32", font=FONT_BOLD)
        self.out.tag_config("ERR", foreground="#b00020")
        self.out.configure(state="disabled")

        root.after(200, self.poll)

    def update_send_button(self):
        ready = bool(self.chat_text.get().strip()) and not self.running
        self.chat_button.configure(state="normal" if ready else "disabled")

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
            rounds = max(1, min(10, int(self.rounds.get())))
        except ValueError:
            rounds = 2

        self.reset()
        self.motion = q
        self.write(f"კითხვა: {q}\nრაუნდები: {rounds}\n\n", "JUDGE")
        self.begin("⏳ PRO ფიქრობს...")
        self.spawn(self.run_debate, q, rounds)

    def reset(self):
        """Forget the current debate: output, transcript, verdict and chat memory."""
        self.motion, self.transcript, self.verdict = "", [], ""
        self.last = {"PRO": "", "CON": "", "JUDGE": ""}
        self.history = {"PRO": [], "CON": [], "JUDGE": []}
        self.out.configure(state="normal")
        self.out.delete("1.0", "end")
        self.out.configure(state="disabled")

    def clear(self):
        """The 🧹 button: empty the topic and chat boxes too, ready for a new topic."""
        if self.running:
            return
        self.reset()
        self.question.delete(0, "end")
        self.chat_entry.delete(0, "end")
        self.status.configure(text="")
        self.question.focus_set()

    def begin(self, status: str):
        self.events = queue.Queue()
        self.stop_event = threading.Event()
        self.running = True
        self.button.configure(state="disabled")
        self.chat_button.configure(state="disabled")
        self.clear_button.configure(state="disabled")
        self.translate_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.status.configure(text=status)

    def spawn(self, fn, *args):
        q, ev = self.events, self.stop_event
        def runner():
            use_stop_event(ev)
            _task.q = q
            fn(*args)
        threading.Thread(target=runner, daemon=True).start()

    def stop(self):
        """Free the window at once; the old task notices its flag and quits by itself."""
        if self.running:
            self.stop_event.set()
            self.events = queue.Queue()
            self.write("⏹ შეწყდა.\n\n", "ERR")
            self.finish("⏹ შეწყდა")

    def run_debate(self, q: str, rounds: int):
        try:
            arena = build_debate_graph()
            state = {"motion": q, "total_rounds": rounds, "round": 1,
                     "transcript": [], "verdict": ""}
            for update in arena.stream(state, stream_mode="updates"):
                for node, data in update.items():
                    if node in ("pro", "con") and data.get("transcript"):
                        t = data["transcript"][-1]
                        _task.q.put(("turn", t["speaker"], t["round"], t["text"]))
                    elif node == "judge":
                        _task.q.put(("verdict", data.get("verdict", "")))
            _task.q.put(("done",))
        except Stopped:
            _task.q.put(("stopped",))
        except Exception as exc:  # e.g. Ollama not running
            _task.q.put(("error", f"{type(exc).__name__}: {exc}"))

    # ---- 🌐 translate button ------------------------------------------------
    def translate_click(self):
        if self.running:
            return
        agent = self.target.get()
        try:
            text, source = self.out.get("sel.first", "sel.last").strip(), "მონიშნული ტექსტი"
        except tk.TclError:                       # nothing selected
            text, source = "", ""
        if not text and self.chat_entry.get().strip():
            text, source = self.chat_entry.get().strip(), "ჩატის ტექსტი"
            self.chat_entry.delete(0, "end")
        if not text:
            text, source = self.last[agent], f"{AGENT_NAMES[agent]}-ის ბოლო პასუხი"
        if not text:
            messagebox.showinfo("Debate Arena", "სათარგმნი არაფერია: მონიშნე ტექსტი ან "
                                "ჯერ დაიწყე კამათი.")
            return
        direction = self.direction.get()
        self.begin("⏳ ვთარგმნი...")
        self.spawn(self.run_translate, text, direction, source)

    def run_translate(self, text: str, direction: str, source: str):
        try:
            _task.q.put(("translated", source, direction,
                             translate(text, DIRECTIONS[direction])))
            _task.q.put(("done",))
        except Stopped:
            _task.q.put(("stopped",))
        except Exception as exc:
            _task.q.put(("error", f"{type(exc).__name__}: {exc}"))

    # ---- direct chat with one agent ---------------------------------------
    def send(self):
        if self.running:
            return
        msg = self.chat_entry.get().strip()
        if not msg:
            return
        if not self.motion:
            self.motion = self.question.get().strip()
            if not self.motion:
                messagebox.showinfo("Debate Arena", "ჯერ ჩაწერე კითხვა ან თემა ზემოთ.")
                return
        agent = self.target.get()
        self.chat_entry.delete(0, "end")
        self.write(f"შენ → {AGENT_NAMES[agent]}: ", "USER")
        self.write(msg + "\n\n")
        self.begin(f"⏳ {AGENT_NAMES[agent]} ფიქრობს...")
        self.spawn(self.run_chat, agent, msg)

    def run_chat(self, agent: str, msg: str):
        try:
            # Translation happens only via the 🌐 button, never from chat text.
            reply = chat_with(agent, msg, self.motion, self.transcript, self.verdict,
                              self.history[agent])
            _task.q.put(("reply", agent, msg, reply))
            _task.q.put(("done",))
        except Stopped:
            _task.q.put(("stopped",))
        except Exception as exc:
            _task.q.put(("error", f"{type(exc).__name__}: {exc}"))

    def poll(self):
        try:
            while True:
                ev = self.events.get_nowait()
                kind = ev[0]
                if kind == "turn":
                    _, speaker, rnd, text = ev
                    self.transcript.append({"speaker": speaker, "round": rnd, "text": text})
                    self.last[speaker] = text
                    label = "PRO (დიახ / მომხრე)" if speaker == "PRO" else "CON (არა / მოწინააღმდეგე)"
                    self.write(f"[რაუნდი {rnd}]  {label}\n", speaker)
                    self.write(text + "\n\n")
                    nxt = "CON" if speaker == "PRO" else "PRO / მსაჯი"
                    self.status.configure(text=f"⏳ {nxt} ფიქრობს...")
                elif kind == "verdict":
                    self.verdict = self.last["JUDGE"] = ev[1]
                    self.write("═" * 40 + "\nმსაჯი: ლოგიკის შეჯამება, ქულები და დასკვნა\n"
                               + "═" * 40 + "\n", "JUDGE")
                    self.write(ev[1] + "\n\n")
                elif kind == "reply":
                    _, agent, msg, reply = ev
                    self.history[agent].append((msg, reply))
                    self.last[agent] = reply
                    if agent == "JUDGE":
                        if "WINNER" in reply:      # the judge gave a full new verdict
                            self.verdict = reply
                    else:
                        # The debate (and the judge) now see the updated argument.
                        rnd = self.transcript[-1]["round"] if self.transcript else 1
                        self.transcript.append({"speaker": agent, "round": rnd,
                                                "text": reply, "revised": True})
                    self.write(f"{AGENT_NAMES[agent]} → შენ:\n", agent)
                    self.write(reply + "\n\n")
                elif kind == "translated":
                    _, source, direction, text = ev
                    self.write(f"🌐 თარგმანი ({source}, {direction}):\n", "USER")
                    self.write(text + "\n\n")
                elif kind == "stopped":
                    self.write("⏹ შეწყდა.\n\n", "ERR")
                    self.finish("⏹ შეწყდა")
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
        self.update_send_button()
        self.clear_button.configure(state="normal")
        self.translate_button.configure(state="normal")
        self.stop_button.configure(state="disabled")
        self.status.configure(text=msg)


if __name__ == "__main__":
    root = tk.Tk()
    DebateApp(root)
    root.mainloop()
