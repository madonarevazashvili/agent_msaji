# 🥊 Debate Arena — ადვერსარიული მულტი-აგენტი + მსაჯი

ფაილი: `debate_arena.py` · ტექნოლოგია: **LangGraph** + **OpenAI (gpt-4o-mini)**

---

## 💡 იდეა ერთ წინადადებად
**ორი AI აგენტი ერთ თემაზე ერთმანეთს ეკამათება, მესამე AI კი მსაჯობს და გამარჯვებულს აცხადებს.**

---

## 👥 სამი როლი
| აგენტი | რას აკეთებს |
|--------|-------------|
| **PRO** | ემხრობა თემას |
| **CON** | ეწინააღმდეგება თემას |
| **JUDGE (მსაჯი)** | ორივეს აფასებს 1–10 ქულით და აცხადებს გამარჯვებულს |

---

## ⚙️ როგორ მუშაობს (ნაკადი)

```
START → PRO → CON → (კიდევ რაუნდი? → PRO …) → JUDGE → END
```

1. მომხმარებელი აძლევს **თემას** (მაგ. „სოციალური ქსელები მეტ ზიანს აყენებს").
2. **PRO** და **CON** რამდენიმე რაუნდს ეკამათებიან. თითოეული ხედავს **მთელ წინა კამათს**, ამიტომ მე-2 რაუნდიდან რეალურად **პასუხობს** მოწინააღმდეგეს.
3. **მსაჯი** კითხულობს სრულ დებატს და გამოაქვს განაჩენი.

ტექნიკურად: LangGraph `StateGraph`, საერთო მდგომარეობა (`transcript`) = მეხსიერება, რომლითაც აგენტები „ისმენენ" ერთმანეთს; ციკლი conditional edge-ით (`route_after_con`) აკონტროლებს რაუნდებს.

---

## 🆕 რატომ არის ეს ახალი პატერნი
კურსის დანარჩენი აგენტები ძირითადად **თანამშრომლობენ** (supervisor, handoffs, parallel, map-reduce, research).
ეს კი აგენტებს **განზრახ აწინააღმდეგებს ერთმანეთს**, ობიექტური მსაჯი კი წყვეტს ვინ მოიგო.

პატერნი: **Adversarial Multi-Agent** + **LLM-as-a-Judge**.

---

## 📦 დაყენება

საჭიროა **Python 3.10+**.

```bash
# 1. (სურვილისამებრ) ვირტუალური გარემო
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux

# 2. დამოკიდებულებები
pip install -r requirements.txt
```

**`requirements.txt`:**
```
langgraph
langchain-openai
langchain-core
python-dotenv
```

### API გასაღები
შექმენი `.env` ფაილი ამ საქაღალდეში და ჩაწერე შენი OpenAI გასაღები:

```
OPENAI_API_KEY=sk-...შენი-გასაღები...
```

> `.env` განზრახ არ აიტვირთება GitHub-ზე (`.gitignore`-შია) — გასაღები საიდუმლოდ რჩება.

---

## ▶️ გაშვება

```bash
python debate_arena.py
python debate_arena.py "AI will replace most jobs within 20 years"
python debate_arena.py "Remote work is better than office work" 3
```

- **არ არის აუცილებელი არგუმენტები!** თუ უბრალოდ გაუშვებ `python debate_arena.py`-ს, პროგრამა **თვითონ გკითხავს** თემას და რაუნდების რაოდენობას — უბრალოდ აკრიფე.
- თუ გინდა, პირდაპირ არგუმენტადაც გადასცემ: **არგუმენტი 1** = თემა, **არგუმენტი 2** = რაუნდების რაოდენობა (ნაგულისხმევი: 2).
- გაშვებისას იქმნება `debate_graph.png` — გრაფის სურათი (სჭირდება ინტერნეტი; არასავალდებულოა).

---

## 🆓 უფასო ლოკალური გაშვება (Ollama) — API გასაღების გარეშე

თუ OpenAI გასაღები არ გაქვს, იგივე აგენტი შეგიძლია გაუშვა **ლოკალურ მოდელზე** [Ollama](https://ollama.com)-თი — უფასოდ და ინტერნეტის გარეშე (მოდელის ერთჯერადი ჩამოწერის შემდეგ).

```bash
# 1. დააინსტალირე Ollama (https://ollama.com), შემდეგ ჩამოწერე მოდელი:
ollama pull llama3.2

# 2. დამატებითი პაკეტი:
pip install langchain-ollama

# 3. გაუშვი ლოკალური ვერსია:
python debate_arena_ollama.py
python debate_arena_ollama.py "AI will replace most jobs within 20 years" 2
```

> `debate_arena_ollama.py` იგივე ლოგიკაა, უბრალოდ `ChatOpenAI`-ს ნაცვლად `ChatOllama`-ს იყენებს. CPU-ზე უფრო ნელია; სისწრაფისთვის სცადე პატარა მოდელი (`ollama pull llama3.2:1b`) ან 1 რაუნდი.

---

## 🖥️ მაგალითი შედეგი

```
[რაუნდი 1] PRO: სოც. ქსელები ავრცელებს დეზინფორმაციას და ამცირებს ყურადღებას...
[რაუნდი 1] CON: სამაგიეროდ აკავშირებს ადამიანებს მანძილზე და აძლევს ხმას...
[რაუნდი 2] PRO: ის კავშირი ზედაპირულია — კვლევები აჩვენებს მარტოობის ზრდას...

======================================================================
  JUDGE'S VERDICT
======================================================================
PRO score: 8/10 - strong concrete examples
CON score: 6/10 - weak rebuttal
WINNER: PRO
WHY: PRO backed its stance with evidence; CON stayed on generalities.
```

---

## 📄 ლიცენზია
[MIT](LICENSE) © 2026 Madona Revazashvili
