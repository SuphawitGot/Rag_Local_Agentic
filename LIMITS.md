# RagSale: what it can and cannot do

Written 2026-11-24 for v1.22.16, updated 2026-11-26 for deployment (qwen3:14b on Ollama 0.40.17, 42 customer
projects + 33 manuals; measured again with a 10x test copy of 420 projects).
Numbers come from the code (`src/ragsale/rag/*.py`) and the evaluation runs.

Limits come in three kinds. Each needs a different answer:

| Kind | Example | What to do about it |
|---|---|---|
| **Hard limits** (numbers set in code) | 200 MB per PDF, 180 s per question | Known and fixed; raise them if needed |
| **Data limits** (what the PDFs contain and how they are read) | a price written only in a picture | Better OCR or better documents, not rules |
| **Judgement limits** (what qwen3:14b and the search get wrong) | Qwen rejects "Control Box: Electrical and PLC" as proof of a PLC | Tell the user, don't patch: a rule here can hide right answers |

The rule of thumb for the third kind: **RagSale should show the user when it is unsure, instead of a
rule deciding silently.** It already does this in several places (listed at the end).

---

## 1. Documents and upload

| Limit | Value | Notes |
|---|---|---|
| File type | PDF only | Word, Excel, PowerPoint and images must be saved as PDF first |
| File size | 200 MB | `RAG_MAX_PDF_MB` |
| Pages per file | 1,000 | `RAG_MAX_PDF_PAGES` |
| Uploads at once | one is indexed at a time | Others wait in the queue |
| Indexing speed | about 0.5–1 s per page that needs OCR | A 100-page scanned PDF takes 1–2 minutes |
| OCR workers | 3 pages at once | `RAG_OCR_WORKERS` |
| Languages | Thai and English | Other languages are not read reliably (OCR and the Thai word splitter) |
| Project = one file | each PDF is one project in the list | Two PDFs of the same job are two projects |
| Customer project or manual | guessed from the file name ("manual", "datasheet", a version number), can be set by hand | A manual named like a project is counted as a customer project |

**What is read from a page:**

| Content | Read? |
|---|---|
| Typed text | ✅ yes, exactly |
| Text inside pictures, screenshots, scanned pages | ⚠️ by OCR (PaddleOCR Thai): mostly right, but errors happen ("Baroede" for "Barcode", "10o.o00 %" for "100 %") |
| Tables | ⚠️ as plain text, row by row; a value split across two lines can lose its label |
| Diagrams, charts, photos | ❌ only the words written on them; RagSale cannot see what a picture shows |
| Handwriting | ❌ not reliable |
| Colours, layout, which box belongs to which label | ❌ lost |

## 2. Search (finding the right pages)

| Limit | Value |
|---|---|
| Text pieces (chunks) | 1,000 characters with 200 overlap (median 676) |
| Meaning model | F2LLM-v2-0.6B, 1,024 numbers per piece |
| Pages read per project per question | 5 for one project, 3 per project otherwise |
| Exact-text search | every page of every project, for codes ("IV2-G30F", "PLC") and names ("Zebra Aurora"), at most 3 hits per project |

**Measured accuracy** (44 eval questions with known answer pages, 2026-11-16):

| Measure | Result | Meaning |
|---|---|---|
| Right page among the pages Qwen reads | 84% (with Qwen's search words) | About 1 in 6 answer pages is never read |
| Right page in the top 10 | 96% | The search usually finds it, but not always in the top few |
| Right project in the top 10 for "which projects" questions | 13 of 25 questions (all expected projects) | Why "which projects" questions also use word and meaning checks |

**What search cannot do well:**

- **Words that mean the same but are written differently.** "food" does not find Cocopure, whose pages
  say "ขวดกะทิ" (coconut-milk bottle). Different spellings across languages are tried ("hair" ↔ "เส้นผม",
  "บาร์โค้ด" → "barcode"), but only through Qwen's suggestions.
- **Long reports with repeated tables.** The PCB report repeats its criteria tables (pp14–17 = pp28–32);
  they fill every slot and the page with IPC-A-610 is never read.
- **A reranker did not help** (step 6b): better ranking (22/25 in the top 10) but worse answers (68/88).

## 3. The model (qwen3:14b)

| Limit | Value |
|---|---|
| Model | qwen3:14b (14 billion parameters), local, no internet |
| Memory per call | 16,384 tokens; RagSale sends at most 14,000 bytes (Thai uses 3 bytes per letter) |
| Answer length | up to 1,600 tokens |
| Model calls per question | 7 (decision loop); "which projects": as many as the time allows (the whole catalog is searched) |
| Time per question | 180 s; "which projects" lists: 180 s up to 100 projects, +1 s per project after that, at most 10 min (the extra time only for projects whose pages hold the asked word); number questions 180 s. Median 25 s (normal), 35 s (hard) |
| Bigger model | Qwen3.8 27B fits the GPU, but not the 15.5 GB RAM: needs 32 GB RAM |

**What qwen3:14b judges wrongly** (from the rules-off eval, 2026-11-24):

- Accepts loose evidence: "BASLER Camera" as proof of an IV2-G30F; an OCR typo "Baroede" as a barcode.
- Rejects clear evidence: "Control Box: Electrical and PLC" in Bolt Inspection's design list is
  "not supported" even when the whole page is shown and the prompt explains it.
- Leaves items out of lists: "What equipment did Acme project use?" misses "5 MP"; Bolt Inspection
  misses Tower Light and HMI.
- Answers a value that is not stated: ACME's lens "800", ACME's price, instead of "not stated".
- Drops the second condition of a question: "แล้วโปรเจคไหนใช้กล้อง 2 ตัวแล้วเกี่ยวกับอาหาร" became the condition
  "ใช้กล้อง 2 ตัว" (👎 #31, 2026-11-27). With the count rule off it was still wrong (it then listed ACME for an
  OCR'd "Food Freezer" label), so this is the model, not a rule.
- Its output changes with any change in its input: a new field, a different order, a newer Ollama
  (81/88 on Ollama 0.24 → 77/88 on 0.40 with the same code). Re-run a changed question 3 times.

Without the 16 patch rules, it scored **60/88** instead of 77/88: it cannot judge alone yet.

## 4. Question types

| Question | Works | Limits |
|---|---|---|
| One fact from one project ("price of Tray Checker") | ✅ well | Needs the right page among 5; a value inside a picture depends on OCR |
| "Which projects use X?" | ✅ when X is written on the page | Misses projects that describe X in other words; never claims the list is complete |
| Category questions ("food related", "PCB") | ⚠️ partly | Uses the project cards (6 of 7 test questions pass) and Qwen's judgement |
| Comparison | ✅ up to 6 projects, 4 aspects | More than 6: only a measured number (cycle time) is ranked by Python |
| Ranking by a number ("highest accuracy", "more than 500,000 B") | ✅ Python compares | Only values written with a unit Python knows; a target ("Need 90%") can be mistaken for a result |
| Counting things ("more than 1 camera", "ใช้กล้อง 2 ตัว", "multiple cameras") | ✅ Python counts | Only the things listed in `measures.COUNTED` (camera, lens, light, robot, computer, sensor, scanner; add more there); a count written only in a table column ("Camera \| acA2500-14gm \| 5") is not read |
| Two conditions in one "which projects" question ("2 cameras and food", "BASLER projects over 500,000 B") | ❌ one is dropped | Qwen keeps only one condition when it reads the question; nothing checks the other. Ask one condition at a time |
| Report of one project | ✅ | Fixed sections; a fact on an unread page is missing |
| Follow-up ("and the lead time?") | ✅ last 3 turns, 700 characters each | Older turns are forgotten; "that project" after several projects is asked back |
| Vague question ("ราคาเท่าไหร่") | ✅ asks back | — |
| Questions about the manuals (Open eVision, Hitachi UX) | ✅ when named | Left out of "which projects" lists (shown apart) |
| Anything not in the PDFs (market prices, opinions, today's date) | ❌ | Not answered; RagSale only uses its documents |
| Pictures in the answer, editing PDFs, writing quotations | ❌ | Not built |

## 5. Hardware and running

| Limit | Value |
|---|---|
| GPU | RTX 2080 Ti (22 GB): Qwen, F2LLM and PaddleOCR share it |
| RAM | 15.5 GB; Ollama's RAM prompt cache must be off (`LLAMA_ARG_CACHE_RAM=0`) or the PC freezes |
| Users at once | all questions share one GPU and one Qwen; several at once are each slower |
| First question after start | slower while the models load; Qwen then stays loaded 30 minutes after the last question |
| Network | the whole office network can open it (port 8000); **no login** to ask or upload, so anyone on the network can read and upload; removing files and changing projects need the admin password (`/admin`) |
| Backups | daily at 12:30 by a systemd timer (`scripts/setup-ragsale.sh`), also when RagSale is closed; last 10 kept (fewer when the disk fills up); same disk, so copy one to a USB drive now and then |
| Heavy jobs | one at a time (eval, re-index, tests): two together have frozen the PC |
| Nobody maintains it | started from the desktop icon in a window (closing it stops RagSale; not with the PC), restarts after a crash, offline (no model downloads), Qwen pinned as `ragsale-qwen3-14b`; the page warns when Ollama or Qwen changed, the disk is almost full (uploads refused under 10 GB) or no backup in 3 days |

## 5b. With hundreds of projects (measured 2026-11-26)

The 42 projects are a test set; hundreds more will be uploaded. A test copy with every customer project
10 times (420 projects, 18,934 pages) measured what changes. Questions about **one project** do not get
slower: they read only that project.

| At 420 projects, 3-minute limit (before the limit grew with the catalog) | Result |
|---|---|
| Search (meaning + exact text over all pages) | ~25 s of the 3 minutes |
| Qwen review | 10-15 projects per minute |
| "Which projects use a PLC?" (50 expected) | 18 confirmed + 32 "also mention": all 50 listed |
| "Which projects are food related?" (50 expected) | 34 listed, project cards included |
| "price more than 500,000 B" (50 state a price) | all 50 values read by Python |
| "โปรเจคไหนใช้ deep learning บ้าง" (90 expected) | 45 listed, 55 not reviewed in time (named in the answer) |
| The same with the limit growing with the catalog (500 s at 420 projects) | all 420 reviewed in 347 s, 74 listed |

What makes this work at any size:

- **Python reads every page** for codes ("PLC", "IV2-G30F") and for the measure of a number question
  ("price", "ราคา", "cost", "lead time" …), and those projects are reviewed first.
- **The answer names every project it did not reach** ("ask about them by name: …", the first 15 and a
  count); projects whose pages hold the word but were not confirmed are listed under "Also mention".
- **A review cut off by the time limit still answers** with what was reviewed.
- **Project cards get their turn** in the last 45 s, even with page batches still waiting.
- **The time limit for "which projects" grows with the catalog**: 180 s up to 100 projects, then +1 s per
  project, at most 10 minutes, spent on projects whose pages hold the asked word. Number questions keep
  3 minutes: Python reads the values on every page whatever the time. A long answer keeps the browser
  waiting (a space every 15 s).

What does not scale away: a common word in hundreds of projects needs minutes of Qwen review, and one
GPU serves everybody, so other questions wait meanwhile.

## 6. How we know (and don't know) the quality

| Fact | Value |
|---|---|
| Eval questions | 95 (normal 39, hard 36, conversations 20) |
| Score | 83/95 (v1.23.0) |
| Who wrote them | Claude, from page text; most rules were tuned on these same questions |
| Not yet measured | questions written by real users (the held-out set, step 0) |

So 83/95 is an upper estimate: on new questions the score will likely be lower, mostly in
"which projects" and category questions.

---

## How RagSale shows its limits to the user today

| When | The answer says |
|---|---|
| The word is on a page but Qwen did not confirm it | "มีคำว่า … ในเอกสาร แต่ไม่ได้ยืนยันว่าใช้" / "Also mention … (not confirmed)" |
| Projects were dropped because the asked word is not in them | "ตัดออกโดย Python N โครงการ" / "N ruled out by Python" |
| A project was found only by meaning | "Related by meaning (the documents do not use the word …)" |
| A claim's quote was not on the page | "N claims were dropped because the quote was not found" |
| Every page was read for a code | "Exact text check: every page of all 42 projects was read for …" |
| The list may be incomplete | "Retrieved excerpts do not establish an exhaustive list of matches." |
| A Thai word is on no page | "ไม่มีเอกสารใดเขียนคำว่า … ตรงตัว จึงตรวจจากคำภาษาอังกฤษ … แทน" |
| Time or step limit reached | "The agent reached its time or step limit …" |
| Manuals were left out of a project list | "N reference documents (manuals, datasheets) were not included" |

Every answer cites its pages, so the user can open the PDF page and check.
