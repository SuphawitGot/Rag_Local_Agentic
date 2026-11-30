# RagSale user guide

RagSale answers questions about past machine-vision projects from their PDF documents (proposals,
test reports, concept designs, manuals). Every answer shows the pages it came from, so you can check it.

It is a **search assistant, not an expert**: it only knows what is written in the uploaded PDFs, and
it can miss or misread things. Treat each answer as "here is what the documents say, and where",
then open the page before you send a number to a customer.

For the technical limits behind this guide, see [LIMITS.md](LIMITS.md).

---

## 1. Open RagSale

1. Open the address you were given in Chrome, Edge or Firefox (for example `http://<RagSale PC>:8000`).
2. Look at the lamp at the top: **Connected** (green) means you can ask.
   **Server not reachable** (red): press **Retry**; if it stays red, RagSale is not started:
   double-click **RagSale** on the RagSale PC's desktop (see "Looking after RagSale" at the end).
3. The first question after RagSale starts is slower while the models load.

## 2. Upload project PDFs

1. Press **Upload PDFs** (top right).
2. Drop PDFs on the box or choose files. Several at once is fine.
3. Press **Upload**. You can then close the window or the page: the server keeps reading the files.

| Rule | Value |
|---|---|
| File type | **PDF only**. Save Word, Excel, PowerPoint and photos as PDF first. |
| Size | up to 200 MB and 1,000 pages per file |
| Speed | files are read one at a time; a scanned page takes about 0.5–1 s |

What the status lines mean:

| Status | Meaning |
|---|---|
| Waiting on the server (number N in line) | Other files are being read first |
| Reading the PDF… | In progress |
| **Ready to search** · "N pages read (M by OCR)" | Done. M pages were pictures or scans read by OCR. |
| Already uploaded, skipped | This exact file is already in RagSale |
| "Another file has this name. Both are kept" | Questions that name it will ask which one you mean |
| **Warning** (for example noisy OCR) | The file is searchable, but some text was read badly: answers from it need more checking |
| **Failed** | The file was not added; the message says why |

**Before uploading, check:**

- **One PDF = one project.** RagSale names the project after the file, so use a clear file name
  ("ACME Auto Label Inspection.pdf", not "Report.pdf" or "Scan.pdf").
- **Manuals and datasheets** are kept apart from customer projects when the file name says so
  ("manual", "datasheet", "user guide", a version number like 26.6.0.1236).
- **Typed text is best.** Text inside pictures and scans is read by OCR, with mistakes.
  Charts, photos and diagrams: only the words written on them are read.
- **Only the admin can remove a file** (admin page, below). Upload a corrected version, then ask the admin
  to remove the old one.

## 3. Ask a question

Type in the box at the bottom and press **Enter** (Shift+Enter for a new line). Thai or English;
the answer comes in the language you typed. **New chat** clears the conversation (you can **Undo** for 10 s).

### What you can ask

| Kind | Example | What you get |
|---|---|---|
| A fact from one project | "What is the price of the Tray Checker system?" · "Test Report ยา ราคาเท่าไหร่" | The value, a quote from the page, the page link |
| Equipment / details of one project | "What equipment did Bolt Inspection project use?" | A list, one source per item |
| Which projects… | "Which projects use a PLC?" · "โปรเจคไหนใช้ deep learning บ้าง" | A list of projects with a quote each, plus notes on what was checked |
| Compare | "Compare the process cycle time of Test Report Decal and Tray Checker" · "เปรียบเทียบจำนวนกล้องของ ACME กับ Test Report ยา" | A table, up to 6 projects |
| Numbers and conditions | "Which project price more than 500,000 B" · "Which projects have a process cycle time faster than 1 second per piece?" | Python reads and compares the numbers |
| Highest / lowest | "Which project using BASLER camera has the highest accuracy?" | Projects ordered by the value |
| Summary of a project | "สรุปรายงานโปรเจค Test Report ยา" · "Generate a report for the ACME auto label inspection project" | A report with sections and a **Download report (.md)** button |
| Follow-up | after a ACME answer: "and the lead time?" · "แล้วใช้กล้องกี่ตัว" | Answered about the same project. "Understood as: …" shows how it was read. |
| Only a name | "hitachi" · "ORION" | Topic buttons: Equipment, Price, Cycle time, Summary |

### When RagSale asks back

- **"Which project?"** (for example after "ราคาเท่าไหร่" with no project): type the project name, or
  press a project button. **Compare these projects** asks all of them at once.
- **"that project" after an answer about several projects**: it asks which one instead of guessing.
- **Nonsense or one letter**: it shows example questions.

## 4. Read the answer

```
Projects with supporting excerpts: uses a PLC
- Cocopure_Riverside rev1 [75] — "Sensor & PLC : PLC process time: 50ms"      <- confirmed, with its quote
- Test Report กระดุม [37] — "PLC / CONTROLLER"

Also mention "PLC" (not confirmed as an answer; check the cited page):        <- the word is there,
- Bolt Inspection Report [69] — "-Electrical and PLC"                          but Qwen did not confirm it

Search coverage: 42/42 projects searched, 42 reviewed (36 ruled out by Python …)
Exact text check: every page of all 42 projects was read for "PLC"; it appears in 5 projects.
```

| Part | What it means | What to do |
|---|---|---|
| **[75]** after a line | The source number | Click the matching chip under the answer |
| **Sources** chips | Each opens the PDF at the cited page in a new tab | **Open it before using a number** |
| **Show the quoted text** | The exact text RagSale read | Quick check without opening the PDF |
| **Also mention … (not confirmed)** / "มีคำว่า … แต่ไม่ได้ยืนยันว่าใช้" | The word is on the page, but it may be an option, a list or a typo | Open the page and decide yourself; often it **is** a real match |
| **Related by meaning** | Found without the asked word (for example "cake" for "food") | Check that it really fits |
| **N ruled out by Python** | Projects whose pages never contain the asked word were skipped | A project describing it in other words can be missing |
| **Exact text check … appears in N projects** | Every page was read for a code ("IV2-G30F", "PLC") | The count is reliable; the "uses it" judgement is not |
| **"does not establish an exhaustive list"** | The list may be incomplete | Never tell a customer "only these projects" |
| **N claims were dropped** | Some statements had no matching quote on the page and were removed | Ask again more specifically if something is missing |
| **"not found in the documents of X"** | The pages read did not answer it | It reads the closest pages only: check the PDF if it matters |
| **Understood as: …** | How a follow-up was rewritten | If it is wrong, ask the full question |
| **Calls / Time** (under the answer) | How long each step took | Only needed when looking into a slow answer |

## 5. Questions that often go wrong

These come from the evaluation (83 of 95 test questions pass). The answer looks normal, so you must check.

| Kind of question | What goes wrong | Example | What to do |
|---|---|---|---|
| **"Which projects…" for a category** | Projects that describe it in other words are missed; loosely related ones added | "food related" did not find Cocopure (its pages say "ขวดกะทิ", coconut-milk bottle) | Ask with the words the documents use ("bottle", "label", "sauce"); ask several ways |
| **"Which projects use X" where X is in a design list** | Shown under "not confirmed" instead of in the list | "โปรเจ็คไหนใช้ PLC บ้าง ?": Bolt Inspection is in "Also mention" | Read the "not confirmed" part too |
| **Full equipment lists** | Items left out | "What equipment did Acme project use?" leaves out "5 MP"; Bolt Inspection leaves out Tower Light, HMI | Open the concept / hardware page; ask about one item ("Does Bolt Inspection use an HMI?") |
| **A value that is not in the documents** | A number from a nearby line instead of "not stated" | "What lens focal length does the ACME auto label project use?" answers "800"; ACME price answers with an empty "Price (…)" line | If the quote does not show the unit or the asked thing, treat it as not stated |
| **Two conditions in one "which projects" question** | Only one condition is checked; the other is dropped | "แล้วโปรเจคไหนใช้กล้อง 2 ตัวแล้วเกี่ยวกับอาหาร" listed all six 2-camera projects; "food" was not checked (right: Nexo, Suace dispenser) | Ask one condition at a time: "โปรเจคไหนเกี่ยวกับอาหาร", then check the camera count of each |
| **Targets vs results** | A requirement ("Need … 90%") taken as a measured result | "Which projects have an inspection match rate below 99%?" lists ShirtButtons' target | Check that the quote is a test result |
| **Values read by OCR** | Wrong digits or words | "10o.o00 %" read as a number; "Baroede" for "Barcode" | Open the page for every number from a scanned page |
| **Long reports** | The answer page is never read | "Which inspection standard does the Bright Circuit PCB test follow?" misses IPC-A-610 | Ask about that project only, with the exact word ("IPC") |
| **Summaries** | One section can miss a fact | Data Bridge summary: 3 of 4 facts | Use it as a starting point; check price and lead time pages |
| **Old conversation** | Only the last 3 turns are remembered | "the second one" after 5 questions | Name the project again |
| **The same question twice** | Usually the same answer, but a small change in wording can change it | — | If an answer looks wrong, rephrase once |

## 6. Tips for better answers

| Do | Don't |
|---|---|
| Name the project: "ACME auto label lead time" | "What is the lead time?" with no project (it asks back) |
| Use the words the documents use: "BASLER", "PLC", "barcode", "Ring Light" | Very general words: "good projects", "related stuff" |
| One thing per question: "Tray Checker price" then "Tray Checker lead time" | Many unrelated things in one sentence |
| One condition per "which projects" question: "projects with 2 cameras", then "food projects" | "2 cameras **and** food" in one question |
| Exact codes and models: "IV2-G30F", "IPC-A-610" | Half a code: "IV2" |
| For "which projects", try 2 wordings (Thai and English) | Trust one list as complete |
| Open the source page before quoting a price, a date or a spec | Copy a number from the answer without checking |

## 7. What RagSale cannot do

- Answer anything not written in the uploaded PDFs: market prices, competitors, opinions, today's date.
- See pictures: it reads only the words on diagrams, photos and charts.
- Promise that a "which projects" list is complete.
- Write quotations, edit PDFs or send email.
- Remove an uploaded file without the admin password.
- Keep users apart: **there is no login**. Everyone on the office network sees every uploaded PDF,
  so do not upload documents that only some people may see.

## 8. Feedback

Under each answer: **👍 Helpful** or **👎 Not helpful**, with a short comment ("wrong value",
"missing equipment", "wrong project"). Each 👎 is read and has led to fixes; please use it,
especially when an answer looked right but was wrong.

## 9. Problems

| Problem | What to do |
|---|---|
| "Server not reachable" / "Cannot reach the RagSale server" | Press Retry; if it stays, double-click **RagSale** on the RagSale PC and wait 2-3 minutes |
| An answer takes more than a minute | Normal for "which projects" (up to ~1–2 min); one GPU serves everybody, so it is slower when others ask too |
| "The agent reached its time or step limit" | Ask a narrower question, or name the project |
| "Something went wrong" (page error) | Press Reload; uploaded documents are not affected |
| An upload says **Failed** | Check it is a real PDF under 200 MB and 1,000 pages; the other files were still processed |
| A project is missing from answers | Check its upload finished ("Ready to search") and its file name is clear |

---

## Looking after RagSale (nobody has to, most of the time)

RagSale runs on one office PC. **Start it** by double-clicking **RagSale** on that PC's desktop: a window
opens, the models load for a minute or two, then the browser opens. **Keep that window open** (minimise it):
**closing the window stops RagSale** for everybody. It does not start by itself when the PC starts. While the
window is open, RagSale looks after itself:

| It does by itself | When |
|---|---|
| Restarts | 15 s after a crash (the window says so) |
| Backs up all uploads and data | every day at 12:30, even when RagSale is closed; a day the PC was off is caught up at the next login; the last 10 are kept (fewer when the disk fills up) |
| Warns on the page | a yellow **⚠ warning** next to "Connected" when something drifted (below) |
| Refuses uploads when the disk is almost full | under 10 GB free, with a message saying so |

### The admin page: `http://<RagSale PC>:8000/admin`

One person in the company holds the admin password (set when RagSale was installed). Asking and uploading
need no login; these do:

| Tab | What you can do |
|---|---|
| **Files** | Find a file; open it; **Rename** its project (typing another project's exact name joins the two); **Own project** takes a file out of a shared project; set **Kind**: customer project or manual/datasheet (manuals are left out of "which projects" lists); **Remove…** a wrong or duplicate file |
| **Removed files** | Every removed file for 30 days, with who removed it (the PC's network address) and **Restore**. After 30 days it is deleted for good |
| **Status** | The ⚠ warnings, number of projects and files, free disk, the last backup |
| **👎 Feedback** | What colleagues marked as wrong, with their comment and the answer they got |

A removed file leaves every answer at once; a restored one comes back exactly as it was (no new reading).
Forgot the password? On the RagSale PC, in the RagSale folder: `uv run python -m ragsale.admin --set-password`.
Five wrong passwords lock that computer out for 5 minutes.

**Keep the PC on and connected.** If the team's address stops working, the PC's network address may
have changed: on the RagSale PC run `hostname -I` and give the team the new `http://<address>:8000`
(ask IT to give the PC a fixed address so this does not happen).

**What a ⚠ warning means:**

| Warning | What to do |
|---|---|
| The disk is almost full | Delete large files on the PC that are not RagSale's (Downloads, old videos). Never delete the RagSale folder's `uploads`, `chroma_db`, `data` or `backups` |
| No backup in the last 3 days | Keep RagSale's PC logged in around 12:30; if it stays, someone with a terminal runs `journalctl --user -u ragsale-backup -n 30` |
| Ollama does not answer | Restart the PC, then double-click **RagSale** |
| Ollama is version … / the Qwen model is not the file RagSale was tested with | Someone updated Ollama or downloaded Qwen again. RagSale still works, but its answers were not tested this way. Reinstall Ollama 0.40.17 |

**If the page says "Server not reachable":** on the RagSale PC double-click **RagSale** and wait 2-3 minutes
(the models load). If that does not help, restart the PC and double-click **RagSale** again.

**Do not:** update Ollama or run `ollama pull qwen3:14b`, install a different NVIDIA driver, or run
two heavy programs on this PC at the same time (an evaluation with RagSale busy has frozen it).

For someone with a terminal:

- Status and log: `systemctl --user status ragsale`, `journalctl --user -u ragsale -n 100`.
- Self-check: `uv run python -m ragsale.deploy_check`.
- Copy a backup to a USB drive (the daily ones are on the same disk): `uv run python -m ragsale.backup --to /media/<usb>`.
- Restore: `systemctl --user stop ragsale`, then `uv run python -m ragsale.backup --restore FILE`, then `systemctl --user start ragsale`.
- 👎 comments: `uv run python -m ragsale.feedback`.
- Technical limits and their numbers: [LIMITS.md](LIMITS.md); setup and overview: [README.md](README.md).
