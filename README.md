# RagSale: a local agentic RAG for sales documents

A chat assistant that answers questions about a company's project PDFs (test reports, concept
designs, quotations and manuals, in Thai and English) and shows the PDF page each answer came from.
It runs on one office PC: the documents, the vector database and the language model never leave it.

Built during a software internship (September to November 2026) at a machine-vision systems
integrator, for its sales and engineering team, who used it on the office network.

> **About this copy.** This is a cleaned public copy of a private company repository, published
> with the company's permission. Customer, company and project names were replaced with made-up
> ones (for example *ACME*, *Nexo*, *BlueLeaf*), and figures copied from real reports were changed.
> The PDFs are not included, so the evaluation questions in `evaluation/cases/` show what was tested
> but cannot be re-run as they are. History starts at the final version (v1.24.3).

## What it does

- **Asks across 40+ projects**, for example *"Which projects use a Basler camera?"*,
  *"Which project has the highest accuracy?"*, *"Compare the lead time of A, B and C"*,
  *"Generate a report for project X"*, or *"แล้วใช้กล้องกี่ตัว"* ("and how many cameras?") as a follow-up.
- **Every claim is checked by Python, not trusted from the model.** The model has to quote the
  excerpt it used. Python then checks that the quote is really in that excerpt and that every number
  in the answer appears there. If a claim fails the check it is dropped, and the answer says so.
- **Says "not found" instead of guessing**, and asks back when a question is unclear
  (*"ราคาเท่าไหร่"*, "how much is it?", gets "Which project do you mean?").
- **Numbers are compared in Python**: *"price more than 500,000"*, *"accuracy below 99%"*,
  *"more than 1 camera"*. The model only finds the values; Python does the comparison.
- **Thai and English**: questions, OCR (PaddleOCR PP-OCRv5 Thai on the GPU) and answers in the
  language of the question.
- **Runs unattended**: a launcher window, a daily backup, a 30-day trash for removed files, an
  admin page, health warnings (model file changed, disk almost full, no recent backup) and 👍/👎
  feedback from users.

## How it works

```mermaid
flowchart LR
    subgraph Ingest["When a PDF is added (once)"]
        A[PDF upload] --> B[Text + tables<br/>pdfplumber]
        B --> C[OCR of image pages<br/>PaddleOCR, GPU]
        C --> D[Chunks + F2LLM-v2<br/>embeddings]
        D --> E[(ChromaDB)]
        C --> F[Cover title, project group,<br/>project card]
    end
    subgraph Ask["When a question is asked"]
        Q[Question] --> G[Qwen3 14B classifies it<br/>+ Python resolves project names]
        G --> H{LangGraph<br/>workflow}
        H --> H1[One project]
        H --> H2[Find / rank projects]
        H --> H3[Compare]
        H --> H4[Report]
        H --> H5[Ask back]
        H1 & H2 & H3 & H4 --> S[Search: meaning + keywords<br/>+ exact text on every page]
        S --> R[Qwen reads excerpts,<br/>quotes its evidence]
        R --> V[Python verifies quotes,<br/>numbers and conditions]
        V --> O[Answer + page citations]
    end
    E -.-> S
```

Design choices that mattered most:

| Choice | Why |
|---|---|
| The model can only call 3 search tools, within a budget (4 tool calls, 7 model calls, 180 s) | A 14B model loops and wanders without limits |
| "Which projects…" questions read every page for the asked word (exact search), then the model judges only the pages that contain it | Vector search alone missed projects that use other wording, and with hundreds of projects the model cannot read everything |
| Python checks quotes, numbers and conditions after the model answers | The most common failure was a correct-looking number taken from the wrong line |
| A short "project card" per project, written once at upload | Category questions ("food related") where the pages never use the word |
| Local Qwen3 14B through Ollama | Customer documents may not leave the company, and the model fits the office PC |

## Results

Measured with [Ragas](https://docs.ragas.io) 0.4.3 on 99 hand-labeled questions taken from real user
questions and 👎 reports (see [evaluation/README.md](evaluation/README.md)):

| Set | Passed |
|---|---|
| Normal questions (39) | 33 |
| Hard questions: ranking, numeric conditions, Thai, long lists (40) | 34 |
| Multi-turn conversations (20) | 19 |
| **Total** | **86 / 99** |

An AI judge (gemma4, last run at v1.16) gave Faithfulness 0.91 and Answer Accuracy 0.83.
There are 456 unit tests and 56 releases.

What is still weak, and why, is written down in [LIMITS.md](LIMITS.md). Most remaining failures
come from the model size: for example, Qwen3 14B drops the second condition in *"projects with
2 cameras **and** food"*. A larger model needs more memory than the PC has.

## Tech stack

Python 3.11 · FastAPI · LangGraph · Ollama (Qwen3 14B) · ChromaDB · sentence-transformers
(F2LLM-v2-0.6B) · PaddleOCR / Tesseract · pdfplumber · PyThaiNLP · SQLite · React + Vite ·
Ragas · systemd (backup timer)

## Run it

Requirements: Linux, Python with [uv](https://docs.astral.sh/uv/), Node.js 22.12+ with pnpm,
an NVIDIA GPU (CUDA 12), [Ollama](https://ollama.com) and Poppler.

```bash
uv sync
ollama pull qwen3:14b
ollama cp qwen3:14b ragsale-qwen3-14b
pnpm --dir frontend install
sudo apt-get install poppler-utils tesseract-ocr tesseract-ocr-eng tesseract-ocr-tha
```

Development (two terminals):

```bash
uv run uvicorn ragsale.api.main:app --reload
```

```bash
pnpm --dir frontend dev
```

Open http://localhost:5173, add PDFs with **Upload PDFs**, and ask. Without an NVIDIA GPU,
start the backend with `RAG_OCR_ENGINE=tesseract`.

For an office PC: run `pnpm --dir frontend build`, then `bash scripts/setup-ragsale.sh` once. It adds a
desktop icon that starts everything, asks for an admin password and sets up a daily backup.

| Task | Command |
|---|---|
| Import a folder of PDFs | `uv run python -m ragsale.ingest_folder /path --recursive` |
| Back up / restore | `uv run python -m ragsale.backup` (`--list`, `--verify FILE`, `--restore FILE`) |
| Check the stored data | `uv run python -m evaluation.index_health` |
| Score the chat (Ragas) | `uv run python -m evaluation.ragas_eval` |
| Unit tests | `uv run python -m unittest discover -s tests` |

Settings such as `QWEN_MODEL`, `OLLAMA_BASE_URL`, `RAG_MAX_PDF_MB` and `RAG_OCR_ENGINE` are
environment variables, read at start-up. [USER_GUIDE.md](USER_GUIDE.md) describes the app from the
user's side.

## Folders

```text
src/ragsale/api/    FastAPI endpoints (/api/chat, /api/documents, /api/projects, admin)
src/ragsale/rag/    extraction, OCR, chunking, embeddings, search, agent workflows, checks
frontend/src/       React website (chat, upload queue, admin page)
tests/              unit tests
evaluation/         Ragas evaluation, labeled questions, index health checks
scripts/            launcher, setup and backup scripts
```

## License

[MIT](LICENSE)
