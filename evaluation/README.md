# Evaluation tools

Qwen-based automatic reviews, question drafting and answer grading were removed
on 2026-10-07. The code-repair automation remains paused. Saved reports under
`output/evaluation-agent/` are historical artifacts, not active workflows.

# Agent evaluation with Ragas (current)

The agent evaluation runs on [Ragas](https://docs.ragas.io) 0.4.3. It replaced
`evaluation/agent_eval.py` on 2026-11-13 (in Git history up to v1.16.x). It asks
RagSale the labeled questions in `evaluation/cases/agent_cases.json` (34 cases:
discovery, scoped, not-found, ambiguous, comparison, report and ranking; Thai and
English) or `agent_cases_hard.json` (17 harder cases used to compare model sizes),
then scores every answer with Ragas metrics.

```bash
uv run python -m evaluation.ragas_eval                       # normal cases: answer, then score (~15 + ~40 min)
uv run python -m evaluation.ragas_eval --cases evaluation/cases/agent_cases_hard.json
uv run python -m evaluation.ragas_eval --ids D1 S3           # only these cases
uv run python -m evaluation.ragas_eval --no-judge            # rule and page metrics only (no judge)
uv run python -m evaluation.ragas_eval --rescore output/ragas-eval/<run>   # score saved answers again
QWEN_MODEL=qwen3:8b uv run python -m evaluation.ragas_eval   # another answer model
```

## Two steps, two environments

1. **Answer** (`evaluation/ragas_eval.py`, RagSale's environment): calls the chat
   functions directly over the live Chroma collection and local Ollama (both must be
   running; read-only) and saves `output/ragas-eval/<time>/answers.json` (the cases,
   the project catalog, every answer with its sources, seconds).
2. **Score** (`evaluation/ragas_score.py`, its own environment): started automatically
   with `uv run --script`. Ragas 0.4.3 needs `langchain-community<0.4`, which cannot be
   installed next to RagSale's LangChain 1.x, so the script declares its own packages
   at the top and uv builds a separate, cached environment for it. It does not import
   RagSale. It writes `results.json`, `summary.json` and `report.md` next to the answers.

Because the answers are saved, the scoring can be repeated (`--rescore`) after a case
or metric change without asking the model again.

## Metrics

| Group | Ragas metric | What it checks | Decides PASS? |
|---|---|---|---|
| Rules (no model) | custom `discrete_metric` wrapping `evaluation/eval_rules.py` | `routing`, `project_list` (every expected project named, nothing outside expected + acceptable), `required_facts` (`must_contain`), `forbidden_text` (`must_not_contain`), `report_facts` (`min_facts`), `not_stated`, `asks_back`, `citations_in_scope`, `evidence_cited`, `no_error` | yes, per kind (`PASS_RULES`) |
| Pages (no model) | `IDBasedContextPrecision`, `IDBasedContextRecall` | the pages an answer cites against the case's `evidence` pages | no |
| AI judge | `Faithfulness` | share of the answer's statements that its cited excerpts support | no |
| AI judge | `AnswerAccuracy` | how well the answer matches the case's `reference` answer: 0, 0.5 or 1 | no |

PASS comes only from the rule metrics, with the same rules as the former
`agent_eval.py` except one: the same answers always get the same PASS (rescoring the
v1.16 answers with the old rules gave identical results: 14B 46/51, 8b 49/51).

The exception, 2026-11-16: `not_stated` (questions the documents cannot answer) passes
only when RagSale says the documents do not state it or asks back. It used to pass any
answer that cited only the asked project, which let through answers that never say the
fact is missing (asked ACME's price, the answer listed the price heading, warranty and
lead time). With the stricter rule the v1.16 answers score 14B 45/51, 8b 47/51.
The AI-judge scores are a second opinion. `AnswerAccuracy` averages two 0 / 0.5 / 1
ratings, so the report counts agreement only on clear verdicts (≥ 0.75 = right,
≤ 0.25 = wrong) and lists 0.5 ("partly right", such as half of a project list) apart.
A clear disagreement is worth reading: on the v1.16 answers all three were "not stated"
questions the rules let through and the judge rightly scored 0, which led to the stricter
`not_stated` rule below (since then the judge agrees on all 84 clear verdicts).

Rule metrics, page counts and the per-kind PASS table are also in the unit tests
(`tests/test_eval_rules.py`), which run in RagSale's environment without Ragas.

Page precision and recall count distinct pages: per case `pages` = `{tp, fp, fn}`
(expected pages cited, extra pages, missed pages); per run the pooled counts with
precision, recall and F1, plus Ragas' per-case means. Long answers (reports, "which
projects" lists, rankings) cite many pages, so a low precision there is normal.

The judge reads the answer without RagSale's search notes ("searched 32/32 projects",
"2 claims were dropped", …; `eval_rules.answer_for_judge`): no page can support them,
and with them a correct one-project answer scored 0.11 faithfulness.

## The AI judge

The judge is a local model in Ollama that is not Qwen, so the model never grades
itself. Default: `gemma4-judge`, Gemma 4 26B-A4B (Q4, ~17 GB) with no hidden reasoning,
temperature 0 and room for 4096 output tokens. It was made from
`unsloth/gemma-4-26B-A4B-it-GGUF` (`gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf`) with a Modelfile:

```
FROM ./gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf
RENDERER gemma4
PARSER gemma4
PARAMETER num_ctx 8192
PARAMETER temperature 0
```

and `ollama create gemma4-judge -f Modelfile`. Another Ollama model can be used with
`--judge NAME`; without a judge use `--no-judge`.

The judge and Qwen 14B do not fit on the GPU together, so Ollama swaps them: run the
scoring when the website is not in use. Loading the judge takes a few minutes, then
each answer takes about 30–55 s (Faithfulness is the slower metric).

## Reading the results

Expected answers (`must_contain`, `expected_projects`, `evidence`, `reference`) were
drafted from the stored chunk text and still need the user's review: a failure can
mean the case is wrong. Each case's `note` records the page text behind it. Cases name
projects by catalog name, so they must match the indexed PDFs (the script stops if a
named project is missing). The judge's scores can change between runs; one run per
case is not a statistical benchmark.

# Retrieval test with Ragas (current)

The agent evaluation scores the pages an answer *cites*, so a missed page can be the
search's fault or the model's. This test runs **only the search** (no answer, no judge)
and asks: did the page that holds the answer come back among the excerpts the agent
reads? The agent reads 5 excerpts for a question about one project and 3 per project
otherwise ("agent k").

```bash
uv run python -m evaluation.retrieval_eval              # 44 cases with evidence pages, ~1 min
uv run python -m evaluation.retrieval_eval --classify   # + Qwen's search words, like the agent (~3 min)
uv run python -m evaluation.retrieval_eval --ids H8 D6
uv run python -m evaluation.retrieval_eval --rescore output/retrieval-eval/<run>
```

Step 1 (`retrieval_eval.py`, RagSale's environment) runs the agent's own search
(`retrieve_projects`: meaning + keyword search, per project) over the agent's scope (the
case's projects; for "which projects" every customer project, manuals left out) and saves
each project's ranked excerpts in `output/retrieval-eval/<time>/retrieved.json`. Step 2
(`retrieval_score.py`, `uv run --script`, Ragas 0.4.3) writes `report.md`,
`summary.json` and `results.json`:

| Metric | Ragas metric | Meaning |
|---|---|---|
| Recall@k, recall at agent k | `IDBasedContextRecall` | share of the evidence pages among the first k excerpts of their project |
| Precision@k | `IDBasedContextPrecision` | share of the pages in those excerpts that are evidence pages (low by design: 1–2 evidence pages per case) |
| Rank, hit@k, MRR | — (`retrieval_metrics.py`) | position of the first excerpt from an evidence page |
| Expected projects seen | — | "which projects": expected projects with an evidence page among their 3 excerpts |

Reading it next to the agent evaluation: a failing case whose evidence page ranks within
agent k was **seen by the agent but not used** (prompt or rules); a page outside agent k
was **never shown to the agent** (search, chunking, OCR). Without `--classify` the query is
the question (the project's name removed for a one-project search, as the agent does);
with it, Qwen's search words are added the way the agent adds them, so results depend on
`QWEN_MODEL`. Report cases are approximate: the agent searches six fixed report sections.

Results 2026-11-16 (44 cases, `--classify` with qwen3:14b): recall at agent k 0.837,
recall@10 0.958, 84 of 100 evidence pages and 39 of 41 expected "which projects" projects
within the agent's excerpts.

# Index health check (current)

Deterministic, read-only checks of the indexed data; Python decides pass/fail.

```bash
uv run python -m evaluation.index_health              # all checks, ~1 min of GPU
uv run python -m evaluation.index_health --skip-gpu   # stored data only, seconds
```

| Stage | Checks | Level when it fails |
|---|---|---|
| Extraction | stored text exists; share of noisy OCR text (warn at 40%); empty chunks | fail / warning |
| Chunks | <= 1000 characters, chunk numbers 0..n-1, required metadata, one file name | fail |
| Embeddings | 1024 finite numbers, unit length; GPU: a re-embedded sample matches (cosine >= 0.999) | fail |
| Store | unique IDs that match text + metadata; read-back count equals the collection count | fail / warning |
| Retrieval (GPU) | a chunk's own text finds its document in the top 5 | warning |

"info" marks expected notes (uploads from before fingerprints were stored).
Reports: `output/index-health/<time>/report.md` and `report.json` (ignored by
Git; they contain file names and findings, not document text). Exit code 1 if
any document fails. The same light checks run after every upload and are shown
in the upload list (`health` in the upload response). This replaces the old
extraction/chunking/embedding/storage scripts below for day-to-day checking;
field-level extraction accuracy still needs hand-checked reference pages.

# Removed tools

The September/October extraction, chunking and embedding-comparison scripts
(`evaluate_extraction`, `evaluate_chunking`, `evaluate_documents`,
`store_checked_chunks`, `compare_embeddings`, `generate_test_answers`) were removed
on 2026-11-13: their reference pages and test collections had been deleted, so they
could no longer run. They remain in Git history up to v1.16.0. Measuring OCR
accuracy again needs new hand-checked reference pages.
