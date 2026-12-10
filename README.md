# JobFit-AI

JobFit-AI is an end-to-end job-application system: it scrapes LinkedIn job postings, extracts structured requirements with a local LLM, matches jobs to a resume with semantic vector search, and then hands the shortlist to a **LangGraph multi-agent team** — a *screener* agent that investigates each job and decides which are worth pursuing, and a *preparer* agent that writes tailored application materials for the selected ones, connected by a typed handoff.

The project is built in two layers with deliberately different designs:

- **A deterministic data pipeline** (scrape → extract → index) — batch jobs where control flow should be explicit and repeatable, so no LLM decides anything.
- **An agentic layer** (LangGraph) — where judgment is actually needed: *which* of the matched jobs to pursue, and what tailored materials to produce. The LLM makes those calls through typed tools; everything it does is written back into typed graph state.

## Architecture

### Offline ingestion pipeline (run periodically)

```
LinkedIn (Voyager API)
      │  app/ingestion/fetch_jobs.py
      ▼
  SQLite (scraped_jobs)
      │
      ├── app/ingestion/extract_metadata_batch.py
      │      └─ Ollama (qwen2.5:7b) → validated JobMetadata → job_metadata table
      │
      └── app/ingestion/build_index.py
             └─ sentence-transformers (BAAI/bge-m3) → FAISS index
                (vector position stored back on each scraped_jobs row)
```

### Agent graph (run per resume)

```
        START
          │
          ▼
     ┌────────┐
     │ intake │   (--interactive only: interrupt() asks for skills,
     └───┬────┘    locations, relocation, visa — feeds the filter)
          │
          ▼
     ┌─────────┐   error   ┌─────┐
     │find_jobs├──────────►│ END │
     └────┬────┘           └─────┘
          │ matches
          ▼
 ┌──────────────────┐
 │ extract_metadata │   (fills gaps only — persisted metadata rides along)
 └────────┬─────────┘
          │
          ▼
    ┌──────────┐  tool calls  ┌────────────────┐   analyze_fit,
    │ screener ├─────────────►│ screener_tools │   get_job_description,
    │  (Groq)  │◄─────────────┤                │   check_job_active,
    └────┬─────┘              └────────────────┘   record_screening_decision
          │ no tool calls
          ▼
     ┌─────────┐   typed handoff: ScreeningDecision per job;
     │ handoff │   screener summary stashed, message channel
     └────┬────┘   CLEARED — the preparer starts a fresh context
          │
          ├── nothing pursued ─────────────────────────┐
          ▼                                            │
    ┌──────────┐  tool calls  ┌────────────────┐       │
    │ preparer ├─────────────►│ preparer_tools │       │   research_company,
    │  (Groq)  │◄─────────────┤                │       │   tailor_resume,
    └────┬─────┘              └────────────────┘       │   write_cover_letter
          │ no tool calls                              │   (draft → LLM review
          ▼                                            │      → revise)
 ┌──────────────┐◄─────────────────────────────────────┘
 │ human_review │   interrupt(): approve/skip each prepared application
 └──────┬───────┘
         ▼
        END
```

- `find_jobs` / `extract_metadata` are **deterministic nodes**: embed the resume, search FAISS, apply compatibility filters, enrich with structured requirements. A conditional edge routes to END if matching fails (`state["error"]`).
- **Two specialized agents, not one generalist.** The **screener** investigates each shortlisted job (a deterministic `analyze_fit` report, the full description on demand, an optional LinkedIn liveness check) and records a `ScreeningDecision` (pursue/skip + reason) per job. The **preparer** writes materials for the pursued jobs only. Each agent is bound with **only its own tool roster**, so the capability split is enforced at the model level — the screener cannot generate documents, the preparer cannot re-screen.
- **Typed handoff, isolated contexts.** The agents never share a transcript. The `handoff` node stashes the screener's summary, wipes the message channel (`RemoveMessage(REMOVE_ALL_MESSAGES)`), and the preparer seeds a fresh conversation rendered from `state["screening"]` — all inter-agent communication flows through typed Pydantic state, never prose-in-context. Skipped jobs are recorded with the screener's reason and bypass the preparer entirely.
- The **generation tools run an evaluator-optimizer loop**: every draft is judged by a structured-output LLM reviewer for truthfulness against the original resume and regenerated with the critique when rejected (the same retry-with-feedback idea as the extraction layer, applied to open-ended generation).
- **Applying is not a tool.** Prepared materials stop at the `human_review` interrupt; a person approves or skips each job, and only then are statuses set and artifacts saved. Neither agent can mark anything applied.

## Project structure

```
app/
├── config.py                  # paths + model names (env-overridable), single source of truth
├── schemas/
│   └── job_metadata.py        # Pydantic schema the extraction LLM must satisfy
├── db/
│   └── repository.py          # all SQLite access; schema defined once in init_db()
├── embeddings/
│   ├── encoder.py             # lazy-loaded sentence-transformers model
│   └── index_store.py         # FAISS index load/save
├── ingestion/                 # offline batch jobs
│   ├── fetch_jobs.py          # LinkedIn scraping (ids + full details)
│   ├── metadata_extractor.py  # Ollama extraction w/ validation-feedback retries
│   ├── extract_metadata_batch.py
│   ├── build_index.py         # embed new jobs into FAISS
│   └── helpers.py             # auth, text cleaning, derived fields
├── matching/
│   └── matcher.py             # query-time: embed resume → search → filter → rank
├── agent/                     # LangGraph agentic layer
│   ├── state.py               # domain schemas + AgentState (TypedDict w/ reducers)
│   ├── prompts.py             # all prompt text in one place
│   ├── tools.py               # pipeline functions + LLM-callable action tools
│   ├── nodes.py               # thin state-marshalling adapters over tools
│   ├── llm.py                 # Groq chat-model factory (dependency-injected)
│   ├── graph.py               # graph wiring only
│   └── run.py                 # CLI entrypoint
└── llm/prompts/               # extraction prompt template
tests/                         # pure-logic + graph-wiring tests (no keys/network needed)
```

## Setup

Prerequisites: Python 3.10+, Chrome + ChromeDriver (scraping), [Ollama](https://ollama.com/) with `qwen2.5:7b` pulled (metadata extraction), and a [Groq](https://groq.com/) API key (agent).

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt        # add -r requirements-dev.txt for tests
```

Configuration is environment-driven (see `app/config.py`). Copy `.env.example` to `.env` and fill in your secrets — every entrypoint auto-loads `.env` at startup (via `python-dotenv` in `app/__init__.py`), so you do **not** need to `export` anything:

```bash
cp .env.example .env   # then edit .env and set GROQ_API_KEY=gsk_...
```


| Variable | Purpose | Default |
|---|---|---|
| `GROQ_API_KEY` | Agent reasoning model (required for the agent) | — |
| `GROQ_MODEL` | Override the Groq model | `llama-3.3-70b-versatile` |
| `OLLAMA_MODEL` | Local extraction model | `qwen2.5:7b` |
| `EMBEDDING_MODEL` | sentence-transformers model (after changing it, rebuild with `python -m app.ingestion.build_index --rebuild`) | `BAAI/bge-m3` |
| `EMBEDDING_MAX_TOKENS` | Max tokens the embedding model reads per text; longer text is truncated and logged | `8192` |
| `LINKEDIN_EMAIL` / `LINKEDIN_PASSWORD` | Scraper login | falls back to gitignored `logins.csv` |

## Running the pipeline

Each stage is an idempotent batch job — re-running only processes what is new or previously failed:

```bash
# 1. Discover job ids and fetch full details into SQLite
python -m app.ingestion.fetch_jobs

# 2. Extract structured requirements for unprocessed jobs (Ollama)
python -m app.ingestion.extract_metadata_batch

# 3. Embed new job descriptions into the FAISS index
python -m app.ingestion.build_index
```

## Running the agent

`GROQ_API_KEY` is read from `.env` automatically (see [Setup](#setup) above) — no `export` needed.

```bash
python -m app.agent.run path/to/resume.txt --top-k 5 --experience-years 3

# Ask for preferences (must-have skills, locations, visa) before matching:
python -m app.agent.run path/to/resume.txt --interactive
```

The run pauses twice for input when there is something to decide: at intake (with `--interactive`) and at the approval gate whenever materials were prepared. The agent prints a summary of which jobs it prepared or skipped (and why), then writes tailored resumes and cover letters for the **approved** jobs to `outputs/<job_id>/` along with a per-job status report.

## Design decisions

- **Deterministic spine, agentic head.** Matching and enrichment are plain graph nodes with explicit conditional edges; the LLM loop only starts once there is a concrete, typed shortlist to reason over. Agents should decide things that need judgment — not run ETL. Even inside the loop, `analyze_fit` is deterministic: it reports facts, and the model supplies the judgment.
- **Multi-agent where the split earns its keep.** Screening and preparing are different jobs with different tools, different prompts, and different failure modes — so they are different agents with a typed handoff, not one agent with a longer prompt. The split buys enforced capability boundaries (roster-level, not prompt-level), small isolated contexts (the preparer never pays tokens for the screener's investigation transcript), and independently testable roles.
- **Typed state everywhere, merged by reducers.** `AgentState` is a TypedDict whose fields are Pydantic domain models (`CandidateProfile`, `JobMatch`, `TailoredArtifacts`, `ApplicationRecord`). `messages` appends; `artifacts` and `applications` merge per job (field-wise for artifacts), so the parallel tool calls the model routinely emits in one turn can never clobber each other. `matches` is overwritten wholesale by the node that owns it.
- **Tools write state via `Command`, not prose.** Action tools receive `InjectedState`, look up the job by id, and return a `Command` with per-job *deltas* to typed fields (`artifacts`, `applications`) plus a `ToolMessage`. Results are never smuggled through free-text messages.
- **Generation is reviewed, not trusted.** Tailored resumes and cover letters pass an LLM-as-judge truthfulness check (structured output) and are revised with the critique when rejected; the tool result tells the agent whether the final draft passed.
- **Humans gate side effects.** LangGraph `interrupt()` + a checkpointer pause the run for profile intake and for per-job approval of prepared applications. "Applied" is a status only a human decision can set.
- **Dependency-injected model.** `build_graph(model=...)` accepts any chat model, so the whole graph is testable with a fake — no API key needed (see `tests/test_agent_graph.py`).
- **Schema-validated extraction with error feedback.** The extraction prompt embeds the Pydantic JSON schema; invalid responses are retried with the specific validation error appended, which fixes most malformed outputs within a retry or two.
- **Metadata is extracted once, then reused.** Batch extraction persists requirements to SQLite; at query time the matcher rehydrates them, and the agent's enrichment node only calls the LLM for jobs with gaps.
- **Failures are data, not crashes.** Node failures land in `state["error"]` and route through a conditional edge; per-job failures in batch jobs are collected and reported, leaving the job eligible for retry on the next run.

## Testing

```bash
python -m pytest tests/
```

The suite covers the metadata compatibility filters (including skills / location / visa preferences), metadata rehydration from DB rows, prompt rendering, the fit-report tool, the critique-and-revise loop (revision on rejection, giving up after max rounds), reducer merging under parallel tool calls, and full graph wiring — happy path, error routing, enrichment skipping, the two-agent screener → handoff → preparer flow (including an assertion that the preparer starts from a fresh 2-message context, proving isolation), the skip-all path that bypasses the preparer, and both interrupts (intake and approval) resumed via `Command(resume=...)` — using injected fake/scripted models. No network, database, or API keys required.

## Extraction accuracy evaluation

To validate the LLM-based metadata extraction layer, 50 job postings were manually labeled and compared against the extracted output across the three fields used for hard filtering.

| Field                   | Correct | Wrong | Accuracy |
|-------------------------|---------|-------|----------|
| `min_experience_years`  | 44 / 50 | 6     | 88.0%    |
| `only_english_required` | 48 / 50 | 2     | 96.0%    |
| `higher_education_req`  | 48 / 50 | 2     | 96.0%    |
| **Overall**             | **140 / 150** | **10** | **93.3%** |

`only_english_required` and `higher_education_req` are reliable enough for hard filtering. `min_experience_years` at 88% reflects genuine ambiguity in how experience is stated ("senior level", "3–5 years", "some experience preferred") — which is why unknown values are never treated as disqualifying.

### Input size (job descriptions)

Measured across 3,752 job descriptions in `jobs.db`:

| Metric | Words | Tokens* |
|--------|-------|---------|
| Median | 585   | ~1,090  |
| Mean   | 627   | ~1,140  |
| p95    | 1,135 | ~2,000  |
| Max    | 3,240 | ~5,900  |

*Token counts are estimated (~0.25 tokens/char); word counts are exact.
Every description fits within an 8,192-token context window (max ≈ 5,900).

## Findings, Limitations & future work

- **Embedding input limit (fixed):** the original model, `all-MiniLM-L6-v2`, reads at most 256 word pieces and silently drops the rest. With job descriptions averaging ~1,140 tokens, it embedded only about the first fifth of each one (often the company introduction rather than the requirements), and the same cut applied to the resume. The default is now `BAAI/bge-m3`, which reads up to 8,192 tokens and is multilingual, so every description fits (max ≈ 5,900 tokens). Truncation is now counted and logged, and the index records which model built it, so a model change without a rebuild fails with a clear message instead of mixing vector spaces. Its effect on retrieval quality still needs measuring against the old model (see below).
- **Single-vector representation for job descriptions:** The current retrieval pipeline represents each job description using a single embedding. Since job descriptions contain multiple types of information—such as skills, experience requirements, responsibilities, and other constraints—a single embedding may not represent every requirement equally well. This is a known area for improvement. A future evaluation will compare the current full-document representation against section-level or chunk-based representations using retrieval metrics such as **MRR and NDCG** to determine whether the representation affects retrieval quality.
- **Retrieval roadmap (to do), one change at a time so each can be measured:**
  1. **Build a labelled set.** About 50 jobs, each marked relevant / maybe / not relevant (reuse jobs already shortlisted or applied to). Freeze it as the golden set.
  2. **Measure the embedding switch.** Compare the old model (`all-MiniLM-L6-v2`, 256-token cut) with `BAAI/bge-m3` on the labelled set: precision@10, MRR and nDCG@10, with the same hard filters for both.
  3. **Section-level embeddings.** Embed only the requirements part of each JD, or split it into chunks and score a job by its best chunk (max-pool); embed the resume per section (skills, experience, projects).
  4. **Hybrid retrieval.** Add a keyword side next to FAISS: BM25 over the JD text with the candidate's skills list as the query (not the whole resume), or a skill-overlap score after adding a `required_skills` field to the extraction schema. bge-m3 can also return sparse lexical weights, another keyword-style option. Fuse the two ranked lists with Reciprocal Rank Fusion (each job scores 1/(60 + rank) per list, summed), then apply the hard filters.
  5. **Ablation table** in this README: V0 baseline (MiniLM), V1 bge-m3, V2 keyword only, V3 hybrid, V4 hybrid + cross-encoder reranker on the top 20.
  6. **Error analysis** on each variant's wrong top-10 jobs and missed relevant jobs, sorted into buckets: truncation, synonym miss (keyword side), generic similarity (semantic side), metadata/filter error, unclear label. Fix the biggest bucket next.
- **Context window (local Ollama):** since the model runs locally, set `num_ctx` to what the task actually needs rather than the maximum. A larger window allocates more memory (KV cache) and slows inference even when unused, so size it to the input (one JD + prompt + output fits comfortably in 8,192, Qwen2.5-7B supports up to 32,768).
- **Check Ollama's default:** Ollama applies a low default `num_ctx` (2,048, or 4,096 in newer versions) regardless of the model's real limit, and **silently truncates** input that exceeds it — no error. At the 2,048 default, ~4% of the current job descriptions would be truncated. Set it explicitly in the call: `ollama.chat(..., options={"num_ctx": 8192})`. **Not applied in the code yet:** `_ollama_chat` in `app/ingestion/metadata_extractor.py` calls `ollama.chat` with no `options`, so both the context window and the temperature use Ollama's defaults. To do: pass `options={"num_ctx": 8192, "temperature": 0}`.
- **Persistent sessions**: swap the in-memory checkpointer for `SqliteSaver` so an interrupted run (or a crash mid-loop) can resume across processes, and persist `applications` so past decisions inform future runs.
- **Re-apply hard filters after metadata extraction.** Hard filtering (experience, degree, language, etc.) runs inside `find_jobs`, using the metadata available at search time. The `extract_metadata_node` then fills in metadata for matches that had none — but the hard filter is **not re-run** on those newly-extracted fields. As a result, jobs whose disqualifying attributes (e.g. a higher experience requirement or an unsupported language) are only discovered *during* extraction can leak through into the shortlist, since the filter ran before that metadata existed. Fix: after  `extract_metadata_node`, re-apply `filter_jobs_by_metadata` to any match whose metadata was newly populated, dropping (or flagging) ones that now fail.
- **Two-tower retrieval**: separate resume/job encoders trained on application feedback, replacing the single off-the-shelf embedding model.
- **Re-ranking** with explainable signals (skill overlap, recency, seniority match) on top of cosine similarity.
- Scraping depends on LinkedIn's internal API and cookies; it is best-effort and for personal use.


