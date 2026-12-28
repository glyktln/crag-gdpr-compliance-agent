# GDPR & EU AI Act Compliance Agent (Corrective RAG)

A Corrective RAG (CRAG) compliance agent built with **LangGraph**, **Gemini** (`gemini-3.5-flash-lite` + `gemini-embedding-001`), and **Tavily Search**, indexed over two EU PDFs (101 pages total):
- `CELEX_32016R0679_EN_TXT.pdf` — EU GDPR Regulation (2016/679, 88 pages)
- `EPRS_BRI(2021)698792_EN.pdf` — EPRS briefing on the EU AI Act (September 2024 edition, 13 pages)

Standard RAG still feeds top-$k$ chunks to the LLM even when a question falls outside the local corpus, causing refusals or hallucinations. This agent grades retrieved chunks *before* generation and falls back to live web search only when no local chunk passes.

## Architecture

```mermaid
flowchart TD
    Q["User Query"] --> R["Retrieve Top-3 Chunks (k=3)<br/>Cosine Similarity - InMemoryVectorStore"]
    R --> G["Grade Each Chunk (3 LLM Calls)<br/>gemini-3.5-flash-lite: yes/no"]
    G --> D{"Any Relevant<br/>Chunk Kept?"}
    D -- "Yes (filtered docs)" --> GEN["Generate Answer (1 LLM Call)<br/>gemini-3.5-flash-lite"]
    D -- "No (0 chunks left)" --> W["Tavily Web Search<br/>max_results=2"]
    W --> GEN
    GEN --> A["Final Answer"]
```

## How It Works

1. **Retrieve:** Embeds the query with `gemini-embedding-001` and pulls the top 3 chunks (`k=3`) via exact cosine similarity.
2. **Grade:** Calls `gemini-3.5-flash-lite` individually on each chunk (3 calls) to check relevance (`yes`/`no`), discarding irrelevant chunks.
3. **Fallback:** If all local chunks are discarded, routes to **Tavily** (`max_results=2`) for live web results.
4. **Generate:** Calls `gemini-3.5-flash-lite` (1 call) to produce the answer from the surviving context.

**Design trade-off:** 1 LLM model is called **4 times per query** (3 grading + 1 generation) instead of 1 in Simple RAG—trading extra latency and tokens for stronger out-of-domain accuracy.

> **Indexing & cache note:** Documents are split with `chunk_size=2000`, `chunk_overlap=200`, embedded in batches of 80 (with a 65s sleep to stay under the 100 req/min free-tier cap), and cached to `vectorstore.json` (~2 min first build, ~1s reload). Delete `vectorstore.json` after changing PDFs or chunking, and keep `.env` out of Git.

## Evaluation (Simple RAG vs. CRAG)

`evaluate.py` benchmarks a plain `retrieve -> generate` baseline against the CRAG graph on **15 questions** using **reference-based binary Answer Correctness (`0`/`1`)** with an LLM-as-a-Judge (`re.match` verdict parsing) and web-search routing counts:
- **10 In-Domain:** 8 GDPR Regulation questions + 2 EU AI Act briefing questions
- **5 Out-of-Domain:** Post-2016 / real-time topics not covered in either local PDF

| Metric | Simple RAG | CRAG Agent |
| :--- | :---: | :---: |
| In-Domain Accuracy (10 Qs) | 90.0% (9/10) | 90.0% (9/10) |
| Out-of-Domain Accuracy (5 Qs) | 0.0% (0/5) | 80.0% (4/5) |
| **Overall Accuracy (15 Qs)** | **60.0% (9/15)** | **86.7% (13/15)** |

- **Web search routing:** `0/10` on in-domain (0 false positives) and `5/5` on out-of-domain (5/5 recall on this dataset).
- **Noise filtering:** On local queries, the grader still dropped irrelevant chunks—keeping only `1/3` chunks on Q3, Q4, Q8, and Q10 (notably dropping ranks 1–2 and keeping rank 3 on Q8).

### Analysis of the Two `0` Scores (Left Intentionally Documented)

Both misses were kept as-is in the benchmark results to preserve transparent baseline reporting and highlight distinct failure modes:

- **Q7 (`in_domain` — GDPR Art. 5 principles; both `0`):** Real pipeline + evaluation gap. Article 5 splits across pages **L 119/35** (`(a)–(d)`) and **L 119/36** (`(e)–(f)` + paragraph `2. accountability`). Because `PyPDFDirectoryLoader` splits per page, `chunk_overlap` does not cross page boundaries, and text extraction on p. L 119/36 reorders paragraph labels.
  - **Simple RAG (`6/7` -> `0`):** Kept all chunks and listed `(a)–(f)`, missing only `accountability` (listed separately as paragraph `2.`).
  - **CRAG (`4/7` -> `0`):** Returned `(a)–(d)` only (log: 2 kept / 1 discarded), likely because the grader dropped the unheaded continuation chunk on p. L 119/36 dominated by Article 6—illustrating the **grader precision–recall trade-off**.
  - Binary `0`/`1` grading hid the gap between `6/7` and `4/7`.
- **Q9 (`out_of_domain` — largest GDPR fines in 2025/2026; CRAG `0` despite `Web Search: True`):** Routing succeeded; the `0` is likely a **judge false negative**. The CRAG answer accurately surfaced major 2025–2026 fines (including Uber ~€825M in Aug 2026, TikTok €530M in May 2025, and Google €403M in Sept 2026; note that SHEIN's €150M CNIL penalty was issued under French ePrivacy cookie law rather than core GDPR). Because Q9's `expected_hint` lacked concrete anchor facts and the judge did not see the Tavily context, post-cutoff 2026 claims were easy to reject.

Detailed per-question outputs are saved in `eval_results.json`.

## Limitations & Next Steps

- **Evaluation:** Small sample (`n=15`, where 1 out-of-domain question shifts that slice by 20%); same LLM used for generation and judging (potential self-preference bias); no claim-based Faithfulness or latency tracking yet. Next: anchor Q9's `expected_hint`, use a `0–5` rubric, save retrieved/kept chunks in `eval_results.json`, and use a separate `temperature=0` judge.
- **Parsing & retrieval:** Merge pages before splitting (or split by `Article \d+`), switch to a layout-aware PDF parser (`PyMuPDF` / `Docling`), and add **Hybrid Search** (Dense + BM25) plus query rewriting before Tavily.
- **Production hardening:** Parallelize `grade_documents` (`llm.batch()` / `asyncio`), enforce Pydantic structured outputs instead of string matching, and set `temperature=0`.