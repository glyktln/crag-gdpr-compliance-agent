# GDPR & EU AI Act Agent (Corrective RAG)

A small AI agent that answers questions using two local EU PDFs:
- `CELEX_32016R0679_EN_TXT.pdf` (EU GDPR)
- `EPRS_BRI(2021)698792_EN.pdf` (EU AI Act briefing)

Basic RAG struggles when a question is not inside the PDFs. This agent checks whether the found text is useful first—and searches the web with **Tavily** only when the local PDFs don't help.

## How It Works

```mermaid
flowchart TD
    Q["Question"] --> R["Find Top 3 Text Chunks"]
    R --> G["Check Each Chunk (yes / no)"]
    G --> D{"Any Good<br/>Chunk Left?"}
    D -- "Yes" --> A["Write Answer"]
    D -- "No" --> W["Search Web (Tavily)"]
    W --> A
```

1. **Retrieve:** Uses `gemini-embedding-001` and `InMemoryVectorStore` to find the 3 most similar chunks (`k=3`).
2. **Grade:** Uses `gemini-3.5-flash-lite` to check each chunk (`yes` / `no`) and drops useless ones.
3. **Web Search:** If no chunk passes, searches the web with Tavily (`max_results=2`).
4. **Answer:** Uses `gemini-3.5-flash-lite` to write the final answer from what is left.

*Note:* This uses 4 LLM calls per question (3 checks + 1 answer) instead of 1 in Simple RAG—slower, but better on questions outside the PDFs. Delete `vectorstore.json` if you change the PDFs, and never upload `.env` to Git.

## Evaluation Results

I tested Simple RAG vs. CRAG on **15 questions** (10 from the PDFs, 5 outside the PDFs). An LLM graded each answer as `1` (correct) or `0` (wrong).

| Metric | Simple RAG | CRAG Agent |
| :--- | :---: | :---: |
| In-Domain (10 Qs) | 90.0% (9/10) | 90.0% (9/10) |
| Out-of-Domain (5 Qs) | 0.0% (0/5) | 80.0% (4/5) |
| **Total (15 Qs)** | **60.0% (9/15)** | **86.7% (13/15)** |

- **Web search triggers:** `0/10` on PDF questions (no wrong triggers) and `5/5` on outside questions.
- **Across 3 runs:** Routing stayed the same (`0/10` and `5/5`), Simple RAG stayed at **60.0%**, and CRAG scored **86.7%–93.3%** (`13–14/15`).

Full answers from the latest run are saved in `eval_results.json`.

## Why Some Questions Got `0`

- **Q7 (GDPR Article 5 principles — `0` in all 3 runs):** Article 5 splits across two pages (`L 119/35` and `L 119/36`), and `PyPDFDirectoryLoader` reads each page separately. Simple RAG found 6/7 principles (missed `accountability`). CRAG found 4/7—likely because the second page had no "Article 5" title, so the grader probably dropped it. Because scores are only `0` or `1`, both got `0`.
- **Q9 (2025/2026 GDPR fines — `0` in Run 1, `1` in Runs 2–3):** Web search worked, and the answer listed real fines, but the grading hint was too general, so the LLM judge gave different scores between runs.
- **Q12 (Meta €1.2B fine — `1` in Runs 1–2, `0` in Run 3):** Web search worked and gave the right facts, but the answer started with `"No."` (pointing out that the EDPB set the fine, not the Irish DPC alone), which likely confused the judge in Run 3.

## What I Would Improve Next

- **Better chunking:** Join PDF pages before splitting (or split by `Article`) so articles like Article 5 stay whole.
- **More stable grading:** Use `temperature=0`, a `0–5` score instead of `0`/`1`, clearer hints (especially for Q9), and save the retrieved chunks in `eval_results.json`.
- **Faster & stronger setup:** Run the 3 chunk checks in parallel, use structured outputs instead of text matching, and test Hybrid Search (embeddings + keyword search).