# GDPR Compliance Agent (Corrective RAG)

A Corrective RAG (CRAG) pipeline built with LangGraph, Gemini (`gemini-3.5-flash-lite`), and Tavily Search, indexed on the official 88-page EU GDPR Regulation (2016/679).

The goal was to fix a common issue with basic RAG setups: when a user asks about something outside the local PDFs (like recent GDPR fines or the EU AI Act), standard RAG either hallucinates or gives up. Here, the agent grades the retrieved chunks first and falls back to web search if nothing relevant is found.

## How it works

```mermaid
graph LR
    A[START] --> B[Retrieve PDF Chunks]
    B --> C[Grade Relevance]
    C -->|Relevant| D[Generate Answer]
    C -->|Not Relevant| E[Tavily Web Search]
    E --> D
    D --> F[END]
```

1. **Retrieve:** Pulls the top 3 chunks from the local `gdpr.pdf` vector store.
2. **Grade:** Asks the LLM if each chunk is actually useful for the question (`yes`/`no`). Irrelevant chunks are dropped.
3. **Fallback:** If all local chunks get dropped, it queries Tavily for live web results.
4. **Generate:** Produces the final answer from whatever context survived.

*Note on embeddings:* Since the GDPR PDF splits into a few hundred chunks and Google's free tier caps embeddings at 100 requests/min, `crag_agent.py` batches the indexing and saves the result to `vectorstore.json`. The first run takes ~2 minutes; after that, it loads locally in about a second.

## Evaluation (Simple RAG vs. CRAG)

I wrote `evaluate.py` to compare a plain `retrieve -> generate` baseline against the CRAG graph across 15 questions (8 answerable from the 2016 GDPR text, 7 requiring post-2016 info) using an LLM-as-a-Judge setup.

| Metric | Simple RAG | CRAG Agent |
| :--- | :---: | :---: |
| In-Domain (8 Qs) | 87.5% | 87.5% |
| Out-of-Domain (7 Qs) | 28.6% | 100.0% |
| **Overall (15 Qs)** | **60.0%** | **93.3%** |

- **Web search triggers:** `0/8` on in-domain questions, `5/7` on out-of-domain questions.
- **Takeaway on the 2 missed web triggers:** On two out-of-domain questions that shared heavy GDPR vocabulary (e.g., data transfers and fines), the grader marked the 2016 chunks as relevant, and the model leaned on its own training data to answer correctly. Making the grader prompt stricter about exact dates/events would push this to 7/7.

Full per-question outputs are saved in `eval_results.json`.

