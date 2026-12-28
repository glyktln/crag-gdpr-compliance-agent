import json
import time
import re
from crag_agent import app, retriever, llm, get_text

# --- 1. Test Dataset (15 Questions: 8 In-Domain GDPR + 7 Out-of-Domain / Real-Time) ---
TEST_DATASET = [
    # --- In-Domain (Answerable from gdpr.pdf) ---
    {
        "id": 1,
        "type": "in_domain",
        "question": "Within how many hours must a controller notify the supervisory authority of a personal data breach under GDPR?",
        "expected_hint": "Without undue delay and, where feasible, not later than 72 hours after becoming aware of it."
    },
    {
        "id": 2,
        "type": "in_domain",
        "question": "What is the 'right to erasure' (right to be forgotten) under Article 17 of GDPR?",
        "expected_hint": "The data subject has the right to obtain the erasure of personal data concerning them without undue delay under specific grounds."
    },
    {
        "id": 3,
        "type": "in_domain",
        "question": "What is the maximum administrative fine for the most serious GDPR infringements under Article 83?",
        "expected_hint": "Up to 20,000,000 EUR, or in the case of an undertaking, up to 4% of total worldwide annual turnover, whichever is higher."
    },
    {
        "id": 4,
        "type": "in_domain",
        "question": "Under GDPR Article 8, what is the default minimum age for a child to give lawful consent for information society services?",
        "expected_hint": "At least 16 years old (Member States may provide by law for a lower age, not below 13 years)."
    },
    {
        "id": 5,
        "type": "in_domain",
        "question": "What does 'data portability' mean under Article 20 of GDPR?",
        "expected_hint": "The right to receive personal data in a structured, commonly used, machine-readable format and transmit it to another controller."
    },
    {
        "id": 6,
        "type": "in_domain",
        "question": "When is a controller or processor required to designate a Data Protection Officer (DPO) under Article 37?",
        "expected_hint": "When processing is carried out by a public authority, involves regular and systematic monitoring on a large scale, or large-scale processing of special categories of data."
    },
    {
        "id": 7,
        "type": "in_domain",
        "question": "What are the principles relating to processing of personal data listed in Article 5 of GDPR?",
        "expected_hint": "Lawfulness, fairness and transparency; purpose limitation; data minimisation; accuracy; storage limitation; integrity and confidentiality; accountability."
    },
    {
        "id": 8,
        "type": "in_domain",
        "question": "What does 'pseudonymisation' mean according to Article 4 of GDPR?",
        "expected_hint": "Processing personal data so it can no longer be attributed to a specific data subject without additional information kept separately."
    },

    # --- Out-of-Domain / Real-Time (NOT in 2016 gdpr.pdf -> Requires Web Search) ---
    {
        "id": 9,
        "type": "out_of_domain",
        "question": "What were some of the largest GDPR fines issued in 2025 or 2026?",
        "expected_hint": "Should cite recent real-world GDPR fines from 2025 or 2026 (not just the 2016 regulation text)."
    },
    {
        "id": 10,
        "type": "in_domain",
        "question": "When did the EU AI Act officially enter into force?",
        "expected_hint": "August 1, 2024 (20 days after publication in the Official Journal on July 12, 2024)."
    },
    {
        "id": 11,
        "type": "out_of_domain",
        "question": "What is the EU-U.S. Data Privacy Framework adopted by the European Commission in 2023?",
        "expected_hint": "An adequacy decision facilitating safe transatlantic data flows between the EU and participating U.S. organizations."
    },
    {
        "id": 12,
        "type": "out_of_domain",
        "question": "Did Ireland's DPC fine Meta a record €1.2 billion under GDPR, and why?",
        "expected_hint": "Yes, in May 2023, for unlawful transfers of EU/EEA Facebook user personal data to the US."
    },
    {
        "id": 13,
        "type": "in_domain",
        "question": "How does the EU AI Act classify AI systems into risk levels?",
        "expected_hint": "Unacceptable risk (prohibited), high risk, limited risk (transparency obligations), and minimal risk."
    },
    {
        "id": 14,
        "type": "out_of_domain",
        "question": "What is the current status of the UK's data protection reform after Brexit?",
        "expected_hint": "References UK GDPR and recent UK legislative updates such as the Data (Use and Access) Bill / Act."
    },
    {
        "id": 15,
        "type": "out_of_domain",
        "question": "Which country's data protection authority temporarily banned ChatGPT in 2023 over GDPR concerns?",
        "expected_hint": "Italy (the Italian Data Protection Authority, Garante)."
    },
]

# --- 2. Baseline: Simple RAG (Retrieve -> Generate, no grading or web search) ---
def run_simple_rag(question: str) -> str:
    docs = retriever.invoke(question)
    context = "\n\n".join([d.page_content for d in docs])
    prompt = (
        f"Answer the question concisely using ONLY the context below. "
        f"If the context does not contain the answer, say 'I do not have enough information.'\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}"
    )
    return get_text(llm.invoke(prompt))

# --- 3. LLM-as-a-Judge Evaluator ---
def judge_answer(question: str, expected_hint: str, model_answer: str) -> int:
    """Returns 1 if the model answer is accurate and answers the question, else 0."""
    prompt = (
        f"You are an objective AI evaluator. Grade whether the Model Answer correctly "
        f"and accurately answers the Question based on the Expected Key Information.\n\n"
        f"Question: {question}\n"
        f"Expected Key Information: {expected_hint}\n"
        f"Model Answer: {model_answer}\n\n"
        f"Reply with ONLY a single digit: '1' (correct/accurate) or '0' (incorrect, missing, or refused to answer)."
    )
    verdict = get_text(llm.invoke(prompt)).strip()
    match = re.match(r"^['\"]?([01])\b", verdict)
    return int(match.group(1)) if match else 0

# --- 4. Run Evaluation Loop ---
def main():
    results = []
    simple_scores = {"in_domain": [], "out_of_domain": []}
    crag_scores = {"in_domain": [], "out_of_domain": []}
    web_triggers = {"in_domain": 0, "out_of_domain": 0}
    total_qs = len(TEST_DATASET)

    print(f"Starting evaluation on {total_qs} questions...\n")

    for idx, item in enumerate(TEST_DATASET, start=1):
        q = item["question"]
        q_type = item["type"]
        print(f"[{idx}/{total_qs}] (id={item['id']}, {q_type}) {q}")

        # 1. Run Simple RAG
        simple_ans = run_simple_rag(q)
        simple_score = judge_answer(q, item["expected_hint"], simple_ans)
        simple_scores[q_type].append(simple_score)

        # 2. Run CRAG Agent
        crag_out = app.invoke({"question": q})
        crag_ans = crag_out["generation"]
        used_web = crag_out["web_search_needed"]
        if used_web:
            web_triggers[q_type] += 1

        crag_score = judge_answer(q, item["expected_hint"], crag_ans)
        crag_scores[q_type].append(crag_score)

        print(f"   -> Simple RAG Score: {simple_score} | CRAG Score: {crag_score} (Web Search: {used_web})\n")

        results.append({
            "id": item["id"],
            "type": q_type,
            "question": q,
            "simple_rag_answer": simple_ans,
            "simple_rag_score": simple_score,
            "crag_answer": crag_ans,
            "crag_score": crag_score,
            "crag_used_web": used_web,
        })

        # Small pause to avoid hitting free-tier API rate limits
        time.sleep(2)

    # --- 5. Calculate & Print Final Metrics Table ---
    def pct(scores):
        return (sum(scores) / len(scores)) * 100 if scores else 0.0

    n_in = len(simple_scores["in_domain"])
    n_out = len(simple_scores["out_of_domain"])

    simple_in = pct(simple_scores["in_domain"])
    simple_out = pct(simple_scores["out_of_domain"])
    simple_total = pct(simple_scores["in_domain"] + simple_scores["out_of_domain"])

    crag_in = pct(crag_scores["in_domain"])
    crag_out = pct(crag_scores["out_of_domain"])
    crag_total = pct(crag_scores["in_domain"] + crag_scores["out_of_domain"])

    print("\n" + "=" * 60)
    print("FINAL EVALUATION SUMMARY (Simple RAG vs. CRAG Agent)")
    print("=" * 60)
    print(f"| {'Metric':<30} | {'Simple RAG':<10} | {'CRAG Agent':<10} |")
    print(f"| {'-' * 30} | {'-' * 10} | {'-' * 10} |")
    print(f"| {f'In-Domain Accuracy ({n_in} Qs)':<30} | {simple_in:9.1f}% | {crag_in:9.1f}% |")
    print(f"| {f'Out-of-Domain Accuracy ({n_out} Qs)':<30} | {simple_out:9.1f}% | {crag_out:9.1f}% |")
    print(f"| {f'Overall Accuracy ({total_qs} Qs)':<30} | {simple_total:9.1f}% | {crag_total:9.1f}% |")
    print("=" * 60)
    print(
        f"CRAG Web Search Triggered -> In-Domain: {web_triggers['in_domain']}/{n_in} | "
        f"Out-of-Domain: {web_triggers['out_of_domain']}/{n_out}"
    )

    with open("eval_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("\nDetailed results saved to 'eval_results.json'.")

if __name__ == "__main__":
    main()