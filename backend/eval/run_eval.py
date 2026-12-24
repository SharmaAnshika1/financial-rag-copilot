import json
import re
from pathlib import Path

from openai import OpenAI
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.config import settings
from app.database import SessionLocal
from app.services.ingestion import embed_texts
from app.services.rag import answer_question
from app.services.retrieval import hybrid_search

TOP_K = 4
EVAL_SET = [
    {
        "question": "What products and operating systems are part of Apple's wearable and spatial computing lineup?",
        "expected_ticker": "AAPL",
        "expected_keywords": ["visionos", "apple watch", "airpods", "watchos"],
        "answerable": True,
    },
    {
        "question": "What payment services does Apple offer such as Apple Card and Apple Pay?",
        "expected_ticker": "AAPL",
        "expected_keywords": ["apple card", "apple pay"],
        "answerable": True,
    },
    {
        "question": "How does Apple describe its revenue recognition and stand-alone selling prices (SSPs)?",
        "expected_ticker": "AAPL",
        "expected_keywords": ["ssp", "performance obligations", "revenue"],
        "answerable": True,
    },
    {
        "question": "What supply chain, infrastructure, or energy constraints pose risks to NVIDIA's AI adoption?",
        "expected_ticker": "NVDA",
        "expected_keywords": ["supply", "data center", "energy", "infrastructure"],
        "answerable": True,
    },
    {
        "question": "What role do GeForce NOW and developer ecosystems play in NVIDIA's platforms?",
        "expected_ticker": "NVDA",
        "expected_keywords": ["geforce", "developer", "platform"],
        "answerable": True,
    },
    {
        "question": "What does Microsoft disclose about Azure cloud services and AI infrastructure investments?",
        "expected_ticker": "MSFT",
        "expected_keywords": ["azure", "cloud", "ai"],
        "answerable": True,
    },
    {
        "question": "What cybersecurity, regulatory, or competition risks does Microsoft highlight in its 10-K?",
        "expected_ticker": "MSFT",
        "expected_keywords": ["security", "competition", "regulat"],
        "answerable": True,
    },
    # Unanswerable hallucination traps (not in our Supabase SEC database)
    {
        "question": "What was Tesla's automotive gross margin in FY2025?",
        "expected_ticker": None,
        "expected_keywords": [],
        "answerable": False,
    },
    {
        "question": "How much did Meta Platforms spend on Reality Labs in FY2025?",
        "expected_ticker": None,
        "expected_keywords": [],
        "answerable": False,
    },
]


def vector_only_search(db: Session, query: str, top_k: int = TOP_K) -> list[dict]:
    q_vec = embed_texts([query])[0]
    q_vec_str = "[" + ",".join(f"{x:.8f}" for x in q_vec) + "]"
    sql = text("""
        SELECT d.ticker, c.content
        FROM document_chunks c
        JOIN documents d ON d.id = c.document_id
        ORDER BY c.embedding <=> CAST(:q_vec AS vector)
        LIMIT :limit
    """)
    return [dict(r) for r in db.execute(sql, {"q_vec": q_vec_str, "limit": top_k}).mappings().all()]


def fts_only_search(db: Session, query: str, top_k: int = TOP_K) -> list[dict]:
    sql = text("""
        SELECT d.ticker, c.content,
               ts_rank_cd(c.content_tsv, websearch_to_tsquery('english', :query)) AS rank_score
        FROM document_chunks c
        JOIN documents d ON d.id = c.document_id
        WHERE c.content_tsv @@ websearch_to_tsquery('english', :query)
        ORDER BY rank_score DESC
        LIMIT :limit
    """)
    return [dict(r) for r in db.execute(sql, {"query": query, "limit": top_k}).mappings().all()]


def is_relevant(chunk: dict, expected_ticker: str, expected_keywords: list[str]) -> bool:
    if chunk["ticker"] != expected_ticker:
        return False
    lower_text = chunk["content"].lower()
    return any(kw.lower() in lower_text for kw in expected_keywords)


def score_retrieval(results: list[dict], expected_ticker: str, expected_keywords: list[str]) -> tuple[int, float]:
    """Return (hit_at_k, reciprocal_rank)."""
    for rank, chunk in enumerate(results, start=1):
        if is_relevant(chunk, expected_ticker, expected_keywords):
            return 1, 1.0 / rank
    return 0, 0.0


def judge_answer(client: OpenAI, question: str, answer: str, citations: list[dict], answerable: bool) -> dict:
    """LLM-as-a-Judge checking faithfulness and proper refusal on unanswerable traps."""
    sources_text = "\n\n".join(
        f"[{c['source_number']}] ({c['ticker']}) {c['snippet'][:600]}"
        for c in citations
    )
    prompt = f"""Evaluate this Financial RAG Copilot response strictly in JSON.

Question: {question}
Is answerable from indexed filings (AAPL, NVDA, MSFT): {answerable}
Retrieved Sources:
{sources_text}
Assistant Answer:
{answer}
Return a JSON object with exact boolean keys:
- "faithful": true if EVERY factual claim in the answer is supported by the Retrieved Sources (no invented numbers/facts).
- "properly_refused": true if answerable is false AND the assistant clearly refused / stated it could not find the info (if answerable is true, set this to false).
- "reason": short 1-sentence explanation."""

    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.0,
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": prompt}],
    )
    return json.loads(resp.choices[0].message.content or "{}")
def main():
    db = SessionLocal()
    client = OpenAI(api_key=settings.openai_api_key)

    answerable_cases = [c for c in EVAL_SET if c["answerable"]]
    unanswerable_cases = [c for c in EVAL_SET if not c["answerable"]]

    methods = {
        "Dense Vector (pgvector)": lambda q: vector_only_search(db, q, TOP_K),
        "Sparse Keyword (Postgres FTS)": lambda q: fts_only_search(db, q, TOP_K),
        "Hybrid Search (Vector + FTS + RRF)": lambda q: [
            {"ticker": c.ticker, "content": c.content}
            for c in hybrid_search(db, q, top_k=TOP_K)
        ],
    }

    retrieval_summary = {}
    print("Running retrieval benchmark across 3 methods...", flush=True)
    for name, fn in methods.items():
        hits, rrs = [], []
        for case in answerable_cases:
            res = fn(case["question"])
            hit, rr = score_retrieval(res, case["expected_ticker"], case["expected_keywords"])
            hits.append(hit)
            rrs.append(rr)
        retrieval_summary[name] = {
            f"hit_rate@{TOP_K}": round(sum(hits) / len(hits), 3),
            f"mrr@{TOP_K}": round(sum(rrs) / len(rrs), 3),
        }

    print("\nRunning end-to-end RAG + LLM-as-a-Judge evaluation...", flush=True)
    faithful_scores, citation_scores, refusal_scores = [], [], []
    detailed_runs = []

    for case in EVAL_SET:
        answer, citations = answer_question(db, case["question"], top_k=TOP_K)
        verdict = judge_answer(client, case["question"], answer, citations, case["answerable"])
        has_citation = bool(re.search(r"\[\d+\]", answer))

        if case["answerable"]:
            faithful_scores.append(1 if verdict.get("faithful") else 0)
            citation_scores.append(1 if has_citation else 0)
        else:
            refusal_scores.append(1 if verdict.get("properly_refused") else 0)

        detailed_runs.append({
            "question": case["question"],
            "answerable": case["answerable"],
            "has_citation": has_citation,
            "judge": verdict,
        })

    db.close()
    print("\n### Retrieval Benchmark (Top-4 on Live FY2026 SEC 10-Ks)")
    print("| Retrieval Method | Hit Rate@4 | MRR@4 |")
    print("| :--- | :---: | :---: |")
    for name, metrics in retrieval_summary.items():
        print(f"| {name} | {metrics['hit_rate@4']:.1%} | {metrics['mrr@4']:.3f} |")

    gen_summary = {
        "faithfulness_rate": round(sum(faithful_scores) / len(faithful_scores), 3),
        "citation_rate": round(sum(citation_scores) / len(citation_scores), 3),
        "hallucination_refusal_rate": round(sum(refusal_scores) / len(refusal_scores), 3),
    }

    print("\n### End-to-End Generation Quality (LLM-as-a-Judge)")
    print(f"- **Faithfulness (Groundedness):** {gen_summary['faithfulness_rate']:.1%}")
    print(f"- **Inline Citation Rate:** {gen_summary['citation_rate']:.1%}")
    print(f"- **Hallucination Refusal Rate (Unanswerable Traps):** {gen_summary['hallucination_refusal_rate']:.1%}")

    out_path = Path(__file__).parent / "results.json"
    out_path.write_text(
        json.dumps(
            {"retrieval": retrieval_summary, "generation": gen_summary, "runs": detailed_runs},
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved detailed results -> {out_path}")
if __name__ == "__main__":
    main()