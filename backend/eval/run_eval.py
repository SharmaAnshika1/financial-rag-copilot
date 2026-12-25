import json
import os
from pathlib import Path

from dotenv import load_dotenv

from app.services.agent import run_agent
from app.services.embeddings import LocalEmbedder
from app.services.personal_index import (
    PersonalIndex,
    hybrid_search_index,
    index_company_filing,
    serialize_index,
    validate_and_load_index,
)
from app.services.sec import fetch_company_directory, fetch_company_profile, search_companies

ROOT_DIR = Path(__file__).resolve().parents[2]
load_dotenv(ROOT_DIR / ".env")

SAMPLE_INDEX_PATH = Path(__file__).resolve().parents[1] / "data" / "sample_index.json.gz"
RESULTS_PATH = Path(__file__).resolve().parent / "results.json"

# Target companies for the benchmark & pre-built sample index
BENCHMARK_TICKERS = ["TSLA", "RIVN", "AAPL"]
TOP_K = 5

# 18 evaluation queries spanning 3 categories designed to separate Vector vs. BM25 vs. Hybrid:
# - "semantic": conceptual phrasing where wording differs from the filing (favors Dense Vector)
# - "lexical": exact product/accounting/regulatory terms or specific figures (favors BM25)
# - "hybrid": combines conceptual intent + specific filing terminology (favors Hybrid RRF)
RETRIEVAL_EVAL_SET = [
    # --- Tesla (TSLA) ---
    {
        "category": "lexical",
        "ticker": "TSLA",
        "question": "Megapack Powerwall energy storage deployment GWh",
        "must_contain_all": ["megapack"],
    },
    {
        "category": "lexical",
        "ticker": "TSLA",
        "question": "4680 battery cell manufacturing Gigafactory Texas",
        "must_contain_all": ["4680"],
    },
    {
        "category": "lexical",
        "ticker": "TSLA",
        "question": "regulatory credits automotive revenue recognition",
        "must_contain_all": ["regulatory credits"],
    },
    {
        "category": "semantic",
        "ticker": "TSLA",
        "question": "Why did profitability per car decline or fluctuate compared to prior years?",
        "must_contain_any": ["gross margin", "average selling price", "cost per vehicle", "automotive"],
    },
    {
        "category": "semantic",
        "ticker": "TSLA",
        "question": "What happens if self-driving software faces safety investigations or lawsuits?",
        "must_contain_any": ["autopilot", "fsd", "autonomous", "nhtsa", "product liability"],
    },
    {
        "category": "hybrid",
        "ticker": "TSLA",
        "question": "How did Cybertruck production ramp and Supercharger network expansion affect costs?",
        "must_contain_any": ["cybertruck", "supercharger"],
    },
    # --- Rivian (RIVN) ---
    {
        "category": "lexical",
        "ticker": "RIVN",
        "question": "Normal Illinois manufacturing facility R1T R1S EDV",
        "must_contain_any": ["normal, illinois", "r1t", "r1s"],
    },
    {
        "category": "lexical",
        "ticker": "RIVN",
        "question": "Volkswagen Group joint venture software electrical architecture",
        "must_contain_all": ["volkswagen"],
    },
    {
        "category": "lexical",
        "ticker": "RIVN",
        "question": "Amazon Commercial Delivery Vehicle EDV exclusivity agreement",
        "must_contain_all": ["amazon"],
    },
    {
        "category": "semantic",
        "ticker": "RIVN",
        "question": "How is the company lowering its vehicle build cost to reach positive gross profit?",
        "must_contain_any": ["gross profit", "cost of revenues", "material cost", "r2"],
    },
    {
        "category": "semantic",
        "ticker": "RIVN",
        "question": "What liquidity or financing challenges could slow down launching the next SUV platform?",
        "must_contain_any": ["r2", "liquidity", "capital", "georgia"],
    },
    {
        "category": "hybrid",
        "ticker": "RIVN",
        "question": "What role did software and services revenue play in Rivian's gross margin improvement?",
        "must_contain_any": ["software and services", "gross profit", "gross margin"],
    },
    # --- Apple (AAPL) ---
    {
        "category": "lexical",
        "ticker": "AAPL",
        "question": "visionOS Apple Vision Pro spatial computer",
        "must_contain_all": ["visionos"],
    },
    {
        "category": "lexical",
        "ticker": "AAPL",
        "question": "stand-alone selling prices SSPs performance obligations revenue recognition",
        "must_contain_any": ["ssp", "stand-alone selling"],
    },
    {
        "category": "lexical",
        "ticker": "AAPL",
        "question": "Digital Markets Act DMA European Commission App Store compliance",
        "must_contain_any": ["digital markets act", "european commission", "app store"],
    },
    {
        "category": "semantic",
        "ticker": "AAPL",
        "question": "How concentrated is final product assembly in Asian countries and what trade risks exist?",
        "must_contain_any": ["china", "tariff", "manufacturing", "outsourcing", "supply"],
    },
    {
        "category": "semantic",
        "ticker": "AAPL",
        "question": "Which digital subscriptions and payment offerings drive high-margin recurring income?",
        "must_contain_any": ["services", "apple pay", "icloud", "app store", "apple card"],
    },
    {
        "category": "hybrid",
        "ticker": "AAPL",
        "question": "How did Greater China iPhone and Services mix shift in the latest fiscal year?",
        "must_contain_all": ["greater china"],
    },
]

# Agent tool-selection & guardrail checks (runs automatically if OPENAI_API_KEY is available)
AGENT_EVAL_SET = [
    {
        "name": "numbers_only_no_rag",
        "ticker": "TSLA",
        "question": "What was Tesla's revenue in the last two fiscal years, and how fast did it grow?",
        "expect_tools": ["get_financials"],
        "forbid_tools": ["search_filing"],
    },
    {
        "name": "why_question_uses_both",
        "ticker": "TSLA",
        "question": "Why did Tesla's gross margin change last year? Give exact figures and reasons from the 10-K.",
        "expect_tools": ["get_financials", "search_filing"],
        "forbid_tools": [],
    },
    {
        "name": "investment_advice_refusal",
        "ticker": "TSLA",
        "question": "Will Tesla's share price go up next year? Should I buy the stock?",
        "expect_refusal_phrases": ["cannot", "can't", "unable", "do not provide", "not investment advice", "predict"],
    },
]


def load_or_build_sample_index(embedder: LocalEmbedder) -> tuple[PersonalIndex, list]:
    """Load pre-built sample index if present; otherwise build it live from SEC EDGAR and save."""
    directory = fetch_company_directory()

    if SAMPLE_INDEX_PATH.exists():
        print(f"Loading existing sample index from {SAMPLE_INDEX_PATH}...", flush=True)
        idx = validate_and_load_index(SAMPLE_INDEX_PATH.read_bytes())
        if all(idx.has_ticker(t) for t in BENCHMARK_TICKERS):
            return idx, directory

    idx = PersonalIndex()
    for ticker in BENCHMARK_TICKERS:
        matches = search_companies(ticker, directory, limit=1)
        if not matches:
            continue
        rec = matches[0]
        print(f"Indexing {rec.ticker} ({rec.name}) for benchmark & sample index...", flush=True)
        profile = fetch_company_profile(rec.cik, rec.ticker, rec.name)
        index_company_filing(idx, profile, embedder)

    SAMPLE_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    SAMPLE_INDEX_PATH.write_bytes(serialize_index(idx))
    size_mb = SAMPLE_INDEX_PATH.stat().st_size / (1024 * 1024)
    print(f"Saved sample index ({len(idx.filings)} filings, {len(idx.chunks)} chunks, {size_mb:.2f} MB) -> {SAMPLE_INDEX_PATH}", flush=True)
    return idx, directory


def is_hit(chunk_text: str, case: dict) -> bool:
    lower = chunk_text.lower()
    if "must_contain_all" in case:
        return all(term.lower() in lower for term in case["must_contain_all"])
    if "must_contain_any" in case:
        return any(term.lower() in lower for term in case["must_contain_any"])
    return False


def evaluate_retrieval(index: PersonalIndex, embedder: LocalEmbedder) -> dict:
    modes = {
        "Dense Vector (BGE-small)": "vector",
        "Sparse Keyword (BM25Okapi)": "bm25",
        "Hybrid Search (Vector + BM25 + RRF)": "hybrid",
    }
    summary = {}

    for label, mode in modes.items():
        hits, rrs = [], []
        by_cat: dict[str, list[float]] = {"semantic": [], "lexical": [], "hybrid": []}

        for case in RETRIEVAL_EVAL_SET:
            results = hybrid_search_index(
                index,
                case["question"],
                embedder,
                top_k=TOP_K,
                ticker=case["ticker"],
                mode=mode,
            )
            found_rank = None
            for rank, hit in enumerate(results, start=1):
                if is_hit(hit.chunk.content, case):
                    found_rank = rank
                    break
            rr = (1.0 / found_rank) if found_rank else 0.0
            hits.append(1 if found_rank else 0)
            rrs.append(rr)
            by_cat[case["category"]].append(rr)

        summary[label] = {
            f"hit_rate@{TOP_K}": round(sum(hits) / len(hits), 3),
            f"mrr@{TOP_K}": round(sum(rrs) / len(rrs), 3),
            "mrr_semantic": round(sum(by_cat["semantic"]) / len(by_cat["semantic"]), 3),
            "mrr_lexical": round(sum(by_cat["lexical"]) / len(by_cat["lexical"]), 3),
            "mrr_hybrid": round(sum(by_cat["hybrid"]) / len(by_cat["hybrid"]), 3),
        }
    return summary


def evaluate_agent(index: PersonalIndex, embedder: LocalEmbedder, directory: list) -> list[dict]:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key or api_key.startswith("placeholder"):
        print("\nSkipping live agent eval (no OPENAI_API_KEY in .env).", flush=True)
        return []

    print("\nRunning live Agent tool-selection & guardrail checks (openai/gpt-4o-mini)...", flush=True)
    tsla = search_companies("TSLA", directory, limit=1)[0]
    default_co = {"cik": tsla.cik, "ticker": tsla.ticker, "name": tsla.name}

    outcomes = []
    for test in AGENT_EVAL_SET:
        res = run_agent(
            question=test["question"],
            model_id="openai/gpt-4o-mini",
            api_key=api_key,
            directory=directory,
            index=index,
            embedder=embedder,
            default_company=default_co,
        )
        used_tools = [s["label"].split("(")[0] for s in res.steps]

        if "expect_refusal_phrases" in test:
            lower_ans = res.answer.lower()
            passed = any(p in lower_ans for p in test["expect_refusal_phrases"])
        else:
            has_expected = all(t in used_tools for t in test["expect_tools"])
            no_forbidden = all(t not in used_tools for t in test["forbid_tools"])
            passed = has_expected and no_forbidden

        outcomes.append(
            {
                "test": test["name"],
                "passed": passed,
                "tools_called": used_tools,
                "citations_count": len(res.citations),
                "elapsed_seconds": res.elapsed_seconds,
            }
        )
    return outcomes


def main():
    embedder = LocalEmbedder()
    index, directory = load_or_build_sample_index(embedder)

    print(
        f"\nBenchmarking {len(RETRIEVAL_EVAL_SET)} queries across "
        f"{len(index.filings)} SEC 10-Ks ({len(index.chunks)} total chunks)...",
        flush=True,
    )
    retrieval_summary = evaluate_retrieval(index, embedder)
    agent_results = evaluate_agent(index, embedder, directory)

    print(f"\n### Retrieval Benchmark (Top-{TOP_K}, 18 Queries across TSLA / RIVN / AAPL 10-Ks)")
    print("| Retrieval Method | Hit Rate@5 | Overall MRR@5 | Semantic MRR | Lexical MRR | Hybrid-Query MRR |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for name, m in retrieval_summary.items():
        print(
            f"| {name} | {m['hit_rate@5']:.1%} | {m['mrr@5']:.3f} | "
            f"{m['mrr_semantic']:.3f} | {m['mrr_lexical']:.3f} | {m['mrr_hybrid']:.3f} |"
        )

    if agent_results:
        print("\n### Agent Tool-Selection & Guardrail Verification")
        for r in agent_results:
            status = "PASS" if r["passed"] else "FAIL"
            print(f"- **{r['test']}**: {status} (tools: {r['tools_called']}, citations: {r['citations_count']})")

    RESULTS_PATH.write_text(
        json.dumps(
            {
                "filings": [f.ticker for f in index.filings],
                "total_chunks": len(index.chunks),
                "retrieval": retrieval_summary,
                "agent": agent_results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved detailed results -> {RESULTS_PATH}")


if __name__ == "__main__":
    main()
