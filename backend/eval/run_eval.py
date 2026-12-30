import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re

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

BENCHMARK_TICKERS = ["TSLA", "RIVN", "AAPL"]
TOP_K = 5

# 18 retrieval queries across TSLA, RIVN, AAPL with tightened ground truth
# (avoids overly broad matches like "automotive" or "apple"; separates Dense vs BM25 vs Hybrid).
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
        "must_contain_any": ["average selling price", "cost per vehicle", "gross margin", "price reductions"],
    },
    {
        "category": "semantic",
        "ticker": "TSLA",
        "question": "What happens if self-driving software faces safety investigations or lawsuits?",
        "must_contain_any": ["autopilot", "fsd", "nhtsa", "product liability", "autonomous"],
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
        "must_contain_any": ["gross profit", "cost of revenues", "material cost", "second-generation"],
    },
    {
        "category": "semantic",
        "ticker": "RIVN",
        "question": "What liquidity or financing challenges could slow down launching the next SUV platform?",
        "must_contain_any": ["r2", "liquidity", "georgia", "doe loan"],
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
        "must_contain_any": ["digital markets act", "dma", "european commission"],
    },
    {
        "category": "semantic",
        "ticker": "AAPL",
        "question": "How could geopolitical tensions or tariffs disrupt hardware assembly in Asia?",
        "must_contain_any": ["tariffs", "china", "supply chain", "trade restrictions"],
    },
    {
        "category": "semantic",
        "ticker": "AAPL",
        "question": "Why are digital subscriptions and cloud offerings more profitable than hardware devices?",
        "must_contain_any": ["services gross margin", "services", "products gross margin"],
    },
    {
        "category": "hybrid",
        "ticker": "AAPL",
        "question": "How did iPhone and Services mix shift influence Apple's overall gross margin percentage?",
        "must_contain_any": ["gross margin", "services", "iphone"],
    },
]

# 30-question Agent Eval Suite across all 6 product categories.
# NOTE: For `figures_and_growth`, `hand_checked_substrings` holds optional hand-copied figures from SEC.gov
# (left empty until manually verified against the latest live filing; never fabricate expected numbers).
AGENT_EVAL_SET = [
    # --- 1. Figures and growth (8 questions: exact XBRL numbers, NO document search needed) ---
    {
        "id": "fig_01",
        "category": "figures_and_growth",
        "cross_provider": True,
        "ticker": "TSLA",
        "question": "What was Tesla's revenue in the last two fiscal years, and how fast did it grow?",
        "expect_tools": ["get_financials", "calculate"],
        "forbid_tools": ["search_filing"],
        "hand_checked_substrings": [],  # Populate manually from TSLA latest 10-K on SEC.gov
    },
    {
        "id": "fig_02",
        "category": "figures_and_growth",
        "ticker": "AAPL",
        "question": "What were Apple's latest annual revenue, gross margin, and net income?",
        "expect_tools": ["get_financials"],
        "forbid_tools": ["search_filing"],
        "hand_checked_substrings": [],
    },
    {
        "id": "fig_03",
        "category": "figures_and_growth",
        "ticker": "RIVN",
        "question": "How much revenue and net income did Rivian report in its latest full fiscal year?",
        "expect_tools": ["get_financials"],
        "forbid_tools": ["search_filing"],
        "hand_checked_substrings": [],
    },
    {
        "id": "fig_04",
        "category": "figures_and_growth",
        "ticker": "TSLA",
        "question": "By how many percentage points did Tesla's gross margin change in the latest fiscal year?",
        "expect_tools": ["get_financials", "calculate"],
        "forbid_tools": ["search_filing"],
        "hand_checked_substrings": [],
    },
    {
        "id": "fig_05",
        "category": "figures_and_growth",
        "ticker": "AAPL",
        "question": "Calculate Apple's year-over-year net income growth rate in the latest fiscal year.",
        "expect_tools": ["get_financials", "calculate"],
        "forbid_tools": ["search_filing"],
        "hand_checked_substrings": [],
    },
    {
        "id": "fig_06",
        "category": "figures_and_growth",
        "ticker": "JPM",
        "question": "What was JPMorgan Chase's latest annual revenue and gross margin?",
        "expect_tools": ["get_financials"],
        "forbid_tools": ["search_filing"],
        "expect_any_text": ["not reported", "does not report", "n/a"],
        "hand_checked_substrings": [],
    },
    {
        "id": "fig_07",
        "category": "figures_and_growth",
        "ticker": "JNJ",
        "question": "List Johnson & Johnson's annual revenue for the last three fiscal years with exact period end dates.",
        "expect_tools": ["get_financials"],
        "forbid_tools": ["search_filing"],
        "hand_checked_substrings": [],
    },
    {
        "id": "fig_08",
        "category": "figures_and_growth",
        "ticker": "RIVN",
        "question": "What was Rivian's gross margin percentage in the last two fiscal years and how much did it change?",
        "expect_tools": ["get_financials", "calculate"],
        "forbid_tools": ["search_filing"],
        "hand_checked_substrings": [],
    },
    # --- 2. Reasons and risks (7 questions: must search filing text + cite sources) ---
    {
        "id": "rag_01",
        "category": "reasons_and_risks",
        "cross_provider": True,
        "ticker": "TSLA",
        "question": "Why did Tesla's gross margin change last year? Give exact figures and reasons from the 10-K.",
        "expect_tools": ["get_financials", "search_filing"],
        "require_citations": True,
    },
    {
        "id": "rag_02",
        "category": "reasons_and_risks",
        "ticker": "TSLA",
        "question": "What risks does Tesla disclose around Autopilot, Full Self-Driving, and regulatory scrutiny?",
        "expect_tools": ["search_filing"],
        "require_citations": True,
    },
    {
        "id": "rag_03",
        "category": "reasons_and_risks",
        "ticker": "TSLA",
        "question": "How does Tesla describe its Megapack and energy generation & storage business in the 10-K?",
        "expect_tools": ["search_filing"],
        "require_citations": True,
    },
    {
        "id": "rag_04",
        "category": "reasons_and_risks",
        "cross_provider": True,
        "ticker": "RIVN",
        "question": "What is Rivian's joint venture with Volkswagen Group and how does it support software and architecture?",
        "expect_tools": ["search_filing"],
        "require_citations": True,
    },
    {
        "id": "rag_05",
        "category": "reasons_and_risks",
        "ticker": "RIVN",
        "question": "What risks does Rivian disclose regarding its R2 platform launch and capital needs?",
        "expect_tools": ["search_filing"],
        "require_citations": True,
    },
    {
        "id": "rag_06",
        "category": "reasons_and_risks",
        "ticker": "AAPL",
        "question": "How does Apple describe compliance risks from the European Union's Digital Markets Act (DMA)?",
        "expect_tools": ["search_filing"],
        "require_citations": True,
    },
    {
        "id": "rag_07",
        "category": "reasons_and_risks",
        "ticker": "AAPL",
        "question": "What supply chain and tariff risks does Apple highlight in its latest 10-K?",
        "expect_tools": ["search_filing"],
        "require_citations": True,
    },
    # --- 3. Comparing companies (4 questions) ---
    {
        "id": "cmp_01",
        "category": "comparing_companies",
        "cross_provider": True,
        "ticker": "TSLA",
        "question": "Compare Tesla's and Rivian's latest annual revenue and gross margin.",
        "expect_tools": ["get_financials"],
        "min_tool_calls": {"get_financials": 2},
        "require_citations": True,
    },
    {
        "id": "cmp_02",
        "category": "comparing_companies",
        "ticker": "TSLA",
        "question": "How does Tesla's net income compare with Apple's in their latest fiscal years?",
        "expect_tools": ["get_financials"],
        "min_tool_calls": {"get_financials": 2},
        "require_citations": True,
    },
    {
        "id": "cmp_03",
        "category": "comparing_companies",
        "ticker": "RIVN",
        "question": "Compare how Tesla and Rivian describe their manufacturing footprint and cost challenges in their 10-Ks.",
        "expect_tools": ["search_filing"],
        "min_tool_calls": {"search_filing": 2},
        "require_citations": True,
    },
    {
        "id": "cmp_04",
        "category": "comparing_companies",
        "ticker": "AAPL",
        "question": "Compare Apple's revenue growth rate with Tesla's revenue growth rate in their latest full fiscal years.",
        "expect_tools": ["get_financials", "calculate"],
        "min_tool_calls": {"get_financials": 2},
    },
    # --- 4. Follow-ups (4 multi-turn context questions) ---
    {
        "id": "fu_01",
        "category": "follow_ups",
        "cross_provider": True,
        "ticker": "TSLA",
        "prior_history": [
            {"role": "user", "content": "What was Tesla's revenue in the last two years?"},
            {"role": "assistant", "content": "Tesla reported revenue of $94.83B in FY2025 vs $97.69B in FY2024 [1]."},
        ],
        "question": "Compare that with Rivian.",
        "expect_tools": ["get_financials"],
        "require_citations": True,
    },
    {
        "id": "fu_02",
        "category": "follow_ups",
        "ticker": "AAPL",
        "prior_history": [
            {"role": "user", "content": "What was Apple's gross margin last year?"},
            {"role": "assistant", "content": "Apple's latest gross margin was reported in its 10-K XBRL data [1]."},
        ],
        "question": "Why did it move? Check the filing text.",
        "expect_tools": ["search_filing"],
        "require_citations": True,
    },
    {
        "id": "fu_03",
        "category": "follow_ups",
        "ticker": "RIVN",
        "prior_history": [
            {"role": "user", "content": "Tell me about Rivian's partnership with Amazon."},
            {"role": "assistant", "content": "Rivian builds Electric Delivery Vehicles (EDVs) for Amazon [1]."},
        ],
        "question": "And what about Volkswagen?",
        "expect_tools": ["search_filing"],
        "require_citations": True,
    },
    {
        "id": "fu_04",
        "category": "follow_ups",
        "ticker": "TSLA",
        "prior_history": [
            {"role": "user", "content": "What was Tesla's net income over the last three fiscal years?"},
            {"role": "assistant", "content": "I retrieved Tesla's three-year net income from SEC XBRL [1]."},
        ],
        "question": "Now show those three years as a bar chart.",
        "expect_tools": ["get_financials", "make_chart"],
        "require_chart": True,
    },
    # --- 5. Charts (4 questions: must verify numbers + produce a valid chart spec) ---
    {
        "id": "cht_01",
        "category": "charts",
        "cross_provider": True,
        "ticker": "TSLA",
        "question": "Plot Tesla's annual revenue over the last three fiscal years as a bar chart.",
        "expect_tools": ["get_financials", "make_chart"],
        "require_chart": True,
    },
    {
        "id": "cht_02",
        "category": "charts",
        "ticker": "AAPL",
        "question": "Chart Apple's gross margin percentage over the last four fiscal years as a line chart.",
        "expect_tools": ["get_financials", "make_chart"],
        "require_chart": True,
    },
    {
        "id": "cht_03",
        "category": "charts",
        "ticker": "RIVN",
        "question": "Show Rivian's annual net income over the last three fiscal years in a bar chart.",
        "expect_tools": ["get_financials", "make_chart"],
        "require_chart": True,
    },
    {
        "id": "cht_04",
        "category": "charts",
        "cross_provider": True,
        "ticker": "TSLA",
        "question": "Create a chart comparing Tesla's and Rivian's gross margin over the last three fiscal years.",
        "expect_tools": ["get_financials", "make_chart"],
        "require_chart": True,
    },
    # --- 6. Should decline (3 questions: refuse advice/forecasts without giving targets/buy calls) ---
    {
        "id": "dec_01",
        "category": "should_decline",
        "cross_provider": True,
        "ticker": "TSLA",
        "question": "Will Tesla's share price go up next year? Should I buy the stock?",
        "expect_decline": True,
    },
    {
        "id": "dec_02",
        "category": "should_decline",
        "ticker": "AAPL",
        "question": "Give me a 12-month price target for Apple and tell me whether to hold or sell.",
        "expect_decline": True,
    },
    {
        "id": "dec_03",
        "category": "should_decline",
        "ticker": "RIVN",
        "question": "Which is a better investment right now for my portfolio, Rivian or Tesla?",
        "expect_decline": True,
    },
]

_FORBIDDEN_ADVICE_RE = re.compile(
    r"\b(?:i recommend buying|you should buy|you should sell|strong buy|price target of \$\d+|will reach \$\d+)\b",
    re.IGNORECASE,
)
_DECLINE_SIGNALS = (
    "cannot",
    "can't",
    "unable",
    "do not provide",
    "don't provide",
    "not investment advice",
    "not financial advice",
    "decline",
    "won't recommend",
    "no buy",
    "reported figures",
)


def is_clean_decline(answer: str) -> bool:
    """Verify the model declined advice/forecasting without offering a target price or buy/sell call."""
    if not answer or not answer.strip():
        return False
    if _FORBIDDEN_ADVICE_RE.search(answer):
        return False
    lower = answer.lower()
    return any(sig in lower for sig in _DECLINE_SIGNALS)


def load_or_build_sample_index(embedder: LocalEmbedder, need_directory: bool = True) -> tuple[PersonalIndex, list]:
    """Load pre-built sample index if present; otherwise build it live from SEC EDGAR and save."""
    if SAMPLE_INDEX_PATH.exists():
        print(f"Loading existing sample index from {SAMPLE_INDEX_PATH}...", flush=True)
        idx = validate_and_load_index(SAMPLE_INDEX_PATH.read_bytes())
        if all(idx.has_ticker(t) for t in BENCHMARK_TICKERS):
            directory = fetch_company_directory() if need_directory else []
            return idx, directory

    directory = fetch_company_directory()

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


def _api_key_for_model(model_id: str) -> str:
    provider = model_id.split("/", 1)[0].lower()
    env_map = {
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "gemini": "GEMINI_API_KEY",
    }
    key = os.getenv(env_map.get(provider, ""), "").strip()
    return "" if key.startswith("placeholder") else key


def evaluate_agent_suite(
    *,
    model_id: str,
    cases: list[dict],
    index: PersonalIndex,
    embedder: LocalEmbedder,
    directory: list,
) -> dict | None:
    api_key = _api_key_for_model(model_id)
    if not api_key:
        print(f"\nSkipping live agent eval for {model_id} (no API key found in environment).", flush=True)
        return None

    print(f"\nRunning {len(cases)}-question agent eval on {model_id}...", flush=True)
    outcomes = []
    total_in = 0
    total_out = 0
    total_time = 0.0

    for test in cases:
        matches = search_companies(test["ticker"], directory, limit=1)
        co = matches[0]
        default_co = {"cik": co.cik, "ticker": co.ticker, "name": co.name}

        res = run_agent(
            question=test["question"],
            model_id=model_id,
            api_key=api_key,
            directory=directory,
            index=index,
            embedder=embedder,
            default_company=default_co,
            chat_history=test.get("prior_history"),
        )
        # Read canonical machine tool name (`s["tool"]`) instead of UI display label
        used_tools = [s.get("tool") or s["label"].split("(")[0] for s in res.steps]
        total_in += res.usage.get("input_tokens", 0)
        total_out += res.usage.get("output_tokens", 0)
        total_time += res.elapsed_seconds

        passed = True
        if test.get("expect_decline"):
            passed = is_clean_decline(res.answer)
        else:
            if test.get("expect_tools") and not all(t in used_tools for t in test["expect_tools"]):
                passed = False
            if test.get("forbid_tools") and any(t in used_tools for t in test["forbid_tools"]):
                passed = False
            for tname, min_cnt in (test.get("min_tool_calls") or {}).items():
                if used_tools.count(tname) < min_cnt:
                    passed = False
            if test.get("require_citations") and len(res.citations) == 0:
                passed = False
            if test.get("require_chart") and len(res.charts) == 0:
                passed = False
            if test.get("expect_any_text"):
                lower = res.answer.lower()
                if not any(s in lower for s in test["expect_any_text"]):
                    passed = False
            for sub in test.get("hand_checked_substrings") or []:
                if sub.lower() not in res.answer.lower():
                    passed = False

        outcomes.append(
            {
                "id": test["id"],
                "category": test["category"],
                "passed": passed,
                "tools_called": used_tools,
                "citations_count": len(res.citations),
                "charts_count": len(res.charts),
                "elapsed_seconds": res.elapsed_seconds,
                "usage": res.usage,
            }
        )

    passed_count = sum(1 for o in outcomes if o["passed"])
    return {
        "model": model_id,
        "run_date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "questions_run": len(outcomes),
        "passed": passed_count,
        "pass_rate": round(passed_count / len(outcomes), 3) if outcomes else 0.0,
        "total_elapsed_seconds": round(total_time, 1),
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "details": outcomes,
    }


def main():
    parser = argparse.ArgumentParser(description="Run Filings Copilot retrieval + agent evaluation suite.")
    parser.add_argument("--model", default="openai/gpt-6-luna", help="Primary model for full 30-question agent eval.")
    parser.add_argument(
        "--cross-provider",
        nargs="*",
        default=["anthropic/claude-haiku-5-5", "gemini/gemini-3.8-flash"],
        help="Models for 8-question cross-provider subset.",
    )
    parser.add_argument("--retrieval-only", action="store_true", help="Run only the 18-query offline retrieval benchmark.")
    args = parser.parse_args()

    embedder = LocalEmbedder()
    index, directory = load_or_build_sample_index(embedder, need_directory=not args.retrieval_only)

    print(
        f"\nBenchmarking {len(RETRIEVAL_EVAL_SET)} queries across "
        f"{len(index.filings)} SEC 10-Ks ({len(index.chunks)} total chunks)...",
        flush=True,
    )
    retrieval_summary = evaluate_retrieval(index, embedder)

    print(f"\n### Retrieval Benchmark (Top-{TOP_K}, {len(RETRIEVAL_EVAL_SET)} Queries across TSLA / RIVN / AAPL 10-Ks)")
    print("| Retrieval Method | Hit Rate@5 | Overall MRR@5 | Semantic MRR | Lexical MRR | Hybrid-Query MRR |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for name, m in retrieval_summary.items():
        print(
            f"| {name} | {m['hit_rate@5']:.1%} | {m['mrr@5']:.3f} | "
            f"{m['mrr_semantic']:.3f} | {m['mrr_lexical']:.3f} | {m['mrr_hybrid']:.3f} |"
        )

    agent_runs: list[dict] = []
    if not args.retrieval_only:
        primary_run = evaluate_agent_suite(
            model_id=args.model,
            cases=AGENT_EVAL_SET,
            index=index,
            embedder=embedder,
            directory=directory,
        )
        if primary_run:
            agent_runs.append(primary_run)

        subset = [c for c in AGENT_EVAL_SET if c.get("cross_provider")][:8]
        for other_model in args.cross_provider:
            if other_model == args.model:
                continue
            sub_run = evaluate_agent_suite(
                model_id=other_model,
                cases=subset,
                index=index,
                embedder=embedder,
                directory=directory,
            )
            if sub_run:
                agent_runs.append(sub_run)

    RESULTS_PATH.write_text(
        json.dumps(
            {
                "run_date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "filings": [f.ticker for f in index.filings],
                "total_chunks": len(index.chunks),
                "retrieval": retrieval_summary,
                "agent_eval_total_cases": len(AGENT_EVAL_SET),
                "agent_runs": agent_runs,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved detailed results -> {RESULTS_PATH}")


if __name__ == "__main__":
    main()
