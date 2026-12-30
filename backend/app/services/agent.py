import ast
import json
import operator
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from anthropic import Anthropic
from google import genai
from google.genai import types
from openai import OpenAI

from app.services.embeddings import LocalEmbedder
from app.services.financials import (
    fetch_company_financials,
    format_currency,
    format_percent,
)
from app.services.llm import parse_model_id
from app.services.personal_index import (
    PersonalIndex,
    hybrid_search_index,
    index_company_filing,
)
from app.services.sec import (
    CompanyRecord,
    fetch_company_profile,
    search_companies,
)

AGENT_SYSTEM_PROMPT = """You are Filings Copilot, a precise financial research assistant analyzing official US SEC filings.

Core principles:
1. NUMBERS COME FROM STRUCTURED DATA: Always call `get_financials` for revenue, gross profit, gross margin, operating income, and net income. Never guess or rely on memory.
2. EXACT MATH: Call `calculate` whenever computing growth rates, percentage-point margin changes, ratios, or differences between years or companies.
3. EXPLANATIONS COME FROM FILING TEXT: Call `search_filing` when the user asks *why* something changed, about business drivers, segments, risks, or strategy. You do NOT need `search_filing` if the question is purely about reported revenue/margin numbers.
4. TWO-COMPANY COMPARISONS: You may call `get_financials` and `search_filing` for multiple tickers (e.g., TSLA and RIVN) and present a clear Markdown comparison table.
5. CITATIONS:
   - Cite EVERY factual claim (both structured numbers from `get_financials` AND filing passages from `search_filing`) inline using the exact bracketed `source_number` returned by the tools, e.g. [1] or [1][2].
   - Never invent a citation number that was not returned by a tool in this turn.
   - For structured numbers from `get_financials`, always state the fiscal period and end date (e.g., FY2025, ended 2025-12-31).
   - If a figure is `Not reported`, state that clearly—never invent numbers.
6. GUARDRAILS:
   - Decline requests to predict future share prices or give buy/sell/hold investment advice. Explain briefly that you can show reported figures, growth, margins, and disclosed risks instead.
   - Keep answers concise, well-structured, and checkable."""

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_SAFE_FUNCS = {"abs": abs, "round": round, "min": min, "max": max}
def safe_calculate(expression: str) -> float:
    """Safely evaluate basic arithmetic expressions via Python's AST (no code execution)."""
    tree = ast.parse(expression.strip(), mode="eval")
    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("Exponent too large.")
            return float(_BIN_OPS[type(node.op)](left, right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return float(_UNARY_OPS[type(node.op)](_eval(node.operand)))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
            args = [_eval(a) for a in node.args]
            return float(_SAFE_FUNCS[node.func.id](*args))
        raise ValueError(f"Unsupported expression element: {ast.dump(node)}")

    return _eval(tree)
TOOL_DEFS = [
    {
        "name": "get_financials",
        "description": (
            "Fetch exact structured annual (last 5 FYs) and recent quarterly financial figures "
            "(revenue, gross profit, gross margin, operating income, net income) directly from "
            "SEC EDGAR XBRL data for any US 10-K/10-Q company by ticker or company name."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "company": {
                    "type": "string",
                    "description": "US stock ticker or company name, e.g. 'TSLA', 'RIVN', 'AAPL', 'NVIDIA'.",
                }
            },
            "required": ["company"],
        },
    },
    {
        "name": "calculate",
        "description": (
            "Perform exact arithmetic calculations (growth %, margin point deltas, ratios, differences). "
            "Example: '((94.83 - 97.69) / 97.69) * 100'."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "Arithmetic expression using numbers, +, -, *, /, **, abs(), round().",
                },
                "label": {
                    "type": "string",
                    "description": "Short label describing what is being calculated, e.g. 'FY2025 revenue YoY %'.",
                },
            },
            "required": ["expression"],
        },
    },
    {
        "name": "search_filing",
        "description": (
            "Search a US company's official 10-K filing text using hybrid search (dense vectors + BM25 + RRF) "
            "to find management explanations, margin drivers, business segments, or risk factors. "
            "Automatically downloads and indexes the company's latest 10-K into the user's personal index if needed."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "company": {
                    "type": "string",
                    "description": "US stock ticker or company name, e.g. 'TSLA' or 'RIVN'.",
                },
                "query": {
                    "type": "string",
                    "description": "Focused search query describing the topic to find in the 10-K filing.",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Number of passages to retrieve (default 5, max 8).",
                },
            },
            "required": ["company", "query"],
        },
    },
]
@dataclass
class AgentStep:
    label: str
    detail: str
@dataclass
class AgentResult:
    answer: str
    citations: list[dict] = field(default_factory=list)
    steps: list[dict] = field(default_factory=list)
    elapsed_seconds: float = 0.0
    indexed_new_filing: bool = False
class ToolExecutor:
    """Executes agent tool calls against live SEC XBRL data, safe math, and the user's PersonalIndex."""
    def __init__(
        self,
        *,
        directory: list[CompanyRecord],
        index: PersonalIndex,
        embedder: LocalEmbedder,
        default_company: dict,
        on_step: Callable[[str, str], None] | None = None,
    ) -> None:
        self.directory = directory
        self.index = index
        self.embedder = embedder
        self.default_company = default_company
        self.on_step = on_step
        self.citations: list[dict] = []
        self.steps: list[dict] = []
        self.indexed_new_filing = False
        self._profile_cache: dict[str, object] = {}
        
    def _record_step(self, label: str, detail: str) -> None:
        self.steps.append({"label": label, "detail": detail})
        if self.on_step:
            self.on_step(label, detail)

    def _resolve_company(self, query: str) -> CompanyRecord:
        q = (query or "").strip()
        if not q:
            return CompanyRecord(
                cik=self.default_company["cik"],
                ticker=self.default_company["ticker"],
                name=self.default_company["name"],
            )
        matches = search_companies(q, self.directory, limit=1)
        if not matches:
            raise ValueError(f"Could not find a US SEC issuer matching '{query}'.")
        return matches[0]

    def _get_profile(self, rec: CompanyRecord):
        if rec.cik not in self._profile_cache:
            self._profile_cache[rec.cik] = fetch_company_profile(rec.cik, rec.ticker, rec.name)
        return self._profile_cache[rec.cik]

    def execute(self, name: str, args: dict) -> str:
        try:
            if name == "get_financials":
                return self._tool_get_financials(args.get("company", ""))
            if name == "calculate":
                return self._tool_calculate(args.get("expression", ""), args.get("label", ""))
            if name == "search_filing":
                return self._tool_search_filing(
                    args.get("company", ""),
                    args.get("query", ""),
                    int(args.get("top_k", 5) or 5),
                )
            return json.dumps({"error": f"Unknown tool: {name}"})
        except Exception as exc:
            self._record_step(f"{name} (error)", str(exc))
            return json.dumps({"error": str(exc)})

    def _tool_get_financials(self, company: str) -> str:
        rec = self._resolve_company(company)
        profile = self._get_profile(rec)
        if profile.status != "ok":
            self._record_step(f"get_financials({rec.ticker})", profile.status_message)
            return json.dumps({"ticker": rec.ticker, "error": profile.status_message})

        fin = fetch_company_financials(rec.cik, years=5)
        annual_rows = [
            {
                "fiscal_year": f"FY{a.fiscal_year}",
                "period_end": a.period_end,
                "revenue_usd": a.revenue,
                "revenue_formatted": format_currency(a.revenue),
                "gross_profit_usd": a.gross_profit,
                "gross_margin_pct": round(a.gross_margin * 100, 2) if a.gross_margin is not None else None,
                "gross_margin_formatted": format_percent(a.gross_margin),
                "operating_income_usd": a.operating_income,
                "operating_income_formatted": format_currency(a.operating_income),
                "net_income_usd": a.net_income,
                "net_income_formatted": format_currency(a.net_income),
            }
            for a in fin.annual
        ]
        latest = annual_rows[-1] if annual_rows else {}
        summary = (
            f"Loaded {len(annual_rows)} annual periods from SEC XBRL for **{rec.ticker}** ({profile.name}). "
            f"Latest ({latest.get('fiscal_year', 'N/A')}, ended {latest.get('period_end', 'N/A')}): "
            f"Revenue {latest.get('revenue_formatted', 'N/A')}, "
            f"Gross margin {latest.get('gross_margin_formatted', 'N/A')}, "
            f"Net income {latest.get('net_income_formatted', 'N/A')}."
        )
        source_num = len(self.citations) + 1
        latest_fy_int = fin.annual[-1].fiscal_year if fin.annual else 0
        latest_end = fin.annual[-1].period_end if fin.annual else ""
        self.citations.append(
            {
                "source_number": source_num,
                "chunk_id": f"{rec.ticker}_xbrl_{latest_end}",
                "ticker": rec.ticker,
                "company_name": profile.name,
                "filing_type": "10-K (XBRL)",
                "fiscal_year": latest_fy_int,
                "report_date": latest_end,
                "section": "SEC XBRL Company Facts",
                "url": profile.latest_10k["url"] if profile.latest_10k else "",
                "snippet": summary.replace("**", ""),
                "rrf_score": None,
                "vector_rank": None,
                "bm25_rank": None,
            }
        )
        self._record_step(f"get_financials({rec.ticker})", summary)
        return json.dumps(
            {
                "source_number": source_num,
                "ticker": rec.ticker,
                "company_name": profile.name,
                "cik": rec.cik,
                "latest_10k_url": profile.latest_10k["url"] if profile.latest_10k else None,
                "annual": annual_rows,
                "recent_quarters": fin.quarterly[-4:],
            }
        )

    def _tool_calculate(self, expression: str, label: str) -> str:
        result = safe_calculate(expression)
        rounded = round(result, 4)
        step_title = f"calculate({label or expression})"
        self._record_step(step_title, f"`{expression}` = **{rounded}**")
        return json.dumps({"label": label, "expression": expression, "result": rounded})

    def _tool_search_filing(self, company: str, query: str, top_k: int) -> str:
        top_k = max(1, min(top_k, 8))
        rec = self._resolve_company(company)
        profile = self._get_profile(rec)
        if profile.status != "ok" or not profile.latest_10k:
            self._record_step(f"search_filing({rec.ticker})", profile.status_message)
            return json.dumps({"ticker": rec.ticker, "error": profile.status_message})

        # On-demand indexing if this company's 10-K isn't in the user's personal index yet
        if not self.index.has_filing(profile.cik, profile.latest_10k["accession_number"]):
            filing, added = index_company_filing(self.index, profile, self.embedder)
            if added:
                self.indexed_new_filing = True
                self._record_step(
                    f"index_filing({rec.ticker})",
                    f"Downloaded & embedded {rec.ticker} {filing.form} FY{filing.fiscal_year} "
                    f"({filing.chunk_count} chunks) into your personal index.",
                )

        hits = hybrid_search_index(
            self.index,
            query,
            self.embedder,
            top_k=top_k,
            ticker=rec.ticker,
        )
        if not hits:
            self._record_step(f"search_filing({rec.ticker}, \"{query[:40]}\")", "No matching passages found.")
            return json.dumps({"ticker": rec.ticker, "passages": []})

        passages = []
        for hit in hits:
            c = hit.chunk
            source_num = len(self.citations) + 1
            self.citations.append(
                {
                    "source_number": source_num,
                    "chunk_id": c.chunk_id,
                    "ticker": c.ticker,
                    "company_name": c.company_name,
                    "filing_type": c.form,
                    "fiscal_year": c.fiscal_year,
                    "report_date": c.report_date,
                    "section": c.section,
                    "url": c.url,
                    "snippet": c.content,
                    "rrf_score": round(hit.rrf_score, 5),
                    "vector_rank": hit.vector_rank,
                    "bm25_rank": hit.bm25_rank,
                }
            )
            passages.append(
                {
                    "source_number": source_num,
                    "ticker": c.ticker,
                    "filing": f"{c.form} FY{c.fiscal_year} (ended {c.report_date})",
                    "section": c.section,
                    "text": c.content,
                }
            )

        sections = ", ".join(dict.fromkeys(p["section"] for p in passages[:3]))
        self._record_step(
            f"search_filing({rec.ticker}, \"{query[:45]}\")",
            f"Found {len(passages)} passages via hybrid search (sections: {sections}).",
        )
        return json.dumps({"ticker": rec.ticker, "passages": passages})


# --- Provider-Specific Tool-Calling Loops ---
def _build_context_note(default_company: dict) -> str:
    return (
        f"Active company currently selected in the UI: "
        f"{default_company['name']} (ticker: {default_company['ticker']}, CIK: {default_company['cik']}). "
        "If the user says 'this company', 'last year', or doesn't name another company, assume this company."
    )


def _run_openai_loop(
    model_name: str,
    api_key: str,
    question: str,
    history: list[dict],
    default_company: dict,
    executor: ToolExecutor,
    max_steps: int,
) -> str:
    client = OpenAI(api_key=api_key)
    instructions = AGENT_SYSTEM_PROMPT + "\n\n" + _build_context_note(default_company)
    tools = [
        {
            "type": "function",
            "name": t["name"],
            "description": t["description"],
            "parameters": t["parameters"],
        }
        for t in TOOL_DEFS
    ]

    input_items: list = []
    for msg in history[-6:]:
        if msg.get("role") in ("user", "assistant") and msg.get("content"):
            input_items.append({"role": msg["role"], "content": msg["content"]})
    input_items.append({"role": "user", "content": question})

    for _ in range(max_steps):
        resp = client.responses.create(
            model=model_name,
            instructions=instructions,
            input=input_items,
            tools=tools,
        )
        fn_calls = [item for item in resp.output if getattr(item, "type", "") == "function_call"]

        if not fn_calls:
            return resp.output_text or ""

        # Pass the model's full output (including any private reasoning items) back unchanged
        input_items.extend(resp.output)

        for fc in fn_calls:
            args = json.loads(fc.arguments or "{}")
            tool_out = executor.execute(fc.name, args)
            input_items.append(
                {
                    "type": "function_call_output",
                    "call_id": fc.call_id,
                    "output": tool_out,
                }
            )

    # Final synthesis pass if max_steps reached
    resp = client.responses.create(
        model=model_name,
        instructions=instructions,
        input=input_items,
        tools=tools,
        tool_choice="none",
    )
    return resp.output_text or ""


def _run_anthropic_loop(
    model_name: str,
    api_key: str,
    question: str,
    history: list[dict],
    default_company: dict,
    executor: ToolExecutor,
    max_steps: int,
) -> str:
    client = Anthropic(api_key=api_key)
    tools = [
        {
            "name": t["name"],
            "description": t["description"],
            "input_schema": t["parameters"],
        }
        for t in TOOL_DEFS
    ]
    system = AGENT_SYSTEM_PROMPT + "\n\n" + _build_context_note(default_company)
    messages: list[dict] = []
    for msg in history[-6:]:
        if msg.get("role") in ("user", "assistant") and msg.get("content"):
            messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": question})

    for _ in range(max_steps):
        resp = client.messages.create(
            model=model_name,
            max_tokens=16000,
            system=system,
            tools=tools,
            messages=messages,
        )
        tool_uses = [b for b in resp.content if getattr(b, "type", "") == "tool_use"]
        if not tool_uses:
            text_blocks = [b.text for b in resp.content if getattr(b, "type", "") == "text"]
            return "\n".join(text_blocks)

        messages.append({"role": "assistant", "content": resp.content})
        tool_results = []
        for tu in tool_uses:
            tool_out = executor.execute(tu.name, dict(tu.input or {}))
            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": tu.id,
                    "content": tool_out,
                }
            )
        messages.append({"role": "user", "content": tool_results})

    resp = client.messages.create(
        model=model_name,
        max_tokens=16000,
        system=system,
        tools=tools,
        tool_choice={"type": "none"},
        messages=messages,
    )
    return "\n".join(b.text for b in resp.content if getattr(b, "type", "") == "text")


def _gemini_tool_declarations() -> list[types.FunctionDeclaration]:
    decls = []
    for t in TOOL_DEFS:
        props = {}
        for pname, pspec in t["parameters"]["properties"].items():
            ptype = types.Type.INTEGER if pspec["type"] == "integer" else types.Type.STRING
            props[pname] = types.Schema(type=ptype, description=pspec.get("description", ""))
        decls.append(
            types.FunctionDeclaration(
                name=t["name"],
                description=t["description"],
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties=props,
                    required=t["parameters"].get("required", []),
                ),
            )
        )
    return decls


def _run_gemini_loop(
    model_name: str,
    api_key: str,
    question: str,
    history: list[dict],
    default_company: dict,
    executor: ToolExecutor,
    max_steps: int,
) -> str:
    client = genai.Client(api_key=api_key)
    config = types.GenerateContentConfig(
        system_instruction=AGENT_SYSTEM_PROMPT + "\n\n" + _build_context_note(default_company),
        tools=[types.Tool(function_declarations=_gemini_tool_declarations())],
    )
    contents: list[types.Content] = []
    for msg in history[-6:]:
        if msg.get("role") in ("user", "assistant") and msg.get("content"):
            role = "model" if msg["role"] == "assistant" else "user"
            contents.append(types.Content(role=role, parts=[types.Part.from_text(text=msg["content"])]))
    contents.append(types.Content(role="user", parts=[types.Part.from_text(text=question)]))

    for _ in range(max_steps):
        resp = client.models.generate_content(model=model_name, contents=contents, config=config)
        fn_calls = resp.function_calls or []
        if not fn_calls:
            return resp.text or ""

        if resp.candidates and resp.candidates[0].content:
            contents.append(resp.candidates[0].content)

        response_parts = []
        for fc in fn_calls:
            tool_out = executor.execute(fc.name, dict(fc.args or {}))
            response_parts.append(
                types.Part.from_function_response(
                    name=fc.name,
                    response={"result": tool_out},
                )
            )
        contents.append(types.Content(role="user", parts=response_parts))

    final_config = types.GenerateContentConfig(
        system_instruction=AGENT_SYSTEM_PROMPT + "\n\n" + _build_context_note(default_company),
        tools=[types.Tool(function_declarations=_gemini_tool_declarations())],
        tool_config=types.ToolConfig(
            function_calling_config=types.FunctionCallingConfig(
                mode=types.FunctionCallingConfigMode.NONE
            )
        ),
    )
    resp = client.models.generate_content(model=model_name, contents=contents, config=final_config)
    return resp.text or ""


_CITATION_RE = re.compile(r"\[(\d+)\]")
EMPTY_ANSWER_FALLBACK = (
    "I reached the tool-step limit without producing a final answer. "
    "Please try rephrasing or asking a more focused question."
)


def verify_and_filter_citations(
    answer: str,
    all_citations: list[dict],
) -> tuple[str, list[dict]]:
    """
    Strip non-existent citation numbers (e.g. [99]) from `answer` and return ONLY
    the source objects actually cited in the cleaned answer.
    """
    valid_by_num = {int(c["source_number"]): c for c in all_citations}
    cited_order: list[int] = []

    def _check_match(match: re.Match) -> str:
        num = int(match.group(1))
        if num in valid_by_num:
            if num not in cited_order:
                cited_order.append(num)
            return match.group(0)
        return ""

    cleaned = _CITATION_RE.sub(_check_match, answer)
    # Collapse any stray double spaces left behind when stripping an invalid [99]
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r" +([.,;:])", r"\1", cleaned).strip()

    cited_sources = [valid_by_num[n] for n in cited_order]
    return cleaned, cited_sources


def run_agent(
    *,
    question: str,
    model_id: str,
    api_key: str,
    directory: list[CompanyRecord],
    index: PersonalIndex,
    embedder: LocalEmbedder,
    default_company: dict,
    chat_history: list[dict] | None = None,
    on_step: Callable[[str, str], None] | None = None,
    max_steps: int = 6,
) -> AgentResult:
    """Run the multi-step tool-calling agent loop and return answer + citations + tool trace."""
    t0 = time.monotonic()
    provider, model_name = parse_model_id(model_id)
    executor = ToolExecutor(
        directory=directory,
        index=index,
        embedder=embedder,
        default_company=default_company,
        on_step=on_step,
    )
    history = chat_history or []

    if provider == "openai":
        answer = _run_openai_loop(model_name, api_key, question, history, default_company, executor, max_steps)
    elif provider == "anthropic":
        answer = _run_anthropic_loop(model_name, api_key, question, history, default_company, executor, max_steps)
    elif provider == "gemini":
        answer = _run_gemini_loop(model_name, api_key, question, history, default_company, executor, max_steps)
    else:
        raise ValueError(f"Unsupported provider '{provider}'. Use openai, anthropic, or gemini.")

    if not answer or not answer.strip():
        answer = EMPTY_ANSWER_FALLBACK
        verified_citations = []
    else:
        answer, verified_citations = verify_and_filter_citations(answer, executor.citations)

    return AgentResult(
        answer=answer,
        citations=verified_citations,
        steps=executor.steps,
        elapsed_seconds=round(time.monotonic() - t0, 1),
        indexed_new_filing=executor.indexed_new_filing,
    )
