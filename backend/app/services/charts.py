"""Validated in-chat chart specification and deterministic ECharts builder (no Streamlit imports)."""

from __future__ import annotations

import math
import re

VALID_KINDS = ("bar", "line")
VALID_UNITS = ("usd_billions", "percent")
MIN_LABELS = 2
MAX_LABELS = 8
MAX_SERIES = 2

_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])(-?\$?\d{1,3}(?:,\d{3})*(?:\.\d+)?|-?\$?\d+(?:\.\d+)?)\s*(%|billion|million|thousand|B|M)?", re.IGNORECASE)


def _is_valid_number(val: object) -> bool:
    return (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(float(val))
    )


def extract_numbers_from_financials(payload: dict) -> list[float]:
    """Extract all reported financial numbers (raw USD, billions, millions, and percents)."""
    nums: list[float] = []
    for row in payload.get("annual", []) or []:
        for key in ("revenue_usd", "gross_profit_usd", "operating_income_usd", "net_income_usd"):
            v = row.get(key)
            if _is_valid_number(v):
                fv = float(v)
                nums.append(fv)
                nums.append(fv / 1e9)
                nums.append(fv / 1e6)
        gm = row.get("gross_margin_pct")
        if _is_valid_number(gm):
            nums.append(float(gm))

    for row in payload.get("recent_quarters", []) or []:
        for key in ("revenue", "net_income", "gross_profit", "operating_income"):
            v = row.get(key)
            if _is_valid_number(v):
                fv = float(v)
                nums.append(fv)
                nums.append(fv / 1e9)
                nums.append(fv / 1e6)
        gm = row.get("gross_margin")
        if _is_valid_number(gm):
            nums.append(float(gm) * 100.0)
            nums.append(float(gm))

    return nums


def extract_numbers_from_text(text: str) -> list[float]:
    """Extract signed numeric values mentioned in filing text passages."""
    nums: list[float] = []
    if not text:
        return nums
    for raw_num, suffix in _NUM_RE.findall(text):
        cleaned = raw_num.replace("$", "").replace(",", "")
        try:
            fv = float(cleaned)
        except ValueError:
            continue
        if not math.isfinite(fv):
            continue
        nums.append(fv)
        suf = (suffix or "").lower()
        if suf in ("million", "m"):
            nums.append(fv / 1000.0)  # allow expressing millions as billions
        elif suf == "thousand":
            nums.append(fv / 1_000_000.0)
    return nums


def _matches_allowed(value: float, allowed_numbers: list[float]) -> bool:
    """Return True if `value` matches an allowed number with the same sign within rounding tolerance."""
    for ref in allowed_numbers:
        if not _is_valid_number(ref):
            continue
        fref = float(ref)
        # Preserve sign strictly (a negative value cannot match a positive figure)
        if value < -1e-9 and fref > 1e-9:
            continue
        if value > 1e-9 and fref < -1e-9:
            continue
        tol = max(0.06, abs(fref) * 0.015)
        if abs(value - fref) <= tol:
            return True
    return False


def validate_chart_spec(
    spec: dict,
    allowed_numbers: list[float],
) -> tuple[bool, dict | None, str]:
    """
    Validate a structured chart request against strict schema rules AND against
    numbers returned earlier in the same turn. Missing values stay `None` (never `0`).
    """
    if not isinstance(spec, dict):
        return False, None, "Chart specification must be a JSON object."

    kind = str(spec.get("kind", "")).strip().lower()
    if kind not in VALID_KINDS:
        return False, None, f"Invalid chart kind '{kind}'. Must be 'bar' or 'line'."

    unit = str(spec.get("unit", "")).strip().lower()
    if unit not in VALID_UNITS:
        return False, None, f"Invalid chart unit '{unit}'. Must be 'usd_billions' or 'percent'."

    title = str(spec.get("title", "")).strip()
    if not title:
        return False, None, "Chart title must be a non-empty string."

    labels_raw = spec.get("labels")
    if not isinstance(labels_raw, list) or not (MIN_LABELS <= len(labels_raw) <= MAX_LABELS):
        return (
            False,
            None,
            f"Chart must have between {MIN_LABELS} and {MAX_LABELS} labels.",
        )
    labels = [str(lbl).strip() for lbl in labels_raw]
    if any(not lbl for lbl in labels):
        return False, None, "Every chart label must be a non-empty string."

    series_raw = spec.get("series")
    if not isinstance(series_raw, list) or not (1 <= len(series_raw) <= MAX_SERIES):
        return False, None, f"Chart must have 1 or {MAX_SERIES} data series."

    cleaned_series: list[dict] = []
    non_null_count = 0

    for idx, s in enumerate(series_raw):
        if not isinstance(s, dict):
            return False, None, f"Series #{idx + 1} must be an object with 'name' and 'values'."
        name = str(s.get("name", "")).strip()
        if not name:
            return False, None, f"Series #{idx + 1} is missing a non-empty 'name'."
        values_raw = s.get("values")
        if not isinstance(values_raw, list) or len(values_raw) != len(labels):
            return (
                False,
                None,
                f"Series '{name}' has {len(values_raw) if isinstance(values_raw, list) else 'invalid'} "
                f"values, but there are {len(labels)} labels. Lengths must match.",
            )

        cleaned_vals: list[float | None] = []
        for pos, val in enumerate(values_raw):
            if val is None:
                cleaned_vals.append(None)
                continue
            if not _is_valid_number(val):
                return (
                    False,
                    None,
                    f"Series '{name}' at '{labels[pos]}' has non-numeric value '{val}'. Use null for missing data.",
                )
            fv = round(float(val), 2)
            if not _matches_allowed(fv, allowed_numbers):
                return (
                    False,
                    None,
                    f"Value {fv} in series '{name}' at '{labels[pos]}' was not found in numbers "
                    "returned earlier in this turn. Fetch the figures with get_financials or calculate first.",
                )
            cleaned_vals.append(fv)
            non_null_count += 1

        cleaned_series.append({"name": name, "values": cleaned_vals})

    if non_null_count < 2:
        return False, None, "Chart must contain at least 2 numeric data points."

    validated = {
        "kind": kind,
        "title": title,
        "unit": unit,
        "labels": labels,
        "series": cleaned_series,
    }
    return True, validated, "ok"


def format_chart_value(val: float | None, unit: str) -> str:
    if val is None:
        return "Not reported"
    if unit == "usd_billions":
        return f"-${abs(val):.2f}B" if val < 0 else f"${val:.2f}B"
    return f"{val:.1f}%"


def chart_to_table_rows(spec: dict) -> list[dict]:
    """Convert a validated chart spec into plain rows for the 'View data' table."""
    rows: list[dict] = []
    unit = spec["unit"]
    for i, label in enumerate(spec["labels"]):
        row: dict[str, str] = {"Period": label}
        for s in spec["series"]:
            row[s["name"]] = format_chart_value(s["values"][i], unit)
        rows.append(row)
    return rows


def build_echarts_option(spec: dict) -> tuple[dict, str | None, str]:
    """
    Build a deterministic ECharts configuration from a validated chart spec.
    Returns (option_dict, zoom_note_or_none, accessible_alt_text).
    """
    kind = spec["kind"]
    title = spec["title"]
    unit = spec["unit"]
    labels = spec["labels"]
    series_list = spec["series"]

    all_nums = [v for s in series_list for v in s["values"] if v is not None]
    min_val = min(all_nums) if all_nums else 0.0
    max_val = max(all_nums) if all_nums else 0.0

    value_fmt = "${value}B" if unit == "usd_billions" else "{value}%"
    tooltip_fmt = "$%.2fB" if unit == "usd_billions" else "%.1f%%"
    label_fmt = "$%.2fB" if unit == "usd_billions" else "%.1f%%"

    zoom_note: str | None = None
    y_axis: dict = {
        "type": "value",
        "axisLabel": {"formatter": value_fmt},
    }

    if kind == "bar":
        # Bars always include zero cleanly (min=0 when all values >= 0; natural zero baseline when negative)
        if min_val >= 0:
            y_axis["min"] = 0
    else:
        # Line chart: zoom only when all positive values sit meaningfully above zero
        if min_val > 0 and max_val > 0 and (min_val / max_val) > 0.35:
            y_axis["scale"] = True
            zoom_note = "Note: vertical axis is zoomed to show movement and does not start at zero."
        elif min_val >= 0:
            y_axis["min"] = 0

    echarts_series: list[dict] = []
    single_series = len(series_list) == 1
    palette = ["#1D4ED8", "#64748B"]

    for s_idx, s in enumerate(series_list):
        if kind == "bar":
            if single_series:
                # Grey earlier bars, blue latest non-null bar
                last_non_null = max(
                    (i for i, v in enumerate(s["values"]) if v is not None),
                    default=-1,
                )
                data_items = []
                for i, v in enumerate(s["values"]):
                    if v is None:
                        data_items.append(None)
                    else:
                        color = "#1D4ED8" if i == last_non_null else "#94A3B8"
                        data_items.append({"value": v, "itemStyle": {"color": color}})
                echarts_series.append(
                    {
                        "name": s["name"],
                        "type": "bar",
                        "barMaxWidth": 44,
                        "data": data_items,
                        "label": {"show": True, "position": "top", "formatter": label_fmt},
                    }
                )
            else:
                echarts_series.append(
                    {
                        "name": s["name"],
                        "type": "bar",
                        "barMaxWidth": 34,
                        "data": s["values"],
                        "itemStyle": {"color": palette[s_idx % len(palette)]},
                    }
                )
        else:
            echarts_series.append(
                {
                    "name": s["name"],
                    "type": "line",
                    "smooth": False,
                    "connectNulls": False,
                    "symbolSize": 8,
                    "lineStyle": {"width": 2.5},
                    "itemStyle": {"color": palette[s_idx % len(palette)]},
                    "data": s["values"],
                }
            )

    option: dict = {
        "title": {
            "text": title,
            "left": "left",
            "textStyle": {"fontSize": 14, "fontWeight": 600},
        },
        "tooltip": {"trigger": "axis", "valueFormatter": tooltip_fmt},
        "grid": {
            "left": 58,
            "right": 20,
            "top": 56 if not single_series else 46,
            "bottom": 34,
        },
        "xAxis": {"type": "category", "data": labels},
        "yAxis": y_axis,
        "series": echarts_series,
    }
    if not single_series:
        option["legend"] = {"top": 24, "left": "left"}

    # Build concise screen-reader summary
    parts = []
    for s in series_list:
        vals_str = ", ".join(
            f"{lbl}: {format_chart_value(v, unit)}" for lbl, v in zip(labels, s["values"])
        )
        parts.append(f"{s['name']} ({vals_str})")
    alt_text = f"{title} ({kind} chart). " + "; ".join(parts)

    return option, zoom_note, alt_text
