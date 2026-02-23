"""GPT lookup agent for changelog scraping via OpenAI Responses API."""

from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse
from urllib.request import Request, urlopen
from urllib.error import HTTPError

from pipeline.config import UpdateDetectionGptLookupConfig

_OPENAI_URL = "https://api.openai.com/v1/responses"
_OPENAI_TIMEOUT_SEC = 30


def _parse_iso_date_or_datetime(value: Any) -> Optional[dt.date]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        return dt.datetime.fromisoformat(text).date()
    except ValueError:
        try:
            return dt.date.fromisoformat(text)
        except ValueError:
            return None


def _load_env_file(env_path: Path) -> None:
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        raw = line.strip()
        if not raw or raw.startswith("#") or "=" not in raw:
            continue
        key, value = raw.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _get_openai_api_key() -> Optional[str]:
    env_path = Path(__file__).resolve().parents[1] / ".env"
    _load_env_file(env_path)
    return os.environ.get("OPENAI_API_KEY")


def _trusted_domains(sources: List[str]) -> List[str]:
    domains: List[str] = []
    for src in sources:
        if not src:
            continue
        parsed = urlparse(src if "://" in src else f"https://{src}")
        if parsed.netloc:
            domains.append(parsed.netloc)
    return domains


def _build_agent_prompts(task: Dict[str, Any]) -> Tuple[str, str]:
    system = (
        "You are a changelog analyst. You MUST only use the provided trusted_sources and the web_search tool "
        "with domain filters. Find changelog entries within ±window_days of reference_date. "
        "The window bounds are provided as window_start and window_end (inclusive). "
        "You MUST only cite entries between window_start and window_end. "
        "You MUST extract the exact date for every candidate entry and compare it to window_start and window_end (inclusive). "
        "Return STATUS: FOUND only if at least one entry date is within the window. "
        "If an entry date is outside the window, you MUST say it is outside and it cannot count toward FOUND. "
        "If the date is missing or ambiguous, return STATUS: UNCERTAIN. "
        "You MUST check relevant subpages for specific models/firmware when they exist, not just top-level pages. "
        "You MUST check every URL listed in trusted_sources and include every one of them in the SOURCES line, "
        "even if no relevant entries are found on a page. "
        "Return ONLY plain text in this exact format:\n"
        "First line: STATUS: FOUND|NOT_FOUND|UNCERTAIN\n"
        "Then 2-6 short lines summarizing evidence.\n"
        "Final line: SOURCES: <comma-separated URLs>\n"
        "Do not include JSON, markdown, or extra text."
    )
    user_payload = {
        "device_type": task.get("device_type"),
        "reference_date": task.get("reference_date"),
        "reference_source": task.get("reference_source"),
        "window_days": task.get("window_days"),
        "window_start": task.get("window_start"),
        "window_end": task.get("window_end"),
        "trusted_sources": task.get("trusted_sources", []),
        "threshold_ratio": task.get("threshold_ratio"),
        "window_rounds": task.get("window_rounds"),
        "window_avg_ratio": task.get("window_avg_ratio"),
        "window_ratios": task.get("window_ratios", []),
        "update_date_counts": task.get("update_date_counts", {}),
    }
    return system, json.dumps(user_payload, ensure_ascii=True)


def _call_openai_agent(model: str, system: str, user: str, allowed_domains: List[str]) -> Dict[str, Any]:
    api_key = _get_openai_api_key()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is missing; set it in tools/fl_pipeline/.env")
    payload: Dict[str, Any] = {
        "model": model,
        "instructions": system,
        "input": user,
        "temperature": 0.0,
        "tools": [
            {
                "type": "web_search",
                "filters": {"allowed_domains": allowed_domains} if allowed_domains else {},
            }
        ],
        "include": ["web_search_call.action.sources"],
    }
    req = Request(
        _OPENAI_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urlopen(req, timeout=_OPENAI_TIMEOUT_SEC) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except HTTPError as exc:
        try:
            detail = exc.read().decode("utf-8")
        except Exception:
            detail = str(exc)
        raise RuntimeError(f"OpenAI Responses API error: {detail}") from exc


def _extract_output_text(resp: Dict[str, Any]) -> Optional[str]:
    for item in resp.get("output", []):
        if item.get("type") != "message":
            continue
        for content in item.get("content", []):
            if content.get("type") in ("output_text", "text") and content.get("text"):
                return content.get("text")
    return None


def _normalize_assessment_text(output_text: Optional[str], sources_used: List[str]) -> str:
    text = (output_text or "").strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        src_line = "SOURCES: " + ", ".join(sources_used) if sources_used else "SOURCES:"
        return "\n".join(["STATUS: UNCERTAIN", "No response text.", src_line])
    if not lines[0].upper().startswith("STATUS:"):
        lines.insert(0, "STATUS: UNCERTAIN")
    else:
        status = lines[0].split(":", 1)[1].strip().upper()
        if status not in ("FOUND", "NOT_FOUND", "UNCERTAIN"):
            lines[0] = "STATUS: UNCERTAIN"
    if not any(line.upper().startswith("SOURCES:") for line in lines):
        src_line = "SOURCES: " + ", ".join(sources_used) if sources_used else "SOURCES:"
        lines.append(src_line)
    return "\n".join(lines)


def _status_from_assessment(text: str) -> str:
    if not text:
        return "uncertain"
    first = text.strip().splitlines()[0].strip()
    if not first.upper().startswith("STATUS:"):
        return "uncertain"
    status = first.split(":", 1)[1].strip().upper()
    if status == "FOUND":
        return "found"
    if status == "NOT_FOUND":
        return "not_found"
    return "uncertain"


def _extract_citations(resp: Dict[str, Any]) -> List[Dict[str, Any]]:
    citations: List[Dict[str, Any]] = []
    for item in resp.get("output", []):
        if item.get("type") != "message":
            continue
        for content in item.get("content", []):
            for annotation in content.get("annotations", []) or []:
                if annotation.get("type") == "url_citation":
                    citations.append(annotation)
    return citations


def _extract_search_sources(resp: Dict[str, Any]) -> List[Dict[str, Any]]:
    sources: List[Dict[str, Any]] = []
    for item in resp.get("output", []):
        if item.get("type") != "web_search_call":
            continue
        action = item.get("action", {})
        for source in action.get("sources", []) or []:
            sources.append(source)
    return sources


def run_gpt_lookup(
    tasks: List[Dict[str, Any]],
    cfg: UpdateDetectionGptLookupConfig,
    log_result,
    logger,
) -> None:
    for task in tasks:
        device_type = task.get("device_type", "unknown")
        sources = task.get("trusted_sources") or cfg.trusted_sources.get(device_type, [])
        trigger_ts = task.get("trigger_ts_min")
        update_date_raw = task.get("update_date")
        reference_date = None
        reference_source = "trigger_ts"
        if update_date_raw:
            reference_date = _parse_iso_date_or_datetime(update_date_raw)
            if reference_date is not None:
                reference_source = "update_date"
        if reference_date is None and trigger_ts:
            try:
                reference_date = dt.datetime.fromisoformat(trigger_ts).date()
            except ValueError:
                reference_date = None
        if reference_date is None:
            reference_date = dt.date.today()
            reference_source = "fallback_today"

        task["reference_date"] = reference_date.isoformat()
        task["reference_source"] = reference_source
        task["window_days"] = cfg.window_days
        task["trusted_sources"] = sources
        window_delta = dt.timedelta(days=cfg.window_days)
        task["window_start"] = (reference_date - window_delta).isoformat()
        task["window_end"] = (reference_date + window_delta).isoformat()

        if not sources:
            payload = {
                "device_type": device_type,
                "trigger_ts_min": trigger_ts,
                "trigger_ts_max": task.get("trigger_ts_max"),
                "update_date": update_date_raw,
                "reference_date": reference_date.isoformat(),
                "reference_source": reference_source,
                "window_days": cfg.window_days,
                "lookup_status": "no_sources",
                "assessment": "No trusted sources configured; lookup skipped.",
                "confidence": "low",
                "changelog_matches": [],
                "sources_used": [],
                "citations": [],
            }
            log_result(payload)
            continue

        try:
            system, user = _build_agent_prompts(task)
            allowed_domains = _trusted_domains(sources)
            resp = _call_openai_agent("gpt-4.1", system, user, allowed_domains)
            output_text = _extract_output_text(resp)
            citations = _extract_citations(resp)
            search_sources = _extract_search_sources(resp)
            sources_used = [src.get("url") for src in search_sources if src.get("url")]
            if not sources_used:
                sources_used = sources
            assessment = _normalize_assessment_text(output_text, sources_used)
            lookup_status = _status_from_assessment(assessment)
            confidence = "low"
            payload = {
                "device_type": device_type,
                "trigger_ts_min": trigger_ts,
                "trigger_ts_max": task.get("trigger_ts_max"),
                "update_date": update_date_raw,
                "reference_date": reference_date.isoformat(),
                "reference_source": reference_source,
                "window_days": cfg.window_days,
                "lookup_status": lookup_status,
                "assessment": assessment,
                "confidence": confidence,
                "changelog_matches": [],
                "sources_used": sources_used,
                "citations": citations,
                "web_search_sources": search_sources,
                "response_id": resp.get("id"),
            }
            log_result(payload)
        except Exception as exc:
            logger.exception("GPT lookup failed for %s", device_type)
            sources_used = sources
            assessment = _normalize_assessment_text(
                f"STATUS: UNCERTAIN\nGPT lookup failed: {exc}\nSOURCES:", sources_used
            )
            payload = {
                "device_type": device_type,
                "trigger_ts_min": trigger_ts,
                "trigger_ts_max": task.get("trigger_ts_max"),
                "update_date": update_date_raw,
                "reference_date": reference_date.isoformat(),
                "reference_source": reference_source,
                "window_days": cfg.window_days,
                "lookup_status": "uncertain",
                "assessment": assessment,
                "confidence": "low",
                "changelog_matches": [],
                "sources_used": sources_used,
                "citations": [],
            }
            log_result(payload)
