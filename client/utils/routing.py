"""Pure URL query-parameter routing helpers for CliniSight state persistence."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

NAV_SECTIONS = ("Overview", "Ask questions", "Diet and lifestyle", "Doctor visit")
DEFAULT_SECTION = "Overview"
EXPIRED_REPORT_NOTICE = "This report is no longer available"


def extract_param_value(params: Mapping[str, Any], key: str) -> Optional[str]:
    """Extract a single string value from query params (handling str or list)."""
    if not params or key not in params:
        return None
    raw = params.get(key)
    if isinstance(raw, (list, tuple)):
        raw = raw[0] if raw else None
    if raw is None:
        return None
    val = str(raw).strip()
    return val or None


def normalize_section(section: Optional[str]) -> str:
    """Return a valid navigation section name, defaulting to Overview."""
    if not section:
        return DEFAULT_SECTION
    cleaned = str(section).strip()
    for candidate in NAV_SECTIONS:
        if cleaned == candidate:
            return candidate
    return DEFAULT_SECTION


def resolve_route_from_state(
    query_params: Mapping[str, Any],
    has_session_report: bool,
    fetched_state: Optional[Dict[str, Any]] = None,
    fetch_ok: bool = False,
    not_found: bool = False,
) -> Dict[str, Any]:
    """
    Determine initial route and query-param cleanup action from URL params and backend state.

    Returns a dict with:
      - action: "session" | "empty" | "expired_clear" | "error" | "verify" | "dashboard"
      - report_id: Optional[str]
      - section: Optional[str]
      - notice: Optional[str]
    """
    requested_section = normalize_section(extract_param_value(query_params, "section"))
    if has_session_report:
        return {
            "action": "session",
            "report_id": extract_param_value(query_params, "report"),
            "section": requested_section,
            "notice": None,
        }

    report_id = extract_param_value(query_params, "report")
    if not report_id:
        return {
            "action": "empty",
            "report_id": None,
            "section": None,
            "notice": None,
        }

    if not fetch_ok or not fetched_state:
        if not_found:
            return {
                "action": "expired_clear",
                "report_id": None,
                "section": None,
                "notice": EXPIRED_REPORT_NOTICE,
            }
        return {
            "action": "error",
            "report_id": report_id,
            "section": None,
            "notice": None,
        }

    status = str(fetched_state.get("status") or "").strip().lower()
    verified = bool(fetched_state.get("verified_by_user", False))

    if status in {"pending_verification", "incomplete"} or not verified:
        return {
            "action": "verify",
            "report_id": report_id,
            "section": None,
            "notice": None,
        }

    return {
        "action": "dashboard",
        "report_id": report_id,
        "section": requested_section,
        "notice": None,
    }
