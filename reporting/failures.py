"""Classify inference failures from new journal fields or historical trace evidence."""

from baselines.evidence import events

KINDS = ("inference_timeout", "inference_error", "reasoning_failure", "limit")


def failure_kind(result, path):
    """Legacy runs recorded the Python exception and HTTP response instead of a category."""
    reported = result.get("failure_kind")
    if result["status"] not in ("failed", "limit"):
        if reported is not None:
            raise ValueError("Successful result has a failure kind")
        return None
    if reported is not None:
        if reported not in KINDS:
            raise ValueError("Unknown failure kind")
        return reported
    if result["status"] == "limit":
        return "limit"
    last_response = None
    for event in events(path):
        if event["event"] == "response":
            last_response = event
    error = (result.get("error") or "").lower()
    if any(marker in error for marker in ("timeouterror", "timed out", "inference deadline")):
        return "inference_timeout"
    if last_response:
        if last_response.get("status") in (408, 504):
            return "inference_timeout"
        if last_response.get("error"):
            return "inference_error"
    return "reasoning_failure"


def annotate(row, result, path, settings):
    row["failure_kind"] = failure_kind(result, path)
    row["request_seconds"] = settings["request_seconds"]
    return row


def counts(rows):
    return {kind: sum(row.get("failure_kind") == kind for row in rows) for kind in KINDS}


def validate_counts(summary, rows):
    """Validate new summary categories while retaining compatibility with old runs."""
    totals = counts(rows)
    if (
        "timeout_failures" in summary
        and summary["timeout_failures"] != totals["inference_timeout"]
        or "failure_kinds" in summary
        and summary["failure_kinds"] != {kind: n for kind, n in totals.items() if n}
    ):
        raise ValueError("Failure summary disagrees with journal evidence")
