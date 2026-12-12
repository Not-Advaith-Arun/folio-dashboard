"""Opt-in order-attempt verification over the immutable replay archive."""

from copy import deepcopy

from research import replay_evidence
from research.replay_attempts import validate_attempt_lineage

CAPTURE_VERSION = "rebalance-attempt-capture-1"
FIELD = "orderAttemptEvidence"


def _verify(record, decisions, calendar):
    replay = record.get("replay") or {}
    evidence = replay.get(FIELD)
    if record.get("missing") or any(type(replay.get(key)) is not list
                                    for key in ("curve", "orders", "unfilledTargets")):
        raise ValueError("Complete replay details required for order attempt evidence")
    fields = {"version", "sessions", "decisions", "attempts", "fills", "shortfalls"}
    if type(evidence) is not dict or set(evidence) != fields or evidence["version"] != CAPTURE_VERSION:
        raise ValueError("Missing or unsupported order attempt evidence")
    for key, value in (("decisionsSha256", decisions), ("calendarSha256", calendar)):
        if replay_evidence.digest(value) != record[key]:
            raise ValueError(f"Order attempt lineage differs from {key}")

    scheduled = [
        {"decisionId": f"d-{index}", "signal": row["signal"], "entry": row["entry"]}
        for index, row in enumerate(decisions)
    ]
    sessions = [row["date"] for row in replay["curve"] if row["phase"] == "close"]
    if evidence["decisions"] != scheduled or evidence["sessions"] != sessions or sessions != calendar["sessions"]:
        raise ValueError("Order attempt schedule or sessions differ")
    validate_attempt_lineage(
        sessions, scheduled, evidence["attempts"], evidence["fills"], evidence["shortfalls"],
    )
    for captured, recorded, keys in (
        ("fills", "orders", ("date", "symbol", "side", "units")),
        ("shortfalls", "unfilledTargets", ("date", "symbol", "wantedUnits", "filledUnits")),
    ):
        projected = [{key: row[key] for key in keys} for row in evidence[captured]]
        actual = [{key: row[key] for key in keys} for row in replay[recorded]]
        if replay_evidence.digest(projected) != replay_evidence.digest(actual):
            raise ValueError(f"Order attempt receipts differ from replay {recorded}")
    return evidence


def attach(record, evidence, *, decisions, calendar):
    """Build a new record for sealing. The caller binds the capture code in its protocol."""
    record = deepcopy(record)
    if type(record.get("replay")) is not dict or FIELD in record["replay"]:
        raise ValueError("An unextended replay result is required")
    record["replay"][FIELD] = deepcopy(evidence)
    _verify(record, decisions, calendar)
    return record


def read(root, identity_sha256, payload_sha256, *, as_of, book, scenario, kind, decisions, calendar):
    """Require validated attempt evidence for one specifically selected sealed record."""
    payload = replay_evidence.read(root, identity_sha256, payload_sha256, as_of=as_of)
    for record in payload["records"]:
        if (record["book"], record["scenario"], record["kind"]) == (book, scenario, kind):
            return _verify(record, decisions, calendar)
    raise ValueError("Requested replay record absent")
