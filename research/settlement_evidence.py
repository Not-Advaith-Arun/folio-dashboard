"""Offline interpretation of reviewed NSE cash T+1 clearing notices."""

import hashlib
import json

from research.calendar_evidence import _constant, _day, _fields, _hash, _instant, _name, _pairs


def clearing_evidence(raw, expected_sha256, *, trade_date, settlement_class, as_of):
    """Report a locally reviewed schedule as of a cutoff, with no cash release inference."""
    if not isinstance(raw, bytes) or len(raw) > 1024 * 1024:
        raise ValueError("Invalid clearing bundle or byte budget")
    if hashlib.sha256(raw).hexdigest() != _hash(expected_sha256):
        raise ValueError("Clearing bundle digest mismatch")
    trade = _day(trade_date)
    _name(settlement_class)
    cutoff = _instant(as_of)
    bundle = json.loads(raw, object_pairs_hook=_pairs, parse_constant=_constant)
    _fields(bundle, "scope notices settlementDays")
    if bundle["scope"] != "NSE:CM:T+1":
        raise ValueError("Unsupported clearing scope")
    notices = {}
    for row in bundle["notices"]:
        _fields(row, "id tradeDate settlementClass settlementDate sourceSha256 availableAt supersedes")
        identity = _name(row["id"])
        if identity in notices or _day(row["settlementDate"]) <= _day(row["tradeDate"]):
            raise ValueError("Duplicate notice or invalid clearing date")
        _hash(row["sourceSha256"])
        _name(row["settlementClass"])
        _instant(row["availableAt"])
        if row["supersedes"] is not None:
            _name(row["supersedes"])
        notices[identity] = row

    days = {}
    for row in bundle["settlementDays"]:
        _fields(row, "date status sourceSha256 availableAt")
        day = _day(row["date"])
        _hash(row["sourceSha256"])
        if row["status"] not in ("open", "closed"):
            raise ValueError("Invalid settlement day status")
        if _instant(row["availableAt"]) <= cutoff:
            days.setdefault(day, []).append(row)

    visible = {
        identity: row for identity, row in notices.items()
        if row["tradeDate"] == trade.isoformat()
        and row["settlementClass"] == settlement_class
        and _instant(row["availableAt"]) <= cutoff
    }
    result = {
        "status": "pending", "settlementDate": None, "notice": None, "settlementDayEvidence": [],
        "brokerBuyingPower": "unknown", "cashTradingOccurrence": "unknown",
    }
    if not visible:
        return result

    superseded = set()
    for row in visible.values():
        predecessor = row["supersedes"]
        if predecessor is None:
            continue
        prior = visible.get(predecessor)
        if (prior is None or predecessor in superseded
                or _instant(prior["availableAt"]) >= _instant(row["availableAt"])):
            return {**result, "status": "conflict"}
        superseded.add(predecessor)
    tips = visible.keys() - superseded
    if len(tips) != 1:
        return {**result, "status": "conflict"}

    notice = visible[next(iter(tips))]
    day_evidence = days.get(_day(notice["settlementDate"]), [])
    result.update(notice=notice, settlementDayEvidence=day_evidence)
    if any(row["status"] == "closed" for row in day_evidence):
        return {**result, "status": "conflict"}
    if not day_evidence:
        return result
    return {**result, "status": "scheduled", "settlementDate": notice["settlementDate"]}
