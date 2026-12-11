"""Validate declared same-session order lineage for future offline replays."""

from research.calendar_evidence import _day, _name


def _index(rows, field):
    indexed = {}
    for row in rows:
        identifier = _name(row.get(field))
        if identifier in indexed:
            raise ValueError(f"Duplicate {field}")
        indexed[identifier] = row
    return indexed


def validate_attempt_lineage(sessions, decisions, attempts, fills, shortfalls):
    """Check explicit links and quantities within one replay's supplied evidence.

    A null decisionId denotes terminal liquidation. Completeness is relative
    to the supplied attempts and receipts.
    """
    days = [_day(day) for day in sessions]
    if not days or days != sorted(set(days)):
        raise ValueError("Unique ordered replay sessions required")
    terminal = days[-1]
    entry_by_decision = {}
    for identifier, decision in _index(decisions, "decisionId").items():
        signal, entry = _day(decision.get("signal")), _day(decision.get("entry"))
        if entry not in days or not signal < entry < terminal:
            raise ValueError("Decision must precede a scheduled nonterminal entry")
        entry_by_decision[identifier] = entry

    by_attempt = _index(attempts, "attemptId")
    fills_by_attempt = _index(fills, "attemptId")
    shortfalls_by_attempt = _index(shortfalls, "attemptId")
    if (fills_by_attempt.keys() | shortfalls_by_attempt.keys()) - by_attempt.keys():
        raise ValueError("Receipt references unknown attempt")

    for identifier, attempt in by_attempt.items():
        day = _day(attempt.get("date"))
        symbol = _name(attempt.get("symbol"))
        side = attempt.get("side")
        wanted = attempt.get("wantedUnits")
        if side not in ("buy", "sell") or type(wanted) is not int or wanted <= 0:
            raise ValueError("Attempt requires a side and positive whole units")
        if "decisionId" not in attempt:
            raise ValueError("Attempt requires an explicit origin")
        origin = attempt["decisionId"]
        if origin is None:
            if day != terminal or side != "sell":
                raise ValueError("Terminal liquidation requires a sale on the final session")
        elif day != entry_by_decision.get(_name(origin)):
            raise ValueError("Attempt does not match the originating decision's entry session")

        fill = fills_by_attempt.get(identifier)
        shortfall = shortfalls_by_attempt.get(identifier)
        for receipt in (fill, shortfall):
            if receipt is not None and (
                _day(receipt.get("date")), receipt.get("symbol"), receipt.get("side")
            ) != (day, symbol, side):
                raise ValueError("Receipt does not match the attempt's date, symbol and side")
        filled = 0 if fill is None else fill.get("units")
        if type(filled) is not int or not 0 <= filled <= wanted or (fill is not None and filled == 0):
            raise ValueError("Invalid whole fill quantity")
        if (filled < wanted) != (shortfall is not None):
            raise ValueError("Shortfall required exactly when the attempt is underfilled")
        if shortfall is not None and (
            type(shortfall.get("wantedUnits")) is not int
            or type(shortfall.get("filledUnits")) is not int
            or (shortfall["wantedUnits"], shortfall["filledUnits"]) != (wanted, filled)
        ):
            raise ValueError("Shortfall quantities do not match the attempt and fill")
