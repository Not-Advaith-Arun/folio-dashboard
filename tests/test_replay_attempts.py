from copy import deepcopy
import unittest

from research.replay_attempts import validate_attempt_lineage


class ReplayAttemptWorkflow(unittest.TestCase):
    def test_explicit_attempt_lineage(self):
        first, last = "2026-02-02", "2026-02-03"
        decisions = [{"decisionId": "d1", "signal": "2026-01-30", "entry": first}]
        buy = {"attemptId": "a1", "date": first, "symbol": "ABC", "side": "buy"}
        unfunded = dict(buy, attemptId="a2", symbol="XYZ")
        sell = dict(buy, attemptId="a3", date=last, side="sell")
        attempts = [
            dict(buy, decisionId="d1", wantedUnits=5),
            dict(unfunded, decisionId="d1", wantedUnits=2),
            dict(sell, decisionId=None, wantedUnits=3),
        ]
        fills = [dict(buy, units=3), dict(sell, units=3)]
        shortfalls = [
            dict(buy, wantedUnits=5, filledUnits=3),
            dict(unfunded, wantedUnits=2, filledUnits=0),
        ]
        validate_attempt_lineage([first, last], decisions, attempts, fills, shortfalls)

        for original, change, error in [
            (attempts, lambda rows: rows[0].pop("decisionId"), "explicit origin"),
            (attempts, lambda rows: rows[0].update(decisionId="other"), "originating decision"),
            (attempts, lambda rows: rows[2].update(date=first), "final session"),
            (fills, lambda rows: rows[0].update(date=last), "does not match"),
            (fills, lambda rows: rows[0].update(attemptId="other"), "unknown attempt"),
            (fills, lambda rows: rows.append(rows[0]), "Duplicate"),
            (shortfalls, lambda rows: rows.pop(0), "Shortfall required"),
            (shortfalls, lambda rows: rows[0].update(filledUnits=4), "quantities"),
        ]:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                modified = deepcopy(original)
                change(modified)
                validate_attempt_lineage(
                    [first, last], decisions,
                    modified if original is attempts else attempts,
                    modified if original is fills else fills,
                    modified if original is shortfalls else shortfalls,
                )
