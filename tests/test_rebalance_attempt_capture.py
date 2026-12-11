from pathlib import Path
from hashlib import sha256
import unittest

import pandas as pd

from research.rebalance import replay_rebalanced
from research.rebalance_attempt_capture import ATTEMPT_CAPTURE_VERSION, replay_with_attempts
from research.replay_attempts import validate_attempt_lineage
from research.replay_evidence import digest


class ReplayCaptureWorkflow(unittest.TestCase):
    def test_capture_preserves_legacy_result(self):
        path = Path(__file__).resolve().parents[1] / "research/rebalance.py"
        self.assertEqual(
            sha256(path.read_bytes()).hexdigest(),
            "5ceef11a1b797dc47c5bed905799cd52bf60b68e019652250fc2639a3f883234",
        )
        days = pd.date_range("2026-02-02", periods=4)
        frame = pd.DataFrame(dict(open=100., high=100., low=100., close=100., volume=1000,
                                  splits=0., dividends=0.), index=days)
        frames = {"ABC": frame, "XYZ": frame.copy()}
        decisions = [
            {"signal": "2026-01-30", "entry": "2026-02-02", "weights": {"ABC": 1.0}},
            {"signal": "2026-02-02", "entry": "2026-02-03", "weights": {"ABC": 0.5, "XYZ": 0.5}},
        ]
        args = (frames, decisions, "2026-02-05", {"ABC": 1, "XYZ": 1})
        baseline = replay_rebalanced(*args, initial=1000)
        evidence, captured = replay_with_attempts(*args, initial=1000)
        self.assertEqual(captured, baseline)
        assert evidence["version"] == ATTEMPT_CAPTURE_VERSION
        digest(evidence)
        receipts = [evidence[key] for key in ("sessions", "decisions", "attempts", "fills", "shortfalls")]
        validate_attempt_lineage(*receipts)
        assert any(0 < row["filledUnits"] < row["wantedUnits"] for row in evidence["shortfalls"])
        assert any(row["filledUnits"] == 0 for row in evidence["shortfalls"])
        assert any(row["decisionId"] is None and row["side"] == "sell" for row in evidence["attempts"])
        for key, legacy, fields in (
            ("fills", "orders", ("date", "symbol", "side", "units")),
            ("shortfalls", "unfilledTargets", ("date", "symbol", "wantedUnits", "filledUnits")),
        ):
            assert [tuple(row[k] for k in fields) for row in evidence[key]] == [
                tuple(row[k] for k in fields) for row in baseline[legacy]
            ]
