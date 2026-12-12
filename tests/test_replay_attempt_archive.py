from copy import deepcopy
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from research import replay_attempt_archive, replay_evidence
from research.rebalance_attempt_capture import replay_with_attempts


class ReplayAttemptArchiveWorkflow(unittest.TestCase):
    def test_sealed_attempt_lineage(self):
        days = pd.date_range("2026-02-02", periods=3)
        frame = pd.DataFrame(dict(open=100., high=100., low=100., close=100.,
                                  volume=1000, splits=0., dividends=0.), index=days)
        decisions = [{"signal": "2026-01-30", "entry": "2026-02-02", "weights": {"ABC": 1.0}}]
        lots = {"ABC": 1}
        evidence, replay = replay_with_attempts({"ABC": frame}, decisions, "2026-02-04", lots, initial=1000)
        calendar = {"source": "synthetic", "sessions": evidence["sessions"]}
        key = {"book": "fixture", "scenario": "5", "kind": "main"}
        record = dict(key, start="2026-02-02", end="2026-02-04", initial=1000,
                      lots=lots, slippageBps=5, decisionsSha256=replay_evidence.digest(decisions),
                      calendarSha256=replay_evidence.digest(calendar), pricesSha256="2" * 64,
                      replay=replay, missing={})
        module_dir = Path(__file__).resolve().parents[1] / "research"
        contract = {
            "version": replay_evidence.VERSION, "experimentId": "attempt-fixture", "mode": "synthetic",
            "protocol": {"sha256": "1" * 64, "frozenAt": "2026-02-01T00:00:00+00:00"},
            "producedAt": datetime.now(timezone.utc).isoformat(),
            "sources": [{"id": "ABC", "sha256": "2" * 64, "availability": "unknown",
                         "firstSeenAt": None, "receiptSha256": None}],
            "code": {name: sha256((module_dir / path).read_bytes()).hexdigest() for name, path in
                     (("replaySha256", "rebalance_attempt_capture.py"), ("feeSha256", "execution.py"))},
            "cost": {"feeSource": replay["feeSource"], "feeChecked": replay["feeChecked"],
                     "settlement": "sale-next-session-no-cashflows", "turnover": replay_evidence.TURNOVER},
            "expected": [key],
        }
        inputs = dict(decisions=decisions, calendar=calendar)
        extended = replay_attempt_archive.attach(record, evidence, **inputs)
        truncated = {**evidence, "attempts": [], "fills": [], "shortfalls": []}
        with self.assertRaisesRegex(ValueError, "receipts differ"):
            replay_attempt_archive.attach(record, truncated, **inputs)

        with TemporaryDirectory() as root:
            receipt = replay_evidence.seal(root, contract, [extended])
            args = (root, receipt["identitySha256"], receipt["payloadSha256"])
            cutoff = receipt["recordedAt"]
            self.assertEqual(replay_attempt_archive.read(*args, as_of=cutoff, **key, **inputs), evidence)
            self.assertEqual(replay_evidence.read(*args, as_of=cutoff)["summary"][0]["status"], "complete")
            before = datetime.fromisoformat(cutoff) - timedelta(microseconds=1)
            with self.assertRaisesRegex(ValueError, "not sealed"):
                replay_attempt_archive.read(*args, as_of=before.isoformat(), **key, **inputs)
            stale = deepcopy(decisions)
            stale[0]["weights"]["ABC"] = 0.5
            with self.assertRaisesRegex(ValueError, "decisionsSha256"):
                replay_attempt_archive.read(*args, as_of=cutoff, **key, decisions=stale, calendar=calendar)
            archive = Path(root) / f"{args[1]}.json"
            archive.write_bytes(archive.read_bytes().replace(b'"a-0"', b'"a-9"'))
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                replay_attempt_archive.read(*args, as_of=cutoff, **key, **inputs)

        with TemporaryDirectory() as root:
            receipt = replay_evidence.seal(root, contract, [record])
            args = (root, receipt["identitySha256"], receipt["payloadSha256"])
            cutoff = receipt["recordedAt"]
            self.assertEqual(replay_evidence.read(*args, as_of=cutoff)["records"], [record])
            with self.assertRaisesRegex(ValueError, "Missing or unsupported"):
                replay_attempt_archive.read(*args, as_of=cutoff, **key, **inputs)
