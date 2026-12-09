"""Synthetic clearing schedule workflow with explicit information cutoffs."""

import hashlib
import json
import unittest

from research.settlement_evidence import clearing_evidence


class SettlementEvidenceTests(unittest.TestCase):
    def test_schedule_revision_and_cash_boundary(self):
        initial = "2026-01-28T12:00:00+05:30"
        revised = "2026-01-31T12:00:00+05:30"
        notice = {
            "id": "initial", "tradeDate": "2026-02-01", "settlementClass": "M",
            "settlementDate": "2026-02-02", "sourceSha256": "a" * 64,
            "availableAt": initial, "supersedes": None,
        }
        revision = dict(notice, id="revised", settlementDate="2026-02-03",
                        availableAt=revised, supersedes="initial")
        days = [
            {"date": day, "status": status, "sourceSha256": "b" * 64, "availableAt": initial}
            for day, status in [("2026-02-01", "closed"), ("2026-02-02", "open"),
                                ("2026-02-03", "open"), ("2026-02-19", "closed")]
        ]

        def query(notices, *, day="2026-02-01", kind="M", cutoff=revised, calendar=days):
            raw = json.dumps({"scope": "NSE:CM:T+1", "notices": notices, "settlementDays": calendar}).encode()
            pin = hashlib.sha256(raw).hexdigest()
            return clearing_evidence(raw, pin, trade_date=day, settlement_class=kind, as_of=cutoff)

        scheduled = query([notice, revision], cutoff=initial)
        self.assertEqual(scheduled["settlementDate"], "2026-02-02")
        self.assertEqual(scheduled["brokerBuyingPower"], "unknown")
        self.assertEqual(query([notice, revision])["settlementDate"], "2026-02-03")
        self.assertEqual(query([revision], cutoff=initial)["status"], "pending")
        self.assertEqual(query([revision])["status"], "conflict")
        self.assertEqual(query([notice, dict(revision, supersedes=None)])["status"], "conflict")
        self.assertEqual(query([notice], kind="Z")["status"], "pending")
        self.assertEqual(query([notice], calendar=[])["status"], "pending")
        self.assertEqual(query([dict(notice, settlementDate="2026-02-19")])["status"], "conflict")
        holiday = query([notice], day="2026-02-19")
        self.assertEqual(holiday["status"], "pending")
        self.assertEqual(holiday["cashTradingOccurrence"], "unknown")

        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            clearing_evidence(b"{}", "0" * 64, trade_date="2026-02-01", settlement_class="M", as_of=initial)
