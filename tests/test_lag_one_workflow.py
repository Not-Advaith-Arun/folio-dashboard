"""Exercise the frozen lag-one runner with a generated offline fixture."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from research import architecture, calibration_evidence, lag_one, replay_evidence
from research.engine import utc_now
from research.rebalance import replay_rebalanced


def pin(path):
    return {"path": str(path.absolute()), "sha256": architecture.sha(path)}


class LagOneWorkflow(unittest.TestCase):
    def test_fit_to_sealed_replay_and_cache(self):
        sessions = pd.bdate_range("2020-01-01", periods=730)
        symbols = tuple("ABCDEFGHIJKL")
        rng = np.random.default_rng(70)
        frames = {}
        for symbol in symbols:
            close = 100 * np.exp(np.cumsum(rng.normal(.004, .028, len(sessions))))
            opening = close * np.exp(rng.normal(0, .001, len(sessions)))
            frames[symbol] = pd.DataFrame({
                "open": opening, "close": close, "high": np.maximum(close, opening),
                "low": np.minimum(close, opening), "volume": rng.integers(10000, 50000, len(sessions)),
                "splits": 0., "dividends": 0.,
            }, index=sessions)
        panel, coverage = lag_one.lag_one_panel(
            frames, sessions, symbols, calendar_source="synthetic", price_basis="synthetic",
        )
        schedule, memberships, controls = [], {}, {}
        for position in (640, 680, 715):
            signal, entry = (str(sessions[index].date()) for index in (position, position + 1))
            schedule.append({"signal": signal, "entry": entry, "status": "fitted"})
            calibration_start = position - 147
            ranges = {"train": range(199, calibration_start - 21),
                      "calibration": range(calibration_start, position - 21)}
            memberships[signal] = {"signal": signal, "memberships": [
                {"partition": part, "symbol": symbol, "session": str(sessions[index].date()),
                 "entryAt": str(sessions[index + 1].date()), "labelEndAt": str(sessions[index + 21].date())}
                for part, indices in ranges.items() for index in indices for symbol in symbols
            ]}
            for row in panel.loc[panel.date == sessions[position]].itertuples():
                controls[signal, row.symbol] = {
                    "actual": float(row.actual) if np.isfinite(row.actual) else None,
                    "q10": -.01, "uniformRidge": 0., "zero": 0., "featureStatus": row.featureStatus,
                }
        restart = schedule[1]["entry"]
        sources = [{"symbol": symbol, "sha256": "a" * 64} for symbol in symbols]
        original = {"featureInputs": sources, "executionInputs": sources, "end": str(sessions[-1].date()),
                    "lots": dict.fromkeys(symbols, 1), "capital": 100000., "primarySlippage": 5.,
                    "slippageScenarios": [0., 5., 10.], "calendarSource": "synthetic", "calendarExcluded": []}
        cash = replay_rebalanced(frames, [{**entry, "weights": {}} for entry in schedule],
                                 original["end"], original["lots"])
        prepared = {"panel": panel, "raw": frames, "coverage": coverage, "original": original,
                    "symbols": symbols, "schedule": schedule, "memberships": memberships, "controls": controls,
                    "observed": {key for key, row in controls.items() if row["actual"] is not None},
                    "saved_main": {slip: {"ensemble_mean_only": cash} for slip in ("0.0", "5.0", "10.0")},
                    "saved_restart": {"start": restart, "books": {}},
                    "benchmarks": dict.fromkeys(("cash", "ridge_mean_only", "equal_buy_hold", "stock_intercept_dual"), cash)}
        with TemporaryDirectory() as temporary:
            root = Path(temporary) / "synthetic"
            root.mkdir(mode=0o700)
            design = root / "design.json"
            design.write_text(json.dumps({"inherited": {
                "chronology": {"expectedNewFits": 3, "expectedCandidates": 36, "expectedForecasts": 36},
                "sixMonthRestart": {"start": restart},
            }}))
            binding = root / "binding.json"
            binding.write_text(json.dumps({
                "frozenAt": "2020-01-01T00:00:00+00:00", "design": pin(design),
                "code": [pin(Path(lag_one.__file__))], "validation": pin(Path(__file__)),
                "runtime": lag_one.runtime_identity(),
            }))
            protocol = pin(binding)
            with patch.object(lag_one, "prepare_inputs", return_value=prepared) as preflight:
                result = lag_one.run(protocol)
                cached = lag_one.run(protocol)
                preflight.assert_called_once()
            self.assertFalse(result.pop("cacheHit"))
            self.assertTrue(cached.pop("cacheHit"))
            self.assertEqual(result, cached)
            self.assertEqual(result["fitCount"], 3)
            self.assertEqual(result["predictionMetrics"]["count"], 24)
            self.assertEqual(len(list((root / "run/fit-journal").glob("*.json"))), 6)

            forecasts = json.loads((root / "run/forecasts.json").read_text())
            pending = [row for row in forecasts if row["actual"] is None]
            self.assertEqual(len(pending), 12)
            self.assertTrue(all(row["issuedAt"] and row["stockLagOneMean"] is not None for row in pending))
            receipts = json.loads((root / "run/calibration-receipts.json").read_text())
            for receipt in receipts:
                evidence = calibration_evidence.read_evidence(
                    root / "run/calibration" / receipt["signal"], receipt["identitySha256"],
                    receipt["payloadSha256"], as_of=utc_now(),
                )
                self.assertEqual(evidence["summary"]["calibration"]["rows"], 126 * len(symbols))
                self.assertEqual(evidence["summary"]["calibration"]["missingPredictions"], 0)
            receipt = result["replayEvidence"]
            replay = replay_evidence.read(
                root / "run/replay-evidence", receipt["identitySha256"], receipt["payloadSha256"], as_of=utc_now(),
            )
            self.assertEqual(len(replay["summary"]), 8)
            self.assertTrue(all(row["status"] == "complete" and row["orderCount"] > 0 for row in replay["summary"]))
            self.assertNotEqual(result["comparison"]["5.0"]["stock_lag_one_dual"]["ending"],
                                result["sixMonthRestart"]["books"]["stock_lag_one_dual"]["ending"])
