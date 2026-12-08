"""Completed-close lag-one return correlation for the offline Ridge experiment."""

import math

import numpy as np
import pandas as pd

from research import architecture

FEATURE = "stockLagOne60"
FEATURES = [*architecture.FEATURES, FEATURE]


def _center(vector):
    shifted = [value - vector[0] for value in vector]
    mean = math.fsum(shifted) / len(shifted)
    return [value - mean for value in shifted]


def lag_one_correlation(closes):
    """Use exactly 61 positive closes. Unavailable windows produce NaN."""
    if len(closes) != 61:
        return math.nan
    prices = [float(close) for close in closes]
    if any(not math.isfinite(close) or close <= 0 for close in prices):
        return math.nan
    returns = [current / previous - 1 for previous, current in zip(prices, prices[1:])]
    if not all(map(math.isfinite, returns)):
        return math.nan
    try:
        left, right = _center(returns[:-1]), _center(returns[1:])
        left_variance = math.fsum(value * value for value in left) / 59
        right_variance = math.fsum(value * value for value in right) / 59
        if any(not math.isfinite(v) or v <= 0 for v in (left_variance, right_variance)):
            return math.nan
        covariance = math.fsum(x * y for x, y in zip(left, right, strict=True)) / 59
        correlation = (covariance / math.sqrt(left_variance)) / math.sqrt(right_variance)
    except (OverflowError, ValueError):
        return math.nan
    return correlation if math.isfinite(correlation) else math.nan


def lag_one_panel(frames, sessions, symbols, *, calendar_source, price_basis):
    """Append the candidate input while preserving original readiness and rows."""
    if len(symbols) != 12 or len(set(symbols)) != 12 or set(frames) != set(symbols):
        raise ValueError("Exactly twelve known stock identities required")
    panel, coverage = architecture.architecture_panel(
        frames, sessions, calendar_source=calendar_source, price_basis=price_basis
    )
    values = pd.Series(np.nan, index=panel.index, dtype=float)
    for _, group in panel.groupby("symbol", sort=False):
        group = group.sort_values("date")
        closes = group.close.to_numpy(dtype=float)
        for position in np.flatnonzero(group.featureReady.to_numpy()):
            if position >= 60:
                values.loc[group.index[position]] = lag_one_correlation(closes[position - 60:position + 1])
    panel[FEATURE] = values
    coverage["candidateFeatures"] = FEATURES
    coverage["lagOneReadyRows"] = int(np.isfinite(values).sum())
    return panel, coverage


def fit_weighted_ridge(train, symbols):
    """Fit the frozen estimator to a caller-verified mature training partition."""
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits

    if len(symbols) != 12 or set(train.symbol) != set(symbols):
        raise ValueError("Missing or unknown training stock identity")
    if not train.featureReady.all() or train.duplicated(["date", "symbol"]).any():
        raise ValueError("Invalid training membership")
    inputs = train[FEATURES].to_numpy(dtype=float)
    labels = train.actual.to_numpy(dtype=float)
    if not np.isfinite(inputs).all() or not np.isfinite(labels).all():
        raise ValueError("Unavailable feature or training label")
    weights = 1.0 / train.groupby("date").symbol.transform("size").to_numpy()
    weights /= weights.mean()
    estimator = make_pipeline(StandardScaler(), Ridge(alpha=100.0, fit_intercept=True))
    with threadpool_limits(limits=2):
        estimator.fit(inputs, labels, standardscaler__sample_weight=weights, ridge__sample_weight=weights)
    return estimator


def signal_partitions(panel, schedule_entry, expected, symbols):
    """Rebuild the original whole-date split and refuse drift before estimation."""
    signal = pd.Timestamp(schedule_entry["signal"])
    gates = architecture.SPEC
    if set(panel.symbol) != set(symbols) or panel.duplicated(["date", "symbol"]).any():
        raise ValueError("Invalid panel identities")
    snapshot = panel.loc[(panel.date == signal) & panel.featureReady].sort_values("symbol")
    if len(snapshot) < gates["minimumCandidates"]:
        if schedule_entry["status"] != "insufficient_current_candidates" or expected is not None:
            raise ValueError("Frozen signal readiness changed")
        return None
    if schedule_entry["status"] != "fitted" or expected is None or expected["signal"] != schedule_entry["signal"]:
        raise ValueError("Frozen schedule or membership missing")
    if set(snapshot.symbol) != set(symbols):
        raise ValueError("Eligible signal stock set changed")
    past = panel.loc[
        (panel.date < signal) & (panel.labelEnd < signal) & panel.featureReady
        & np.isfinite(panel.actual) & np.isfinite(panel[architecture.FEATURES]).all(axis=1)
    ]
    past = past.loc[past.groupby("date").symbol.transform("size") >= gates["minimumCandidates"]]
    dates = sorted(past.date.unique())
    if len(dates) < gates["minimumTrainDates"] + gates["calibrationDates"]:
        raise ValueError("Insufficient frozen mature dates")
    calibration_dates = dates[-gates["calibrationDates"]:]
    cutoff = calibration_dates[0]
    mature_train = past.loc[(past.date < cutoff) & (past.labelEnd < cutoff)]
    train_dates = sorted(mature_train.date.unique())[-gates["maximumTrainDates"]:]
    if len(train_dates) < gates["minimumTrainDates"]:
        raise ValueError("Insufficient frozen purged dates")
    frames = {
        "train": mature_train.loc[mature_train.date.isin(train_dates)],
        "calibration": past.loc[past.date.isin(calibration_dates)],
    }
    from research.skewness import membership

    wanted = sorted(
        (row["partition"], row["symbol"], row["session"], row["entryAt"][:10], row["labelEndAt"][:10])
        for row in expected["memberships"]
    )
    if membership(frames) != wanted:
        raise ValueError("Frozen membership changed")
    if any(not np.isfinite(frame[FEATURES]).all(axis=None) for frame in (*frames.values(), snapshot)):
        raise ValueError("Missing lag-one feature in frozen membership")
    return snapshot, frames


def fit_signal(panel, schedule_entry, expected, symbols):
    """Fit one eligible split and retain raw and calibrated paths."""
    partitions = signal_partitions(panel, schedule_entry, expected, symbols)
    if partitions is None:
        return None
    snapshot, paths = partitions
    model = fit_weighted_ridge(paths["train"], symbols)
    paths = {part: frame.copy() for part, frame in paths.items()}
    snapshot = snapshot.copy()
    for frame in (*paths.values(), snapshot):
        frame["rawLagOne"] = model.predict(frame[FEATURES].to_numpy(dtype=float))
    calibration = paths["calibration"]
    bias = float((calibration.actual - calibration.rawLagOne).groupby(calibration.date).mean().mean())
    for frame in (*paths.values(), snapshot):
        frame["lagOneMean"] = frame.rawLagOne + bias
        if not np.isfinite(frame[["rawLagOne", "lagOneMean"]]).all(axis=None):
            raise ValueError("Nonfinite lag-one prediction")
    return snapshot, paths, model, bias


def seal_calibration(out, protocol, feature_inputs, signal, fitted_at, paths, model, bias):
    """Persist inspectable model parameters and seal the mature prediction paths."""
    from datetime import datetime, timezone

    from research.calibration_evidence import write_evidence
    from research.engine import atomic_json
    from research.payoff import reference_cost
    from research.skewness import pinned_json

    binding = pinned_json(protocol)
    marker = lambda value: pd.Timestamp(value).tz_localize("UTC").isoformat()
    sources = [{"id": item["symbol"], "sha256": item["sha256"], "receiptSha256": None,
                "firstSeenAt": None, "availability": "unknown"} for item in feature_inputs]
    source_ids = [item["id"] for item in sources]
    scaler, ridge = model.steps[0][1], model.steps[1][1]
    model_path = out / "models" / (str(pd.Timestamp(signal).date()) + ".json")
    model_path.parent.mkdir(mode=0o700, exist_ok=True)
    if model_path.exists():
        raise FileExistsError(model_path)
    atomic_json(model_path, {
        "signal": str(pd.Timestamp(signal).date()), "fittedAt": fitted_at,
        "protocolSha256": protocol["sha256"], "features": FEATURES,
        "scaleMean": scaler.mean_.tolist(), "scaleScale": scaler.scale_.tolist(),
        "coefficients": ridge.coef_.tolist(), "intercept": float(ridge.intercept_), "bias": bias,
    })
    model_sha = architecture.sha(model_path)
    cost = reference_cost()
    records = [
        {"partition": part, "symbol": row.symbol, "session": str(row.date.date()),
         "featureAt": marker(row.date), "entryAt": marker(row.entryDate), "labelEndAt": marker(row.labelEnd),
         "featureObservedAt": None, "labelObservedAt": None, "raw": float(row.rawLagOne),
         "calibrated": float(row.lagOneMean), "label": float(row.actual), "cost": cost, "risk": None,
         "sourceIds": source_ids,
         "missing": {"featureObservedAt": "not_recorded", "labelObservedAt": "not_recorded", "risk": "unavailable"}}
        for part, frame in paths.items() for row in frame.itertuples()
    ]
    contract = {
        "version": "calibration-evidence-1", "experimentId": "stock-lag-one-60-20-1",
        "mode": "retrospective", "sessionTimezone": "UTC", "signalAt": marker(signal),
        "issuedAt": datetime.now(timezone.utc).isoformat(),
        "protocol": {"sha256": protocol["sha256"], "frozenAt": binding["frozenAt"]},
        "model": {"sha256": model_sha, "fittedAt": fitted_at},
        "target": {"name": "20-session-open-to-open", "functional": "mean", "score": "squared_error",
                   "quantile": None, "unit": "return_fraction"},
        "sources": sources,
        "expectedRows": {"train": len(paths["train"]), "calibration": len(paths["calibration"]), "forecast": 0},
    }
    archive = out / "calibration"
    archive.mkdir(mode=0o700, exist_ok=True)
    return write_evidence(archive / str(pd.Timestamp(signal).date()), contract, records)


def load_controls(design):
    """Load all saved comparators and verify the matched scored cohort."""
    from pathlib import Path

    from research.payoff import load_reference
    from research.skewness import CONTROLS, load_dispersion_recovery, pinned_json

    inherited = design["inherited"]
    ordinary = inherited["referenceProtocols"]
    runs = {name: load_reference(ref) for name, ref in ordinary.items()}
    recovery = inherited["dispersionRecoveryReference"]
    runs["dispersion"] = load_dispersion_recovery(recovery, ordinary)
    skew_dir = Path(design["skewnessReference"]["path"]).parent
    skew_manifest = pinned_json(design["skewnessReference"])["artifacts"]
    skew_pins = {item["path"]: item["sha256"] for item in design["skewnessArtifacts"]}
    if skew_pins != {str(skew_dir / name): digest for name, digest in skew_manifest.items()}:
        raise ValueError("Skewness artifact inventory mismatch")
    skew_result = pinned_json({"path": str(skew_dir / "results.json"), "sha256": skew_manifest["results.json"]})
    runs["skewness"] = (None, skew_dir, skew_result)
    forecasts = {}
    fields = {**CONTROLS, "skewness": {"stockSkewnessMean": "skewnessMean"}}
    for name, (_, directory, _) in runs.items():
        path = str(directory / "forecasts.json")
        if name == "dispersion":
            pin = next(item for item in recovery["attemptArtifacts"] if item["path"] == path)
        else:
            artifacts = skew_manifest if name == "skewness" else pinned_json(ordinary[name]["completed"])["artifacts"]
            pin = {"path": path, "sha256": artifacts["forecasts.json"]}
        raw = pinned_json(pin)
        index = {(row["date"], row["symbol"]): row for row in raw}
        if len(index) != len(raw):
            raise ValueError(f"Duplicate saved forecast in {name}")
        forecasts[name] = index

    original = forecasts["original"]
    observed = {key for key, row in original.items() if row["actual"] is not None and row["ridge"] is not None}
    chronology = inherited["chronology"]
    if (len(original) != chronology["expectedCandidates"] or len(observed) != chronology["expectedScoredRows"]
            or len({date for date, _ in observed}) != chronology["expectedScoredDates"]):
        raise ValueError("Saved cohort size changed")
    rows = {}
    for key, row in original.items():
        controls = {"zero": 0.0}
        for name, mapping in fields.items():
            saved = forecasts[name][key]
            if saved["actual"] != row["actual"]:
                raise ValueError(f"Saved outcome changed in {name}")
            controls.update({label: saved[column] for label, column in mapping.items()})
        if key in observed and any(value is None or not math.isfinite(value) for value in controls.values()):
            raise ValueError("Missing prediction on the matched scored cohort")
        rows[key] = {"actual": row["actual"], "q10": row["q10"], "featureStatus": row["featureStatus"], **controls}

    prior = skew_result["comparison"]
    restart = skew_result["sixMonthRestart"]
    names = {book for group in design["controlBooks"].values() for book in group}
    if (len(names) != 26 or set(restart["books"]) != names
            or set(prior) != {str(slip) for slip in inherited["slippageScenarios"]}
            or any(set(books) != names for books in prior.values())):
        raise ValueError("Saved book or scenario coverage changed")
    if len(fields) != len(runs) or len(next(iter(rows.values()))) - 3 != len(design["pointControls"]):
        raise ValueError("Frozen point control count changed")
    return rows, observed, prior, restart


def compare_predictions(predictions, controls, observed):
    """Score candidate and controls on the identical frozen stock/date keys."""
    from research.skewness import error_interval

    matched = {key for key, value in predictions.items() if value is not None and controls[key]["actual"] is not None}
    if matched != observed:
        raise ValueError("Candidate scored cohort differs from the saved cohort")
    names = sorted(set(controls[next(iter(sorted(observed)))]) - {"actual", "q10", "featureStatus"})
    rows = []
    for key in sorted(observed):
        if not math.isfinite(predictions[key]):
            raise ValueError("Nonfinite candidate prediction")
        rows.append({"date": key[0], "stockLagOneMean": predictions[key], **controls[key]})
    metrics = {"count": len(rows), "signalDates": len({row["date"] for row in rows})}
    for metric, power in (("mse", 2), ("mae", 1)):
        metrics[metric] = {
            name: math.fsum(abs(row["actual"] - row[name]) ** power for row in rows) / len(rows)
            for name in [*names, "stockLagOneMean"]
        }
    # The prior study's date-block implementation uses its own candidate key.
    paired = error_interval([{**row, "skewnessMean": row["stockLagOneMean"]} for row in rows], "uniformRidge")
    checks = {
        "same_scored_coverage": True,
        "mse_below_all_controls": metrics["mse"]["stockLagOneMean"] < min(metrics["mse"][name] for name in names),
        "paired_mse_interval_positive": paired is not None and paired["lower95"] > 0,
    }
    return metrics, paired, checks


BOOKS = {"stock_lag_one_dual": "dual_head", "stock_lag_one_mean": "ensemble_mean_only"}


def candidate_decisions(schedule_entry, snapshot, controls):
    signal = schedule_entry["signal"]
    selected = None
    if snapshot is not None:
        downside = [controls[signal, symbol]["q10"] for symbol in snapshot.symbol]
        if any(value is None or not math.isfinite(value) for value in downside):
            raise ValueError("Missing saved downside prediction")
        selected = snapshot.assign(mean=snapshot.lagOneMean, q10=downside)
    return {
        book: {"signal": signal, "entry": schedule_entry["entry"],
               "weights": {symbol: float(weight) for symbol, weight in architecture.allocate(selected, allocator).items()}}
        for book, allocator in BOOKS.items()
    }


def replay_candidate(out, protocol, original, raw, decisions, restart_start):
    """Replay and seal the two candidate books from fresh starting capital."""
    from datetime import datetime, timezone
    from pathlib import Path

    from research import replay_evidence
    from research.execution import FEE_CHECKED, FEE_SOURCE
    from research.rebalance import replay_rebalanced
    from research.skewness import pinned_json

    binding = pinned_json(protocol)
    if set(decisions) != set(BOOKS):
        raise ValueError("Candidate books changed")
    prices = original["executionInputs"]
    price_hash = replay_evidence.digest(prices)
    main, restart, records = {}, {}, []
    for kind, scenarios in (("main", original["slippageScenarios"]), ("restart", [original["primarySlippage"]])):
        for slip in scenarios:
            scenario = str(slip)
            books = main.setdefault(scenario, {}) if kind == "main" else restart
            for book, history in decisions.items():
                orders = history if kind == "main" else [row for row in history if row["entry"] >= restart_start]
                if not orders:
                    raise ValueError("No scheduled replay entry")
                replay = replay_rebalanced(raw, orders, original["end"], original["lots"],
                                           initial=original["capital"], slippage_bps=slip)
                books[book] = replay
                calendar = {"source": original["calendarSource"], "excluded": original["calendarExcluded"],
                            "sessions": [row["date"] for row in replay["curve"] if row["phase"] == "close"]}
                records.append({
                    "book": book, "scenario": scenario, "kind": kind, "start": orders[0]["entry"],
                    "end": original["end"], "initial": original["capital"], "lots": original["lots"],
                    "slippageBps": float(slip), "decisionsSha256": replay_evidence.digest(orders),
                    "calendarSha256": replay_evidence.digest(calendar), "pricesSha256": price_hash,
                    "replay": replay, "missing": {},
                })
    contract = {
        "version": replay_evidence.VERSION, "experimentId": "stock-lag-one-60-20-1", "mode": "retrospective",
        "protocol": {"sha256": protocol["sha256"], "frozenAt": binding["frozenAt"]},
        "producedAt": datetime.now(timezone.utc).isoformat(),
        "sources": [{"id": item["symbol"], "sha256": item["sha256"], "receiptSha256": None,
                     "firstSeenAt": None, "availability": "unknown"} for item in prices],
        "code": {"replaySha256": architecture.sha(Path(__file__).with_name("rebalance.py")),
                 "feeSha256": architecture.sha(Path(__file__).with_name("execution.py"))},
        "cost": {"feeSource": FEE_SOURCE, "feeChecked": FEE_CHECKED,
                 "settlement": "sale-next-session-no-cashflows", "turnover": replay_evidence.TURNOVER},
        "expected": [{key: row[key] for key in ("book", "scenario", "kind")} for row in records],
    }
    archive = out / "replay-evidence"
    archive.mkdir(mode=0o700)
    receipt = replay_evidence.seal(archive, contract, records)
    checked = replay_evidence.read(archive, receipt["identitySha256"], receipt["payloadSha256"],
                                   as_of=datetime.now(timezone.utc).isoformat())
    if any(row["status"] != "complete" for row in checked["summary"]):
        raise ValueError("Incomplete new-book replay evidence")
    return main, restart, receipt


def compare_books(main, restart, saved_main, saved_restart, benchmarks):
    """Evaluate the fixed dual-book gates using retained benchmark curves."""
    def summary(replay):
        return {key: replay[key] for key in ("ending", "netReturn", "dailyCloseDrawdown", "fees")}

    comparison = {
        slip: {**saved_main[slip], **{book: summary(result) for book, result in books.items()}}
        for slip, books in main.items()
    }
    restart_comparison = {**saved_restart, "books": {
        **saved_restart["books"], **{book: summary(result) for book, result in restart.items()},
    }}
    dual = "stock_lag_one_dual"
    checks = {}
    for slip in ("5.0", "10.0"):
        candidate = main[slip][dual]
        checks[f"positive_{slip}"] = candidate["netReturn"] > 0
        checks[f"beats_all_old_books_{slip}"] = all(
            candidate["ending"] > result["ending"] for result in saved_main[slip].values()
        )
    primary = main["5.0"][dual]
    checks["drawdown_no_worse"] = (
        primary["dailyCloseDrawdown"] >= saved_main["5.0"]["ensemble_mean_only"]["dailyCloseDrawdown"]
    )
    intervals = {name: architecture.excess_interval(primary, benchmarks[name])
                 for name in ("cash", "ridge_mean_only", "equal_buy_hold", "stock_intercept_dual")}
    checks["excess_intervals_positive"] = all(value is not None and value["lower95"] > 0 for value in intervals.values())
    return comparison, restart_comparison, intervals, checks


def prepare_inputs(design):
    """Verify frozen inputs, every split, and paired replay dates before fitting."""
    from pathlib import Path

    from research.execution import validated_calendar
    from research.skewness import checked_pin, pinned_json

    inherited = design["inherited"]
    references = inherited["referenceProtocols"]
    original = pinned_json(references["original"]["protocol"])
    for key in ("featureInputs", "executionInputs"):
        if original[key] != inherited[key]:
            raise ValueError(f"Frozen {key} differ from the original protocol")
        for pin in original[key]:
            checked_pin(pin)

    frames = architecture.load_frames(original["featureInputs"])
    raw = architecture.load_frames(original["executionInputs"])
    sessions = pd.DatetimeIndex(sorted(set().union(*(set(frame.index) for frame in frames.values()))))
    excluded = pd.to_datetime(original["calendarExcluded"])
    raw = {symbol: frame.loc[~frame.index.isin(excluded)] for symbol, frame in raw.items()}
    start, end = pd.Timestamp(original["start"]), pd.Timestamp(original["end"])
    replay_days = validated_calendar(raw, start, end)
    if (list(sessions[(sessions >= start) & (sessions <= end)]) != replay_days
            or sessions.isin(excluded).any()
            or any(frame.loc[start:end, "splits"].ne(0).any() for frame in raw.values())):
        raise ValueError("Original calendar or action assumptions changed")

    symbols = inherited["membershipUniverse"]
    panel, coverage = lag_one_panel(frames, sessions, symbols,
                                    calendar_source=original["calendarSource"], price_basis=original["priceBasis"])
    checked_pin(design["qualification"])
    qualification = {}
    for pin in design["qualificationArtifacts"]:
        path = checked_pin(pin)
        if path.name == "RESULTS.json":
            qualification = pinned_json(pin)["data"]["featuresByStockDate"]
    if not qualification:
        raise ValueError("Missing pinned feature qualification")
    candidate_values = panel.set_index(["symbol", "date"])[FEATURE]
    for identity, row in qualification.items():
        symbol, session = identity.split("|")
        value = candidate_values.loc[(symbol, pd.Timestamp(session))]
        if (float(value) if np.isfinite(value) else None) != row["value"]:
            raise ValueError("Candidate feature differs from the pinned qualification")
    controls, observed, saved_main, saved_restart = load_controls(design)
    chronology = inherited["chronology"]
    schedule = chronology["schedule"]
    membership_rows = pinned_json(chronology["memberships"])
    memberships = {group["signal"]: group for group in membership_rows}
    eligible = {row["signal"] for row in schedule if row["status"] == "fitted"}
    if (len(eligible) != chronology["expectedNewFits"] or set(memberships) != eligible
            or len(memberships) != len(membership_rows)
            or len({entry["signal"] for entry in schedule}) != len(schedule)
            or len(schedule) - len(eligible) != chronology["expectedSkippedDates"]):
        raise ValueError("Frozen schedule or membership inventory changed")

    checked = set()
    scored = set()
    for entry in schedule:
        signal = entry["signal"]
        position = sessions.get_loc(pd.Timestamp(signal))
        if position + 1 >= len(sessions) or sessions[position + 1] != pd.Timestamp(entry["entry"]):
            raise ValueError("Frozen next-session entry changed")
        split = signal_partitions(panel, entry, memberships.get(signal), symbols)
        ready = set() if split is None else set(split[0].symbol)
        for row in panel.loc[panel.date == pd.Timestamp(signal)].itertuples():
            key = (signal, row.symbol)
            actual = float(row.actual) if pd.notna(row.labelEnd) and row.labelEnd <= end and np.isfinite(row.actual) else None
            saved = controls[key]
            if actual != saved["actual"] or row.featureStatus != saved["featureStatus"]:
                raise ValueError("Frozen outcome or availability changed")
            if row.symbol in ready:
                if saved["q10"] is None or not math.isfinite(saved["q10"]):
                    raise ValueError("Invalid saved downside forecast")
                if actual is not None:
                    scored.add(key)
            checked.add(key)
    if checked != controls.keys() or scored != observed:
        raise ValueError("Frozen candidate or scored set changed")

    benchmarks = {}
    for name, books in (("original", ("cash", "ridge_mean_only", "equal_buy_hold")),
                        ("stockIntercept", ("stock_intercept_dual",))):
        completion = references[name]["completed"]
        digest = pinned_json(completion)["artifacts"]["replays.json"]
        path = Path(completion["path"]).with_name("replays.json")
        replays = pinned_json({"path": str(path), "sha256": digest})[str(original["primarySlippage"])]
        for book in books:
            curve = replays[book]["curve"]
            first_entry = schedule[0]["entry"]
            expected = [(first_entry, "before-entry")] + [
                (str(day.date()), "close") for day in replay_days if str(day.date()) >= first_entry
            ]
            if ([(row["date"], row["phase"]) for row in curve] != expected
                    or any(not math.isfinite(row["equity"]) or row["equity"] <= 0 for row in curve)):
                raise ValueError(f"Invalid paired replay curve for {book}")
            benchmarks[book] = replays[book]
    return {
        "original": original, "raw": raw, "panel": panel, "coverage": coverage, "schedule": schedule,
        "symbols": symbols, "memberships": memberships, "controls": controls, "observed": observed,
        "saved_main": saved_main, "saved_restart": saved_restart, "benchmarks": benchmarks,
    }


def evaluate(inputs, design, out, protocol):
    """Execute the frozen schedule and retain evidence from the first computation."""
    from research.engine import atomic_json, utc_now
    from research.prospective import seal

    chronology = design["inherited"]["chronology"]
    original = inputs["original"]
    controls = inputs["controls"]
    decisions = {book: [] for book in BOOKS}
    predictions, receipts, fit_schedule = {}, [], []
    forecasts = []
    for entry in inputs["schedule"]:
        signal = entry["signal"]
        declared = inputs["memberships"].get(signal)
        if declared is not None:
            seal(out / "fit-journal" / f"{signal}-start.json", {"signal": signal, "startedAt": utc_now()})
        fitted = fit_signal(inputs["panel"], entry, declared, inputs["symbols"])
        fit_schedule.append(entry)
        snapshot = None
        selected = {}
        if fitted is not None:
            fitted_at = utc_now()
            seal(out / "fit-journal" / f"{signal}-finish.json", {"signal": signal, "fittedAt": fitted_at})
            snapshot, paths, model, bias = fitted
            receipt = seal_calibration(out, protocol, original["featureInputs"], signal, fitted_at, paths, model, bias)
            receipts.append({"signal": signal, **receipt})
            selected = {row.symbol: (float(row.rawLagOne), float(row.lagOneMean)) for row in snapshot.itertuples()}
        issued_at = utc_now() if fitted is not None else None
        for symbol in inputs["symbols"]:
            key = (signal, symbol)
            raw, mean = selected.get(symbol, (None, None))
            predictions[key] = mean
            forecasts.append({
                "date": signal, "symbol": symbol, "entry": entry["entry"], "issuedAt": issued_at,
                "mode": "retrospective", "rawLagOne": raw, "stockLagOneMean": mean,
                "fitStatus": entry["status"], **controls[key],
            })
        for book, decision in candidate_decisions(entry, snapshot, controls).items():
            decisions[book].append(decision)

    if (len(receipts) != chronology["expectedNewFits"]
            or len(forecasts) != chronology["expectedCandidates"]
            or sum(value is not None for value in predictions.values()) != chronology["expectedForecasts"]):
        raise ValueError("Frozen fit or forecast counts changed")
    for name, value in (("forecasts", forecasts), ("fits", fit_schedule), ("decisions", decisions),
                        ("calibration-receipts", receipts), ("coverage", inputs["coverage"])):
        atomic_json(out / f"{name}.json", value)

    metrics, paired, predictive = compare_predictions(predictions, controls, inputs["observed"])
    main, restart, replay_receipt = replay_candidate(
        out, protocol, original, inputs["raw"], decisions, design["inherited"]["sixMonthRestart"]["start"],
    )
    comparison, restart_comparison, intervals, economic = compare_books(
        main, restart, inputs["saved_main"], inputs["saved_restart"], inputs["benchmarks"],
    )
    return {
        "version": "stock-lag-one-60-20-1", "mode": "retrospective", "protocolSha256": protocol["sha256"],
        "fitCount": len(receipts), "predictionMetrics": metrics, "pairedMseImprovement": paired,
        "predictiveAcceptanceChecks": predictive, "predictiveAcceptancePassed": all(predictive.values()),
        "economicAcceptanceChecks": economic, "economicAcceptancePassed": all(economic.values()),
        "comparison": comparison, "sixMonthRestart": restart_comparison, "dailyExcessIntervals": intervals,
        "replayEvidence": replay_receipt, "livePromotionAllowed": False,
    }


def runtime_identity():
    import platform
    from importlib.metadata import version

    return {"python": platform.python_version(),
            **{name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn")}}


def verify_binding(protocol):
    from pathlib import Path

    from research.skewness import checked_pin, pinned_json

    binding = pinned_json(protocol)
    paths = [checked_pin(pin) for pin in binding["code"]]
    if Path(__file__).absolute() not in paths or binding["runtime"] != runtime_identity():
        raise ValueError("Candidate code or runtime binding mismatch")
    checked_pin(binding["validation"])
    return pinned_json(binding["design"])


def artifact_inventory(out):
    import os
    import stat

    artifacts = {}
    for path in sorted(out.rglob("*")):
        info = path.lstat()
        mode = stat.S_IMODE(info.st_mode)
        if info.st_uid != os.getuid():
            raise ValueError("Foreign-owned run artifact")
        if stat.S_ISDIR(info.st_mode) and mode == 0o700:
            continue
        if not stat.S_ISREG(info.st_mode) or mode != 0o600:
            raise ValueError("Unsafe run artifact")
        if path != out / "completed.json":
            artifacts[path.relative_to(out).as_posix()] = architecture.sha(path)
    return artifacts


def run(protocol):
    """Reuse a verified completion or execute exactly one attempt under the shared lock."""
    import fcntl
    import os
    import stat
    from pathlib import Path

    from research.engine import atomic_json, utc_now
    from research.prospective import read_seal, seal
    from research.skewness import pinned_json

    design = verify_binding(protocol)
    root = Path(protocol["path"]).parent
    out = root / "run"
    lock_path = root.parent / ".folio-market-training.lock"
    fd = os.open(lock_path, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    with os.fdopen(fd, "a") as lock:
        info = os.fstat(lock.fileno())
        if not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600 or info.st_uid != os.getuid():
            raise ValueError("Unsafe training lock")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out.mkdir(mode=0o700, exist_ok=True)
        info = out.lstat()
        if not stat.S_ISDIR(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o700 or info.st_uid != os.getuid():
            raise ValueError("Unsafe run directory")
        artifacts = artifact_inventory(out)
        completed = out / "completed.json"
        fingerprint = protocol["sha256"]
        if completed.exists():
            saved = read_seal(completed)
            if saved["fingerprint"] != fingerprint or saved["artifacts"] != artifacts:
                raise ValueError("Immutable lag-one completion changed")
            return {**pinned_json({"path": str(out / "results.json"), "sha256": artifacts["results.json"]}), "cacheHit": True}
        if artifacts or any(out.iterdir()):
            raise ValueError("Interrupted lag-one attempt preserved")

        inputs = prepare_inputs(design)
        verify_binding(protocol)
        seal(out / "started.json", {"fingerprint": fingerprint, "startedAt": utc_now()})
        try:
            result = evaluate(inputs, design, out, protocol)
            verify_binding(protocol)
            atomic_json(out / "results.json", result)
            seal(completed, {"fingerprint": fingerprint, "completedAt": utc_now(), "artifacts": artifact_inventory(out)})
        except Exception as exc:
            seal(out / "failure.json", {"type": type(exc).__name__, "error": str(exc), "failedAt": utc_now()})
            raise
        return {**result, "cacheHit": False}
