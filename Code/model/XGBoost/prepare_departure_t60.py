"""Build a T-60 departure cohort using fixed morning forecast vintages."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import XGBoost as common


def delay_rate(count, n_delayed):
    return np.divide(n_delayed, count, out=np.full(len(count), np.nan), where=count > 0)


def recent_operations(event_time, delayed, cutoffs, minutes):
    order = np.argsort(event_time)
    times, labels = event_time[order], delayed[order]
    start = np.searchsorted(times, cutoffs - np.timedelta64(minutes, "m"), side="left")
    stop = np.searchsorted(times, cutoffs, side="left")
    count = stop - start
    sums = np.r_[0, np.cumsum(labels)]
    n_delayed = sums[stop] - sums[start]
    return count, n_delayed, delay_rate(count, n_delayed)


def recent_airline_arrivals(airline, times, delayed, targets, target_times):
    arrivals_by_airline = airline.groupby(airline).indices
    count = np.full(len(targets), np.nan)
    rate = np.full(len(targets), np.nan)
    for code, ids in targets.groupby(targets).indices.items():
        arrivals = arrivals_by_airline.get(code, np.empty(0, dtype=int))
        count[ids], _, rate[ids] = recent_operations(times[arrivals], delayed[arrivals], target_times[ids], 60)
    return count, rate


def departure_backlog(scheduled, confirmed, cutoffs):
    """Count departures 15–60 minutes past the plan with no confirmation before cutoff."""
    eligible_from = scheduled + np.timedelta64(15, "m")
    eligible_through = scheduled + np.timedelta64(60, "m")
    # Unknown confirmation times stay eligible through the end of the window.
    eligible_through = np.fmin(eligible_through, confirmed)
    valid = eligible_from <= eligible_through
    starts = np.searchsorted(np.sort(eligible_from[valid]), cutoffs, side="right")
    ends = np.searchsorted(np.sort(eligible_through[valid]), cutoffs, side="left")
    return starts - ends


def prepare(output, event_lag):
    defaults = common.parser().parse_args([])
    flights = pd.read_csv(defaults.flights, dtype={"id": str, "mask": str, "airline_code": str})
    if not flights.id.is_unique:
        raise ValueError("Duplicate flight IDs")
    plan = pd.to_datetime(flights.schd_date + " " + flights.schd_time, format="%Y-%m-%d %H:%M")
    cutoffs = plan - pd.to_timedelta(60, unit="min")
    morning = pd.to_datetime(flights.schd_date + " 05:30", format="%Y-%m-%d %H:%M")
    actual = plan + pd.to_timedelta(flights.delay_min, unit="min")
    reliable = (flights["mask"].eq("False") & flights.status.isin(["on_time", "delayed"])
                & flights.actual_time.eq(actual.dt.strftime("%H:%M")))
    # Use the same morning forecast and historical feature vintage for both
    # variants. Early T-60s cannot be guaranteed to have that entire vintage.
    departures = flights.direction.eq("departure")
    available_events = actual + pd.to_timedelta(event_lag, unit="min")
    already_departed = reliable & actual.lt(cutoffs)
    selected = departures & cutoffs.ge(morning) & ~already_departed
    targets = flights.loc[selected].copy().reset_index(drop=True)
    if targets.empty:
        raise ValueError("No departures with a T-60 at or after the morning forecast cutoff")
    target_times = cutoffs.loc[selected].to_numpy(dtype="datetime64[ns]")
    dynamic = pd.DataFrame({"id": targets.id})
    dynamic[common.DEPARTURE_BACKLOG] = departure_backlog(
        plan.loc[departures].to_numpy(dtype="datetime64[ns]"),
        available_events.where(reliable).loc[departures].to_numpy(dtype="datetime64[ns]"),
        target_times,
    )
    for direction, prefix in (("arrival", "arr"), ("departure", "dep")):
        events = reliable & flights.direction.eq(direction)
        times = available_events.loc[events].to_numpy(dtype="datetime64[ns]")
        delayed = flights.loc[events, "status"].eq("delayed").to_numpy(dtype=np.int64)
        recent = recent_operations(times, delayed, target_times, 30)
        hour = recent_operations(times, delayed, target_times, 60)
        for minutes, stats in ((30, recent), (60, hour)):
            for name, values in zip(("count", "delayed", "rate"), stats):
                dynamic[f"t60_{prefix}_{minutes}m_{name}"] = values
        previous_rate = delay_rate(hour[0] - recent[0], hour[1] - recent[1])
        dynamic[f"t60_{prefix}_delay_rate_change_30m"] = recent[2] - previous_rate
        if direction == "arrival":
            airline_stats = recent_airline_arrivals(flights.loc[events, "airline_code"], times, delayed,
                                                   targets.airline_code, target_times)
            dynamic[common.RECENT_AIRLINE] = np.column_stack(airline_stats)

    groups = common.feature_groups(defaults)
    numeric = [feature for features in groups.values() for feature in features]
    inputs = pd.read_csv(defaults.inputs, usecols=["id", *numeric], dtype={"id": str})
    joined = dynamic.merge(inputs, on="id", how="left", validate="one_to_one", indicator=True)
    if not joined.pop("_merge").eq("both").all():
        raise ValueError("Some departure targets are missing morning features")
    # Age the same archived forecast through the flight-level prediction cutoff.
    delta = (cutoffs.loc[selected] - morning.loc[selected]).dt.total_seconds().to_numpy() / 3600
    joined["wx_issue_age_h"] += delta
    output.mkdir(parents=True, exist_ok=False)
    targets["prediction_cutoff_kst"] = cutoffs.loc[selected].dt.strftime("%Y-%m-%d %H:%M").to_numpy()
    targets.to_csv(output / "flights.csv.gz", index=False)
    dynamic_columns = [*common.RECENT_OPS, *common.RECENT_TRENDS, *common.RECENT_AIRLINE, common.DEPARTURE_BACKLOG]
    joined[["id", *numeric, *dynamic_columns]].to_csv(output / "inputs.csv.gz", index=False)
    audit = {"departure_rows": int(departures.sum()), "cohort_rows": len(targets),
             "labelled_rows": int(targets["mask"].eq("False").sum()),
             "early_cutoffs_excluded": int((departures & cutoffs.lt(morning)).sum()),
             "already_departed_excluded_after_0530": int((departures & cutoffs.ge(morning) & already_departed).sum()),
             "forecast": "Same 05:30-available forecast vintage for both variants; time-of-flight forecast retained",
             "events": "Schedule plus validated signed delay reproduces the recorded actual time. Availability is assumed to equal event time plus the specified lag.",
             "schedule": "Historical reconstructed schedule; no per-flight T-60 snapshots available",
             "event_lag_minutes": event_lag,
             "cutoff_rule": "Windows use event time plus reporting lag, inclusive start and exclusive cutoff",
             "trend": "Recent 30-minute delay rate minus the preceding 30-minute rate; missing if either window is empty",
             "airline": "Arrival count and delay rate over 60 minutes for the target departure's airline code",
             "departure_backlog": "Scheduled departures 15 to 60 minutes before cutoff, inclusive, without a reliable departure confirmation strictly before cutoff",
             "labels": "Existing status, delayed is more than 15 minutes where delay minutes are reliable",
             "dynamic_columns": dynamic_columns,
             "event_rows": flights.loc[reliable, "direction"].value_counts().to_dict()}
    common.write_json(output / "data_audit.json", audit)
    print(json.dumps(common.clean(audit), ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=common.ROOT / "Data/model/results/XGBoost/departure_t60/data")
    parser.add_argument("--event-lag-minutes", type=int, default=0)
    args = parser.parse_args()
    if args.event_lag_minutes < 0:
        parser.error("event-lag-minutes must be nonnegative")
    prepare(args.output, args.event_lag_minutes)


if __name__ == "__main__":
    main()
