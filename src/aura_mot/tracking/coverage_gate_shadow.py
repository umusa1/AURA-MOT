"""Causal coverage-gate controller with explicit shadow and active modes."""

import csv
import os
from collections import deque

import numpy as np


def _write_row(config, row):
    csv_path = config.get("csv_path")
    if not csv_path:
        return
    parent = os.path.dirname(csv_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    first_write = not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0
    with open(csv_path, "a", newline="") as log_file:
        writer = csv.DictWriter(log_file, fieldnames=list(row.keys()))
        if first_write:
            writer.writeheader()
        writer.writerow(row)


def _new_state(config, active_gate):
    return {
        "sequence": config.get("sequence", ""),
        "frame": None,
        "frame_position": 0,
        "current_minima": [],
        "history": deque(maxlen=int(config.get("window_frames", 200))),
        "proposed_gate": float(active_gate),
        "last_target": np.nan,
        "last_updated": False,
    }


def _advance_to_frame(config, state, new_frame, configured_gate):
    if state["frame"] is not None:
        completed = np.asarray(state["current_minima"], dtype=np.float64)
        completed = completed[np.isfinite(completed) & (completed >= 0.0)]
        # Match the frozen offline definition: only frames containing at least
        # one pre-gate candidate observation advance the adaptive window.
        if completed.size:
            state["history"].append(completed)
            state["frame_position"] += 1

    history_arrays = [values for values in state["history"] if values.size]
    pooled = np.concatenate(history_arrays) if history_arrays else np.empty(0, dtype=np.float64)
    warmup = int(config.get("warmup_frames", 50))
    min_samples = int(config.get("min_samples", 200))
    interval = int(config.get("update_interval", 10))
    should_update = (
        len(state["history"]) >= warmup
        and pooled.size >= min_samples
        and state["frame_position"] % interval == 0
    )

    target = np.nan
    if should_update:
        quantile = float(config.get("quantile", 0.95))
        eta = float(config.get("eta", 0.05))
        lower = float(config.get("lower_gate", configured_gate / 4.0))
        upper = float(config.get("upper_gate", configured_gate * 2.0))
        raw_target = float(np.quantile(pooled, quantile))
        target = float(np.clip(raw_target, lower, upper))
        previous = max(float(state["proposed_gate"]), np.finfo(float).tiny)
        state["proposed_gate"] = float(
            np.exp((1.0 - eta) * np.log(previous) + eta * np.log(target))
        )

    state["frame"] = new_frame
    state["current_minima"] = []
    state["last_target"] = target
    state["last_updated"] = should_update
    mode = config.get("mode", "shadow")
    applied_gate = (
        state["proposed_gate"]
        if mode in ("active", "car_active")
        else configured_gate
    )
    _write_row(config, {
        "sequence": config.get("sequence", ""),
        "frame": new_frame,
        "mode": mode,
        "configured_gate": float(configured_gate),
        "active_gate": float(applied_gate),
        "proposed_gate": float(state["proposed_gate"]),
        "target_gate": target,
        "updated": int(should_update),
        "history_frames": len(state["history"]),
        "history_samples": int(pooled.size),
        "quantile": float(config.get("quantile", 0.95)),
        "window_frames": int(config.get("window_frames", 200)),
        "warmup_frames": warmup,
        "update_interval": interval,
        "eta": float(config.get("eta", 0.05)),
    })


def begin_coverage_frame(params):
    """Finalize the prior frame and freeze one gate for the new frame."""
    config = params.get("coverage_shadow")
    if not config or not config.get("enabled", False):
        return
    configured_gate = float(params.get("chi2_gate", 7.815))
    sequence = config.get("sequence", "")
    frame = config.get("frame", "")
    state = config.get("state")
    if state is None or state.get("sequence") != sequence:
        state = _new_state(config, configured_gate)
        config["state"] = state
    if state["frame"] != frame:
        _advance_to_frame(config, state, frame, configured_gate)


def association_gate(params, fallback_gate, class_id=None):
    """Return the proposal only for classes enabled by an explicit active mode."""
    config = params.get("coverage_shadow")
    if not config or not config.get("enabled", False):
        return float(fallback_gate)
    mode = config.get("mode", "shadow")
    if mode not in ("active", "car_active"):
        return float(fallback_gate)
    if mode == "car_active" and (class_id is None or int(class_id) != 0):
        return float(fallback_gate)
    state = config.get("state")
    if state is None or state.get("frame") != config.get("frame", ""):
        return float(fallback_gate)
    return float(state["proposed_gate"])


def observe_detection_minima(params, detection_minima, class_id=None):
    """Accumulate pre-gate minima from classes selected by the active mode."""
    config = params.get("coverage_shadow")
    if not config or not config.get("enabled", False):
        return
    if config.get("mode", "shadow") == "car_active" and (
            class_id is None or int(class_id) != 0):
        return
    state = config.get("state")
    if state is None or state.get("frame") != config.get("frame", ""):
        begin_coverage_frame(params)
        state = config.get("state")
    state["current_minima"].extend(float(value) for value in detection_minima)

