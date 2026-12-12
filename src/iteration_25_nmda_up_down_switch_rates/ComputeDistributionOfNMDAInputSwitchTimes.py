"""Compute empirical NMDA switching and mean first-passage distributions."""

import unittest
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from CompartmentCurveColors import (
    CURVE_GAMMA,
    CURVE_VOLTAGE,
    bistability_region_style,
    compartment_curve_color,
    gamma_bifurcation_style,
)
from brian2 import Hz, kHz, ms, mV, nS
from scipy.special import expi
from scipy.stats import norm

from iteration_21_nmda_spikes_under_ei_balance.GeneralizedLambert import find_fixed_points
from iteration_21_nmda_spikes_under_ei_balance.NMDABifurcationParameters import (
    NMDABifurcationParameters,
    POLSKY_MAGNESIUM_CONCENTRATION,
)
from iteration_21_nmda_spikes_under_ei_balance.ShotNoiseCumulants import (
    filtered_nmda_shot_noise_cumulants,
)
from iteration_21_nmda_spikes_under_ei_balance.SimulateNMDASpikesUnderEIBalanceScripts import (
    AmpaNmdaExperimentConfig,
    simulate_ampa_nmda_single_compartment_ensemble,
)


OUTPUT_DIR = Path(__file__).resolve().parent / "plot_output"
MODE_S = "mode_s"
MODE_GAMMA = "mode_gamma"
TRACE_TIME_WINDOW_MS = (500.0, 1500.0)

# Local palette for the six distributions in the dwell-time figure. These
# colors are specific to this figure and intentionally do not belong to the
# reusable per-compartment palette in CompartmentCurveColors.py.
SWITCHING_DISTRIBUTION_COLORS = {
    "voltage_t_down": "#7189A3",
    "voltage_t_up": "#B58A68",
    "gamma_t_down": "#765A9A",
    "gamma_t_up": "#D0644F",
    "delta_t_down_up": "#D0644F",
    "delta_t_up_down": "#765A9A",
}


def _nmda_display_quantity(result, analysis, experiment, mode):
    """Return the selected NMDA coordinate, thresholds, and plot labels."""
    if mode == MODE_S:
        return {
            "values": np.asarray(result["s_nmda"]),
            "thresholds": analysis["s_bifurcations"],
            "symbol": "s",
            "axis_label": r"$s_{\mathrm{NMDA}}$",
        }
    if mode == MODE_GAMMA:
        if experiment is None:
            raise ValueError("experiment is required in mode_gamma")
        scale = (
            float(experiment.g_nmda_max / nS)
            / (int(experiment.n_nmda) * float(experiment.g_L / nS))
        )
        # Preserve s_nmda and add the rescaled trace as a separate result array.
        result["gamma_nmda"] = np.asarray(result["s_nmda"]) * scale
        return {
            "values": result["gamma_nmda"],
            "thresholds": tuple(value * scale for value in analysis["s_bifurcations"]),
            "symbol": r"\gamma",
            "axis_label": r"$\gamma$",
        }
    raise ValueError(f"mode must be {MODE_S!r} or {MODE_GAMMA!r}, got {mode!r}")

def classify_hysteretic_states(values, lower_threshold, upper_threshold, initial_states=None):
    """Classify traces as Down=-1 or Up=1 with hysteresis between thresholds."""
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[None, :]
    if values.ndim != 2 or values.shape[1] == 0:
        raise ValueError("values must be a non-empty 1-D or 2-D array")
    if not lower_threshold < upper_threshold:
        raise ValueError("lower_threshold must be below upper_threshold")
    if initial_states is None:
        midpoint = 0.5 * (lower_threshold + upper_threshold)
        initial_states = np.where(values[:, 0] <= midpoint, -1, 1)
    initial_states = np.asarray(initial_states, dtype=int)
    if initial_states.ndim == 0:
        initial_states = np.full(values.shape[0], int(initial_states))
    if initial_states.shape != (values.shape[0],) or not np.all(
        np.isin(initial_states, (-1, 1))
    ):
        raise ValueError("initial_states must contain one -1 or 1 per trace")

    states = np.empty(values.shape, dtype=np.int8)
    states[:, 0] = initial_states
    for time_index in range(1, values.shape[1]):
        previous = states[:, time_index - 1]
        current_values = values[:, time_index]
        states[:, time_index] = previous
        states[(previous == -1) & (current_values > upper_threshold), time_index] = 1
        states[(previous == 1) & (current_values < lower_threshold), time_index] = -1
    return states


def transition_events(states, time_ms):
    """Return numbered state-transition records for every compartment."""
    states = np.asarray(states, dtype=np.int8)
    if states.ndim == 1:
        states = states[None, :]
    time_ms = np.asarray(time_ms, dtype=float)
    if states.ndim != 2 or states.shape[1] != time_ms.size:
        raise ValueError("states and time_ms must have matching time dimensions")
    events = []
    for compartment_index, trace in enumerate(states):
        indices = np.flatnonzero(trace[1:] != trace[:-1]) + 1
        direction_counts = {"down_to_up": 0, "up_to_down": 0}
        for index in indices:
            direction = "down_to_up" if trace[index] == 1 else "up_to_down"
            direction_counts[direction] += 1
            events.append({
                "compartment_index": compartment_index,
                "sample_index": int(index),
                "time_ms": float(time_ms[index]),
                "direction": direction,
                "event_number": direction_counts[direction],
            })
    return events


def complete_dwell_intervals(states, time_ms):
    """Return uncensored Down/Up dwell intervals bounded by two transitions."""
    states = np.asarray(states, dtype=np.int8)
    if states.ndim == 1:
        states = states[None, :]
    time_ms = np.asarray(time_ms, dtype=float)
    if states.ndim != 2 or states.shape[1] != time_ms.size:
        raise ValueError("states and time_ms must have matching time dimensions")
    intervals = []
    for compartment_index, trace in enumerate(states):
        transitions = np.flatnonzero(trace[1:] != trace[:-1]) + 1
        for interval_number, (start, stop) in enumerate(
            zip(transitions[:-1], transitions[1:]), start=1
        ):
            intervals.append({
                "compartment_index": compartment_index,
                "interval_number": interval_number,
                "state": int(trace[start]),
                "state_name": "Up" if trace[start] == 1 else "Down",
                "start_time_ms": float(time_ms[start]),
                "stop_time_ms": float(time_ms[stop]),
                "duration_ms": float(time_ms[stop] - time_ms[start]),
            })
    return intervals


def complete_ordered_dwell_intervals(accepted_transitions, time_key):
    """Return dwell intervals bounded by consecutive accepted switch records.

    Eliminated gamma excursions never enter ``accepted_transitions``.  Using
    ``start_time_ms`` therefore measures effective gamma-state durations,
    whereas ``voltage_time_ms`` measures the corresponding voltage-state
    durations.  Only alternating directions bound a genuine complete dwell.
    """
    records_by_compartment = {}
    for record in accepted_transitions:
        records_by_compartment.setdefault(record["compartment_index"], []).append(
            record
        )
    intervals = []
    for compartment_index, records in records_by_compartment.items():
        records.sort(key=lambda item: item[time_key])
        interval_number = 0
        for start_record, stop_record in zip(records[:-1], records[1:]):
            if start_record["direction"] == stop_record["direction"]:
                continue
            start_time_ms = float(start_record[time_key])
            stop_time_ms = float(stop_record[time_key])
            if stop_time_ms <= start_time_ms:
                continue
            state = 1 if start_record["direction"] == "down_to_up" else -1
            interval_number += 1
            intervals.append({
                "compartment_index": compartment_index,
                "interval_number": interval_number,
                "state": state,
                "state_name": "Up" if state == 1 else "Down",
                "start_time_ms": start_time_ms,
                "stop_time_ms": stop_time_ms,
                "duration_ms": stop_time_ms - start_time_ms,
            })
    return intervals


def pair_corresponding_transitions(
    s_events, voltage_events, maximum_response_delay_ms=100.0
):
    """Pair an s transition with the voltage response it produces.

    For each compartment and direction, match chronologically to the earliest
    still-unused voltage transition that occurs from 0 to
    ``maximum_response_delay_ms`` after the s transition.  An s transition with
    no such response is ignored *only* for lag calculation; the original event
    and state arrays are not modified.
    """
    if maximum_response_delay_ms < 0:
        raise ValueError("maximum_response_delay_ms must be non-negative")

    voltage_by_stream = {}
    for event in voltage_events:
        key = (event["compartment_index"], event["direction"])
        voltage_by_stream.setdefault(key, []).append(event)
    for events in voltage_by_stream.values():
        events.sort(key=lambda event: event["time_ms"])

    used_voltage_event_ids = set()
    pairs = []
    for s_event in sorted(s_events, key=lambda event: event["time_ms"]):
        key = (s_event["compartment_index"], s_event["direction"])
        voltage_event = None
        for candidate in voltage_by_stream.get(key, []):
            candidate_id = id(candidate)
            delay_ms = candidate["time_ms"] - s_event["time_ms"]
            if candidate_id in used_voltage_event_ids or delay_ms < 0:
                continue
            if delay_ms <= maximum_response_delay_ms:
                voltage_event = candidate
            break
        if voltage_event is None:
            continue
        used_voltage_event_ids.add(id(voltage_event))
        pairs.append({
            "compartment_index": s_event["compartment_index"],
            "direction": s_event["direction"],
            "event_number": s_event["event_number"],
            "s_time_ms": s_event["time_ms"],
            "voltage_time_ms": voltage_event["time_ms"],
            "voltage_minus_s_ms": voltage_event["time_ms"] - s_event["time_ms"],
        })
    return pairs


def summarize_switching_times(s_intervals, voltage_intervals, transition_pairs):
    """Return counts and empirical means for dwell times and V-minus-s lags."""
    summary = {}
    for source_name, intervals in (("s", s_intervals), ("voltage", voltage_intervals)):
        for state_value, state_name in ((-1, "down"), (1, "up")):
            durations = np.asarray(
                [item["duration_ms"] for item in intervals if item["state"] == state_value],
                dtype=float,
            )
            summary[f"{source_name}_{state_name}_count"] = int(durations.size)
            summary[f"{source_name}_{state_name}_mean_ms"] = (
                float(np.mean(durations)) if durations.size else np.nan
            )
    for direction in ("down_to_up", "up_to_down"):
        deltas = np.asarray(
            [pair["voltage_minus_s_ms"] for pair in transition_pairs
             if pair["direction"] == direction],
            dtype=float,
        )
        summary[f"{direction}_pair_count"] = int(deltas.size)
        summary[f"{direction}_mean_voltage_minus_s_ms"] = (
            float(np.mean(deltas)) if deltas.size else np.nan
        )
    return summary


def classify_voltage_states(voltage_mV, middle_fixed_point_mV):
    """Classify voltage independently using the stationary unstable root ``V2(s0)``.

    Values strictly below the threshold are Down (-1); values at or above it are
    Up (+1).  In particular, the instantaneous NMDA state must never override the
    observed voltage state.
    """
    voltage_mV = np.asarray(voltage_mV, dtype=float)
    if voltage_mV.ndim == 1:
        voltage_mV = voltage_mV[None, :]
    if voltage_mV.ndim != 2 or voltage_mV.shape[1] == 0:
        raise ValueError("voltage_mV must be a non-empty 1-D or 2-D array")
    if not np.isfinite(middle_fixed_point_mV):
        raise ValueError("middle_fixed_point_mV must be finite")
    return np.where(voltage_mV < middle_fixed_point_mV, -1, 1).astype(np.int8)


def compute_stationary_middle_fixed_point(experiment):
    """Return analytical stationary ``s0`` and its unstable voltage root V2."""
    s0 = filtered_nmda_shot_noise_cumulants(
        float(experiment.n_nmda * experiment.r_e / Hz),
        float(experiment.tau_nmda_rise / ms),
        float(experiment.tau_nmda_decay / ms),
        float(experiment.alpha_nmda / kHz),
        experiment.w_nmda,
    )[0]
    aggregate_nmda_conductance_nS = (
        float(experiment.g_nmda_max / nS) / int(experiment.n_nmda) * s0
    )
    roots = find_fixed_points(
        aggregate_nmda_conductance_nS,
        g_l=float(experiment.g_L / nS),
        e_l=float(experiment.E_L / mV),
        e_e=float(experiment.E_E / mV),
        a=float(experiment.magnesium) / 3.57,
        b=0.08,
    )
    if len(roots) != 3:
        raise ValueError(
            f"stationary s0={s0:.6g} does not produce three voltage fixed points"
        )
    return float(s0), float(roots[1])


def voltage_to_additive_noise_coordinate(
    voltage_mV, experiment, *, reference_voltage_mV=None
):
    r"""Evaluate the closed-form multiplicative-to-additive transform ``Y(V)``.

    This implements

    .. math::

       Y(V)=-\frac{N C_m}{\bar g_{\rm NMDA}}
       \int_{V_0}^{V}\frac{1+A e^{-B V'}}{V'-E_E}\,dV',

    with ``B=0.08 / mV`` and, by default, ``V0=E_L``.  The returned coordinate
    is in milliseconds because ``C_m / g_NMDA`` has units of time.
    """
    voltage_mV = np.asarray(voltage_mV, dtype=float)
    voltage = voltage_mV * mV
    e_e = experiment.E_E
    if reference_voltage_mV is None:
        reference_voltage_mV = float(experiment.E_L / mV)
    reference_voltage_mV = float(reference_voltage_mV)
    reference_voltage = reference_voltage_mV * mV
    if np.any(np.isclose((voltage - e_e) / mV, 0.0)) or np.isclose(
        (reference_voltage - e_e) / mV, 0.0
    ):
        raise ValueError("Y(V) is singular at the excitatory reversal potential")

    magnesium_a = float(experiment.magnesium) / 3.57
    magnesium_b = 0.08 / mV
    voltage_distance = voltage - e_e
    reference_distance = reference_voltage - e_e
    primitive_difference = np.log(
        np.abs(voltage_distance / reference_distance)
    ) + magnesium_a * np.exp(-magnesium_b * e_e) * (
        expi(np.asarray(-magnesium_b * voltage_distance))
        - expi(float(-magnesium_b * reference_distance))
    )
    time_scale = (
        int(experiment.n_nmda)
        * experiment.C_m
        / experiment.g_nmda_max
    )
    return np.asarray(-time_scale * primitive_difference / ms, dtype=float)


def analyze_empirical_switching(result, experiment):
    """Compute s/V states, complete dwell times, and matched transition lags."""
    bifurcation_points = NMDABifurcationParameters.compute_bifurcation_points(
        experiment
    )
    s_bifurcation_1, s_bifurcation_2 = tuple(
        point.s_nmda for point in bifurcation_points
    )
    # Points are ordered by increasing gamma/s.  The lower gamma fold is the
    # upper-voltage fold V_bif,2; the upper gamma fold is V_bif,1.
    voltage_bifurcations = tuple(
        {
            "gamma_bifurcation_index": gamma_index,
            "voltage_bifurcation_index": 3 - gamma_index,
            "voltage_mV": point.voltage_mV,
            "y_ms": float(
                voltage_to_additive_noise_coordinate(point.voltage_mV, experiment)
            ),
        }
        for gamma_index, point in enumerate(bifurcation_points, start=1)
    )
    s_states = classify_hysteretic_states(
        result["s_nmda"], s_bifurcation_1, s_bifurcation_2
    )
    stationary_s0, middle_fixed_point_mV = compute_stationary_middle_fixed_point(
        experiment
    )
    voltage_states = classify_voltage_states(
        result["voltage_mV"], middle_fixed_point_mV
    )
    result["y_voltage_ms"] = voltage_to_additive_noise_coordinate(
        result["voltage_mV"], experiment
    )
    middle_fixed_point_y_ms = float(
        voltage_to_additive_noise_coordinate(middle_fixed_point_mV, experiment)
    )
    s_events = transition_events(s_states, result["time_ms"])
    voltage_events = transition_events(voltage_states, result["time_ms"])
    s_dwell_intervals = complete_dwell_intervals(s_states, result["time_ms"])
    voltage_dwell_intervals = complete_dwell_intervals(
        voltage_states, result["time_ms"]
    )
    transition_pairs = pair_corresponding_transitions(s_events, voltage_events)
    return {
        "s_bifurcations": (s_bifurcation_1, s_bifurcation_2),
        "voltage_bifurcations": voltage_bifurcations,
        "stationary_s0": stationary_s0,
        "middle_fixed_point_mV": middle_fixed_point_mV,
        "middle_fixed_point_y_ms": middle_fixed_point_y_ms,
        "s_states": s_states,
        "voltage_states": voltage_states,
        "s_events": s_events,
        "voltage_events": voltage_events,
        "s_dwell_intervals": s_dwell_intervals,
        "voltage_dwell_intervals": voltage_dwell_intervals,
        "transition_pairs": transition_pairs,
        "summary": summarize_switching_times(
            s_dwell_intervals, voltage_dwell_intervals, transition_pairs
        ),
    }


def analyze_ordered_empirical_switching(result, experiment):
    """Analyze dwell times and lags using the accepted moving-boundary pairs.

    The import is intentionally local: the ordered-transition module reuses
    the simulation and basic state utilities from this file.  At runtime both
    modules are fully initialized, while their shared numerical implementation
    remains identical to the diagnostic plots and animations.
    """
    from iteration_25_nmda_up_down_switch_rates.DetectOrderedNMDAInputSwitchTimes import (
        classify_voltage_states_by_instantaneous_separatrix,
        detect_ordered_transitions,
        instantaneous_middle_fixed_point_envelope,
    )

    analysis = analyze_empirical_switching(result, experiment)
    gamma_display = _nmda_display_quantity(
        result, analysis, experiment, MODE_GAMMA
    )
    envelopes_mV = instantaneous_middle_fixed_point_envelope(
        gamma_display["values"],
        experiment,
        gamma_display["thresholds"],
    )
    voltage_states = np.empty_like(analysis["voltage_states"])
    for compartment in range(result["voltage_mV"].shape[0]):
        voltage_states[compartment] = (
            classify_voltage_states_by_instantaneous_separatrix(
                result["voltage_mV"][compartment],
                gamma_display["values"][compartment],
                envelopes_mV[compartment],
                gamma_display["thresholds"],
                time_ms=result["time_ms"],
            )
        )

    analysis["voltage_states"] = voltage_states
    analysis["voltage_events"] = transition_events(
        voltage_states, result["time_ms"]
    )
    ordering = detect_ordered_transitions(result, analysis, experiment)
    accepted = ordering["accepted_transitions"]
    transition_pairs = []
    for record in accepted:
        gamma_time_ms = float(record["start_time_ms"])
        voltage_time_ms = float(record["voltage_time_ms"])
        lag_ms = voltage_time_ms - gamma_time_ms
        if lag_ms < 0:
            raise ValueError(
                "accepted voltage transition precedes its numbered gamma transition"
            )
        transition_pairs.append({
            "compartment_index": record["compartment_index"],
            "direction": record["direction"],
            "event_number": record["event_number"],
            "s_time_ms": gamma_time_ms,
            "voltage_time_ms": voltage_time_ms,
            "voltage_minus_s_ms": lag_ms,
        })

    analysis["s_dwell_intervals"] = complete_ordered_dwell_intervals(
        accepted, "start_time_ms"
    )
    analysis["voltage_dwell_intervals"] = complete_ordered_dwell_intervals(
        accepted, "voltage_time_ms"
    )
    analysis["transition_pairs"] = transition_pairs
    analysis["ordering"] = ordering
    analysis["middle_fixed_point_envelopes_mV"] = envelopes_mV
    analysis["summary"] = summarize_switching_times(
        analysis["s_dwell_intervals"],
        analysis["voltage_dwell_intervals"],
        transition_pairs,
    )
    return analysis


def _plot_state_segmented_trace(axis, time_ms, values, states, color, label):
    axis.plot(time_ms, np.where(states == -1, values, np.nan), ":", color=color,
              lw=1.5, label=f"{label} Down")
    axis.plot(time_ms, np.where(states == 1, values, np.nan), "-", color=color,
              lw=1.5, label=f"{label} Up")


def plot_empirical_switching_diagnostics(
    result, analysis, output_path, *, experiment=None, mode=MODE_S,
    chosen_model_indices=(0, 1, 2), show_plot=False
):
    """Plot state-segmented V/s traces plus empirical distributions and fits."""
    figure, axes = plt.subplots(2, 3, figsize=(15, 9),
                               gridspec_kw={"width_ratios": [2, 1, 1]})
    nmda_display = _nmda_display_quantity(result, analysis, experiment, mode)
    rows = (
        (result["voltage_mV"], analysis["voltage_states"], "V [mV]", 2, CURVE_VOLTAGE),
        (nmda_display["values"], analysis["s_states"], nmda_display["axis_label"], 1, CURVE_GAMMA),
    )
    for row_index, (values, states, label, components, curve_type) in enumerate(rows):
        trace_axis, histogram_axis, fit_axis = axes[row_index]
        for model_index in chosen_model_indices:
            _plot_state_segmented_trace(
                trace_axis, result["time_ms"], values[model_index],
                states[model_index],
                compartment_curve_color(model_index, curve_type),
                f"compartment {model_index}",
            )
        flattened = np.asarray(values).ravel()
        histogram_axis.hist(flattened, bins=75, density=True,
                            orientation="horizontal", color="tab:green", alpha=0.7)
        fit_axis.hist(flattened, bins=75, density=True, orientation="horizontal",
                      color="0.88")
        if components == 1:
            mean, sigma = norm.fit(flattened)
            grid = np.linspace(flattened.min(), flattened.max(), 1000)
            fit_axis.plot(norm.pdf(grid, mean, sigma), grid, color="tab:red", lw=2,
                          label=rf"Normal: $\mu={mean:.2f}$, $\sigma={sigma:.2f}$")
        else:
            median = np.median(flattened)
            for subset, color, name in (
                (flattened[flattened <= median], "tab:purple", "Down-side Normal"),
                (flattened[flattened > median], "tab:pink", "Up-side Normal"),
            ):
                mean, sigma = norm.fit(subset)
                grid = np.linspace(subset.min(), subset.max(), 500)
                fit_axis.plot(norm.pdf(grid, mean, sigma), grid, color=color, lw=2,
                              label=name)
        if row_index == 0:
            voltage_bifurcations_mV = sorted(
                item["voltage_mV"]
                for item in analysis.get("voltage_bifurcations", ())
            )
            for voltage_axis in (trace_axis, histogram_axis, fit_axis):
                if len(voltage_bifurcations_mV) == 2:
                    voltage_axis.axhspan(
                        *voltage_bifurcations_mV,
                        **bistability_region_style(),
                        zorder=0,
                        label="bistable region",
                    )
        if row_index == 1:
            for s_axis in (trace_axis, histogram_axis, fit_axis):
                s_axis.axhspan(
                    *nmda_display["thresholds"],
                    **bistability_region_style(),
                    zorder=0,
                    label="bistable region",
                )
            for bifurcation_index, threshold in enumerate(
                nmda_display["thresholds"], start=1
            ):
                bifurcation_label = (
                    rf"${nmda_display['symbol']}_{{\mathrm{{bif}},{bifurcation_index}}}="
                    rf"{threshold:.2f}$"
                )
                for s_axis in (trace_axis, histogram_axis, fit_axis):
                    s_axis.axhline(
                        threshold,
                        **gamma_bifurcation_style(bifurcation_index),
                        linewidth=1.6,
                        label=bifurcation_label,
                    )
        trace_axis.set(xlabel="time [ms]", ylabel=label)
        trace_axis.set_xlim(*TRACE_TIME_WINDOW_MS)
        histogram_axis.set(xlabel="probability density", ylabel=label)
        fit_axis.set(xlabel="fitted density", ylabel=label)
        trace_axis.legend(fontsize=7, ncol=2)
        if row_index in (0, 1):
            histogram_axis.legend(fontsize=8)
        fit_axis.legend(fontsize=8)
    axes[0, 0].set_title("State-segmented traces: dotted Down, solid Up")
    axes[0, 1].set_title("Empirical distribution")
    axes[0, 2].set_title("Normal fits")
    figure.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    if show_plot:
        plt.show(block=False)
    else:
        plt.close(figure)
    return output_path, figure, axes


def plot_switching_time_distributions(
    analysis, output_path, *, mode=MODE_S, show_plot=False
):
    """Plot complete dwell-time and matched V-minus-s transition-lag distributions."""
    figure, axes = plt.subplots(3, 2, figsize=(14, 13))
    nmda_name = r"$s_{\mathrm{NMDA}}$" if mode == MODE_S else r"$\gamma$"
    if mode not in (MODE_S, MODE_GAMMA):
        raise ValueError(f"mode must be {MODE_S!r} or {MODE_GAMMA!r}, got {mode!r}")
    state_names = {-1: "Down", 1: "Up"}
    voltage_colors = {
        -1: SWITCHING_DISTRIBUTION_COLORS["voltage_t_down"],
        1: SWITCHING_DISTRIBUTION_COLORS["voltage_t_up"],
    }
    nmda_colors = {
        -1: SWITCHING_DISTRIBUTION_COLORS["gamma_t_down"],
        1: SWITCHING_DISTRIBUTION_COLORS["gamma_t_up"],
    }
    sources = (
        ("V", analysis["voltage_dwell_intervals"], voltage_colors, (0.0, 1000.0)),
        (nmda_name, analysis["s_dwell_intervals"], nmda_colors, (0.0, 600.0)),
    )
    for row, (source_name, intervals, colors, x_limits) in enumerate(sources):
        for column, state in enumerate((-1, 1)):
            durations = [item["duration_ms"] for item in intervals if item["state"] == state]
            axis = axes[row, column]
            if durations:
                axis.hist(durations, bins="auto", color=colors[state], alpha=0.85)
                axis.axvline(np.mean(durations), color="black", ls="--",
                             label=rf"mean={np.mean(durations):.2f} ms")
                axis.legend(fontsize=11)
            if source_name == "V":
                title = rf"$V_{{\mathrm{{{state_names[state]}}}}}$"
            elif mode == MODE_GAMMA:
                title = rf"$\gamma_{{\mathrm{{{state_names[state]}}}}}$"
            else:
                title = rf"$s_{{\mathrm{{NMDA}},{state_names[state]}}}$"
            axis.set_title(title, fontsize=14)
            axis.set_xlabel("duration [ms]")
            axis.set_ylabel("count")
            axis.set_xlim(*x_limits)
    transition_specs = (
        (
            "down_to_up",
            "Down",
            "Up",
            SWITCHING_DISTRIBUTION_COLORS["delta_t_down_up"],
        ),
        (
            "up_to_down",
            "Up",
            "Down",
            SWITCHING_DISTRIBUTION_COLORS["delta_t_up_down"],
        ),
    )
    for column, (direction, initial_state, final_state, color) in enumerate(
        transition_specs
    ):
        axis = axes[2, column]
        deltas = [pair["voltage_minus_s_ms"] for pair in analysis["transition_pairs"]
                  if pair["direction"] == direction]
        if deltas:
            axis.hist(deltas, bins="auto", color=color, alpha=0.85)
            axis.axvline(np.mean(deltas), color="black", ls="--",
                         label=rf"mean={np.mean(deltas):.2f} ms")
            axis.legend(fontsize=11)
        transition = rf"\mathrm{{{initial_state}}}\to\mathrm{{{final_state}}},i"
        if mode == MODE_GAMMA:
            nmda_transition = rf"\gamma_{{{transition}}}"
            nmda_time_label = r"\gamma"
        else:
            nmda_transition = rf"s_{{\mathrm{{NMDA}},{transition}}}"
            nmda_time_label = r"s_{\mathrm{NMDA}}"
        axis.set_title(
            rf"$\Delta t \left[V_{{{transition}}}-{nmda_transition} \right]$",
            fontsize=14,
        )
        axis.set_xlabel(rf"$t_V-t_{{{nmda_time_label}}}$ [ms]")
        axis.set_ylabel("count")
    for axis in axes.flat:
        axis.xaxis.label.set_size(13)
        axis.yaxis.label.set_size(13)
        axis.tick_params(axis="both", labelsize=12)
    figure.suptitle("Durations of Up and Down states", fontsize=18, y=0.985)
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.95), h_pad=4.5, w_pad=2.5)
    lag_row_top = max(axis.get_position().y1 for axis in axes[2])
    figure.text(
        0.5,
        lag_row_top + 0.055,
        "Time lag in state transitions",
        ha="center",
        va="bottom",
        fontsize=16,
        fontweight="bold",
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    if show_plot:
        plt.show(block=False)
    else:
        plt.close(figure)
    return output_path, figure, axes


def plot_individual_state_split_traces(
    result,
    analysis,
    output_dir,
    *,
    experiment=None,
    mode=MODE_S,
    chosen_model_indices=(0, 1, 2),
    output_paths_by_model=None,
    show_plot=False,
):
    """Save one three-panel V/gamma/Y(V) diagnostic per compartment."""
    nmda_display = _nmda_display_quantity(result, analysis, experiment, mode)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_paths = []
    for model_index in chosen_model_indices:
        if not 0 <= model_index < result["voltage_mV"].shape[0]:
            raise IndexError(f"compartment index {model_index} is out of range")
        voltage_color = compartment_curve_color(model_index, CURVE_VOLTAGE)
        gamma_color = compartment_curve_color(model_index, CURVE_GAMMA)
        figure, axes = plt.subplots(3, 1, figsize=(12, 9.5), sharex=True)
        _plot_state_segmented_trace(
            axes[0],
            result["time_ms"],
            result["voltage_mV"][model_index],
            analysis["voltage_states"][model_index],
            voltage_color,
            f"compartment {model_index}",
        )
        voltage_bifurcations_mV = sorted(
            item["voltage_mV"]
            for item in analysis.get("voltage_bifurcations", ())
        )
        if len(voltage_bifurcations_mV) == 2:
            axes[0].axhspan(
                *voltage_bifurcations_mV,
                **bistability_region_style(),
                zorder=0,
                label="bistable region",
            )
        for bifurcation in analysis.get("voltage_bifurcations", ()):
            gamma_index = bifurcation["gamma_bifurcation_index"]
            voltage_index = bifurcation["voltage_bifurcation_index"]
            voltage_mV = bifurcation["voltage_mV"]
            axes[0].axhline(
                voltage_mV,
                **gamma_bifurcation_style(gamma_index),
                linewidth=1.6,
                label=(
                    rf"$V_{{\mathrm{{bif}},{voltage_index}}}"
                    rf"(\gamma_{{\mathrm{{bif}},{gamma_index}}})="
                    rf"{voltage_mV:.2f}\,\mathrm{{mV}}$"
                ),
            )
        _plot_state_segmented_trace(
            axes[1],
            result["time_ms"],
            nmda_display["values"][model_index],
            analysis["s_states"][model_index],
            gamma_color,
            f"compartment {model_index}",
        )
        axes[1].axhspan(
            *nmda_display["thresholds"],
            **bistability_region_style(),
            zorder=0,
            label="bistable region",
        )
        for bifurcation_index, threshold in enumerate(
            nmda_display["thresholds"], start=1
        ):
            bifurcation_style = gamma_bifurcation_style(bifurcation_index)
            axes[1].axhline(
                threshold,
                **bifurcation_style,
                linewidth=1.6,
                label=(
                    rf"${nmda_display['symbol']}_{{\mathrm{{bif}},{bifurcation_index}}}="
                    rf"{threshold:.2f}$"
                ),
            )
        if "y_voltage_ms" in result:
            _plot_state_segmented_trace(
                axes[2],
                result["time_ms"],
                result["y_voltage_ms"][model_index],
                analysis["voltage_states"][model_index],
                voltage_color,
                f"compartment {model_index}",
            )
        y_bifurcations_ms = sorted(
            item["y_ms"] for item in analysis.get("voltage_bifurcations", ())
        )
        if len(y_bifurcations_ms) == 2:
            axes[2].axhspan(
                *y_bifurcations_ms,
                **bistability_region_style(),
                zorder=0,
                label="bistable region",
            )
        for bifurcation in analysis.get("voltage_bifurcations", ()):
            gamma_index = bifurcation["gamma_bifurcation_index"]
            voltage_index = bifurcation["voltage_bifurcation_index"]
            y_ms = bifurcation["y_ms"]
            axes[2].axhline(
                y_ms,
                **gamma_bifurcation_style(gamma_index),
                linewidth=1.6,
                label=(
                    rf"$Y(V_{{\mathrm{{bif}},{voltage_index}}})="
                    rf"{y_ms:.2f}\,\mathrm{{ms}}$"
                ),
            )
        axes[0].set_ylabel(r"$V$ [mV]")
        axes[1].set_ylabel(nmda_display["axis_label"])
        axes[2].set_ylabel(r"$y=Y(V)$ [ms]")
        axes[2].set_xlabel("time [ms]")
        axes[2].set_xlim(*TRACE_TIME_WINDOW_MS)
        axes[0].set_title(
            f"Membrane voltage with NMDA Up and Down states induced by filtered "r"$\gamma(t)$"
        )
        axes[1].set_title(
            r"$\gamma(t)$"f" with " r"$\gamma$ Up and Down states"
        )
        axes[2].set_title(
            r"Additive-noise coordinate $y(t)=Y(V(t))$"
        )
        figure.suptitle(f"Simulation of compartment {model_index} under stochastic Poissonian input")
        for axis in axes:
            axis.legend(fontsize=8, loc="best")
        figure.tight_layout()
        output_path = (
            Path(output_paths_by_model[model_index])
            if output_paths_by_model is not None
            and model_index in output_paths_by_model
            else output_dir / f"compartment_{model_index}_state_split_traces.png"
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_path, dpi=220, bbox_inches="tight")
        if show_plot:
            plt.show(block=False)
        else:
            plt.close(figure)
        output_paths.append(output_path)
    return output_paths


def simulate_and_plot_empirical_switching_times(
    experiment, output_dir, *, mode=MODE_S, chosen_model_indices=(0, 1, 2),
    show_plot=False
):
    """Run Brian2, analyze empirical switching, and save both diagnostics."""
    result = simulate_ampa_nmda_single_compartment_ensemble(experiment)
    analysis = analyze_ordered_empirical_switching(result, experiment)
    output_dir = Path(output_dir)
    diagnostics_path, _, _ = plot_empirical_switching_diagnostics(
        result, analysis, output_dir / "empirical_switching_diagnostics.png",
        experiment=experiment, mode=mode,
        chosen_model_indices=chosen_model_indices, show_plot=show_plot,
    )
    timing_path, _, _ = plot_switching_time_distributions(
        analysis, output_dir / "empirical_switching_time_distributions.png",
        mode=mode, show_plot=show_plot,
    )
    individual_trace_paths = plot_individual_state_split_traces(
        result,
        analysis,
        output_dir / "individual_compartments",
        experiment=experiment, mode=mode,
        chosen_model_indices=chosen_model_indices,
        show_plot=show_plot,
    )
    return {
        "experiment": experiment,
        "result": result,
        "analysis": analysis,
        "mode": mode,
        "diagnostics_path": diagnostics_path,
        "timing_path": timing_path,
        "individual_trace_paths": individual_trace_paths,
    }


def default_gamma_switching_experiment():
    """Canonical seeded experiment shared by static traces and animations."""
    return AmpaNmdaExperimentConfig.from_fitted_apic20(
        r_e=28 * Hz,
    ).with_property(
        simulation_time=3_000 * ms,
        w_ampa=0 * nS,
        g_L=3.056 * nS,
        E_L=-70 * mV,
        E_E=0 * mV,
        tau_nmda_rise=2 * ms,
        tau_nmda_decay=50 * ms,
        alpha_nmda=0.46 * kHz,
        g_nmda_max=13.92 * nS,
        w_nmda=1.0,
        magnesium=POLSKY_MAGNESIUM_CONCENTRATION,
        random_seed=21,
    )

class ComputeDistributionOfNMDAInputSwitchTimes(unittest.TestCase):
    """IDE-runnable NMDA-only switching-time distribution simulations."""

    def test_closed_form_voltage_to_y_transform(self):
        """The closed form has Y(E_L)=0 and derivative Y'(V)=1/g(V)."""
        experiment = default_gamma_switching_experiment()
        voltages_mV = np.array([-65.0, -55.0, -45.0, -30.0])
        step_mV = 1e-4
        numerical_derivative = (
            voltage_to_additive_noise_coordinate(
                voltages_mV + step_mV, experiment
            )
            - voltage_to_additive_noise_coordinate(
                voltages_mV - step_mV, experiment
            )
        ) / (2.0 * step_mV)
        magnesium_a = float(experiment.magnesium) / 3.57
        e_e_mV = float(experiment.E_E / mV)
        time_scale_ms = float(
            int(experiment.n_nmda)
            * experiment.C_m
            / experiment.g_nmda_max
            / ms
        )
        expected_derivative = -time_scale_ms * (
            1.0 + magnesium_a * np.exp(-0.08 * voltages_mV)
        ) / (voltages_mV - e_e_mV)
        np.testing.assert_allclose(
            numerical_derivative, expected_derivative, rtol=1e-8, atol=1e-10
        )
        self.assertAlmostEqual(
            float(
                voltage_to_additive_noise_coordinate(
                    float(experiment.E_L / mV), experiment
                )
            ),
            0.0,
        )

    def test_simulate_and_plot_empirical_switching_times(self):
        """Run the 28 Hz experiment directly from PyCharm; no assertions."""
        experiment = default_gamma_switching_experiment()
        return simulate_and_plot_empirical_switching_times(
            experiment,
            OUTPUT_DIR / "empirical_switching_times" / "28_Hz",
            chosen_model_indices=(0, 1, 2),
            mode=MODE_GAMMA,
            show_plot=True,
        )


if __name__ == "__main__":
    unittest.main()
