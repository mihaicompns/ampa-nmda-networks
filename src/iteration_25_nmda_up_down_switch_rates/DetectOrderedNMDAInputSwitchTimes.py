"""Diagnose the chronological pairing of gamma excursions and voltage switches.

Unlike a switching-curve approximation, this module does not assume that every
crossing into a monostable gamma region switches the membrane.  A monostable
excursion is retained only when the corresponding voltage transition follows
within the configured response window.  Rejected excursions are shown as E in
the diagnostic plots, while accepted gamma/voltage events receive the same
chronological number.
"""

import unittest
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation
import numpy as np
from CompartmentCurveColors import (
    CURVE_GAMMA,
    CURVE_VOLTAGE,
    compartment_curve_color,
    gamma_bifurcation_style,
)
from brian2 import Hz, kHz, ms, mV, nF, nS
from scipy.optimize import curve_fit

from iteration_20_nonlin_dynamics_NMDA.SimulateFittedApic20NullclineScripts import (
    classify_intersection_stability,
    estimate_zero_crossings,
)

from iteration_21_nmda_spikes_under_ei_balance.GeneralizedLambert import (
    find_fixed_points,
    fixed_point_current_slope,
)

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
from iteration_25_nmda_up_down_switch_rates.ComputeDistributionOfNMDAInputSwitchTimes import (
    MODE_GAMMA,
    _nmda_display_quantity,
    analyze_empirical_switching,
    default_gamma_switching_experiment,
    transition_events,
)


OUTPUT_DIR = Path(__file__).resolve().parent / "plot_output" / "ordered_transitions"
DIAGNOSTIC_TIME_WINDOW_MS = (500.0, 1500.0)
MAXIMUM_RESPONSE_DELAY_MS = 100.0
POST_EXCURSION_RESPONSE_MS = 20.0

MONOSTABLE_DOWN = -1
BISTABLE = 0
MONOSTABLE_UP = 1


def estimate_empirical_gamma_tau(
    gamma, time_ms, *, maximum_lag_ms=300.0, fit_window_ms=(10.0, 200.0)
):
    """Estimate gamma's decay time from the simulated ensemble autocovariance.

    The identically distributed traces are centered by their pooled ensemble-
    time mean. Autocovariances are then pooled across compartments and
    normalized at zero lag before fitting ``A exp(-lag/tau)``. No theoretical
    NMDA time constant enters the estimate.
    """
    gamma = np.asarray(gamma, dtype=float)
    time_ms = np.asarray(time_ms, dtype=float)
    if gamma.ndim == 1:
        gamma = gamma[None, :]
    if gamma.ndim != 2 or gamma.shape[1] != time_ms.size or time_ms.size < 3:
        raise ValueError("gamma and time_ms must have matching time dimensions")
    dt_ms = float(np.median(np.diff(time_ms)))
    if dt_ms <= 0 or not np.allclose(np.diff(time_ms), dt_ms):
        raise ValueError("time_ms must be uniformly increasing")
    maximum_lag_samples = min(
        int(round(maximum_lag_ms / dt_ms)), gamma.shape[1] - 1
    )
    centered = gamma - gamma.mean()
    transform_length = 1 << (2 * gamma.shape[1] - 1).bit_length()
    spectra = np.fft.rfft(centered, n=transform_length, axis=1)
    autocovariance = np.fft.irfft(
        spectra * spectra.conjugate(), n=transform_length, axis=1
    )[:, : maximum_lag_samples + 1]
    sample_counts = gamma.shape[1] - np.arange(maximum_lag_samples + 1)
    autocovariance = (autocovariance / sample_counts).mean(axis=0)
    normalized = autocovariance / autocovariance[0]
    lags_ms = np.arange(maximum_lag_samples + 1) * dt_ms

    fit_mask = (
        (lags_ms >= fit_window_ms[0])
        & (lags_ms <= fit_window_ms[1])
        & (normalized > 0)
    )
    if np.count_nonzero(fit_mask) < 3:
        raise ValueError("fit window contains too few positive autocovariance values")

    def exponential(lag, amplitude, tau_ms):
        return amplitude * np.exp(-lag / tau_ms)

    parameters, _ = curve_fit(
        exponential,
        lags_ms[fit_mask],
        normalized[fit_mask],
        p0=(1.0, 50.0),
        bounds=((0.0, dt_ms), (np.inf, np.inf)),
    )
    amplitude, tau_ms = map(float, parameters)
    fitted = exponential(lags_ms, amplitude, tau_ms)
    return {
        "lags_ms": lags_ms,
        "normalized_autocovariance": normalized,
        "fitted_autocovariance": fitted,
        "fit_amplitude": amplitude,
        "tau_ms": tau_ms,
        "fit_window_ms": tuple(map(float, fit_window_ms)),
    }


def theoretical_filtered_nmda_autocorrelation(lags_ms, tau_rise_ms, tau_decay_ms):
    """Normalized autocorrelation of the filtered NMDA shot-noise process."""
    lags_ms = np.abs(np.asarray(lags_ms, dtype=float))
    tau_rise_ms = float(tau_rise_ms)
    tau_decay_ms = float(tau_decay_ms)
    if tau_decay_ms <= 0 or tau_rise_ms < 0:
        raise ValueError("NMDA time constants must be non-negative")
    if tau_rise_ms == 0:
        return np.exp(-lags_ms / tau_decay_ms)
    if np.isclose(tau_rise_ms, tau_decay_ms):
        tau_ms = 0.5 * (tau_rise_ms + tau_decay_ms)
        return (1.0 + lags_ms / tau_ms) * np.exp(-lags_ms / tau_ms)
    return (
        tau_decay_ms * np.exp(-lags_ms / tau_decay_ms)
        - tau_rise_ms * np.exp(-lags_ms / tau_rise_ms)
    ) / (tau_decay_ms - tau_rise_ms)


def plot_gamma_autocorrelation(gamma_tau, experiment, output_dir, *, show_plot=False):
    """Plot the simulated autocorrelation against the theoretical prediction."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    lags_ms = gamma_tau["lags_ms"]
    theoretical = theoretical_filtered_nmda_autocorrelation(
        lags_ms,
        float(experiment.tau_nmda_rise / ms),
        float(experiment.tau_nmda_decay / ms),
    )
    figure, axis = plt.subplots(figsize=(8, 5.5))
    axis.plot(
        lags_ms,
        gamma_tau["normalized_autocovariance"],
        color="tab:purple",
        lw=2.2,
        label="empirical simulation",
    )
    axis.plot(
        lags_ms,
        theoretical,
        color="black",
        lw=2,
        ls="--",
        label="theoretical filtered shot noise",
    )
    fit_start, fit_stop = gamma_tau["fit_window_ms"]
    fit_mask = (lags_ms >= fit_start) & (lags_ms <= fit_stop)
    axis.plot(
        lags_ms[fit_mask],
        gamma_tau["fitted_autocovariance"][fit_mask],
        color="0.45",
        lw=1.8,
        ls=":",
        label=rf"empirical exponential fit, $\tau_\gamma={gamma_tau['tau_ms']:.1f}$ ms",
    )
    axis.axhline(0, color="0.75", lw=1)
    axis.set_xlabel(r"lag $\Delta t$ [ms]", fontsize=13)
    axis.set_ylabel(r"normalized autocovariance $C_\gamma(\Delta t)/C_\gamma(0)$", fontsize=13)
    axis.set_title(r"Autocorrelation of the simulated $\gamma$ process", fontsize=15)
    axis.tick_params(labelsize=11)
    axis.legend(fontsize=10)
    figure.tight_layout()
    path = output_dir / "gamma_autocorrelation_empirical_vs_theoretical.png"
    figure.savefig(path, dpi=220, bbox_inches="tight")
    if show_plot:
        plt.show(block=False)
    else:
        plt.close(figure)
    return path


def classify_gamma_regions(gamma, gamma_bifurcation_1, gamma_bifurcation_2):
    """Return -1/0/+1 for monostable Down/bistable/monostable Up."""
    gamma = np.asarray(gamma, dtype=float)
    if gamma.ndim == 1:
        gamma = gamma[None, :]
    if gamma.ndim != 2 or gamma.shape[1] == 0:
        raise ValueError("gamma must be a non-empty 1-D or 2-D array")
    if not gamma_bifurcation_1 < gamma_bifurcation_2:
        raise ValueError("gamma_bifurcation_1 must be below gamma_bifurcation_2")
    regions = np.full(gamma.shape, BISTABLE, dtype=np.int8)
    regions[gamma < gamma_bifurcation_1] = MONOSTABLE_DOWN
    regions[gamma > gamma_bifurcation_2] = MONOSTABLE_UP
    return regions


def monostable_excursions(gamma_regions, time_ms):
    """Return contiguous visits to either monostable gamma region."""
    regions = np.asarray(gamma_regions, dtype=np.int8)
    if regions.ndim == 1:
        regions = regions[None, :]
    time_ms = np.asarray(time_ms, dtype=float)
    if regions.ndim != 2 or regions.shape[1] != time_ms.size:
        raise ValueError("gamma_regions and time_ms must have matching dimensions")
    excursions = []
    for compartment_index, trace in enumerate(regions):
        starts = np.flatnonzero((trace != BISTABLE) & np.r_[True, trace[1:] != trace[:-1]])
        for start in starts:
            region = int(trace[start])
            stop = start + 1
            while stop < trace.size and trace[stop] == region:
                stop += 1
            excursions.append({
                "compartment_index": compartment_index,
                "region": region,
                "direction": "down_to_up" if region == MONOSTABLE_UP else "up_to_down",
                "start_index": int(start),
                "stop_index": int(stop - 1),
                "start_time_ms": float(time_ms[start]),
                "stop_time_ms": float(time_ms[stop - 1]),
            })
    return excursions


def pair_effective_gamma_excursions(
    excursions,
    voltage_events,
    *,
    voltage_states=None,
    time_ms=None,
    maximum_response_delay_ms=MAXIMUM_RESPONSE_DELAY_MS,
    post_excursion_response_ms=POST_EXCURSION_RESPONSE_MS,
):
    """Pair responsive excursions and explicitly retain eliminated ones.

    A voltage transition must have the same direction and compartment, occur no
    earlier than entry into the monostable region, no later than 100 ms after
    entry, and no later than 20 ms after the final monostable sample.  Each
    voltage event is consumed at most once.  When ``voltage_states`` and
    ``time_ms`` are supplied, the requested state must still be present at the
    end of the post-excursion response window.  A merely transient crossing of
    the moving separatrix is then eliminated rather than counted as an
    effective gamma-induced switch.  Accepted events are numbered in
    chronological order independently for each compartment.
    """
    if maximum_response_delay_ms < 0 or post_excursion_response_ms < 0:
        raise ValueError("response windows must be non-negative")
    if (voltage_states is None) != (time_ms is None):
        raise ValueError("voltage_states and time_ms must be supplied together")
    if voltage_states is not None:
        voltage_states = np.asarray(voltage_states, dtype=np.int8)
        if voltage_states.ndim == 1:
            voltage_states = voltage_states[None, :]
        time_ms = np.asarray(time_ms, dtype=float)
        if voltage_states.ndim != 2 or voltage_states.shape[1] != time_ms.size:
            raise ValueError("voltage_states and time_ms must have matching dimensions")
    events_by_compartment = {}
    for event in voltage_events:
        events_by_compartment.setdefault(event["compartment_index"], []).append(event)
    for events in events_by_compartment.values():
        events.sort(key=lambda event: event["time_ms"])

    used_event_ids = set()
    accepted = []
    eliminated = []
    for excursion in sorted(
        excursions, key=lambda item: (item["compartment_index"], item["start_time_ms"])
    ):
        deadline = min(
            excursion["start_time_ms"] + maximum_response_delay_ms,
            excursion["stop_time_ms"] + post_excursion_response_ms,
        )
        response = None
        for candidate in events_by_compartment.get(excursion["compartment_index"], []):
            if id(candidate) in used_event_ids or candidate["direction"] != excursion["direction"]:
                continue
            if candidate["time_ms"] < excursion["start_time_ms"]:
                continue
            if candidate["time_ms"] <= deadline:
                response = candidate
            break
        record = dict(excursion)
        record["response_deadline_ms"] = deadline
        if response is None:
            record["elimination_reason"] = "no matching voltage transition in response window"
            eliminated.append(record)
            continue
        used_event_ids.add(id(response))
        if voltage_states is not None:
            validation_time_ms = excursion["stop_time_ms"] + post_excursion_response_ms
            validation_index = min(
                int(np.searchsorted(time_ms, validation_time_ms, side="left")),
                time_ms.size - 1,
            )
            target_state = 1 if excursion["direction"] == "down_to_up" else -1
            compartment = excursion["compartment_index"]
            record.update({
                "voltage_time_ms": response["time_ms"],
                "lag_ms": response["time_ms"] - excursion["start_time_ms"],
                "validation_time_ms": float(time_ms[validation_index]),
            })
            if voltage_states[compartment, validation_index] != target_state:
                record["elimination_reason"] = (
                    "voltage crossing did not persist through the post-excursion window"
                )
                eliminated.append(record)
                continue
        record.update({
            "voltage_time_ms": response["time_ms"],
            "lag_ms": response["time_ms"] - excursion["start_time_ms"],
        })
        accepted.append(record)

    counters = {}
    for record in accepted:
        compartment = record["compartment_index"]
        counters[compartment] = counters.get(compartment, 0) + 1
        record["event_number"] = counters[compartment]
    return accepted, eliminated


def detect_ordered_transitions(result, analysis, experiment):
    """Build gamma regions, accepted pairs, and eliminated excursions."""
    display = _nmda_display_quantity(result, analysis, experiment, MODE_GAMMA)
    regions = classify_gamma_regions(display["values"], *display["thresholds"])
    excursions = monostable_excursions(regions, result["time_ms"])
    accepted, eliminated = pair_effective_gamma_excursions(
        excursions,
        analysis["voltage_events"],
        voltage_states=analysis["voltage_states"],
        time_ms=result["time_ms"],
    )
    return {
        "gamma": display["values"],
        "gamma_bifurcations": display["thresholds"],
        "gamma_regions": regions,
        "excursions": excursions,
        "accepted_transitions": accepted,
        "eliminated_excursions": eliminated,
    }


def instantaneous_middle_fixed_point_envelope(
    gamma,
    experiment,
    gamma_bifurcations,
    *,
    lookup_size=2001,
):
    """Return the saddle-node-extended unstable threshold ``V2(gamma(t))``.

    In the bistable interval, the threshold is the instantaneous middle root.
    Outside that interval, where the middle root no longer exists, it is held
    at the saddle-node voltage at which that root disappeared:

    * below gamma_bif,1: upper-voltage fold V_bif,2;
    * above gamma_bif,2: lower-voltage fold V_bif,1.

    The folds are computed once and the middle branch is evaluated on a dense
    gamma grid, then interpolated onto the simulated samples.  This is much
    quicker than solving the nonlinear equation at every time step.
    """
    gamma = np.asarray(gamma, dtype=float)
    lower_gamma, upper_gamma = map(float, gamma_bifurcations)
    if gamma.ndim != 1 or gamma.size == 0:
        raise ValueError("gamma must be a non-empty 1-D trace")
    if not lower_gamma < upper_gamma:
        raise ValueError("gamma bifurcations must be strictly ordered")
    if lookup_size < 3:
        raise ValueError("lookup_size must be at least 3")

    # Avoid the saddle-node endpoints, where a repeated root can be returned
    # only once by the root de-duplication in find_fixed_points().
    epsilon = 1e-7 * (upper_gamma - lower_gamma)
    lookup_gamma = np.linspace(
        lower_gamma + epsilon, upper_gamma - epsilon, int(lookup_size)
    )
    g_leak_nS = float(experiment.g_L / nS)
    solver_parameters = {
        "g_l": g_leak_nS,
        "e_l": float(experiment.E_L / mV),
        "e_e": float(experiment.E_E / mV),
        "a": float(experiment.magnesium) / 3.57,
        "b": 0.08,
    }
    lookup_middle_mV = []
    for value in lookup_gamma:
        conductance_nS = value * g_leak_nS
        roots = find_fixed_points(conductance_nS, **solver_parameters)
        if len(roots) != 3:
            raise ValueError(
                f"expected three roots at gamma={value:.8g}, found {roots}"
            )
        middle = float(roots[1])
        slope = fixed_point_current_slope(
            middle,
            conductance_nS,
            g_l=solver_parameters["g_l"],
            e_e=solver_parameters["e_e"],
            a=solver_parameters["a"],
            b=solver_parameters["b"],
        )
        if slope >= 0.0:
            raise ValueError(
                f"middle root at gamma={value:.8g} is not unstable: "
                f"V={middle:.8g}, slope={slope:.8g}"
            )
        lookup_middle_mV.append(middle)
    lookup_middle_mV = np.asarray(lookup_middle_mV, dtype=float)
    fold_points = NMDABifurcationParameters.compute_bifurcation_points(experiment)
    if len(fold_points) != 2:
        raise ValueError(f"expected two bifurcation points, found {fold_points}")
    # Fold points are ordered by increasing gamma.  Consequently the first
    # point is the upper-voltage fold and the second is the lower-voltage fold.
    lower_gamma_fold_voltage_mV = float(fold_points[0].voltage_mV)
    upper_gamma_fold_voltage_mV = float(fold_points[1].voltage_mV)

    envelope_mV = np.empty(gamma.shape, dtype=float)
    envelope_mV[gamma < lower_gamma] = lower_gamma_fold_voltage_mV
    envelope_mV[gamma > upper_gamma] = upper_gamma_fold_voltage_mV
    bistable = (gamma >= lower_gamma) & (gamma <= upper_gamma)
    envelope_mV[bistable] = np.interp(
        gamma[bistable],
        lookup_gamma,
        lookup_middle_mV,
        left=lower_gamma_fold_voltage_mV,
        right=upper_gamma_fold_voltage_mV,
    )
    return envelope_mV


def classify_voltage_states_by_instantaneous_separatrix(
    voltage_mV,
    gamma,
    middle_fixed_point_envelope_mV,
    gamma_bifurcations,
    *,
    initial_state=None,
    time_ms=None,
    minimum_transition_interval_ms=0.0,
):
    """Classify V from its side of the extended instantaneous threshold.

    Every directional crossing changes state.  ``minimum_transition_interval_ms``
    is retained for API compatibility but must be zero: a refractory/exclusion
    window belongs to event pairing, not to the geometrical state definition.
    """
    voltage_mV = np.asarray(voltage_mV, dtype=float)
    gamma = np.asarray(gamma, dtype=float)
    envelope_mV = np.asarray(middle_fixed_point_envelope_mV, dtype=float)
    if voltage_mV.shape != gamma.shape or gamma.shape != envelope_mV.shape:
        raise ValueError("voltage, gamma, and envelope must have identical shapes")
    lower_gamma, upper_gamma = map(float, gamma_bifurcations)
    if not lower_gamma < upper_gamma:
        raise ValueError("gamma bifurcations must be strictly ordered")
    if np.any(~np.isfinite(envelope_mV)):
        raise ValueError("the extended middle-root envelope must be finite")
    if initial_state is None:
        initial_state = -1 if voltage_mV[0] < envelope_mV[0] else 1
    if initial_state not in (-1, 1):
        raise ValueError("initial_state must be -1 or 1")
    if minimum_transition_interval_ms != 0:
        raise ValueError(
            "minimum_transition_interval_ms must be zero; filter events after "
            "classifying every separatrix crossing"
        )
    if time_ms is None:
        time_ms = np.arange(gamma.size, dtype=float)
    else:
        time_ms = np.asarray(time_ms, dtype=float)
        if time_ms.shape != gamma.shape or np.any(np.diff(time_ms) <= 0):
            raise ValueError("time_ms must match the trace and increase strictly")

    signed_distance = voltage_mV - envelope_mV
    states = np.empty(gamma.shape, dtype=np.int8)
    states[0] = int(initial_state)
    for index in range(1, gamma.size):
        current_distance = signed_distance[index]
        if current_distance > 0.0:
            states[index] = 1
        elif current_distance < 0.0:
            states[index] = -1
        else:
            # At exact equality retain the prior state; the transition is
            # registered on the first sample strictly across the boundary.
            states[index] = states[index - 1]
    return states


def plot_ordered_transition_diagnostics(
    result,
    analysis,
    ordering,
    output_dir,
    *,
    chosen_model_indices=(0, 1, 2),
    time_window_ms=DIAGNOSTIC_TIME_WINDOW_MS,
    middle_fixed_point_envelopes=None,
    show_plot=False,
):
    """Plot numbered V/gamma pairs and E labels for rejected excursions."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    time_ms = np.asarray(result["time_ms"])
    gamma_tau = ordering.get("gamma_tau")
    for compartment in chosen_model_indices:
        figure, axes = plt.subplots(2, 1, figsize=(18, 8), sharex=True)
        voltage_color = compartment_curve_color(compartment, CURVE_VOLTAGE)
        gamma_color = compartment_curve_color(compartment, CURVE_GAMMA)
        voltage = np.asarray(result["voltage_mV"])[compartment]
        gamma = ordering["gamma"][compartment]
        voltage_states = analysis["voltage_states"][compartment]
        axes[0].plot(time_ms, np.where(voltage_states == -1, voltage, np.nan), ":", color=voltage_color, lw=1.5, label="V Down")
        axes[0].plot(time_ms, np.where(voltage_states == 1, voltage, np.nan), "-", color=voltage_color, lw=1.5, label="V Up")
        axes[0].axhline(analysis["middle_fixed_point_mV"], color="black", ls="--", lw=1.5, label=r"$V_2(s_0)$")
        if middle_fixed_point_envelopes is not None and compartment in middle_fixed_point_envelopes:
            axes[0].plot(
                time_ms,
                middle_fixed_point_envelopes[compartment],
                color="tab:green",
                lw=1.8,
                label=r"instantaneous $V_2(\gamma(t))$",
                zorder=4,
            )
        gamma_states = analysis["s_states"][compartment]
        axes[1].plot(
            time_ms,
            np.where(gamma_states == -1, gamma, np.nan),
            ":",
            color=gamma_color,
            lw=1.5,
            label=r"$\gamma$ Down",
        )
        axes[1].plot(
            time_ms,
            np.where(gamma_states == 1, gamma, np.nan),
            "-",
            color=gamma_color,
            lw=1.3,
            label=r"$\gamma$ Up",
        )
        for index, threshold in enumerate(ordering["gamma_bifurcations"], start=1):
            axes[1].axhline(
                threshold,
                **gamma_bifurcation_style(index),
                lw=1.7,
                label=rf"$\gamma_{{\mathrm{{bif}},{index}}}={threshold:.2f}$",
            )

        accepted = [item for item in ordering["accepted_transitions"] if item["compartment_index"] == compartment]
        eliminated = [item for item in ordering["eliminated_excursions"] if item["compartment_index"] == compartment]
        gamma_span = max(np.ptp(gamma), 1.0)
        for item in eliminated:
            x = 0.5 * (item["start_time_ms"] + item["stop_time_ms"])
            midpoint_index = min(int(np.searchsorted(time_ms, x)), gamma.size - 1)
            offset = 0.07 * gamma_span
            y = gamma[midpoint_index] + (
                offset if item["region"] == MONOSTABLE_UP else -offset
            )
            axes[1].text(
                x,
                y,
                "E",
                ha="center",
                va="bottom" if item["region"] == MONOSTABLE_UP else "top",
                color="crimson",
                fontsize=10,
                fontweight="bold",
                clip_on=True,
            )
            axes[1].axvspan(item["start_time_ms"], item["stop_time_ms"], color="crimson", alpha=0.08)
        for item in accepted:
            number = str(item["event_number"])
            direction_sign = 1 if item["direction"] == "down_to_up" else -1
            gamma_index = int(np.searchsorted(time_ms, item["start_time_ms"]))
            voltage_index = int(np.searchsorted(time_ms, item["voltage_time_ms"]))
            axes[1].annotate(number, (item["start_time_ms"], gamma[gamma_index]), xytext=(0, 12 * direction_sign), textcoords="offset points", ha="center", color="black", fontsize=11, fontweight="bold", clip_on=True)
            axes[0].annotate(number, (item["voltage_time_ms"], voltage[voltage_index]), xytext=(0, 12 * direction_sign), textcoords="offset points", ha="center", color="black", fontsize=11, fontweight="bold", clip_on=True)
            for axis, x in ((axes[1], item["start_time_ms"]), (axes[0], item["voltage_time_ms"])):
                axis.axvline(x, color="0.55", ls=":", lw=0.8)

        axes[0].set_ylabel(r"$V$ [mV]")
        axes[1].set_ylabel(r"$\gamma$")
        axes[1].set_xlabel("time [ms]")
        axes[1].set_xlim(*time_window_ms)
        axes[0].set_title("Voltage transitions (numbers match accepted gamma excursions)")
        gamma_title = (
            "Gamma regions: E marks a monostable excursion without a lasting voltage response"
        )
        if gamma_tau is not None:
            gamma_title += rf"; empirical $\tau_\gamma={gamma_tau['tau_ms']:.1f}$ ms"
        axes[1].set_title(gamma_title)
        figure.suptitle(f"Ordered transition detection, compartment {compartment}", fontsize=16)
        for axis in axes:
            axis.legend(loc="best", fontsize=9)
            axis.tick_params(labelsize=11)
        figure.tight_layout()
        path = output_dir / f"compartment_{compartment}_ordered_transitions.png"
        figure.savefig(path, dpi=220, bbox_inches="tight")
        if show_plot:
            plt.show(block=False)
        else:
            plt.close(figure)
        paths.append(path)
    return paths


def animate_compartment_instantaneous_separatrix(
    result,
    analysis,
    ordering,
    envelope_mV,
    output_path,
    *,
    compartment=1,
    experiment=None,
    time_window_ms=DIAGNOSTIC_TIME_WINDOW_MS,
    frame_count=1500,
    fps=20,
):
    """Animate one compartment using the green boundary as the state definition.

    Voltage below the instantaneous/extended separatrix is always dotted Down;
    voltage above it is always solid Up.  The 1500 default frames are three
    times the resolution of the original 500-frame dynamics animation.
    """
    if experiment is None:
        raise ValueError("experiment is required to construct the nullclines")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    time_ms = np.asarray(result["time_ms"], dtype=float)
    voltage = np.asarray(result["voltage_mV"], dtype=float)[compartment]
    gamma = np.asarray(ordering["gamma"], dtype=float)[compartment]
    envelope_mV = np.asarray(envelope_mV, dtype=float)
    voltage_states = np.asarray(analysis["voltage_states"])[compartment]
    gamma_states = np.asarray(analysis["s_states"])[compartment]
    s_nmda = np.asarray(result["s_nmda"], dtype=float)[compartment]
    g_ampa = np.asarray(
        result.get("g_ampa_nS", np.zeros_like(result["voltage_mV"])), dtype=float
    )[compartment]
    candidates = np.flatnonzero(
        (time_ms >= float(time_window_ms[0]))
        & (time_ms <= float(time_window_ms[1]))
    )
    if candidates.size == 0:
        raise ValueError("animation window contains no simulated samples")
    frame_indexes = np.unique(
        np.linspace(
            candidates[0],
            candidates[-1],
            min(int(frame_count), candidates.size),
            dtype=int,
        )
    )
    voltage_color = compartment_curve_color(compartment, CURVE_VOLTAGE)
    gamma_color = compartment_curve_color(compartment, CURVE_GAMMA)
    figure, axes = plt.subplots(3, 1, figsize=(18, 12))
    axes[0].sharex(axes[1])
    v_down, = axes[0].plot([], [], ":", color=voltage_color, lw=1.5, label="V Down")
    v_up, = axes[0].plot([], [], "-", color=voltage_color, lw=1.5, label="V Up")
    green, = axes[0].plot([], [], color="tab:green", lw=1.8, label=r"instantaneous $V_2(\gamma(t))$")
    axes[0].axhline(
        analysis["middle_fixed_point_mV"], color="black", ls="--", lw=1.5,
        label=r"$V_2(s_0)$",
    )
    gamma_down, = axes[1].plot([], [], ":", color=gamma_color, lw=1.5, label=r"$\gamma$ Down")
    gamma_up, = axes[1].plot([], [], "-", color=gamma_color, lw=1.3, label=r"$\gamma$ Up")
    for number, threshold in enumerate(ordering["gamma_bifurcations"], start=1):
        axes[1].axhline(
            threshold,
            **gamma_bifurcation_style(number),
            lw=1.7,
            label=rf"$\gamma_{{\mathrm{{bif}},{number}}}={threshold:.2f}$",
        )
    for axis, values in ((axes[0], voltage), (axes[1], gamma)):
        shown = values[candidates]
        padding = max(0.06 * float(np.ptp(shown)), 0.25)
        axis.set_ylim(float(shown.min() - padding), float(shown.max() + padding))
        axis.set_xlim(*time_window_ms)
        axis.legend(loc="upper right", fontsize=9)
        axis.tick_params(labelsize=11)
    axes[0].set_ylabel(r"$V$ [mV]")
    axes[1].set_ylabel(r"$\gamma$")
    axes[1].set_xlabel("time [ms]")
    axes[0].set_title("Voltage state relative to the instantaneous green boundary")
    axes[1].set_title("Gamma time course")

    voltage_grid_mV = np.linspace(-90.0, 0.0, 600)
    magnesium_coefficient = float(experiment.magnesium) / 3.57
    g_leak_nS = float(experiment.g_L / nS)
    e_leak_mV = float(experiment.E_L / mV)
    e_excitatory_mV = float(experiment.E_E / mV)
    capacitance_nF = float(experiment.C_m / nF)
    g_nmda_per_source_nS = float(experiment.g_nmda_max / nS) / int(
        experiment.n_nmda
    )

    def nullcline_for(s_value, g_ampa_value_nS):
        sigma_mg = 1.0 / (
            1.0 + magnesium_coefficient * np.exp(-0.08 * voltage_grid_mV)
        )
        outward_current_pA = (
            g_leak_nS * (voltage_grid_mV - e_leak_mV)
            + g_ampa_value_nS * (voltage_grid_mV - e_excitatory_mV)
            + g_nmda_per_source_nS
            * s_value
            * sigma_mg
            * (voltage_grid_mV - e_excitatory_mV)
        )
        return -1e-3 * outward_current_pA / capacitance_nF

    stationary_s0 = filtered_nmda_shot_noise_cumulants(
        float(experiment.n_nmda * experiment.r_e / Hz),
        float(experiment.tau_nmda_rise / ms),
        float(experiment.tau_nmda_decay / ms),
        float(experiment.alpha_nmda / kHz),
        float(experiment.w_nmda),
    )[0]
    stationary_nullcline = nullcline_for(
        stationary_s0, float(np.mean(g_ampa[candidates]))
    )
    axes[2].axhline(0, color="black", lw=1)
    axes[2].plot(
        voltage_grid_mV,
        stationary_nullcline,
        color="0.7",
        ls="--",
        lw=1.8,
        label=rf"stationary nullcline at $s_0={stationary_s0:.2f}$",
    )
    instantaneous_nullcline, = axes[2].plot(
        [], [], color="black", lw=2.2, label="instantaneous nullcline"
    )
    current_voltage_line = axes[2].axvline(
        0, color=voltage_color, lw=1.5, label="current voltage"
    )
    current_voltage_point, = axes[2].plot([], [], "o", color=voltage_color)
    stable_points, = axes[2].plot(
        [], [], "o", color="black", markerfacecolor="black", ls="None",
        label="stable fixed point",
    )
    unstable_points, = axes[2].plot(
        [], [], "o", color="black", markerfacecolor="white", ls="None",
        label="unstable fixed point",
    )
    axes[2].set(
        xlim=(-90, 0), ylim=(-10, 10), xlabel="V [mV]",
        ylabel="voltage change [mV/ms]",
        title="Instantaneous voltage nullcline",
    )
    axes[2].legend(loc="upper right", fontsize=9)
    axes[2].tick_params(labelsize=11)
    title = figure.suptitle("", fontsize=16)
    figure.tight_layout()

    def update(frame_number):
        stop = int(frame_indexes[frame_number])
        visible = np.arange(candidates[0], stop + 1)
        v_down.set_data(
            time_ms[visible], np.where(voltage_states[visible] == -1, voltage[visible], np.nan)
        )
        v_up.set_data(
            time_ms[visible], np.where(voltage_states[visible] == 1, voltage[visible], np.nan)
        )
        green.set_data(time_ms[visible], envelope_mV[visible])
        gamma_down.set_data(
            time_ms[visible], np.where(gamma_states[visible] == -1, gamma[visible], np.nan)
        )
        gamma_up.set_data(
            time_ms[visible], np.where(gamma_states[visible] == 1, gamma[visible], np.nan)
        )
        nullcline = nullcline_for(s_nmda[stop], g_ampa[stop])
        instantaneous_nullcline.set_data(voltage_grid_mV, nullcline)
        current_voltage = float(voltage[stop])
        current_voltage_line.set_xdata([current_voltage, current_voltage])
        current_voltage_point.set_data(
            [current_voltage],
            [float(np.interp(current_voltage, voltage_grid_mV, nullcline))],
        )
        intersections = estimate_zero_crossings(voltage_grid_mV, nullcline)
        stable, unstable = classify_intersection_stability(intersections)
        stable_points.set_data(stable, np.zeros_like(stable))
        unstable_points.set_data(unstable, np.zeros_like(unstable))
        title.set_text(
            f"Ordered transition detection, compartment {compartment}"
            f"; t={time_ms[stop]:.1f} ms"
        )
        return (
            v_down, v_up, green, gamma_down, gamma_up,
            instantaneous_nullcline, current_voltage_line,
            current_voltage_point, stable_points, unstable_points, title,
        )

    animation = FuncAnimation(
        figure, update, frames=len(frame_indexes), interval=1000 / fps, blit=False
    )
    animation.save(
        output_path,
        writer=FFMpegWriter(fps=fps, codec="mpeg4", bitrate=4000),
        dpi=140,
    )
    plt.close(figure)
    return output_path


def animate_compartment_1_instantaneous_separatrix(*args, **kwargs):
    """Backward-compatible wrapper for the original compartment-1 helper."""
    kwargs["compartment"] = 1
    return animate_compartment_instantaneous_separatrix(*args, **kwargs)


def simulate_and_plot_compartment_1_with_instantaneous_separatrix(
    experiment=None, output_dir=OUTPUT_DIR, *, show_plot=False, create_mp4=False
):
    """Run the usual simulation and diagnose compartment 1 with moving V2.

    This deliberately leaves the original stationary-threshold analysis
    untouched.  It creates a separate analysis in which compartment 1 voltage
    states and voltage events are defined by the instantaneous unstable fixed
    point of the nullcline corresponding to gamma(t).
    """
    experiment = default_experiment() if experiment is None else experiment
    result = simulate_ampa_nmda_single_compartment_ensemble(experiment)
    stationary_analysis = analyze_empirical_switching(result, experiment)
    display = _nmda_display_quantity(
        result, stationary_analysis, experiment, MODE_GAMMA
    )
    compartment = 1
    envelope_mV = instantaneous_middle_fixed_point_envelope(
        display["values"][compartment],
        experiment,
        display["thresholds"],
    )
    instantaneous_states = classify_voltage_states_by_instantaneous_separatrix(
        result["voltage_mV"][compartment],
        display["values"][compartment],
        envelope_mV,
        display["thresholds"],
        time_ms=result["time_ms"],
    )

    instantaneous_analysis = dict(stationary_analysis)
    instantaneous_analysis["voltage_states"] = np.array(
        stationary_analysis["voltage_states"], copy=True
    )
    instantaneous_analysis["voltage_states"][compartment] = instantaneous_states
    instantaneous_analysis["voltage_events"] = transition_events(
        instantaneous_analysis["voltage_states"], result["time_ms"]
    )
    ordering = detect_ordered_transitions(
        result, instantaneous_analysis, experiment
    )
    instantaneous_output_dir = Path(output_dir) / "instantaneous_separatrix"
    paths = plot_ordered_transition_diagnostics(
        result,
        instantaneous_analysis,
        ordering,
        instantaneous_output_dir,
        chosen_model_indices=(compartment,),
        middle_fixed_point_envelopes={compartment: envelope_mV},
        show_plot=show_plot,
    )
    animation_path = None
    if create_mp4:
        animation_path = animate_compartment_1_instantaneous_separatrix(
            result,
            instantaneous_analysis,
            ordering,
            envelope_mV,
            instantaneous_output_dir
            / "compartment_1_ordered_transitions_1500_frames.mp4",
            experiment=experiment,
        )
    return {
        "result": result,
        "stationary_analysis": stationary_analysis,
        "instantaneous_analysis": instantaneous_analysis,
        "ordering": ordering,
        "middle_fixed_point_envelope_mV": envelope_mV,
        "paths": paths,
        "animation_path": animation_path,
    }


def simulate_and_plot_compartments_with_instantaneous_separatrix(
    compartment_indices=(0, 1, 2),
    experiment=None,
    output_dir=OUTPUT_DIR,
    *,
    show_plot=False,
    create_mp4=True,
):
    """Generate green-boundary diagnostics and movies from one shared run."""
    experiment = default_experiment() if experiment is None else experiment
    result = simulate_ampa_nmda_single_compartment_ensemble(experiment)
    stationary_analysis = analyze_empirical_switching(result, experiment)
    display = _nmda_display_quantity(
        result, stationary_analysis, experiment, MODE_GAMMA
    )
    instantaneous_analysis = dict(stationary_analysis)
    instantaneous_analysis["voltage_states"] = np.array(
        stationary_analysis["voltage_states"], copy=True
    )
    envelopes = {}
    for compartment in compartment_indices:
        envelope_mV = instantaneous_middle_fixed_point_envelope(
            display["values"][compartment],
            experiment,
            display["thresholds"],
        )
        envelopes[compartment] = envelope_mV
        instantaneous_analysis["voltage_states"][compartment] = (
            classify_voltage_states_by_instantaneous_separatrix(
                result["voltage_mV"][compartment],
                display["values"][compartment],
                envelope_mV,
                display["thresholds"],
                time_ms=result["time_ms"],
            )
        )
    instantaneous_analysis["voltage_events"] = transition_events(
        instantaneous_analysis["voltage_states"], result["time_ms"]
    )
    ordering = detect_ordered_transitions(
        result, instantaneous_analysis, experiment
    )
    instantaneous_output_dir = Path(output_dir) / "instantaneous_separatrix"
    paths = plot_ordered_transition_diagnostics(
        result,
        instantaneous_analysis,
        ordering,
        instantaneous_output_dir,
        chosen_model_indices=tuple(compartment_indices),
        middle_fixed_point_envelopes=envelopes,
        show_plot=show_plot,
    )
    animation_paths = []
    if create_mp4:
        for compartment in compartment_indices:
            animation_paths.append(
                animate_compartment_instantaneous_separatrix(
                    result,
                    instantaneous_analysis,
                    ordering,
                    envelopes[compartment],
                    instantaneous_output_dir
                    / f"compartment_{compartment}_ordered_transitions_1500_frames.mp4",
                    compartment=compartment,
                    experiment=experiment,
                )
            )
    return {
        "result": result,
        "stationary_analysis": stationary_analysis,
        "instantaneous_analysis": instantaneous_analysis,
        "ordering": ordering,
        "middle_fixed_point_envelopes_mV": envelopes,
        "paths": paths,
        "animation_paths": animation_paths,
    }


def default_experiment():
    """Return the same 3 s, 28 Hz experiment as the dwell-time analysis."""
    return default_gamma_switching_experiment()


def simulate_detect_and_plot_ordered_transitions(
    experiment=None, output_dir=OUTPUT_DIR, *, show_plot=False
):
    """Run Brian2 first, identify states/events, then make the three plots."""
    experiment = default_experiment() if experiment is None else experiment
    result = simulate_ampa_nmda_single_compartment_ensemble(experiment)
    analysis = analyze_empirical_switching(result, experiment)
    ordering = detect_ordered_transitions(result, analysis, experiment)
    ordering["gamma_tau"] = estimate_empirical_gamma_tau(
        ordering["gamma"], result["time_ms"]
    )
    autocorrelation_path = plot_gamma_autocorrelation(
        ordering["gamma_tau"], experiment, output_dir, show_plot=show_plot
    )
    paths = plot_ordered_transition_diagnostics(
        result, analysis, ordering, output_dir, show_plot=show_plot
    )
    return {
        "result": result,
        "analysis": analysis,
        "ordering": ordering,
        "paths": paths,
        "autocorrelation_path": autocorrelation_path,
    }


class DetectOrderedNMDAInputSwitchTimes(unittest.TestCase):
    """IDE-runnable integration diagnostic using the real Brian2 simulation."""

    def test_simulate_then_detect_and_plot_compartments_0_1_2(self):
        run = simulate_detect_and_plot_ordered_transitions(show_plot=True)
        self.assertEqual(len(run["paths"]), 3)
        self.assertTrue(all(path.exists() for path in run["paths"]))

    def test_plot_compartment_1_with_instantaneous_separatrix(self):
        """Display compartment 1 using the moving unstable fixed point."""
        run = simulate_and_plot_compartment_1_with_instantaneous_separatrix(
            show_plot=True
        )
        self.assertEqual(len(run["paths"]), 1)
        self.assertTrue(run["paths"][0].exists())


if __name__ == "__main__":
    unittest.main()
