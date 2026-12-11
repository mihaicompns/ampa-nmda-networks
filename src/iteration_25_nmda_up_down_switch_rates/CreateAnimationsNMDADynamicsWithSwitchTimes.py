"""Create animations of NMDA dynamics together with switching information.

The public API is split deliberately:

``animate_nmda_voltage_dynamics`` animates an already computed result, while
``simulate_and_animate_nmda_voltage_dynamics`` accepts an experiment config,
optional parameter overrides, and a seed, runs Brian2 once, and animates one
selected compartment.
"""

import unittest
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
import numpy as np
from brian2 import Hz, kHz, ms, mV, nF, nS
from CompartmentCurveColors import (
    CURVE_GAMMA,
    CURVE_NMDA_CONDUCTANCE,
    CURVE_VOLTAGE,
    compartment_curve_color,
)

from iteration_20_nonlin_dynamics_NMDA.SimulateFittedApic20NullclineScripts import (
    classify_intersection_stability,
    derivative_ylim,
    estimate_zero_crossings,
)
from iteration_21_nmda_spikes_under_ei_balance.NMDABifurcationParameters import (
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
    MODE_S,
    default_gamma_switching_experiment,
)


OUTPUT_DIR = Path(__file__).resolve().parent / "plot_output"
MODEL_EQUATIONS_TITLE = (
    r"$C_m\,\frac{dV}{dt}=-g_L(V-E_L)"
    r"-g_{\mathrm{NMDA,max}}\,\sigma(V)\,s(t)\,(V-E_E)$"
    "\n"
    r"$g_{\mathrm{NMDA}}(t)="
    r"g_{\mathrm{NMDA,max}}\,\sigma(V)\,s(t)$"
    "\n"
    r"$s(t)=\sum_i\bar{s}"
    r"\left[\exp\!\left(-\frac{t-t_i}{\tau_D}\right)"
    r"-\exp\!\left(-\frac{t-t_i}{\tau_r}\right)\right]H(t-t_i)$"
)


def _nmda_trace_for_mode(result, experiment, mode):
    """Select s or gamma for display while always retaining the original s array."""
    s_nmda = np.asarray(result["s_nmda"], dtype=float)
    if mode == MODE_S:
        return s_nmda, r"$s_{\mathrm{NMDA}}(t)$", r"$s_{\mathrm{NMDA}}$", "s"
    if mode == MODE_GAMMA:
        scale = (
            float(experiment.g_nmda_max / nS)
            / (int(experiment.n_nmda) * float(experiment.g_L / nS))
        )
        result["gamma_nmda"] = s_nmda * scale
        return result["gamma_nmda"], r"$\gamma(t)$", r"$\gamma$", r"\gamma"
    raise ValueError(f"mode must be {MODE_S!r} or {MODE_GAMMA!r}, got {mode!r}")


def _selected_frame_indexes(time_ms, t_min_ms, t_max_ms, frame_count):
    """Return evenly spaced source indexes in the requested time interval."""
    time_ms = np.asarray(time_ms, dtype=float)
    if time_ms.ndim != 1 or time_ms.size == 0:
        raise ValueError("time_ms must be a non-empty 1-D array")
    if frame_count < 1:
        raise ValueError("frame_count must be at least 1")
    start = time_ms[0] if t_min_ms is None else float(t_min_ms)
    stop = time_ms[-1] if t_max_ms is None else float(t_max_ms)
    if start > stop:
        raise ValueError("t_min_ms must not exceed t_max_ms")
    candidates = np.flatnonzero((time_ms >= start) & (time_ms <= stop))
    if candidates.size == 0:
        raise ValueError("the requested animation interval contains no samples")
    indexes = np.unique(
        np.linspace(
            candidates[0],
            candidates[-1],
            min(int(frame_count), candidates.size),
            dtype=int,
        )
    )
    return candidates, indexes


def _histogram_density(values, bin_edges):
    """Density with stable zero output for an empty or degenerate prefix."""
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return np.zeros(len(bin_edges) - 1)
    counts, _ = np.histogram(values, bins=bin_edges)
    widths = np.diff(bin_edges)
    return counts / max(counts.sum(), 1) / widths


def animate_nmda_voltage_dynamics(
    result,
    experiment,
    output_path,
    *,
    mode=MODE_S,
    unit_index=0,
    t_min_ms=None,
    t_max_ms=None,
    frame_count=500,
    fps=20,
    histogram_bins=80,
    voltage_grid_mV=None,
    trace_color=None,
    snapshot_times_ms=(),
    show_plot=False,
):
    """Animate V(t), effective g_NMDA(t), s(t), and the moving nullcline.

    The three time traces occupy the first row and the black nullcline spans
    all three columns below.  A horizontal marginal histogram is attached to
    the left of V(t): the final density is light grey and the cumulative
    samples observed by the current frame stay filled in darker grey.
    """
    output_path = Path(output_path)
    output_format = output_path.suffix.lower()
    if output_format not in {".gif", ".mp4"}:
        raise ValueError("output_path must end in .gif or .mp4")
    if fps < 1 or histogram_bins < 2:
        raise ValueError("fps must be >= 1 and histogram_bins must be >= 2")

    time_ms = np.asarray(result["time_ms"], dtype=float)
    voltage_all = np.asarray(result["voltage_mV"], dtype=float)
    g_nmda_all = np.asarray(result["effective_g_nmda_nS"], dtype=float)
    s_all = np.asarray(result["s_nmda"], dtype=float)
    display_all, display_title, display_ylabel, display_symbol = _nmda_trace_for_mode(
        result, experiment, mode
    )
    g_ampa_all = np.asarray(result.get("g_ampa_nS", np.zeros_like(voltage_all)), dtype=float)
    if voltage_all.ndim != 2 or not (
        voltage_all.shape == g_nmda_all.shape == s_all.shape == g_ampa_all.shape
    ):
        raise ValueError("V, g_NMDA, s, and g_AMPA results must be matching 2-D arrays")
    if voltage_all.shape[1] != time_ms.size:
        raise ValueError("trace and time dimensions do not match")
    if not 0 <= int(unit_index) < voltage_all.shape[0]:
        raise IndexError("unit_index is outside the simulated ensemble")

    candidates, frame_indexes = _selected_frame_indexes(
        time_ms, t_min_ms, t_max_ms, int(frame_count)
    )
    unit_index = int(unit_index)
    curve_colors = {
        curve_type: (
            compartment_curve_color(unit_index, curve_type)
            if trace_color is None
            else trace_color
        )
        for curve_type in (CURVE_VOLTAGE, CURVE_NMDA_CONDUCTANCE, CURVE_GAMMA)
    }
    voltage_mV = voltage_all[unit_index]
    effective_g_nmda_nS = g_nmda_all[unit_index]
    s_nmda = s_all[unit_index]
    nmda_display = display_all[unit_index]
    g_ampa_nS = g_ampa_all[unit_index]
    voltage_grid_mV = np.linspace(-90.0, 0.0, 600) if voltage_grid_mV is None else np.asarray(voltage_grid_mV, dtype=float)

    magnesium_coefficient = float(experiment.magnesium) / 3.57
    g_leak_nS = float(experiment.g_L / nS)
    e_leak_mV = float(experiment.E_L / mV)
    e_excitatory_mV = float(experiment.E_E / mV)
    capacitance_nF = float(experiment.C_m / nF)
    g_nmda_per_source_nS = float(experiment.g_nmda_max / nS) / int(experiment.n_nmda)

    def nullcline_for(s_value, g_ampa_value_nS):
        sigma_mg = 1.0 / (
            1.0 + magnesium_coefficient * np.exp(-0.08 * voltage_grid_mV)
        )
        open_g_nmda_nS = g_nmda_per_source_nS * s_value
        outward_current_pA = (
            g_leak_nS * (voltage_grid_mV - e_leak_mV)
            + g_ampa_value_nS * (voltage_grid_mV - e_excitatory_mV)
            + open_g_nmda_nS * sigma_mg * (voltage_grid_mV - e_excitatory_mV)
        )
        return -1e-3 * outward_current_pA / capacitance_nF

    nullclines = [
        nullcline_for(s_nmda[index], g_ampa_nS[index]) for index in frame_indexes
    ]
    stationary_s0 = filtered_nmda_shot_noise_cumulants(
        float(experiment.n_nmda * experiment.r_e / Hz),
        float(experiment.tau_nmda_rise / ms),
        float(experiment.tau_nmda_decay / ms),
        float(experiment.alpha_nmda / kHz),
        float(experiment.w_nmda),
    )[0]
    stationary_g_ampa_nS = float(np.mean(g_ampa_nS[candidates]))
    stationary_nullcline = nullcline_for(stationary_s0, stationary_g_ampa_nS)
    stationary_intersections = estimate_zero_crossings(
        voltage_grid_mV, stationary_nullcline
    )
    stationary_stable, stationary_unstable = classify_intersection_stability(
        stationary_intersections
    )
    final_voltage = voltage_mV[candidates]
    voltage_padding = max(0.08 * float(np.ptp(final_voltage)), 1.0)
    histogram_range = (
        float(final_voltage.min() - voltage_padding),
        float(final_voltage.max() + voltage_padding),
    )
    bin_edges = np.linspace(*histogram_range, int(histogram_bins) + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    bin_widths = np.diff(bin_edges)
    final_counts, _ = np.histogram(final_voltage, bins=bin_edges)
    figure = plt.figure(figsize=(15, 8))
    grid = figure.add_gridspec(
        2, 3, height_ratios=(1.0, 1.45), hspace=0.38, wspace=0.28
    )
    trace_axes = [figure.add_subplot(grid[0, column]) for column in range(3)]
    nullcline_axis = figure.add_subplot(grid[1, :])
    panels = (
        (voltage_mV, r"$V(t)$", "V [mV]", CURVE_VOLTAGE),
        (effective_g_nmda_nS, r"$g_{\mathrm{NMDA}}(t)$", "conductance [nS]", CURVE_NMDA_CONDUCTANCE),
        (nmda_display, display_title, display_ylabel, CURVE_GAMMA),
    )
    active_lines, current_points = [], []
    start_time, stop_time = time_ms[candidates[0]], time_ms[candidates[-1]]
    for axis, (values, title, ylabel, curve_type) in zip(trace_axes, panels):
        axis.plot(time_ms[candidates], values[candidates], color="0.82", linewidth=1)
        axis.set(xlim=(start_time, stop_time), title=title, ylabel=ylabel)
        value_min, value_max = values[candidates].min(), values[candidates].max()
        padding = max(0.08 * float(value_max - value_min), 1e-6)
        axis.set_ylim(value_min - padding, value_max + padding)
        active_lines.append(axis.plot([], [], color=curve_colors[curve_type], linewidth=2)[0])
        current_points.append(axis.plot([], [], "o", color=curve_colors[curve_type], markersize=5)[0])
        axis.set_xlabel("time [ms]")

    # Marginal density to the left of V(t), pointing outward to the left.
    voltage_histogram_axis = trace_axes[0].inset_axes(
        (-0.34, 0.0, 0.27, 1.0), sharey=trace_axes[0]
    )
    voltage_histogram_axis.barh(
        bin_centers,
        final_counts,
        height=bin_widths,
        color="0.78",
        alpha=0.35,
        linewidth=0,
        label="final counts",
    )
    elapsed_bars = voltage_histogram_axis.barh(
        bin_centers,
        np.zeros_like(bin_centers),
        height=bin_widths,
        color="0.35",
        alpha=0.65,
        linewidth=0,
        label="counts up to current time",
    )
    voltage_histogram_axis.invert_xaxis()
    voltage_histogram_axis.set_xlabel("count", fontsize=8)
    voltage_histogram_axis.set_ylabel(
        "voltage histogram", rotation=270, labelpad=15, fontsize=8
    )
    voltage_histogram_axis.tick_params(axis="both", labelsize=7)
    voltage_histogram_axis.tick_params(axis="y", labelleft=False)
    voltage_histogram_axis.legend(fontsize=6, loc="upper right")

    nullcline_axis.axhline(0, color="black", linewidth=1)
    nullcline_axis.plot(
        voltage_grid_mV,
        stationary_nullcline,
        color="0.7",
        alpha=0.6,
        linestyle="--",
        linewidth=1.8,
        label=rf"stationary nullcline at $s_0={stationary_s0:.2f}$",
        zorder=2,
    )
    nullcline_axis.plot(
        stationary_stable,
        np.zeros_like(stationary_stable),
        "D",
        color="0.35",
        markerfacecolor="0.35",
        linestyle="None",
        markersize=6,
        label=r"stationary stable fixed point",
        zorder=5,
    )
    if stationary_unstable.size:
        nullcline_axis.plot(
            stationary_unstable,
            np.zeros_like(stationary_unstable),
            "D",
            color="0.35",
            markerfacecolor="white",
            linestyle="None",
            markersize=6,
            label=r"stationary unstable fixed point",
            zorder=5,
        )
    nullcline_line = nullcline_axis.plot(
        [], [], color="black", linewidth=2.2, label="instantaneous nullcline", zorder=3
    )[0]
    current_voltage_line = nullcline_axis.axvline(
        0, color=curve_colors[CURVE_VOLTAGE], linewidth=1.5, label="current voltage", zorder=4
    )
    current_voltage_point = nullcline_axis.plot([], [], "o", color=curve_colors[CURVE_VOLTAGE], zorder=5)[0]
    stable_points = nullcline_axis.plot(
        [], [], "o", color="black", markerfacecolor="black", linestyle="None", label="stable fixed point", zorder=5
    )[0]
    unstable_points = nullcline_axis.plot(
        [], [], "o", color="black", markerfacecolor="white", linestyle="None", label="unstable fixed point", zorder=5
    )[0]
    nullcline_axis.set(
        xlim=(voltage_grid_mV.min(), min(0.0, float(voltage_grid_mV.max()))),
        ylim=(-10, 10),
        xlabel="V [mV]",
        ylabel="voltage change [mV/ms]",
        title="Instantaneous voltage nullcline and accumulating voltage density",
    )
    # A fixed location is important here: ``loc='best'`` is recalculated as
    # the instantaneous nullcline changes and makes the legend jump in video.
    nullcline_axis.legend(loc="upper right", fontsize=8)
    title = figure.suptitle("", fontsize=10.5, y=0.995)

    def update(frame_number):
        index = int(frame_indexes[frame_number])
        visible = np.arange(candidates[0], index + 1)
        for line, point, (values, _, _, _) in zip(active_lines, current_points, panels):
            line.set_data(time_ms[visible], values[visible])
            point.set_data([time_ms[index]], [values[index]])
        nullcline = nullclines[frame_number]
        nullcline_line.set_data(voltage_grid_mV, nullcline)
        current_voltage = float(voltage_mV[index])
        current_change = float(np.interp(current_voltage, voltage_grid_mV, nullcline))
        current_voltage_line.set_xdata([current_voltage, current_voltage])
        current_voltage_point.set_data([current_voltage], [current_change])
        intersections = estimate_zero_crossings(voltage_grid_mV, nullcline)
        stable, unstable = classify_intersection_stability(intersections)
        stable_points.set_data(stable, np.zeros_like(stable))
        unstable_points.set_data(unstable, np.zeros_like(unstable))
        elapsed_counts, _ = np.histogram(voltage_mV[visible], bins=bin_edges)
        for bar, width in zip(elapsed_bars, elapsed_counts):
            bar.set_width(width)
        title.set_text(
            MODEL_EQUATIONS_TITLE
            + "\n"
            + f"NMDA membrane dynamics: unit={unit_index}, seed={experiment.random_seed}; "
            f"t={time_ms[index]:.1f} ms, V={current_voltage:.2f} mV, "
            f"g_NMDA={effective_g_nmda_nS[index]:.2f} nS, "
            f"{display_symbol}={nmda_display[index]:.2f}"
        )
        return (
            *active_lines,
            *current_points,
            nullcline_line,
            current_voltage_line,
            current_voltage_point,
            stable_points,
            unstable_points,
            *elapsed_bars,
            title,
        )

    animation = FuncAnimation(
        figure, update, frames=len(frame_indexes), interval=1000 / fps, blit=False
    )
    figure.subplots_adjust(left=0.13, right=0.98, bottom=0.09, top=0.76)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = (
        PillowWriter(fps=fps)
        if output_format == ".gif"
        else FFMpegWriter(fps=fps, codec="mpeg4", bitrate=3000)
    )
    animation.save(output_path, writer=writer, dpi=140)
    snapshot_paths = []
    for snapshot_time_ms in snapshot_times_ms:
        frame_number = int(
            np.argmin(np.abs(time_ms[frame_indexes] - float(snapshot_time_ms)))
        )
        update(frame_number)
        snapshot_path = output_path.with_name(
            f"{output_path.stem}_t{float(snapshot_time_ms):g}ms.png"
        )
        figure.savefig(snapshot_path, dpi=180, bbox_inches="tight")
        snapshot_paths.append(snapshot_path)
    animation.snapshot_paths = tuple(snapshot_paths)
    if show_plot:
        plt.show(block=False)
    else:
        plt.close(figure)
    return output_path


def simulate_and_animate_nmda_voltage_dynamics(
    experiment,
    output_path,
    *,
    mode=MODE_S,
    seed=None,
    parameter_overrides=None,
    unit_indices=None,
    **animation_options,
):
    """Apply explicit parameters/seed, run Brian2, then create GIF or MP4."""
    changes = dict(parameter_overrides or {})
    if seed is not None:
        changes["random_seed"] = int(seed)
    configured_experiment = experiment.with_property(**changes) if changes else experiment
    result = simulate_ampa_nmda_single_compartment_ensemble(configured_experiment)
    output_path = Path(output_path)
    if unit_indices is None:
        unit_indices = (animation_options.pop("unit_index", 0),)
    animation_paths = []
    for unit_index in unit_indices:
        compartment_output_path = output_path.with_name(
            f"{output_path.stem}_compartment_{int(unit_index)}{output_path.suffix}"
        )
        animation_paths.append(
            animate_nmda_voltage_dynamics(
                result,
                configured_experiment,
                compartment_output_path,
                unit_index=int(unit_index),
                mode=mode,
                **animation_options,
            )
        )
    return {
        "experiment": configured_experiment,
        "result": result,
        "mode": mode,
        "animation_paths": tuple(animation_paths),
    }


class CreateAnimationsNMDADynamicsWithSwitchTimes(unittest.TestCase):
    """Assertion-free PyCharm entry point; edit the parameters here."""

    def test_generate_nmda_voltage_dynamics_mp4(self):
        # Use the complete experiment definition from the static ordered-
        # transition plots.  Keeping the seed while changing n_models or the
        # duration changes Brian2's random-number stream and does not guarantee
        # comparable compartment traces.
        experiment = default_gamma_switching_experiment()
        return simulate_and_animate_nmda_voltage_dynamics(
            experiment,
            OUTPUT_DIR / "nmda_voltage_dynamics" / "nmda_voltage_dynamics_seed_21.mp4",
            unit_indices=(0, 1, 2),
            mode=MODE_GAMMA,
            t_min_ms=500,
            t_max_ms=1500,
            frame_count=500,
            fps=20,
            snapshot_times_ms=(600, 700),
        )


if __name__ == "__main__":
    unittest.main()
