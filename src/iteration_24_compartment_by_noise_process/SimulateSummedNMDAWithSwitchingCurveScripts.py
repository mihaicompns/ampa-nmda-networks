"""Runnable NMDA-only scan with switching-curve density overlays.

The Brian2 model is the unchanged summed-input iteration-21 simulation.  This
companion only supplies a second plotting workflow: compact V/s diagnostics,
an aggregate fixed-point comparison, and compartment-conditioned switching
curves together with their pointwise average.
"""

import csv
import unittest
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from brian2 import Hz, ms, mV, nS
from joblib import Parallel, delayed

from iteration_21_nmda_spikes_under_ei_balance.SimulateSummedNMDASpikesUnderEIBalanceScripts import (
    AmpaNmdaExperimentConfig,
    COMPARTMENT_DISTRIBUTION_INDICES,
    compute_theoretical_s0,
    simulate_ampa_nmda_single_compartment_ensemble_with_summed_nmda_input,
)
from iteration_24_compartment_by_noise_process.PlotPiecewiseClosedFormVoltageDensity import (
    compute_piecewise_voltage_density,
    gaussian_nmda_statistics,
)
from iteration_24_compartment_by_noise_process.PlotStationaryVoltageDensity import (
    compute_stationary_voltage_density,
)


OUTPUT_DIR = Path(__file__).resolve().parent / "summed_nmda_switching_curve_scan"
RATES_HZ = tuple(np.arange(25.0, 50.0))
COMPARTMENT_INDICES = COMPARTMENT_DISTRIBUTION_INDICES
PARALLEL_WORKERS = 3
SWITCHING_CURVE_POINTS = 10_001
SHOW_PLOTS = True
BACKGROUND_CURVE_ZORDER = 1
APPROXIMATION_ZORDER = 2
SIMULATION_HISTOGRAM_ZORDER = 3
BACKGROUND_CURVE_ALPHA = 0.25


def switching_curve_run_information(experiment):
    """Format the shared simulation parameters and theoretical NMDA moments."""
    theoretical_s0, theoretical_s_variance = gaussian_nmda_statistics(experiment)
    theoretical_s_std = float(np.sqrt(theoretical_s_variance))
    theoretical_mean_open_g_nmda_nS = float(
        experiment.g_nmda_max / nS
    ) * float(theoretical_s0) / int(experiment.n_nmda)
    return (
        rf"$\tau_r={float(experiment.tau_nmda_rise / ms):g}$ ms, "
        rf"$\tau_D={float(experiment.tau_nmda_decay / ms):g}$ ms; "
        rf"theoretical $s_0={float(theoretical_s0):.5g}$, "
        rf"theoretical $\sigma_s={theoretical_s_std:.5g}$"
        "\n"
        rf"$g_L={float(experiment.g_L / nS):g}$ nS, "
        rf"$g_{{NMDA,max}}={float(experiment.g_nmda_max / nS):g}$ nS, "
        rf"$N_{{NMDA}}={int(experiment.n_nmda)}$; "
        rf"theoretical $\langle g_{{NMDA,open}}\rangle="
        rf"{theoretical_mean_open_g_nmda_nS:.5g}$ nS"
    )


def experiment_conditioned_on_mean_s(
    experiment, compartment_mean_s, theoretical_mean_s=None
):
    """Return a config whose theoretical mean s matches one compartment."""
    if theoretical_mean_s is None:
        theoretical_mean_s = compute_theoretical_s0(experiment)
    theoretical_mean_s = float(theoretical_mean_s)
    if theoretical_mean_s <= 0:
        raise ValueError("theoretical_mean_s must be positive")
    effective_rate = experiment.r_e * (
        float(compartment_mean_s) / theoretical_mean_s
    )
    if effective_rate <= 0 * Hz:
        raise ValueError("compartment_mean_s must be positive")
    return experiment.with_property(r_e=effective_rate)


def switching_curve_density(experiment, number_of_points=SWITCHING_CURVE_POINTS):
    """Evaluate and normalize the piecewise switching-curve approximation."""
    result = compute_piecewise_voltage_density(
        experiment, number_of_points=number_of_points
    )
    voltage_mV = np.asarray(result["voltage"] / mV, dtype=float)
    density_per_mV = np.asarray(result["density"] * mV, dtype=float)
    mass = float(np.trapezoid(density_per_mV, voltage_mV))
    if not np.isfinite(mass) or mass <= 0:
        raise ValueError("switching-curve density has no positive finite mass")
    return {
        "voltage_mV": voltage_mV,
        "density_per_mV": density_per_mV / mass,
        "effective_rate_hz": float(experiment.r_e / Hz),
    }


def average_switching_curve_densities(curves):
    """Normalize, interpolate, and average curves on the first curve's grid."""
    curves = tuple(curves)
    if not curves:
        raise ValueError("curves must not be empty")
    voltage_grid = np.asarray(curves[0]["voltage_mV"], dtype=float)
    normalized = []
    for curve in curves:
        voltage = np.asarray(curve["voltage_mV"], dtype=float)
        density = np.asarray(curve["density_per_mV"], dtype=float)
        mass = float(np.trapezoid(density, voltage))
        if not np.isfinite(mass) or mass <= 0:
            raise ValueError("every switching curve must have positive finite mass")
        normalized.append(
            np.interp(voltage_grid, voltage, density / mass, left=0.0, right=0.0)
        )
    individual = np.asarray(normalized)
    averaged = np.mean(individual, axis=0)
    averaged /= np.trapezoid(averaged, voltage_grid)
    return voltage_grid, individual, averaged


def _save_figure(figure, output_path, show_plots):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Reserve enough room for the shared three-line run-information heading.
    figure.tight_layout(rect=(0, 0, 1, 0.88))
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    if show_plots:
        plt.show(block=False)
    else:
        plt.close(figure)
    return output_path


def plot_voltage_and_s_diagnostics(
    result, experiment, switching_curve, output_path, *, show_plots=False
):
    """Plot only V and s traces/distributions; overlay theory on V density."""
    figure, axes = plt.subplots(
        2, 3, figsize=(20, 11), gridspec_kw={"width_ratios": [4, 1.4, 1.8]}
    )
    for row, (name, label, color) in enumerate(
        (("voltage_mV", "V [mV]", "tab:green"),
         ("s_nmda", r"$s_{NMDA}$", "tab:red"))
    ):
        values = np.asarray(result[name], dtype=float)
        for index in COMPARTMENT_INDICES:
            axes[row, 0].plot(result["time_ms"], values[index], label=f"compartment {index}")
        axes[row, 0].set_ylabel(label)
        axes[row, 0].legend(fontsize=8)
        axes[row, 1].hist(values.ravel(), bins=100, density=True,
                          orientation="horizontal", color=color, alpha=0.7)
        axes[row, 1].set_xlabel("density")
        axes[row, 2].hist(values.ravel(), bins=100, density=True,
                          orientation="horizontal", histtype="step", color=color,
                          linewidth=3, zorder=SIMULATION_HISTOGRAM_ZORDER)
    axes[0, 2].plot(
        switching_curve["density_per_mV"], switching_curve["voltage_mV"],
        color="black", linewidth=4.4, zorder=APPROXIMATION_ZORDER,
        label="switching-curve approximation",
    )
    axes[0, 2].legend(fontsize=8)
    axes[0, 0].set_title("Selected compartment traces")
    axes[0, 1].set_title("Population density")
    axes[0, 2].set_title("Simulation with switching curve")
    axes[-1, 0].set_xlabel("time [ms]")
    figure.suptitle(
        f"NMDA-only V and s diagnostics, r_e={experiment.r_e / Hz:g} Hz\n"
        f"{switching_curve_run_information(experiment)}",
        fontsize=11,
    )
    return _save_figure(figure, output_path, show_plots)


def plot_standalone_voltage_density_approximations(
    result, switching_curve, gwn_density, output_path, *,
    run_information=None, show_plots=False
):
    """Plot the independent density panel rotated to voltage on the x-axis."""
    figure, axis = plt.subplots(figsize=(10, 8))
    simulated_voltage = np.asarray(result["voltage_mV"], dtype=float).ravel()
    axis.hist(
        simulated_voltage,
        bins=100,
        density=True,
        histtype="step",
        color="tab:green",
        linewidth=3,
        zorder=SIMULATION_HISTOGRAM_ZORDER,
        label="simulated V",
    )
    axis.plot(
        switching_curve["voltage_mV"],
        switching_curve["density_per_mV"],
        color="black",
        linewidth=4.4,
        zorder=APPROXIMATION_ZORDER,
        label="switching-curve approximation",
    )
    axis.plot(
        gwn_density["voltage_mV"],
        gwn_density["density_per_mV"],
        color="tab:blue",
        linestyle="--",
        linewidth=4.4,
        zorder=APPROXIMATION_ZORDER,
        label="GWN and Stratonovich approximation",
    )
    # Retain the source panel's voltage range even though the GWN integration
    # grid extends farther, while rotating voltage onto the horizontal axis.
    axis.set_xlim(
        float(np.min(switching_curve["voltage_mV"])),
        float(np.max(switching_curve["voltage_mV"])),
    )
    axis.set(
        xlabel="voltage [mV]",
        ylabel="probability density",
        title="Simulation with switching curve and GWN approximation",
    )
    axis.legend()
    if run_information:
        figure.suptitle(
            f"Standalone voltage-density comparison\n{run_information}",
            fontsize=11,
        )
    return _save_figure(figure, output_path, show_plots)


def compartment_conditioned_switching_curves(result, experiment):
    """Return one switching curve for every compartment's measured mean s."""
    means = np.mean(np.asarray(result["s_nmda"], dtype=float), axis=1)
    theoretical_mean = compute_theoretical_s0(experiment)
    curves = [
        switching_curve_density(
            experiment_conditioned_on_mean_s(experiment, mean_s, theoretical_mean)
        )
        for mean_s in means
    ]
    voltage_grid, individual, averaged = average_switching_curve_densities(curves)
    return means, voltage_grid, individual, averaged


def plot_voltage_with_compartment_switching_curves(
    result, means, voltage_grid, individual_curves, averaged_curve,
    output_path, *, run_information=None, show_plots=False
):
    """Plot simulation with every mean-s-conditioned curve and their average."""
    figure, (voltage_axis, s_axis) = plt.subplots(
        2, 1, figsize=(17, 13), gridspec_kw={"height_ratios": [3, 1]}
    )
    voltage_axis.hist(np.asarray(result["voltage_mV"]).ravel(), bins=150,
                      density=True, histtype="step", linewidth=4,
                      color="tab:green", zorder=SIMULATION_HISTOGRAM_ZORDER,
                      label="simulated V")
    for curve_index, curve in enumerate(individual_curves):
        voltage_axis.plot(
            voltage_grid, curve, color="0.65", linewidth=0.7,
            alpha=BACKGROUND_CURVE_ALPHA, zorder=BACKGROUND_CURVE_ZORDER,
            label="one switching curve per compartment" if curve_index == 0 else None,
        )
    voltage_axis.plot(
        voltage_grid, averaged_curve, color="black", linewidth=6,
        zorder=APPROXIMATION_ZORDER,
        label="average compartment-conditioned switching curve",
    )
    voltage_axis.set(xlabel="voltage [mV]", ylabel="probability density",
                     title="Simulated voltage and compartment-conditioned switching curves")
    voltage_axis.legend()
    s_axis.hist(means, bins=min(50, max(10, int(np.sqrt(means.size)))), color="tab:red")
    s_axis.set(xlabel="per-compartment mean s", ylabel="number of compartments")
    if run_information:
        figure.suptitle(
            f"Voltage distribution with compartment-conditioned switching curves\n"
            f"{run_information}",
            fontsize=11,
        )
    return _save_figure(figure, output_path, show_plots)


def plot_compartment_conditioned_switching_curves(
    result, means, voltage_grid, individual_curves, averaged_curve,
    compartment_indices, output_path, *, run_information=None, show_plots=False
):
    """Plot each mean-s-conditioned curve and their averaged approximation."""
    indices = tuple(compartment_indices)
    figure, axes = plt.subplots(
        len(indices) + 1, 1, figsize=(17, 4.2 * (len(indices) + 1))
    )
    for row, index in enumerate(indices):
        curve = individual_curves[index]
        axes[row].hist(result["voltage_mV"][index], bins=100, density=True,
                       histtype="step", linewidth=4, color="tab:green",
                       zorder=SIMULATION_HISTOGRAM_ZORDER,
                       label=f"compartment {index} simulated V")
        axes[row].plot(voltage_grid, curve, color="black", linewidth=4,
                       zorder=APPROXIMATION_ZORDER,
                       label=f"switching curve at mean s={means[index]:.4g}")
        axes[row].legend(fontsize=8)
        axes[row].set_ylabel("density")
    pooled_voltage = np.asarray(result["voltage_mV"])[list(indices)].ravel()
    axes[-1].hist(pooled_voltage, bins=100, density=True, histtype="step",
                  linewidth=4, color="tab:green",
                  zorder=SIMULATION_HISTOGRAM_ZORDER,
                  label="pooled simulated V")
    for curve_index, curve in enumerate(individual_curves):
        axes[-1].plot(
            voltage_grid, curve, color="0.65", linewidth=0.7,
            alpha=BACKGROUND_CURVE_ALPHA, zorder=BACKGROUND_CURVE_ZORDER,
            label="one switching curve per compartment" if curve_index == 0 else None,
        )
    axes[-1].plot(voltage_grid, averaged_curve, color="tab:purple", linewidth=6,
                  zorder=APPROXIMATION_ZORDER,
                  label="average across all compartment switching curves")
    axes[-1].set(xlabel="voltage [mV]", ylabel="density")
    axes[-1].legend(fontsize=8)
    title = "Per-compartment switching curves and their average"
    if run_information:
        title += f"\n{run_information}"
    figure.suptitle(title, fontsize=11)
    return _save_figure(figure, output_path, show_plots)


def run_one_rate(rate_hz, *, output_dir=OUTPUT_DIR, show_plots=False):
    """Run the unchanged simulator once and create four alternative pages."""
    experiment = AmpaNmdaExperimentConfig.from_fitted_apic20(
        r_e=float(rate_hz) * Hz
    ).with_property(w_ampa=0 * nS)
    result = simulate_ampa_nmda_single_compartment_ensemble_with_summed_nmda_input(
        experiment
    )
    switching_curve = switching_curve_density(experiment)
    gwn_density = compute_stationary_voltage_density(
        experiment, number_of_points=SWITCHING_CURVE_POINTS
    )
    run_information = switching_curve_run_information(experiment)
    means, voltage_grid, individual_curves, averaged_curve = (
        compartment_conditioned_switching_curves(result, experiment)
    )
    prefix = Path(output_dir) / f"r_e_{float(rate_hz):g}_Hz"
    paths = {
        "voltage_s": plot_voltage_and_s_diagnostics(
            result, experiment, switching_curve, prefix.with_name(prefix.name + "_voltage_s.png"),
            show_plots=show_plots,
        ),
        "standalone_voltage_density": plot_standalone_voltage_density_approximations(
            result,
            switching_curve,
            gwn_density,
            prefix.with_name(prefix.name + "_standalone_voltage_density.png"),
            run_information=run_information,
            show_plots=show_plots,
        ),
        "voltage_distribution": plot_voltage_with_compartment_switching_curves(
            result, means, voltage_grid, individual_curves, averaged_curve,
            prefix.with_name(prefix.name + "_voltage_switching_curves.png"),
            run_information=run_information,
            show_plots=show_plots,
        ),
        "compartments": plot_compartment_conditioned_switching_curves(
            result, means, voltage_grid, individual_curves, averaged_curve,
            COMPARTMENT_INDICES,
            prefix.with_name(prefix.name + "_compartment_switching_curves.png"),
            run_information=run_information,
            show_plots=show_plots,
        ),
    }
    return {"rate_hz": float(rate_hz), **paths}


def run_nmda_only_switching_curve_scan():
    """Run rates 25--49 Hz in parallel and save a plot manifest."""
    rows = Parallel(n_jobs=PARALLEL_WORKERS, backend="loky")(
        delayed(run_one_rate)(rate, show_plots=True) for rate in RATES_HZ
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = OUTPUT_DIR / "switching_curve_plot_manifest.csv"
    with manifest.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    if SHOW_PLOTS:
        for row in rows:
            for key in (
                "voltage_s", "standalone_voltage_density",
                "voltage_distribution", "compartments",
            ):
                image = plt.imread(row[key])
                figure, axis = plt.subplots(figsize=(12, 8))
                axis.imshow(image)
                axis.axis("off")
                plt.show(block=False)
    return rows, manifest


class SimulateSummedNMDAWithSwitchingCurveRunnables(unittest.TestCase):
    def test_screen_input_rates_nmda_only_with_switching_curves(self):
        """Scan NMDA-only rates and compare simulation to switching curves."""
        rows, manifest = run_nmda_only_switching_curve_scan()
        self.assertEqual([row["rate_hz"] for row in rows], list(RATES_HZ))
        self.assertTrue(manifest.exists())
        for row in rows:
            for key in (
                "voltage_s", "standalone_voltage_density",
                "voltage_distribution", "compartments",
            ):
                self.assertTrue(row[key].exists())


if __name__ == "__main__":
    unittest.main()
