"""Compare the stationary voltage density with simulated voltage samples.

The manual unittest runnable at the bottom is intended for PyCharm.  It runs
the iteration-24 Stratonovich--Heun white-noise model and the Brian2 summed
NMDA-input reference, then displays their post-burn-in densities together
with the normalized analytical stationary density.
"""

import unittest

import matplotlib.pyplot as plt
import numpy as np
from brian2 import Hz, mV, nF, nS

from iteration_21_nmda_spikes_under_ei_balance.SimulateSummedNMDASpikesUnderEIBalanceScripts import (
    AmpaNmdaExperimentConfig,
    simulate_ampa_nmda_single_compartment_ensemble_with_summed_nmda_input,
)
from iteration_24_compartment_by_noise_process.HorsthemkeApproximations_NoiseProcessNMDASpikesScripts import (
    simulate_stratonovich_heun,
)
from iteration_24_compartment_by_noise_process.PlotStationaryVoltageDensity import (
    EXCITATORY_REVERSAL_MARGIN_MV,
    VOLTAGE_POINTS,
    compute_stationary_voltage_density,
    stationary_density_terms,
)


HISTOGRAM_BINS = 100
COMPARTMENT_INDEX = 0
MAGNESIUM_BLOCK_VOLTAGE_SLOPE_PER_MV = 0.08
STATIONARY_COMPARISON_OFFSET_MV = 2
STATIONARY_COMPARISON_MAXIMUM_MV = -2


def approximate_stationary_density_terms(voltage_mV, experiment):
    r"""Evaluate the first-order closed-form approximation to the exponent.

    The returned ``log_exponential`` is the logarithm of the exponential
    factor in the question, expanded through first order in ``V - E_L``.
    Voltages are expressed in mV and times in ms, consistently with the full
    numerical stationary solution.
    """
    voltage_mV = np.asarray(voltage_mV, dtype=float)
    e_l_mV = float(experiment.E_L / mV)
    e_e_mV = float(experiment.E_E / mV)
    if np.any(voltage_mV < e_l_mV) or np.any(voltage_mV >= e_e_mV):
        raise ValueError("the approximation requires E_L <= V < E_E")

    full_terms = stationary_density_terms(voltage_mV, experiment)
    capacitance_nF = float(experiment.C_m / nF)
    leak_per_ms = float(experiment.g_L / nS) / capacitance_nF / 1000.0
    nmda_per_ms = (
        float(experiment.g_nmda_max / nS)
        / int(experiment.n_nmda)
        / capacitance_nF
        / 1000.0
    )
    sigma_squared_ms = full_terms["sigma_squared_ms"]
    bar_g_1 = 2.0 * leak_per_ms / (nmda_per_ms**2 * sigma_squared_ms)
    bar_g_2 = (
        2.0 * full_terms["s_0"] / (nmda_per_ms * sigma_squared_ms)
    )

    delta_e_mV = e_e_mV - e_l_mV
    scaled_distance_to_reversal = (e_e_mV - voltage_mV) / delta_e_mV
    magnesium_a = float(experiment.magnesium) / 3.57
    slope = MAGNESIUM_BLOCK_VOLTAGE_SLOPE_PER_MV
    block_at_voltage = magnesium_a * np.exp(-slope * voltage_mV)
    block_at_leak = magnesium_a * np.exp(-slope * e_l_mV)

    linear_coefficient = (
        block_at_leak
        * (
            2.0 * bar_g_1 * (1.0 - slope * delta_e_mV)
            + bar_g_2
        )
        + bar_g_1
        * block_at_leak**2
        * (1.0 - 2.0 * slope * delta_e_mV)
    )
    log_exponential = (
        -(bar_g_1 + bar_g_2) * np.log(scaled_distance_to_reversal)
        - bar_g_1
        / scaled_distance_to_reversal
        * (1.0 + block_at_voltage) ** 2
        + bar_g_1 * (1.0 + block_at_leak) ** 2
        + (voltage_mV - e_l_mV) / delta_e_mV * linear_coefficient
    )
    return {
        "log_exponential": log_exponential,
        "g_mV_per_ms": full_terms["g_mV_per_ms"],
        "bar_G_1": bar_g_1,
        "bar_G_2": bar_g_2,
        "sigma_sqrt_ms": full_terms["sigma_sqrt_ms"],
        "sigma_squared_ms": sigma_squared_ms,
        "s_0": full_terms["s_0"],
    }


def compute_approximated_stationary_voltage_density(
    experiment,
    *,
    number_of_points=VOLTAGE_POINTS,
    reversal_margin_mV=EXCITATORY_REVERSAL_MARGIN_MV,
):
    r"""Compute and normalize the first-order approximation on ``[E_L,E_E)``."""
    if number_of_points < 3:
        raise ValueError("number_of_points must be at least 3")
    e_l_mV = float(experiment.E_L / mV)
    e_e_mV = float(experiment.E_E / mV)
    voltage_max_mV = e_e_mV - float(reversal_margin_mV)
    if not e_l_mV < voltage_max_mV:
        raise ValueError("reversal_margin_mV must leave a nonempty interval")

    voltage_mV = np.linspace(e_l_mV, voltage_max_mV, int(number_of_points))
    terms = approximate_stationary_density_terms(voltage_mV, experiment)
    log_unnormalized = (
        -np.log(np.abs(terms["g_mV_per_ms"]))
        + terms["log_exponential"]
    )
    log_shift = float(np.max(log_unnormalized))
    shifted_density = np.exp(log_unnormalized - log_shift)
    shifted_z_mV = float(np.trapezoid(shifted_density, voltage_mV))
    density_per_mV = shifted_density / shifted_z_mV
    return {
        "voltage_mV": voltage_mV,
        "density_per_mV": density_per_mV,
        "log_unnormalized": log_unnormalized,
        "log_Z": log_shift + np.log(shifted_z_mV),
        "normalization_N": np.exp(-log_shift) / shifted_z_mV,
        "sigma_sqrt_ms": terms["sigma_sqrt_ms"],
        "sigma_squared_ms": terms["sigma_squared_ms"],
        "s_0": terms["s_0"],
        "bar_G_1": terms["bar_G_1"],
        "bar_G_2": terms["bar_G_2"],
    }


def linearized_stationary_density_terms(voltage_mV, experiment):
    r"""Evaluate only the boxed first-order Taylor exponent at ``E_L``.

    This keeps

        bar_G_2 (1 + A exp(-B E_L)) (V - E_L) / (E_E - E_L)

    and discards all terms of order ``(V - E_L)^2`` and higher.
    """
    voltage_mV = np.asarray(voltage_mV, dtype=float)
    e_l_mV = float(experiment.E_L / mV)
    e_e_mV = float(experiment.E_E / mV)
    if np.any(voltage_mV < e_l_mV) or np.any(voltage_mV >= e_e_mV):
        raise ValueError("the linearization requires E_L <= V < E_E")

    full_terms = stationary_density_terms(voltage_mV, experiment)
    capacitance_nF = float(experiment.C_m / nF)
    nmda_per_ms = (
        float(experiment.g_nmda_max / nS)
        / int(experiment.n_nmda)
        / capacitance_nF
        / 1000.0
    )
    bar_g_2 = (
        2.0
        * full_terms["s_0"]
        / (nmda_per_ms * full_terms["sigma_squared_ms"])
    )
    magnesium_a = float(experiment.magnesium) / 3.57
    block_at_leak = magnesium_a * np.exp(
        -MAGNESIUM_BLOCK_VOLTAGE_SLOPE_PER_MV * e_l_mV
    )
    exponent_slope_per_mV = (
        bar_g_2 * (1.0 + block_at_leak) / (e_e_mV - e_l_mV)
    )
    return {
        "log_exponential": exponent_slope_per_mV * (voltage_mV - e_l_mV),
        "exponent_slope_per_mV": exponent_slope_per_mV,
        "g_mV_per_ms": full_terms["g_mV_per_ms"],
        "bar_G_2": bar_g_2,
        "sigma_sqrt_ms": full_terms["sigma_sqrt_ms"],
        "sigma_squared_ms": full_terms["sigma_squared_ms"],
        "s_0": full_terms["s_0"],
    }


def compute_linearized_stationary_voltage_density(
    experiment,
    *,
    number_of_points=VOLTAGE_POINTS,
    reversal_margin_mV=EXCITATORY_REVERSAL_MARGIN_MV,
):
    r"""Normalize the boxed linear stationary approximation on ``[E_L,E_E)``."""
    if number_of_points < 3:
        raise ValueError("number_of_points must be at least 3")
    e_l_mV = float(experiment.E_L / mV)
    e_e_mV = float(experiment.E_E / mV)
    voltage_max_mV = e_e_mV - float(reversal_margin_mV)
    if not e_l_mV < voltage_max_mV:
        raise ValueError("reversal_margin_mV must leave a nonempty interval")

    voltage_mV = np.linspace(e_l_mV, voltage_max_mV, int(number_of_points))
    terms = linearized_stationary_density_terms(voltage_mV, experiment)
    log_unnormalized = (
        -np.log(np.abs(terms["g_mV_per_ms"]))
        + terms["log_exponential"]
    )
    log_shift = float(np.max(log_unnormalized))
    shifted_density = np.exp(log_unnormalized - log_shift)
    shifted_z_mV = float(np.trapezoid(shifted_density, voltage_mV))
    return {
        "voltage_mV": voltage_mV,
        "density_per_mV": shifted_density / shifted_z_mV,
        "log_unnormalized": log_unnormalized,
        "log_Z": log_shift + np.log(shifted_z_mV),
        "normalization_N": np.exp(-log_shift) / shifted_z_mV,
        "exponent_slope_per_mV": terms["exponent_slope_per_mV"],
        "sigma_sqrt_ms": terms["sigma_sqrt_ms"],
        "sigma_squared_ms": terms["sigma_squared_ms"],
        "s_0": terms["s_0"],
        "bar_G_2": terms["bar_G_2"],
    }


def _condition_density_above_leak_reversal(result, e_l_mV):
    """Condition a normalized density on the interval ``[E_L, E_E)``."""
    voltage_mV = np.asarray(result["voltage_mV"], dtype=float)
    density_per_mV = np.asarray(result["density_per_mV"], dtype=float)
    interval = voltage_mV >= float(e_l_mV)
    conditioned_voltage_mV = voltage_mV[interval]
    conditioned_density_per_mV = density_per_mV[interval]
    normalization = float(
        np.trapezoid(conditioned_density_per_mV, conditioned_voltage_mV)
    )
    if normalization <= 0.0 or not np.isfinite(normalization):
        raise ValueError("density has no finite positive mass above E_L")
    conditioned = dict(result)
    conditioned["voltage_mV"] = conditioned_voltage_mV
    conditioned["density_per_mV"] = (
        conditioned_density_per_mV / normalization
    )
    if "log_unnormalized" in conditioned:
        conditioned["log_unnormalized"] = np.asarray(
            conditioned["log_unnormalized"]
        )[interval]
    if "log_Z" in conditioned:
        conditioned["log_Z"] = conditioned["log_Z"] + np.log(normalization)
    if "normalization_N" in conditioned:
        conditioned["normalization_N"] = (
            conditioned["normalization_N"] / normalization
        )
    return conditioned


def compute_stationary_density_comparison(experiment):
    """Compute the full and two approximated stationary densities.

    Both results are normalized on the approximation's stated interval,
    ``[E_L, E_E)``, so their amplitudes can be compared directly.
    """
    stationary = compute_stationary_voltage_density(experiment)
    stationary = _condition_density_above_leak_reversal(
        stationary,
        float(experiment.E_L / mV),
    )
    approximation = compute_approximated_stationary_voltage_density(experiment)
    linearization = compute_linearized_stationary_voltage_density(experiment)
    return {
        "stationary": stationary,
        "stationary_approximation": approximation,
        "stationary_linearization": linearization,
    }


def plot_stationary_density_comparison(
    comparison,
    *,
    minimum_voltage_offset_mV=STATIONARY_COMPARISON_OFFSET_MV,
    maximum_voltage_mV=STATIONARY_COMPARISON_MAXIMUM_MV,
    show_plot=True,
):
    """Plot the three stationary formulas from ``E_L + offset`` to a maximum.

    The cutoff is visual only: both curves retain their normalization on
    ``[E_L, E_E)``.
    """
    stationary = comparison["stationary"]
    approximation = comparison["stationary_approximation"]
    linearization = comparison["stationary_linearization"]
    e_l_mV = float(stationary["voltage_mV"][0])
    voltage_cutoff_mV = e_l_mV + float(minimum_voltage_offset_mV)

    figure, axis = plt.subplots(figsize=(9, 5.5))
    for result, color, linestyle, label in (
        (stationary, "black", "-", r"full numerical $r_0(V)$"),
        (
            approximation,
            "tab:red",
            "--",
            r"first-order approximated $r_0(V)$",
        ),
        (
            linearization,
            "tab:blue",
            ":",
            r"boxed linearized $r_0(V)$",
        ),
    ):
        voltage_mV = np.asarray(result["voltage_mV"], dtype=float)
        displayed = (voltage_mV > voltage_cutoff_mV) & (
            voltage_mV <= float(maximum_voltage_mV)
        )
        axis.plot(
            voltage_mV[displayed],
            np.asarray(result["density_per_mV"])[displayed],
            color=color,
            linestyle=linestyle,
            linewidth=2.2,
            label=label,
        )
    axis.set(
        xlabel="V [mV]",
        ylabel=r"$r_0(V)$ [mV$^{-1}$]",
        title=(
            "Full numerical vs stationary approximations\n"
            rf"displayed for $E_L + {minimum_voltage_offset_mV:g}$ mV"
            rf" $< V \leq {maximum_voltage_mV:g}$ mV"
        ),
    )
    axis.grid(alpha=0.2)
    axis.legend(loc="best")
    figure.tight_layout()
    if show_plot:
        plt.show()
    return figure, axis


def compute_stationary_density_simulation_comparison(experiment):
    """Compute the analytical density and both post-burn-in simulations."""
    stationary_result = compute_stationary_voltage_density(experiment)
    approximated_stationary_result = (
        compute_approximated_stationary_voltage_density(experiment)
    )
    noise_result = simulate_stratonovich_heun(experiment)
    brian2_result = (
        simulate_ampa_nmda_single_compartment_ensemble_with_summed_nmda_input(
            experiment
        )
    )
    return {
        "stationary": stationary_result,
        "stationary_approximation": approximated_stationary_result,
        "noise": noise_result,
        "brian2": brian2_result,
    }


def _plot_empirical_and_stationary(
    axis,
    samples_mV,
    stationary_result,
    approximated_stationary_result,
    bins,
    *,
    empirical_label,
    empirical_color,
    title,
):
    samples_mV = np.asarray(samples_mV, dtype=float).ravel()
    axis.hist(
        samples_mV,
        bins=bins,
        density=True,
        histtype="stepfilled",
        color=empirical_color,
        edgecolor=empirical_color,
        alpha=0.38,
        label=f"{empirical_label} (n={samples_mV.size:,})",
    )
    axis.plot(
        stationary_result["voltage_mV"],
        stationary_result["density_per_mV"],
        color="black",
        linewidth=2.4,
        label=r"stationary $r_0(V)$",
    )
    axis.plot(
        approximated_stationary_result["voltage_mV"],
        approximated_stationary_result["density_per_mV"],
        color="tab:red",
        linestyle="--",
        linewidth=2.0,
        label=r"approximated stationary $r_0(V)$",
    )
    axis.set(title=title, xlabel="V [mV]", ylabel=r"density [mV$^{-1}$]")
    axis.grid(alpha=0.18)
    axis.legend(loc="best", fontsize=8)


def plot_stationary_density_simulation_comparison(
    comparison,
    *,
    compartment_index=COMPARTMENT_INDEX,
    histogram_bins=HISTOGRAM_BINS,
    show_plot=True,
):
    """Display analytical-versus-empirical density comparisons."""
    stationary = comparison["stationary"]
    approximated_stationary = comparison["stationary_approximation"]
    noise_voltage = np.asarray(comparison["noise"]["voltage_mV"], dtype=float)
    brian2_voltage = np.asarray(
        comparison["brian2"]["voltage_mV"], dtype=float
    )
    compartment_index = int(compartment_index)
    if not 0 <= compartment_index < noise_voltage.shape[0]:
        raise IndexError("compartment_index must refer to a simulated unit")

    voltage_min = min(
        float(stationary["voltage_mV"].min()),
        float(noise_voltage.min()),
        float(brian2_voltage.min()),
    )
    voltage_max = max(
        float(stationary["voltage_mV"].max()),
        float(noise_voltage.max()),
        float(brian2_voltage.max()),
    )
    bins = np.linspace(voltage_min, voltage_max, int(histogram_bins) + 1)

    figure, axes = plt.subplots(2, 2, figsize=(15, 10), sharex=True, sharey=True)
    _plot_empirical_and_stationary(
        axes[0, 0],
        noise_voltage.ravel(),
        stationary,
        approximated_stationary,
        bins,
        empirical_label="local Stratonovich--Heun population",
        empirical_color="tab:green",
        title="Stationary density vs local-noise population",
    )
    _plot_empirical_and_stationary(
        axes[0, 1],
        noise_voltage[compartment_index],
        stationary,
        approximated_stationary,
        bins,
        empirical_label=f"local compartment {compartment_index}",
        empirical_color="tab:orange",
        title=f"Stationary density vs compartment {compartment_index}",
    )
    _plot_empirical_and_stationary(
        axes[1, 0],
        brian2_voltage.ravel(),
        stationary,
        approximated_stationary,
        bins,
        empirical_label="Brian2 summed-input population",
        empirical_color="tab:blue",
        title="Stationary density vs Brian2 shot noise",
    )

    combined_axis = axes[1, 1]
    combined_axis.plot(
        stationary["voltage_mV"],
        stationary["density_per_mV"],
        color="black",
        linewidth=2.6,
        label=r"stationary $r_0(V)$",
    )
    combined_axis.plot(
        approximated_stationary["voltage_mV"],
        approximated_stationary["density_per_mV"],
        color="tab:red",
        linestyle="--",
        linewidth=2.2,
        label=r"approximated stationary $r_0(V)$",
    )
    for values, color, label in (
        (noise_voltage.ravel(), "tab:green", "local population"),
        (noise_voltage[compartment_index], "tab:orange", f"compartment {compartment_index}"),
        (brian2_voltage.ravel(), "tab:blue", "Brian2 population"),
    ):
        density, edges = np.histogram(values, bins=bins, density=True)
        centers = 0.5 * (edges[:-1] + edges[1:])
        combined_axis.step(centers, density, where="mid", color=color, label=label)
    combined_axis.set(
        title="All normalized densities",
        xlabel="V [mV]",
        ylabel=r"density [mV$^{-1}$]",
    )
    combined_axis.grid(alpha=0.18)
    combined_axis.legend(loc="best", fontsize=8)

    figure.suptitle(
        "Analytical stationary density vs post-burn-in simulation\n"
        rf"$\sigma={stationary['sigma_sqrt_ms']:.4g}\sqrt{{\mathrm{{ms}}}}$, "
        rf"$s_0={stationary['s_0']:.4g}$"
    )
    figure.tight_layout()
    if show_plot:
        plt.show()
    return figure, axes


def compute_and_plot_default_comparison(*, show_plot=True):
    """Run the fitted APIC20 configuration used by the reference figure."""
    experiment = AmpaNmdaExperimentConfig.from_fitted_apic20().with_property(
        r_e=25 * Hz,
        w_ampa=0 * nS,
    )
    comparison = compute_stationary_density_simulation_comparison(experiment)
    figure, axes = plot_stationary_density_simulation_comparison(
        comparison,
        show_plot=show_plot,
    )
    return comparison, figure, axes


def compute_and_plot_default_stationary_comparison(*, show_plot=True):
    """Compare only the full and approximated stationary formulas."""
    experiment = AmpaNmdaExperimentConfig.from_fitted_apic20().with_property(
        r_e=25 * Hz,
        w_ampa=0 * nS,
    )
    comparison = compute_stationary_density_comparison(experiment)
    figure, axis = plot_stationary_density_comparison(
        comparison,
        show_plot=show_plot,
    )
    return comparison, figure, axis


class CompareStationaryVoltageDensityToSimulationRunnables(unittest.TestCase):
    """Manual PyCharm runnable which computes and shows the comparison."""

    def test_compute_and_show_stationary_density_simulation_comparison(self):
        comparison, _, _ = compute_and_plot_default_comparison(show_plot=True)
        stationary = comparison["stationary"]
        normalization = np.trapezoid(
            stationary["density_per_mV"], stationary["voltage_mV"]
        )
        self.assertAlmostEqual(1.0, float(normalization), places=10)
        self.assertGreater(comparison["noise"]["voltage_mV"].size, 0)
        self.assertGreater(comparison["brian2"]["voltage_mV"].size, 0)

    def test_compute_and_show_only_stationary_density_comparison(self):
        comparison, _, axis = compute_and_plot_default_stationary_comparison(
            show_plot=True
        )
        for result in comparison.values():
            normalization = np.trapezoid(
                result["density_per_mV"], result["voltage_mV"]
            )
            self.assertAlmostEqual(1.0, float(normalization), places=10)
            self.assertTrue(np.all(np.isfinite(result["density_per_mV"])))
            self.assertTrue(np.all(result["density_per_mV"] >= 0.0))
        linearization = comparison["stationary_linearization"]
        e_l_index = 0
        self.assertAlmostEqual(
            0.0,
            float(
                linearization["log_unnormalized"][e_l_index]
                + np.log(
                    abs(
                        stationary_density_terms(
                            [linearization["voltage_mV"][e_l_index]],
                            AmpaNmdaExperimentConfig.from_fitted_apic20().with_property(
                                r_e=25 * Hz,
                                w_ampa=0 * nS,
                            ),
                        )["g_mV_per_ms"][0]
                    )
                )
            ),
            places=10,
        )
        e_l_mV = comparison["stationary"]["voltage_mV"][0]
        for line in axis.lines:
            self.assertTrue(
                np.all(
                    line.get_xdata()
                    > e_l_mV + STATIONARY_COMPARISON_OFFSET_MV
                )
            )
            self.assertTrue(
                np.all(line.get_xdata() <= STATIONARY_COMPARISON_MAXIMUM_MV)
            )


if __name__ == "__main__":
    unittest.main()
