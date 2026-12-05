"""Closed-form UCNA stationary voltage density and Brian2 comparisons.

The reusable functions keep voltage in mV and time in ms.  The runnable
``unittest`` methods at the bottom are intended to be launched individually
from an IDE: one plots only the analytical UCNA density, and one runs several
summed-input Brian2 experiments and overlays their voltage histograms.
"""

import unittest

import matplotlib.pyplot as plt
import numpy as np
from brian2 import Hz, kHz, ms, mV, nF, nS
from scipy.special import expi

from iteration_21_nmda_spikes_under_ei_balance.SimulateSummedNMDASpikesUnderEIBalanceScripts import (
    AmpaNmdaExperimentConfig,
    simulate_ampa_nmda_single_compartment_ensemble_with_summed_nmda_input,
)


VOLTAGE_POINTS = 20_001
EXCITATORY_REVERSAL_MARGIN_MV = 0.01
BRIAN2_RATE_SCAN_HZ = (20.0, 25.0, 30.0)
HISTOGRAM_BINS = 100


def default_experiment(rate_hz=25.0):
    """Return the fitted APIC20 NMDA-only experiment at one input rate."""
    return AmpaNmdaExperimentConfig.from_fitted_apic20().with_property(
        r_e=float(rate_hz) * Hz,
        w_ampa=0 * nS,
    )


def experiment_details_title(experiment, *, include_rate=True):
    """Format the displayed biophysical parameters in compact rows."""
    magnesium_tau = (
        "instantaneous"
        if experiment.magnesium_block_tau is None
        else f"{float(experiment.magnesium_block_tau / ms):.2f} ms"
    )
    input_details = rf"Input: $N={int(experiment.n_nmda)}$"
    if include_rate:
        input_details += rf", $r_e={float(experiment.r_e / Hz):.2f}\,Hz$"
    return (
        f"{input_details}\n"
        rf"Membrane: $C_m={float(experiment.C_m / nF):.2f}\,nF$, "
        rf"$g_L={float(experiment.g_L / nS):.2f}\,nS$, "
        rf"$E_L={float(experiment.E_L / mV):.2f}\,mV$, "
        rf"$E_E={float(experiment.E_E / mV):.2f}\,mV$"
        "\n"
        rf"AMPA: $\tau={float(experiment.tau_ampa / ms):.2f}\,ms$, "
        rf"$w={float(experiment.w_ampa / nS):.2f}\,nS$; NMDA: "
        rf"$\tau_r={float(experiment.tau_nmda_rise / ms):.2f}\,ms$, "
        rf"$\tau_D={float(experiment.tau_nmda_decay / ms):.2f}\,ms$, "
        rf"$\alpha={float(experiment.alpha_nmda / kHz):.2f}\,ms^{{-1}}$, "
        rf"$\bar g={float(experiment.g_nmda_max / nS):.2f}\,nS$, "
        rf"$w={float(experiment.w_nmda):.2f}$"
        "\n"
        rf"Magnesium: $Mg={float(experiment.magnesium):.2f}$, "
        rf"block $\tau={magnesium_tau}$"
    )


def ucna_terms(voltage_mV, experiment):
    r"""Evaluate ``f``, ``g``, ``Gamma`` and the closed-form ``Phi``.

    Here ``f`` and ``g`` are defined by ``dV=f(V)dt+g(V)sqrt(2D_s)dW``.
    Consequently ``D_s = sigma_s^2/2`` for the ``sigma_s`` convention used
    by the existing iteration-24 white-noise implementation.
    """
    voltage_mV = np.asarray(voltage_mV, dtype=float)
    e_l_mV = float(experiment.E_L / mV)
    e_e_mV = float(experiment.E_E / mV)
    if np.any(voltage_mV < e_l_mV) or np.any(voltage_mV >= e_e_mV):
        raise ValueError("UCNA requires E_L <= V < E_E")

    capacitance_nF = float(experiment.C_m / nF)
    leak_per_ms = float(experiment.g_L / nS) / capacitance_nF / 1000.0
    nmda_per_ms = (
        float(experiment.g_nmda_max / nS)
        / int(experiment.n_nmda)
        / capacitance_nF
        / 1000.0
    )
    tau_decay_ms = float(experiment.tau_nmda_decay / ms)
    total_rate_per_ms = float(experiment.n_nmda * experiment.r_e / kHz)
    c_x = (
        float(experiment.alpha_nmda / kHz)
        * float(experiment.w_nmda)
        * float(experiment.tau_nmda_rise / ms)
    )
    s_0 = total_rate_per_ms * c_x * tau_decay_ms
    sigma_s_squared_ms = (c_x * np.sqrt(total_rate_per_ms) * tau_decay_ms) ** 2
    d_s_ms = sigma_s_squared_ms / 2.0

    magnesium_a = float(experiment.magnesium) / 3.57
    magnesium_b_per_mV = 0.08
    sigma_v = 1.0 / (
        1.0 + magnesium_a * np.exp(-magnesium_b_per_mV * voltage_mV)
    )
    f_mV_per_ms = (
        -leak_per_ms * (voltage_mV - e_l_mV)
        -nmda_per_ms * sigma_v * s_0 * (voltage_mV - e_e_mV)
    )
    g_mV_per_ms = -nmda_per_ms * sigma_v * (voltage_mV - e_e_mV)

    gamma = 1.0 - tau_decay_ms * leak_per_ms * (
        (e_e_mV - e_l_mV) / (voltage_mV - e_e_mV)
        + magnesium_b_per_mV
        * (voltage_mV - e_l_mV)
        * (1.0 - sigma_v)
    )

    g_1_ms = leak_per_ms / nmda_per_ms**2
    g_2_ms = s_0 / nmda_per_ms
    distance_mV = e_e_mV - voltage_mV
    phi_ms = (
        -g_1_ms
        * (e_e_mV - e_l_mV)
        * (1.0 + magnesium_a * np.exp(-magnesium_b_per_mV * voltage_mV)) ** 2
        / distance_mV
        -(g_1_ms + g_2_ms) * np.log(distance_mV)
        -magnesium_a
        * np.exp(-magnesium_b_per_mV * e_e_mV)
        * (
            2.0
            * g_1_ms
            * (1.0 - magnesium_b_per_mV * (e_e_mV - e_l_mV))
            + g_2_ms
        )
        * expi(magnesium_b_per_mV * distance_mV)
        -g_1_ms
        * magnesium_a**2
        * np.exp(-2.0 * magnesium_b_per_mV * e_e_mV)
        * (1.0 - 2.0 * magnesium_b_per_mV * (e_e_mV - e_l_mV))
        * expi(2.0 * magnesium_b_per_mV * distance_mV)
    )
    return {
        "f_mV_per_ms": f_mV_per_ms,
        "g_mV_per_ms": g_mV_per_ms,
        "Gamma": gamma,
        "Phi_ms": phi_ms,
        "D_s_ms": d_s_ms,
        "sigma_s_squared_ms": sigma_s_squared_ms,
        "s_0": s_0,
        "G_1_ms": g_1_ms,
        "G_2_ms": g_2_ms,
    }


def compute_ucna_stationary_voltage_density(
    experiment,
    *,
    number_of_points=VOLTAGE_POINTS,
    reversal_margin_mV=EXCITATORY_REVERSAL_MARGIN_MV,
):
    r"""Compute and normalize ``p_st^UCNA(V)`` on ``[E_L,E_E)``."""
    if int(number_of_points) < 3:
        raise ValueError("number_of_points must be at least 3")
    e_l_mV = float(experiment.E_L / mV)
    e_e_mV = float(experiment.E_E / mV)
    voltage_max_mV = e_e_mV - float(reversal_margin_mV)
    if not e_l_mV < voltage_max_mV:
        raise ValueError("reversal_margin_mV must leave a nonempty interval")

    voltage_mV = np.linspace(e_l_mV, voltage_max_mV, int(number_of_points))
    terms = ucna_terms(voltage_mV, experiment)
    phi_at_leak_ms = float(ucna_terms([e_l_mV], experiment)["Phi_ms"][0])
    f_over_g = terms["f_mV_per_ms"] / terms["g_mV_per_ms"]
    exponent = (
        terms["Phi_ms"]
        - phi_at_leak_ms
        - 0.5 * float(experiment.tau_nmda_decay / ms) * f_over_g**2
        + 0.5 * float(experiment.tau_nmda_decay / ms) * terms["s_0"] ** 2
    ) / terms["D_s_ms"]

    with np.errstate(divide="ignore"):
        log_unnormalized = (
            np.log(np.abs(terms["Gamma"]))
            - np.log(np.abs(terms["g_mV_per_ms"]))
            + exponent
        )
    finite = np.isfinite(log_unnormalized)
    if not np.any(finite):
        raise FloatingPointError("UCNA density has no finite support")
    log_shift = float(np.max(log_unnormalized[finite]))
    shifted_density = np.zeros_like(voltage_mV)
    shifted_density[finite] = np.exp(log_unnormalized[finite] - log_shift)
    shifted_z_mV = float(np.trapezoid(shifted_density, voltage_mV))
    if not shifted_z_mV > 0.0 or not np.isfinite(shifted_z_mV):
        raise FloatingPointError("UCNA normalization is not finite and positive")

    return {
        "voltage_mV": voltage_mV,
        "density_per_mV": shifted_density / shifted_z_mV,
        "log_unnormalized": log_unnormalized,
        "log_Z": log_shift + np.log(shifted_z_mV),
        "Gamma": terms["Gamma"],
        "Phi_ms": terms["Phi_ms"],
        "D_s_ms": terms["D_s_ms"],
        "s_0": terms["s_0"],
        "experiment_details": experiment_details_title(experiment),
    }


def plot_ucna_stationary_voltage_density(result, *, show_plot=True):
    """Plot the analytical UCNA stationary distribution alone."""
    figure, axis = plt.subplots(figsize=(11.5, 8.0), layout="constrained")
    axis.plot(
        result["voltage_mV"],
        result["density_per_mV"],
        color="black",
        linewidth=2.4,
        label=r"$p_{\mathrm{st}}^{\mathrm{UCNA}}(V)$",
    )
    axis.set(
        xlabel=r"$V$ [mV]",
        ylabel=r"probability density [mV$^{-1}$]",
        title=(
            "UCNA stationary voltage distribution\n"
            f"{result['experiment_details']}\n"
            rf"$D_s={result['D_s_ms']:.2f}\,\mathrm{{ms}}$, "
            rf"$s_0={result['s_0']:.2f}$"
        ),
    )
    axis.title.set_fontsize(11)
    axis.legend(loc="best")
    if show_plot:
        plt.show()
    return figure, axis


def simulate_brian2_rate_scan(rate_scan_hz=BRIAN2_RATE_SCAN_HZ):
    """Run one summed-input Brian2 experiment for every requested rate."""
    simulations = []
    for rate_hz in rate_scan_hz:
        experiment = default_experiment(rate_hz)
        simulations.append(
            {
                "rate_hz": float(rate_hz),
                "experiment": experiment,
                "ucna": compute_ucna_stationary_voltage_density(experiment),
                "brian2": (
                    simulate_ampa_nmda_single_compartment_ensemble_with_summed_nmda_input(
                        experiment
                    )
                ),
            }
        )
    return simulations


def plot_ucna_brian2_rate_scan(
    simulations, *, histogram_bins=HISTOGRAM_BINS, show_plot=True
):
    """Compare UCNA with Brian2 histograms for several input-rate runs."""
    if not simulations:
        raise ValueError("simulations must contain at least one Brian2 run")
    figure, axes = plt.subplots(
        len(simulations),
        1,
        figsize=(9.5, 4.2 * len(simulations)),
        squeeze=False,
        layout="constrained",
    )
    axes = axes[:, 0]
    for axis, simulation in zip(axes, simulations):
        samples_mV = np.asarray(
            simulation["brian2"]["voltage_mV"], dtype=float
        ).ravel()
        ucna = simulation["ucna"]
        axis.hist(
            samples_mV,
            bins=int(histogram_bins),
            density=True,
            color="tab:blue",
            alpha=0.35,
            label=f"Brian2 (n={samples_mV.size:,})",
        )
        axis.plot(
            ucna["voltage_mV"],
            ucna["density_per_mV"],
            color="black",
            linewidth=2.4,
            label=r"$p_{\mathrm{st}}^{\mathrm{UCNA}}(V)$",
        )
        axis.set(
            xlabel=r"$V$ [mV]",
            ylabel=r"density [mV$^{-1}$]",
            title=(
                rf"Brian2 versus UCNA, $r_e={simulation['rate_hz']:.2f}$ Hz"
            ),
        )
        axis.title.set_fontsize(10)
        axis.legend(loc="best")
    figure.suptitle(
        "Shared simulation parameters\n"
        + experiment_details_title(
            simulations[0]["experiment"], include_rate=False
        ),
        fontsize=10,
    )
    if show_plot:
        plt.show()
    return figure, axes


def compute_and_plot_default_ucna_density(*, show_plot=True):
    """Compute and plot only the default 25 Hz UCNA density."""
    result = compute_ucna_stationary_voltage_density(default_experiment())
    figure, axis = plot_ucna_stationary_voltage_density(
        result, show_plot=show_plot
    )
    return result, figure, axis


def compute_and_plot_default_brian2_rate_scan(*, show_plot=True):
    """Run and plot the default 20, 25, and 30 Hz Brian2 comparisons."""
    simulations = simulate_brian2_rate_scan()
    figure, axes = plot_ucna_brian2_rate_scan(
        simulations, show_plot=show_plot
    )
    return simulations, figure, axes


class PlotUCNAStationaryVoltageDensityRunnables(unittest.TestCase):
    """Manual PyCharm runnables for analytical and Brian2 UCNA plots."""

    def test_compute_and_show_ucna_stationary_density(self):
        """Plot the normalized analytical UCNA distribution by itself."""
        experiment = default_experiment(25.0)
        result = compute_ucna_stationary_voltage_density(experiment)
        plot_ucna_stationary_voltage_density(result, show_plot=True)
        self.assertAlmostEqual(
            1.0,
            float(np.trapezoid(result["density_per_mV"], result["voltage_mV"])),
            places=10,
        )
        self.assertTrue(np.all(np.isfinite(result["density_per_mV"])))
        self.assertTrue(np.all(result["density_per_mV"] >= 0.0))

    def test_closed_form_phi_derivative_matches_f_over_g_squared(self):
        """Guard the supplied Ei primitive against transcription errors."""
        experiment = default_experiment()
        e_l_mV = float(experiment.E_L / mV)
        e_e_mV = float(experiment.E_E / mV)
        voltage_mV = np.linspace(e_l_mV + 1.0, e_e_mV - 2.0, 501)
        terms = ucna_terms(voltage_mV, experiment)
        finite_difference_step_mV = 1e-4
        phi_above = ucna_terms(
            voltage_mV + finite_difference_step_mV, experiment
        )["Phi_ms"]
        phi_below = ucna_terms(
            voltage_mV - finite_difference_step_mV, experiment
        )["Phi_ms"]
        numerical_derivative = (
            phi_above - phi_below
        ) / (2.0 * finite_difference_step_mV)
        expected = terms["f_mV_per_ms"] / terms["g_mV_per_ms"] ** 2
        np.testing.assert_allclose(
            numerical_derivative,
            expected,
            rtol=1e-6,
            atol=2e-8,
        )

    def test_run_and_show_ucna_against_various_brian2_runs(self):
        """Run Brian2 comparisons with simulation details below each title."""
        simulations = simulate_brian2_rate_scan(BRIAN2_RATE_SCAN_HZ)
        plot_ucna_brian2_rate_scan(simulations, show_plot=True)
        self.assertEqual(len(BRIAN2_RATE_SCAN_HZ), len(simulations))
        for simulation in simulations:
            self.assertGreater(simulation["brian2"]["voltage_mV"].size, 0)


if __name__ == "__main__":
    unittest.main()
