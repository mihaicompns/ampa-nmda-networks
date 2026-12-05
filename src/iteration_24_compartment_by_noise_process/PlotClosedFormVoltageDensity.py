"""Plot the boxed closed-form voltage density obtained from Gaussian NMDA drive.

Run the unittest method at the bottom from PyCharm to display the actual plot.
Voltage is represented in mV and conductance in nS throughout the numerical
formula, so the returned density has units of inverse mV.
"""

import unittest

import matplotlib.pyplot as plt
import numpy as np
from brian2 import Hz, mV, nS

from iteration_21_nmda_spikes_under_ei_balance.SimulateSummedNMDASpikesUnderEIBalanceScripts import (
    AmpaNmdaExperimentConfig,
)
from iteration_24_compartment_by_noise_process.CompareStationaryVoltageDensityToSimulation import (
    EXCITATORY_REVERSAL_MARGIN_MV,
    MAGNESIUM_BLOCK_VOLTAGE_SLOPE_PER_MV,
    VOLTAGE_POINTS,
    stationary_density_terms,
)


JACOBIAN_PLOT_MAXIMUM_MV = -5.0


def voltage_nullcline_nmda_drive(
    voltage_mV,
    *,
    number_of_nmda_sources,
    leak_conductance_nS,
    total_nmda_conductance_nS,
    leak_reversal_mV,
    excitatory_reversal_mV,
    magnesium_coefficient,
    magnesium_slope_per_mV,
):
    r"""Return the voltage nullcline ``s(V)`` obtained from ``dV/dt=0``."""
    voltage_mV = np.asarray(voltage_mV, dtype=float)
    e_l = float(leak_reversal_mV)
    e_e = float(excitatory_reversal_mV)
    if np.any(voltage_mV < e_l) or np.any(voltage_mV >= e_e):
        raise ValueError("the nullcline requires E_L <= V < E_E")
    total_nmda_conductance_nS = float(total_nmda_conductance_nS)
    if total_nmda_conductance_nS <= 0.0:
        raise ValueError("total_nmda_conductance_nS must be greater than zero")

    conductance_ratio = (
        int(number_of_nmda_sources)
        * float(leak_conductance_nS)
        / total_nmda_conductance_nS
    )
    magnesium_factor = 1.0 + float(magnesium_coefficient) * np.exp(
        -float(magnesium_slope_per_mV) * voltage_mV
    )
    return (
        conductance_ratio
        * (voltage_mV - e_l)
        * magnesium_factor
        / (e_e - voltage_mV)
    )


def voltage_to_nmda_drive_jacobian(
    voltage_mV,
    *,
    number_of_nmda_sources,
    leak_conductance_nS,
    total_nmda_conductance_nS,
    leak_reversal_mV,
    excitatory_reversal_mV,
    magnesium_coefficient,
    magnesium_slope_per_mV,
):
    r"""Evaluate the requested signed Jacobian :math:`ds(V)/dV`."""
    voltage_mV = np.asarray(voltage_mV, dtype=float)
    e_l = float(leak_reversal_mV)
    e_e = float(excitatory_reversal_mV)
    if np.any(voltage_mV < e_l) or np.any(voltage_mV >= e_e):
        raise ValueError("the Jacobian requires E_L <= V < E_E")
    total_nmda_conductance_nS = float(total_nmda_conductance_nS)
    if total_nmda_conductance_nS <= 0.0:
        raise ValueError("total_nmda_conductance_nS must be greater than zero")

    a_exp = float(magnesium_coefficient) * np.exp(
        -float(magnesium_slope_per_mV) * voltage_mV
    )
    conductance_ratio = (
        int(number_of_nmda_sources)
        * float(leak_conductance_nS)
        / total_nmda_conductance_nS
    )
    distance_to_reversal = e_e - voltage_mV
    return conductance_ratio * (
        (e_e - e_l) * (1.0 + a_exp) / distance_to_reversal**2
        - float(magnesium_slope_per_mV)
        * a_exp
        * (voltage_mV - e_l)
        / distance_to_reversal
    )


def closed_form_voltage_density(
    voltage_mV,
    *,
    number_of_nmda_sources,
    leak_conductance_nS,
    total_nmda_conductance_nS,
    leak_reversal_mV,
    excitatory_reversal_mV,
    magnesium_coefficient,
    magnesium_slope_per_mV,
    s_0,
    sigma_squared,
):
    r"""Evaluate the boxed ``p_0(V)`` formula directly.

    ``sigma_squared`` is the :math:`\sigma^2` appearing in
    ``exp(-(s-s_0)^2 / sigma^2)``; it is twice the Gaussian variance under
    the conventional ``exp(-x^2 / (2 variance))`` notation.
    """
    voltage_mV = np.asarray(voltage_mV, dtype=float)
    e_l = float(leak_reversal_mV)
    e_e = float(excitatory_reversal_mV)
    sigma_squared = float(sigma_squared)
    total_nmda_conductance_nS = float(total_nmda_conductance_nS)
    if np.any(voltage_mV < e_l) or np.any(voltage_mV >= e_e):
        raise ValueError("the boxed density requires E_L <= V < E_E")
    if sigma_squared <= 0.0 or not np.isfinite(sigma_squared):
        raise ValueError("sigma_squared must be finite and greater than zero")
    if total_nmda_conductance_nS <= 0.0:
        raise ValueError("total_nmda_conductance_nS must be greater than zero")

    a_exp = float(magnesium_coefficient) * np.exp(
        -float(magnesium_slope_per_mV) * voltage_mV
    )
    conductance_ratio = (
        int(number_of_nmda_sources)
        * float(leak_conductance_nS)
        / total_nmda_conductance_nS
    )
    distance_to_reversal = e_e - voltage_mV
    inverse_map = voltage_nullcline_nmda_drive(
        voltage_mV,
        number_of_nmda_sources=number_of_nmda_sources,
        leak_conductance_nS=leak_conductance_nS,
        total_nmda_conductance_nS=total_nmda_conductance_nS,
        leak_reversal_mV=e_l,
        excitatory_reversal_mV=e_e,
        magnesium_coefficient=magnesium_coefficient,
        magnesium_slope_per_mV=magnesium_slope_per_mV,
    )
    gaussian_density = np.exp(
        -(inverse_map - float(s_0)) ** 2 / sigma_squared
    ) / np.sqrt(np.pi * sigma_squared)
    jacobian = voltage_to_nmda_drive_jacobian(
        voltage_mV,
        number_of_nmda_sources=number_of_nmda_sources,
        leak_conductance_nS=leak_conductance_nS,
        total_nmda_conductance_nS=total_nmda_conductance_nS,
        leak_reversal_mV=e_l,
        excitatory_reversal_mV=e_e,
        magnesium_coefficient=magnesium_coefficient,
        magnesium_slope_per_mV=magnesium_slope_per_mV,
    )
    return gaussian_density * jacobian


def compute_closed_form_density_from_comparison_parameters(
    experiment, *, number_of_points=VOLTAGE_POINTS,
    reversal_margin_mV=EXCITATORY_REVERSAL_MARGIN_MV
):
    """Use the exact parameter sources of the iteration-24 comparison."""
    e_l_mV = float(experiment.E_L / mV)
    e_e_mV = float(experiment.E_E / mV)
    voltage_mV = np.linspace(
        e_l_mV,
        e_e_mV - float(reversal_margin_mV),
        int(number_of_points),
    )
    noise_terms = stationary_density_terms(voltage_mV, experiment)
    parameters = {
        "number_of_nmda_sources": int(experiment.n_nmda),
        "leak_conductance_nS": float(experiment.g_L / nS),
        "total_nmda_conductance_nS": float(experiment.g_nmda_max / nS),
        "leak_reversal_mV": e_l_mV,
        "excitatory_reversal_mV": e_e_mV,
        "magnesium_coefficient": float(experiment.magnesium) / 3.57,
        "magnesium_slope_per_mV": MAGNESIUM_BLOCK_VOLTAGE_SLOPE_PER_MV,
        "s_0": noise_terms["s_0"],
        "sigma_squared": noise_terms["sigma_squared_ms"],
    }
    density_per_mV = closed_form_voltage_density(voltage_mV, **parameters)
    return {
        "voltage_mV": voltage_mV,
        "density_per_mV": density_per_mV,
        **parameters,
    }


def plot_closed_form_voltage_density(result, *, show_plot=True):
    """Plot the direct boxed expression and optionally show its GUI window."""
    figure, axis = plt.subplots(figsize=(9, 5.5))
    axis.plot(
        result["voltage_mV"],
        result["density_per_mV"],
        color="tab:purple",
        linewidth=2.2,
    )
    axis.set(
        xlabel="V [mV]",
        ylabel=r"$p_0(V)$ [mV$^{-1}$]",
        title=(
            r"Closed-form Gaussian change-of-variables density $p_0(V)$"
            "\n"
            rf"$s_0={result['s_0']:.4g}$, "
            rf"$\sigma^2={result['sigma_squared']:.4g}$"
        ),
    )
    axis.grid(alpha=0.25)
    figure.tight_layout()
    if show_plot:
        plt.show()
    return figure, axis


def compute_and_plot_default_closed_form_density(*, show_plot=True):
    """Use the same fitted APIC20 configuration as the comparison runnable."""
    experiment = AmpaNmdaExperimentConfig.from_fitted_apic20().with_property(
        r_e=25 * Hz,
        w_ampa=0 * nS,
    )
    result = compute_closed_form_density_from_comparison_parameters(experiment)
    figure, axis = plot_closed_form_voltage_density(result, show_plot=show_plot)
    return result, figure, axis


def plot_voltage_to_nmda_drive_jacobian(
    result, *, maximum_voltage_mV=JACOBIAN_PLOT_MAXIMUM_MV, show_plot=True
):
    """Clearly show the requested expression, its sign, and zero crossings."""
    full_voltage_mV = np.asarray(result["voltage_mV"], dtype=float)
    maximum_voltage_mV = float(maximum_voltage_mV)
    if not result["leak_reversal_mV"] < maximum_voltage_mV < result[
        "excitatory_reversal_mV"
    ]:
        raise ValueError("maximum_voltage_mV must lie between E_L and E_E")
    voltage_mV = np.append(
        full_voltage_mV[full_voltage_mV < maximum_voltage_mV],
        maximum_voltage_mV,
    )
    parameter_names = (
        "number_of_nmda_sources",
        "leak_conductance_nS",
        "total_nmda_conductance_nS",
        "leak_reversal_mV",
        "excitatory_reversal_mV",
        "magnesium_coefficient",
        "magnesium_slope_per_mV",
    )
    jacobian = voltage_to_nmda_drive_jacobian(
        voltage_mV, **{name: result[name] for name in parameter_names}
    )
    total_nmda_drive = voltage_nullcline_nmda_drive(
        voltage_mV, **{name: result[name] for name in parameter_names}
    )
    sign_changes = np.flatnonzero(jacobian[:-1] * jacobian[1:] < 0.0)
    zero_crossings_mV = []
    for index in sign_changes:
        v_left, v_right = voltage_mV[index : index + 2]
        j_left, j_right = jacobian[index : index + 2]
        zero_crossings_mV.append(
            float(v_left - j_left * (v_right - v_left) / (j_right - j_left))
        )

    figure, axes = plt.subplots(
        2, 1, figsize=(10, 10), sharex=True, height_ratios=(1.0, 1.0)
    )
    jacobian_axis, nullcline_axis = axes
    jacobian_axis.axhline(0.0, color="black", linewidth=1.1)
    jacobian_axis.plot(
        voltage_mV,
        jacobian,
        color="tab:blue",
        linewidth=2.4,
        label=r"signed Jacobian $ds/dV$",
    )
    jacobian_axis.fill_between(
        voltage_mV,
        jacobian,
        0.0,
        where=jacobian < 0.0,
        color="tab:red",
        alpha=0.28,
        label=r"negative: $ds/dV<0$",
    )
    for crossing in zero_crossings_mV:
        jacobian_axis.axvline(
            crossing, color="tab:red", linestyle="--", linewidth=1.2
        )
        jacobian_axis.annotate(
            f"{crossing:.3f} mV",
            xy=(crossing, 0.0),
            xytext=(6, 12),
            textcoords="offset points",
            rotation=90,
            va="bottom",
            fontsize=9,
        )
        nullcline_axis.axvline(
            crossing, color="tab:red", linestyle="--", linewidth=1.2
        )
    jacobian_axis.set(
        ylabel=r"$ds/dV$ [mV$^{-1}$]",
        title=(
            r"$\frac{N g_L}{\bar g_{\mathrm{NMDA}}}"
            r"\left[\frac{(E_E-E_L)(1+Ae^{-BV})}{(E_E-V)^2}"
            r"-\frac{BAe^{-BV}(V-E_L)}{E_E-V}\right]$"
        ),
    )
    jacobian_axis.grid(alpha=0.22)
    jacobian_axis.legend(loc="best")

    nullcline_axis.axhline(
        result["s_0"],
        color="black",
        linestyle=":",
        linewidth=1.3,
        label=rf"$s_0={result['s_0']:.3f}$ ($z=0$)",
    )
    nullcline_axis.plot(
        voltage_mV,
        total_nmda_drive,
        color="tab:green",
        linewidth=2.4,
        label=r"voltage nullcline: $dV/dt=0$",
    )
    nullcline_axis.scatter(
        zero_crossings_mV,
        np.interp(zero_crossings_mV, voltage_mV, total_nmda_drive),
        color="tab:red",
        zorder=3,
        label="folds",
    )
    nullcline_axis.set(
        xlabel="V [mV]",
        ylabel=r"total NMDA drive $s_0+z$",
        title=(
            r"Voltage nullcline $f(V)+zg(V)=0$:  "
            r"$s_0+z=\frac{N g_L}{\bar g_{\mathrm{NMDA}}}"
            r"\frac{(V-E_L)(1+Ae^{-BV})}{E_E-V}$"
        ),
    )
    nullcline_axis.set_xlim(result["leak_reversal_mV"], maximum_voltage_mV)
    nullcline_axis.grid(alpha=0.22)
    nullcline_axis.legend(loc="best")
    figure.tight_layout()
    if show_plot:
        plt.show()
    return {
        "voltage_mV": voltage_mV,
        "jacobian_per_mV": jacobian,
        "voltage_nullcline_s0_plus_z": total_nmda_drive,
        "zero_crossings_mV": zero_crossings_mV,
    }, figure, axes


def compute_and_plot_default_voltage_to_nmda_drive_jacobian(*, show_plot=True):
    """Plot the requested expression with the comparison's fitted numbers."""
    experiment = AmpaNmdaExperimentConfig.from_fitted_apic20().with_property(
        r_e=25 * Hz,
        w_ampa=0 * nS,
    )
    result = compute_closed_form_density_from_comparison_parameters(experiment)
    return plot_voltage_to_nmda_drive_jacobian(result, show_plot=show_plot)


class PlotClosedFormVoltageDensityRunnables(unittest.TestCase):
    """Manual runnable: use the test play button to display the plot."""

    def test_compute_and_show_closed_form_voltage_density(self):
        result, _, _ = compute_and_plot_default_closed_form_density(
            show_plot=True
        )
        self.assertTrue(np.all(np.isfinite(result["density_per_mV"])))
        self.assertGreater(float(np.max(np.abs(result["density_per_mV"]))), 0.0)

    def test_compute_and_show_voltage_to_nmda_drive_jacobian(self):
        result, _, _ = compute_and_plot_default_voltage_to_nmda_drive_jacobian(
            show_plot=True
        )
        self.assertTrue(np.all(np.isfinite(result["jacobian_per_mV"])))
        self.assertTrue(
            np.all(np.isfinite(result["voltage_nullcline_s0_plus_z"]))
        )
        self.assertEqual(2, len(result["zero_crossings_mV"]))
        self.assertEqual(JACOBIAN_PLOT_MAXIMUM_MV, result["voltage_mV"][-1])


if __name__ == "__main__":
    unittest.main()
