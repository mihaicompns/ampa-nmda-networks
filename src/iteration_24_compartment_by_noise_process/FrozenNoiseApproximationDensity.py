"""Piecewise closed-form voltage density for Gaussian filtered NMDA drive.

All model constants remain Brian2 quantities.  Conversion to dimensionless
NumPy values is limited to calls into SciPy and Matplotlib.
"""

import unittest
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from brian2 import Hz, ms, mV, nS
from scipy.optimize import brentq
from scipy.special import erfi

from iteration_21_nmda_spikes_under_ei_balance.SimulateNMDASpikesUnderEIBalanceScripts import (
    AmpaNmdaExperimentConfig,
    simulate_ampa_nmda_single_compartment_ensemble,
)
from iteration_21_nmda_spikes_under_ei_balance.SimulateSummedNMDASpikesUnderEIBalanceScripts import (
    plot_stationary_voltage_and_s_distributions,
)


MAGNESIUM_DIVISOR = 3.57
MAGNESIUM_VOLTAGE_SLOPE = 0.08 / mV
DEFAULT_RATES = np.arange(20, 50, 1) * Hz
OUTPUT_PATH = Path(__file__).resolve().parent / "piecewise_closed_form_voltage_density.png"
PER_RATE_OUTPUT_DIR = (
    Path(__file__).resolve().parent / "piecewise_closed_form_voltage_density_by_rate"
)
FROZEN_NOISE_COMPARISON_OUTPUT_DIR = (
    Path(__file__).resolve().parent
    / "brian2_piecewise_density_comparison"
    / "stationary_distributions_with_frozen_noise"
)


def gaussian_nmda_statistics(experiment):
    """Return the requested ``s_0`` and ``sigma_s^2`` as unit-checked values."""
    n = experiment.n_nmda
    rate = experiment.r_e
    alpha = experiment.alpha_nmda
    weight = experiment.w_nmda
    tau_r = experiment.tau_nmda_rise
    tau_d = experiment.tau_nmda_decay
    if tau_r < 0 * tau_d:
        raise ValueError("tau_nmda_rise must be nonnegative")
    if tau_r == 0 * tau_d:
        s_0 = n * rate * weight * tau_d
        sigma_squared = n * rate * weight**2 * tau_d / 2
        return s_0, sigma_squared
    s_0 = n * rate * alpha * weight * tau_r * tau_d
    sigma_squared = (
        n * rate * alpha**2 * weight**2 * tau_r**2 * tau_d**2
        / (2 * (tau_d + tau_r))
    )
    return s_0, sigma_squared


def equilibrium_noise_coordinate(voltage, experiment):
    r"""Return the centered fluctuation coordinate :math:`z_{eq}=s_{eq}-s_0`.

    Current balance determines the absolute NMDA state ``s_eq(V)``.  The
    Gaussian and first-passage weights use ``z = s - s_0``, so the mean must
    be subtracted from that absolute state.
    """
    if np.any(voltage < experiment.E_L) or np.any(voltage >= experiment.E_E):
        raise ValueError("voltage must satisfy E_L <= V < E_E")
    a_exp = experiment.magnesium / MAGNESIUM_DIVISOR * np.exp(
        -MAGNESIUM_VOLTAGE_SLOPE * voltage
    )
    s_0, _ = gaussian_nmda_statistics(experiment)
    return (
        experiment.n_nmda
        * experiment.g_L
        / experiment.g_nmda_max
        * (voltage - experiment.E_L)
        / (experiment.E_E - voltage)
        * (1 + a_exp)
        - s_0
    )


def equilibrium_noise_coordinate_derivative(voltage, experiment):
    r"""Evaluate the analytic derivative :math:`dz_{eq}/dV`."""
    if np.any(voltage < experiment.E_L) or np.any(voltage >= experiment.E_E):
        raise ValueError("voltage must satisfy E_L <= V < E_E")
    a_exp = experiment.magnesium / MAGNESIUM_DIVISOR * np.exp(
        -MAGNESIUM_VOLTAGE_SLOPE * voltage
    )
    return experiment.n_nmda * experiment.g_L / experiment.g_nmda_max * (
        (experiment.E_E - experiment.E_L)
        * (1 + a_exp)
        / (experiment.E_E - voltage) ** 2
        - MAGNESIUM_VOLTAGE_SLOPE
        * a_exp
        * (voltage - experiment.E_L)
        / (experiment.E_E - voltage)
    )


def gaussian_noise_density(z, sigma_squared):
    """Centered Gaussian density ``p_s(z)`` from the requested final formula."""
    return np.exp(-(z**2) / (2 * sigma_squared)) / np.sqrt(
        2 * np.pi * sigma_squared
    )


def _roots_from_grid(function, lower, upper, *, points=4001):
    grid = np.linspace(float(lower / mV), float(upper / mV), points) * mV
    values = np.asarray(function(grid), dtype=float)
    indices = np.flatnonzero(values[:-1] * values[1:] < 0)
    return tuple(
        brentq(
            lambda voltage_mV: float(function(voltage_mV * mV)),
            float(grid[index] / mV),
            float(grid[index + 1] / mV),
        )
        * mV
        for index in indices
    )


@dataclass(frozen=True)
class PiecewiseDensityParameters:
    sigma_s: object
    z_bifurcation_1: float
    z_bifurcation_2: float
    voltage_bifurcation_1: object
    voltage_bifurcation_2: object
    u_1_at_z_bifurcation_1: object
    u_3_at_z_bifurcation_2: object

    @property
    def _erfi_denominator(self):
        scale = np.sqrt(2) * float(self.sigma_s)
        return erfi(self.z_bifurcation_2 / scale) - erfi(
            self.z_bifurcation_1 / scale
        )

    def w_plus(self, z):
        scale = np.sqrt(2) * float(self.sigma_s)
        return (erfi(np.asarray(z) / scale) - erfi(self.z_bifurcation_1 / scale)) / self._erfi_denominator

    def w_minus(self, z):
        scale = np.sqrt(2) * float(self.sigma_s)
        return (erfi(self.z_bifurcation_2 / scale) - erfi(np.asarray(z) / scale)) / self._erfi_denominator


def build_piecewise_density_parameters(experiment):
    """Find folds and the two outer-branch roots needed by the five pieces."""
    epsilon = 1e-7 * mV
    folds = _roots_from_grid(
        lambda voltage: equilibrium_noise_coordinate_derivative(voltage, experiment) * mV,
        experiment.E_L + epsilon,
        experiment.E_E - epsilon,
    )
    if len(folds) != 2:
        raise ValueError(f"expected two voltage folds, found {len(folds)}")
    voltage_bifurcation_1, voltage_bifurcation_2 = folds
    fold_coordinates = sorted(
        float(equilibrium_noise_coordinate(voltage, experiment)) for voltage in folds
    )
    z_bifurcation_1, z_bifurcation_2 = fold_coordinates

    u_1 = brentq(
        lambda voltage_mV: float(
            equilibrium_noise_coordinate(voltage_mV * mV, experiment)
            - z_bifurcation_1
        ),
        float(experiment.E_L / mV),
        float(voltage_bifurcation_1 / mV) - 1e-9,
    ) * mV
    u_3 = brentq(
        lambda voltage_mV: float(
            equilibrium_noise_coordinate(voltage_mV * mV, experiment)
            - z_bifurcation_2
        ),
        float(voltage_bifurcation_2 / mV) + 1e-9,
        float((experiment.E_E - epsilon) / mV),
    ) * mV
    _, sigma_squared = gaussian_nmda_statistics(experiment)
    return PiecewiseDensityParameters(
        sigma_s=np.sqrt(sigma_squared),
        z_bifurcation_1=z_bifurcation_1,
        z_bifurcation_2=z_bifurcation_2,
        voltage_bifurcation_1=voltage_bifurcation_1,
        voltage_bifurcation_2=voltage_bifurcation_2,
        u_1_at_z_bifurcation_1=u_1,
        u_3_at_z_bifurcation_2=u_3,
    )


def compute_piecewise_voltage_density(experiment, *, number_of_points=100001):
    """Evaluate all five pieces on ``E_L <= V < E_E``."""
    parameters = build_piecewise_density_parameters(experiment)
    voltage = np.linspace(
        float(experiment.E_L / mV),
        float((experiment.E_E - 0.01 * mV) / mV),
        number_of_points,
    ) * mV
    z = equilibrium_noise_coordinate(voltage, experiment)
    s_0, sigma_squared = gaussian_nmda_statistics(experiment)
    base_density = gaussian_noise_density(z, sigma_squared) * equilibrium_noise_coordinate_derivative(voltage, experiment)
    multiplier = np.zeros(number_of_points)
    multiplier[voltage < parameters.u_1_at_z_bifurcation_1] = 1.0
    lower_transition = (voltage >= parameters.u_1_at_z_bifurcation_1) & (
        voltage < parameters.voltage_bifurcation_1
    )
    multiplier[lower_transition] = parameters.w_minus(z[lower_transition])
    upper_transition = (voltage > parameters.voltage_bifurcation_2) & (
        voltage <= parameters.u_3_at_z_bifurcation_2
    )
    multiplier[upper_transition] = parameters.w_plus(z[upper_transition])
    multiplier[voltage > parameters.u_3_at_z_bifurcation_2] = 1.0
    density = base_density * multiplier
    return {
        "rate": experiment.r_e,
        "voltage": voltage,
        "density": density,
        "parameters": parameters,
        "s_0": s_0,
        "sigma_squared": sigma_squared,
    }


def plot_rate_scan(results, *, show_plots=True, output_path=OUTPUT_PATH):
    """Plot densities for every input rate and save the figure."""
    figure, axis = plt.subplots(figsize=(10, 6.5))
    colors = plt.cm.viridis(np.linspace(0, 1, len(results)))
    for result, color in zip(results, colors):
        axis.plot(
            result["voltage"] / mV,
            result["density"] * mV,
            color=color,
            lw=1.5,
            label=rf"$r_e={float(result['rate'] / Hz):g}$ Hz",
        )
    axis.set(
        xlabel="V [mV]",
        ylabel=r"$p(V)$ [mV$^{-1}$]",
        title="Piecewise closed-form voltage density under Gaussian NMDA drive",
    )
    axis.legend(ncol=2, fontsize=8)
    figure.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    if show_plots:
        plt.show()
    return figure, axis, output_path


def plot_each_rate(
    results,
    *,
    show_plots=True,
    output_dir=PER_RATE_OUTPUT_DIR,
    output_paths=None,
):
    """Create, save, and optionally show a separate density plot per rate."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if output_paths is not None:
        output_paths = [Path(path) for path in output_paths]
        if len(output_paths) != len(results):
            raise ValueError("output_paths must contain one path per result")
    plotted = []
    for result_index, result in enumerate(results):
        rate_hz = float(result["rate"] / Hz)
        parameters = result["parameters"]
        figure, axis = plt.subplots(figsize=(9, 5.5))
        axis.plot(
            result["voltage"] / mV,
            result["density"] * mV,
            color="tab:purple",
            lw=2.0,
        )
        axis.axvspan(
            parameters.voltage_bifurcation_1 / mV,
            parameters.voltage_bifurcation_2 / mV,
            color="0.75",
            alpha=0.25,
            label=r"zero-density interval",
        )
        axis.set(
            xlabel="V [mV]",
            ylabel=r"$p(V)$ [mV$^{-1}$]",
            title=(
                rf"Stationary distribution of membrane voltage under" "\n" rf" frozen noise/switching curve approximation"
                "\n"
                rf"$r_e={rate_hz:g}$ Hz, $s_0=N r_e \alpha w_x \tau_r \tau_D"
                rf"={float(result['s_0']):.5g}$, "
                rf"$\sigma_s^2=\frac{{N r_e \alpha^2 w_x^2 \tau_r^2 "
                rf"\tau_D^2}}{{2(\tau_D+\tau_r)}}"
                rf"={float(result['sigma_squared']):.5g}$"
            ),
        )
        axis.legend()
        figure.tight_layout()
        output_path = (
            output_paths[result_index]
            if output_paths is not None
            else output_dir / f"piecewise_voltage_density_{rate_hz:g}_Hz.png"
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_path, dpi=220, bbox_inches="tight")
        if show_plots:
            plt.show()
        else:
            plt.close(figure)
        plotted.append((figure, axis, output_path))
    return plotted


def generate_piecewise_voltage_density_figure(
    rate_hz,
    output_path,
    *,
    tau_decay_ms=50.0,
    magnesium=0.8925,
    show_plots=False,
):
    """Generate one frozen-noise density figure with its zero-density zone."""
    result = compute_piecewise_voltage_density(
        AmpaNmdaExperimentConfig.from_fitted_apic20(
            r_e=float(rate_hz) * Hz
        ).with_property(
            w_ampa=0 * nS,
            tau_nmda_decay=float(tau_decay_ms) * ms,
            magnesium=float(magnesium),
        )
    )
    plotted = plot_each_rate(
        [result],
        show_plots=show_plots,
        output_dir=Path(output_path).parent,
        output_paths=[output_path],
    )[0]
    figure, axis, output_path = plotted
    return result, figure, axis, output_path


def generate_brian2_frozen_noise_comparison(
    rate_hz,
    output_path,
    *,
    include_s_distribution=True,
    show_plots=False,
    e_l_mV=-70.0,
    g_l_nS=3.055562695206912,
    tau_rise_ms=None,
    tau_decay_ms=50.0,
    magnesium=0.8925,
    n_models=1_000,
    simulation_time_ms=1_000.0,
    burn_in_ms=500.0,
    dt_ms=0.1,
):
    """Generate one Brian2/frozen-noise comparison at a fixed input rate."""
    overrides = {
        "n_models": int(n_models),
        "w_ampa": 0 * nS,
        "E_L": float(e_l_mV) * mV,
        "g_L": float(g_l_nS) * nS,
        "simulation_time": float(simulation_time_ms) * ms,
        "burn_in": float(burn_in_ms) * ms,
        "dt": float(dt_ms) * ms,
        "magnesium": float(magnesium),
    }
    if tau_rise_ms is not None:
        overrides["tau_nmda_rise"] = float(tau_rise_ms) * ms
    if tau_decay_ms is not None:
        overrides["tau_nmda_decay"] = float(tau_decay_ms) * ms
    experiment = AmpaNmdaExperimentConfig.from_fitted_apic20(
        r_e=float(rate_hz) * Hz
    ).with_property(**overrides)
    result = simulate_ampa_nmda_single_compartment_ensemble(experiment)
    frozen_noise = compute_piecewise_voltage_density(experiment)
    theory_voltage_mV = np.asarray(frozen_noise["voltage"] / mV, dtype=float)
    theory_density_per_mV = np.asarray(
        frozen_noise["density"] * mV, dtype=float
    )
    theory_density_per_mV /= np.trapezoid(
        theory_density_per_mV, theory_voltage_mV
    )
    saved_path, figure, axes = plot_stationary_voltage_and_s_distributions(
        result,
        output_path,
        include_s_distribution=include_s_distribution,
        rate_hz=float(rate_hz),
        voltage_density_overlay=(theory_voltage_mV, theory_density_per_mV),
        voltage_density_color="tab:purple",
        voltage_color="tab:green",
        s_color="tab:red",
        experiment=experiment,
        show_plots=show_plots,
    )
    return {
        "experiment": experiment,
        "result": result,
        "frozen_noise": frozen_noise,
        "output_path": saved_path,
        "figure": figure,
        "axes": axes,
    }


def compute_and_plot_rate_scan(
    *, rates=DEFAULT_RATES, show_plots=True, plot_individual_rates=True
):
    """Use iteration-21 fitted constants for the inclusive 20--35 Hz scan."""
    results = [
        compute_piecewise_voltage_density(
            AmpaNmdaExperimentConfig.from_fitted_apic20(r_e=rate)
        )
        for rate in rates
    ]
    figure, axis, output_path = plot_rate_scan(
        results, show_plots=show_plots
    )
    individual_plots = (
        plot_each_rate(results, show_plots=show_plots)
        if plot_individual_rates
        else []
    )
    return results, figure, axis, output_path, individual_plots


def compute_and_plot_brian2_frozen_noise_rate_scan(
    *,
    rates=np.arange(25.0, 36.0) * Hz,
    include_s_distribution=True,
    show_plots=True,
    output_dir=FROZEN_NOISE_COMPARISON_OUTPUT_DIR,
    e_l_mV=-70.0,
    g_l_nS=3.055562695206912,
    tau_rise_ms=None,
    n_models=1_000,
    simulation_time_ms=1_000.0,
    burn_in_ms=500.0,
    dt_ms=0.1,
):
    """Overlay piecewise frozen-noise theory on Brian2 distributions by rate."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    completed = []
    for rate in rates:
        rate_hz = float(rate / Hz)
        overrides = {
            "n_models": int(n_models),
            "w_ampa": 0 * nS,
            "E_L": float(e_l_mV) * mV,
            "g_L": float(g_l_nS) * nS,
            "simulation_time": float(simulation_time_ms) * ms,
            "burn_in": float(burn_in_ms) * ms,
            "dt": float(dt_ms) * ms,
        }
        if tau_rise_ms is not None:
            overrides["tau_nmda_rise"] = float(tau_rise_ms) * ms
        experiment = AmpaNmdaExperimentConfig.from_fitted_apic20(
            r_e=rate
        ).with_property(**overrides)
        result = simulate_ampa_nmda_single_compartment_ensemble(experiment)
        frozen_noise = compute_piecewise_voltage_density(experiment)
        theory_voltage_mV = np.asarray(frozen_noise["voltage"] / mV, dtype=float)
        theory_density_per_mV = np.asarray(
            frozen_noise["density"] * mV, dtype=float
        )
        theory_density_per_mV /= np.trapezoid(
            theory_density_per_mV, theory_voltage_mV
        )
        output_path, _, _ = plot_stationary_voltage_and_s_distributions(
            result,
            output_dir
            / f"stationary_distributions_with_frozen_noise_{rate_hz:g}_Hz.png",
            include_s_distribution=include_s_distribution,
            rate_hz=rate_hz,
            voltage_density_overlay=(theory_voltage_mV, theory_density_per_mV),
            voltage_density_color="tab:purple",
            voltage_color="tab:blue",
            s_color="tab:red",
            show_plots=show_plots,
        )
        completed.append({"rate_hz": rate_hz, "output_path": output_path})
    return completed


class PlotPiecewiseClosedFormVoltageDensityRunnables(unittest.TestCase):
    def test_compute_and_show_20_to_35_hz(self):
        results, _, _, _, individual_plots = compute_and_plot_rate_scan(
            show_plots=True
        )
        self.assertEqual(len(results), 16)
        self.assertEqual(len(individual_plots), 16)

    def test_screen_input_rates_nmda_only_stationary_distributions_with_frozen_noise(
        self,
        show_plots=True,
        include_s_distribution=True,
    ):
        """Compare Brian2 with frozen-noise theory for each displayed r_e."""
        rates = np.arange(25.0, 36.0) * Hz
        completed = compute_and_plot_brian2_frozen_noise_rate_scan(
            rates=rates,
            include_s_distribution=include_s_distribution,
            show_plots=show_plots,
        )
        self.assertEqual(
            [member["rate_hz"] for member in completed],
            [float(rate / Hz) for rate in rates],
        )
        for member in completed:
            self.assertTrue(member["output_path"].exists())
        return completed


if __name__ == "__main__":
    compute_and_plot_rate_scan(show_plots=True)
