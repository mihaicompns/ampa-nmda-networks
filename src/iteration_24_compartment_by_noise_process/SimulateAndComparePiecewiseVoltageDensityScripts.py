"""Brian2 versus piecewise-density implementation and IDE runnables.

This is deliberately one module: editable experiment constants, reusable
simulation/plotting functions, and PyCharm-runnable unittest methods stay in
sync instead of being split across implementation and runnable scripts.
"""

import unittest
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from brian2 import Hz, ms, mV, nS
from joblib import Parallel, delayed

from iteration_21_nmda_spikes_under_ei_balance.SimulateNMDASpikesUnderEIBalanceScripts import (
    AmpaNmdaExperimentConfig,
    plot_chosen_ampa_nmda_traces,
    simulate_ampa_nmda_single_compartment_ensemble,
)
from iteration_24_compartment_by_noise_process.PlotPiecewiseClosedFormVoltageDensity import (
    compute_piecewise_voltage_density,
    gaussian_nmda_statistics,
)


OUTPUT_DIR = Path(__file__).resolve().parent / "brian2_piecewise_density_comparison"


def inclusive_rate_scan(start_hz=25.0, stop_hz=35.0, step_hz=1.0):
    """Return an inclusive floating-point rate scan."""
    if step_hz <= 0:
        raise ValueError("step_hz must be positive")
    if stop_hz < start_hz:
        raise ValueError("stop_hz must not be smaller than start_hz")
    count = int(np.floor((stop_hz - start_hz) / step_hz + 1e-12)) + 1
    rates = start_hz + step_hz * np.arange(count, dtype=float)
    if rates[-1] < stop_hz - 1e-10:
        rates = np.append(rates, float(stop_hz))
    return rates


def build_experiment(
    *,
    rate_hz,
    e_l_mV,
    g_l_nS,
    tau_rise_ms=None,
    tau_decay_ms=None,
    n_models=1_000,
    simulation_time_ms=1_000.0,
    burn_in_ms=500.0,
    dt_ms=0.1,
):
    """Build the one config shared by Brian2 and the closed-form solution."""
    if g_l_nS <= 0:
        raise ValueError("g_l_nS must be positive")
    if tau_rise_ms is not None and tau_rise_ms < 0:
        raise ValueError("tau_rise_ms must be nonnegative")
    if tau_decay_ms is not None and tau_decay_ms <= 0:
        raise ValueError("tau_decay_ms must be positive")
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
    if tau_decay_ms is not None:
        overrides["tau_nmda_decay"] = float(tau_decay_ms) * ms
    return AmpaNmdaExperimentConfig.from_fitted_apic20(
        r_e=float(rate_hz) * Hz
    ).with_property(**overrides)


def prepare_voltage_density_overlay(result, experiment, *, number_of_points=100_001):
    """Return flattened simulation samples and normalized matching theory."""
    theoretical = compute_piecewise_voltage_density(
        experiment, number_of_points=number_of_points
    )
    voltage_mV = np.asarray(theoretical["voltage"] / mV, dtype=float)
    density_per_mV = np.asarray(theoretical["density"] * mV, dtype=float)
    normalization = float(np.trapezoid(density_per_mV, voltage_mV))
    if not np.isfinite(normalization) or normalization <= 0:
        raise ValueError("theoretical voltage density has no positive finite mass")
    s_0, sigma_squared = gaussian_nmda_statistics(experiment)
    return {
        "rate": experiment.r_e,
        "s_0": s_0,
        "sigma_squared": sigma_squared,
        "instantaneous_nmda_rise": experiment.tau_nmda_rise == 0 * ms,
        "tau_rise_ms": float(experiment.tau_nmda_rise / ms),
        "tau_decay_ms": float(experiment.tau_nmda_decay / ms),
        "n_nmda": int(experiment.n_nmda),
        "g_nmda_max_nS": float(experiment.g_nmda_max / nS),
        "mean_g_nmda_open_nS": float(
            experiment.g_nmda_max / experiment.n_nmda * s_0 / nS
        ),
        "simulation_voltage_mV": np.asarray(result["voltage_mV"]).ravel(),
        "theory_voltage_mV": voltage_mV,
        "theory_density_per_mV": density_per_mV / normalization,
    }


def plot_voltage_density_overlay(
    overlay, *, output_path, show_plots=True, histogram_bins=150
):
    """Overlay the Brian2 voltage histogram and piecewise density."""
    rate_hz = float(overlay["rate"] / Hz)
    figure, axis = plt.subplots(figsize=(10, 6.5))
    axis.hist(
        overlay["simulation_voltage_mV"], bins=histogram_bins, density=True,
        color="tab:blue", alpha=0.35, label="Brian2 empirical density",
    )
    axis.plot(
        overlay["theory_voltage_mV"], overlay["theory_density_per_mV"],
        color="tab:red", linewidth=2.2,
        label="Frozen Noise (switch curve approximation)",
    )
    axis.set(
        xlabel="V [mV]", ylabel=r"density [mV$^{-1}$]",
        title=(
            f"Brian2 vs Frozen Noise, r_e={rate_hz:g} Hz\n"
            f"tau_D={overlay['tau_decay_ms']:.5g} ms, "
            f"tau_r={overlay['tau_rise_ms']:.5g} ms, N={overlay['n_nmda']}"
        ),
    )
    axis.legend()
    figure.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    if show_plots:
        plt.show()
    else:
        plt.close(figure)
    return figure, axis, output_path


def run_simulation_and_comparison(
    *, rate_hz=30.0, e_l_mV=-70.0, g_l_nS=3.055562695206912,
    tau_rise_ms=None, tau_decay_ms=None, n_models=1_000,
    simulation_time_ms=1_000.0, burn_in_ms=500.0, dt_ms=0.1,
    show_plots=True, output_dir=OUTPUT_DIR,
):
    """Run Brian2 and closed form using the exact same experiment config."""
    experiment = build_experiment(
        rate_hz=rate_hz, e_l_mV=e_l_mV, g_l_nS=g_l_nS,
        tau_rise_ms=tau_rise_ms, tau_decay_ms=tau_decay_ms,
        n_models=n_models, simulation_time_ms=simulation_time_ms,
        burn_in_ms=burn_in_ms, dt_ms=dt_ms,
    )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Brian2 reads E_L and g_L from this config's simulation namespace.
    result = simulate_ampa_nmda_single_compartment_ensemble(experiment)
    suffix = (
        f"{float(rate_hz):g}_Hz_tau_r_{float(experiment.tau_nmda_rise/ms):g}_ms_"
        f"tau_D_{float(experiment.tau_nmda_decay/ms):g}_ms_"
        f"E_L_{float(experiment.E_L/mV):g}_mV_g_L_{float(experiment.g_L/nS):g}_nS"
    )
    usual_plot_path = plot_chosen_ampa_nmda_traces(
        result, output_path=output_dir / f"usual_plots_{suffix}.png",
        figure_title=(
            f"Brian2 AMPA--NMDA ensemble: r_e={float(rate_hz):g} Hz, "
            f"E_L={float(experiment.E_L/mV):g} mV, "
            f"g_L={float(experiment.g_L/nS):g} nS"
        ),
    )
    # Closed form receives the same object, including the configured E_L/g_L.
    overlay = prepare_voltage_density_overlay(result, experiment)
    _, _, comparison_path = plot_voltage_density_overlay(
        overlay, output_path=output_dir / f"voltage_density_overlay_{suffix}.png",
        show_plots=show_plots,
    )
    return {
        "experiment": experiment, "result": result, "overlay": overlay,
        "usual_plot_path": usual_plot_path, "comparison_path": comparison_path,
    }


def run_rate_scan(*, start_hz=25.0, stop_hz=35.0, step_hz=1.0, simulation_options):
    """Run and save one complete comparison at each rate, inclusively."""
    completed = []
    for rate_hz in inclusive_rate_scan(start_hz, stop_hz, step_hz):
        print(f"Running Brian2/theory comparison at r_e={rate_hz:g} Hz", flush=True)
        run = run_simulation_and_comparison(rate_hz=float(rate_hz), **simulation_options)
        completed.append({
            "rate_hz": float(rate_hz),
            "usual_plot_path": run["usual_plot_path"],
            "comparison_path": run["comparison_path"],
        })
        plt.close("all")
    return completed


# Edit these values before launching a runnable from the IDE.
SINGLE_RATE_HZ = 30.0
SCAN_START_HZ = 25.0
SCAN_STOP_HZ = 35.0
SCAN_STEP_HZ = 1.0

# None uses the fitted biexponential rise time.  Set to 0.0 for the
# instantaneous-rise model, or to another nonnegative value in milliseconds.
TAU_RISE_MS = None

# Shared leak parameters. The same values are passed to Brian2 and theory.
E_L_MV = -70.0
G_L_NS = 3.055562695206912

N_MODELS = 1_000
SIMULATION_TIME_MS = 1_000.0
BURN_IN_MS = 500.0
DT_MS = 0.1
SHOW_PLOTS = True
PARALLEL_WORKERS = 2
TAU_DECAY_SCAN_MS = (100, 150, 200, 250, 300, 350, 450, 500)


def simulation_options():
    return {
        "e_l_mV": E_L_MV,
        "g_l_nS": G_L_NS,
        "tau_rise_ms": TAU_RISE_MS,
        "n_models": N_MODELS,
        "simulation_time_ms": SIMULATION_TIME_MS,
        "burn_in_ms": BURN_IN_MS,
        "dt_ms": DT_MS,
        "show_plots": SHOW_PLOTS,
    }


def run_tau_decay_scan(tau_decay_ms):
    """Pickle-safe worker for one tau_D and the rates 5, 5.5, and 6 Hz."""
    return run_rate_scan(
        start_hz=5,
        stop_hz=6,
        step_hz=0.5,
        simulation_options={
            "e_l_mV": E_L_MV,
            "g_l_nS": G_L_NS,
            "tau_rise_ms": 0,
            "tau_decay_ms": tau_decay_ms,
            "n_models": N_MODELS,
            "simulation_time_ms": SIMULATION_TIME_MS,
            "burn_in_ms": BURN_IN_MS,
            "dt_ms": DT_MS,
            # Matplotlib GUI windows are not safe in loky child processes.
            "show_plots": True,
        },
    )


class SimulateAndComparePiecewiseVoltageDensityRunnables(unittest.TestCase):
    def test_one_input_rate(self):
        """Compare Brian2 and the closed-form density at one editable rate."""
        run = run_simulation_and_comparison(
            rate_hz=SINGLE_RATE_HZ,
            **simulation_options(),
        )

        self.assertTrue(run["usual_plot_path"].exists())
        self.assertTrue(run["comparison_path"].exists())

    def test_input_rate_scan(self):
        """Compare Brian2 and theory across the editable inclusive rate scan."""
        completed = run_rate_scan(
            start_hz=SCAN_START_HZ,
            stop_hz=SCAN_STOP_HZ,
            step_hz=SCAN_STEP_HZ,
            simulation_options=simulation_options(),
        )

        expected_rates = inclusive_rate_scan(
            SCAN_START_HZ, SCAN_STOP_HZ, SCAN_STEP_HZ
        )
        self.assertEqual(
            [member["rate_hz"] for member in completed],
            expected_rates.tolist(),
        )
        for member in completed:
            self.assertTrue(member["usual_plot_path"].exists())
            self.assertTrue(member["comparison_path"].exists())

    def test_input_rate_increasing_tau_decay(self):
        """Compare a short rate scan for each editable NMDA decay time."""
        scans = Parallel(n_jobs=PARALLEL_WORKERS, backend="loky")(
            delayed(run_tau_decay_scan)(tau_d)
            for tau_d in TAU_DECAY_SCAN_MS
        )

        self.assertEqual(len(scans), len(TAU_DECAY_SCAN_MS))
        for completed in scans:
            self.assertEqual(len(completed), 3)
            self.assertEqual(completed[0]["rate_hz"], 5.0)
            self.assertEqual(completed[-1]["rate_hz"], 6.0)
            for member in completed:
                self.assertTrue(member["usual_plot_path"].exists())
                self.assertTrue(member["comparison_path"].exists())


if __name__ == "__main__":
    unittest.main()
