"""Fixed, IDE-runnable entry points for Chapter 3 thesis figures.

Figure construction stays in the source analysis modules.  This file only
selects the thesis parameters and stable output filenames used by Overleaf.
"""

import unittest
from pathlib import Path

from iteration_21_nmda_spikes_under_ei_balance.SimulateSummedNMDASpikesUnderEIBalanceScripts import (
    generate_nmda_only_stationary_distribution,
)
from iteration_21_nmda_spikes_under_ei_balance.NMDABifurcationParameters import (
    NMDABifurcationParameters,
    POLSKY_MAGNESIUM_CONCENTRATION,
)
from iteration_21_nmda_spikes_under_ei_balance.SimulateNMDASpikesUnderEIBalanceScripts import (
    AmpaNmdaExperimentConfig,
)
from brian2 import Hz, ms, nS
from iteration_24_compartment_by_noise_process.FrozenNoiseApproximationDensity import (
    generate_brian2_frozen_noise_comparison,
    generate_piecewise_voltage_density_figure,
)
from iteration_24_compartment_by_noise_process.PlotGammaBifurcation import (
    plot_gamma_bifurcation,
)


THESIS_CHAPTER_3_DIR = Path(__file__).resolve().parent.parent / "thesis" / "chapter3"
NMDA_RATE_HZ = 28.0


class CreateImagesForThesis(unittest.TestCase):
    def test_generate_gamma_bifurcation_diagram(self):
        output_path, _ = plot_gamma_bifurcation(
            output_path=(
                THESIS_CHAPTER_3_DIR
                / "bifurcation_diagram_in_gamma_variable.png"
            ),
            show_plot=True,
        )
        self.assertTrue(output_path.exists())

    def test_generate_nmda_bifurcation_nullclines(self):
        experiment = AmpaNmdaExperimentConfig.from_fitted_apic20(
            r_e=NMDA_RATE_HZ * Hz
        ).with_property(
            w_ampa=0 * nS,
            tau_nmda_decay=50 * ms,
            magnesium=POLSKY_MAGNESIUM_CONCENTRATION,
        )
        output_path, _, _, _ = (
            NMDABifurcationParameters.plot_bifurcation_nullclines(
                experiment,
                THESIS_CHAPTER_3_DIR / "nmda_bifurcation_nullclines.png",
                show_plot=True,
            )
        )
        self.assertTrue(output_path.exists())

    def test_generate_nmda_bimodal_distribution_example(self):
        generated = generate_nmda_only_stationary_distribution(
            NMDA_RATE_HZ,
            THESIS_CHAPTER_3_DIR / "nmda_simulation.png",
            show_plots=True,
        )
        self.assertTrue(generated["output_path"].exists())

    def test_generate_switching_curve_stationary_probability_re_28_hz(self):
        _, _, _, output_path = generate_piecewise_voltage_density_figure(
            NMDA_RATE_HZ,
            THESIS_CHAPTER_3_DIR
            / "switching_curve_stationary_probability_re_28_Hz.png",
            show_plots=True,
        )
        self.assertTrue(output_path.exists())

    def test_generate_frozen_noise_comparison_to_brian2_simulation(self):
        generated = generate_brian2_frozen_noise_comparison(
            NMDA_RATE_HZ,
            THESIS_CHAPTER_3_DIR
            / "comparrison_frozen_noise_stationary_probability_to_brian2_simulation.png",
            show_plots=True,
        )
        self.assertTrue(generated["output_path"].exists())


if __name__ == "__main__":
    unittest.main()
