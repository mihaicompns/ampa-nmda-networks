"""Bifurcation diagram for the dimensionless total NMDA activation gamma."""

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from CompartmentCurveColors import bistability_region_style
from CompartmentCurveColors import gamma_bifurcation_style
from scipy.optimize import brentq


@dataclass(frozen=True)
class ModelParameters:
    A: float = 0.25
    B_per_mV: float = 0.08
    E_L_mV: float = -70.0
    E_E_mV: float = 0.0
    tau_m_ms: float = 1.0 / 0.23208683164176994
    n_nmda: int = 10
    r_e_per_ms: float = 28.0 / 1000.0
    w_nmda: float = 1.0
    tau_nmda_rise_ms: float = 2.0410914401846654
    tau_nmda_decay_ms: float = 50.0
    alpha_nmda_per_ms: float = 0.46920177087184145
    g_L_nS: float = 3.055562695206912
    g_nmda_max_nS: float = 13.927782392735084


@dataclass(frozen=True)
class BifurcationPoint:
    gamma: float
    voltage_mV: float


DEFAULT_PARAMETERS = ModelParameters()
OUTPUT_PATH = Path(__file__).resolve().parent / "gamma_bifurcation_diagram.png"
LABEL_FONT_SIZE = 13
TICK_FONT_SIZE = 12
LEGEND_FONT_SIZE = 11


def gamma_at_equilibrium(voltage_mV, parameters=DEFAULT_PARAMETERS):
    r"""Return gamma on the equilibrium curve.

    This is algebraically identical to the expression in terms of
    ``y = B(E_L - V)``:

        gamma = -y/[B(E_E-E_L)+y] * [1 + A exp(y-B E_L)].
    """
    voltage_mV = np.asarray(voltage_mV, dtype=float)
    p = parameters
    if np.any(voltage_mV < p.E_L_mV) or np.any(voltage_mV >= p.E_E_mV):
        raise ValueError("equilibrium voltage must satisfy E_L <= V < E_E")
    return (
        (voltage_mV - p.E_L_mV)
        / (p.E_E_mV - voltage_mV)
        * (1.0 + p.A * np.exp(-p.B_per_mV * voltage_mV))
    )


def _gamma_log_derivative(voltage_mV, parameters):
    """Derivative of log(gamma), whose interior zeros are the folds."""
    p = parameters
    magnesium_term = p.A * np.exp(-p.B_per_mV * voltage_mV)
    return (
        1.0 / (voltage_mV - p.E_L_mV)
        + 1.0 / (p.E_E_mV - voltage_mV)
        - p.B_per_mV * magnesium_term / (1.0 + magnesium_term)
    )


def find_bifurcation_points(parameters=DEFAULT_PARAMETERS):
    """Return the two saddle-node points ordered by increasing gamma."""
    p = parameters
    epsilon = 1e-8
    grid = np.linspace(p.E_L_mV + epsilon, p.E_E_mV - epsilon, 2001)
    derivative = _gamma_log_derivative(grid, p)
    crossings = np.flatnonzero(derivative[:-1] * derivative[1:] < 0.0)
    if len(crossings) != 2:
        raise ValueError(f"expected two folds, found {len(crossings)}")
    voltages = [
        brentq(_gamma_log_derivative, grid[i], grid[i + 1], args=(p,))
        for i in crossings
    ]
    points = [
        BifurcationPoint(float(gamma_at_equilibrium(v, p)), float(v))
        for v in voltages
    ]
    return tuple(sorted(points, key=lambda point: point.gamma))


def voltage_drift(voltage_mV, gamma, parameters=DEFAULT_PARAMETERS):
    r"""Return the 1D voltage field ``dV/dt`` in mV/ms."""
    voltage_mV = np.asarray(voltage_mV, dtype=float)
    p = parameters
    magnesium_block = 1.0 / (
        1.0 + p.A * np.exp(-p.B_per_mV * voltage_mV)
    )
    scaled_drift_mV = (
        p.E_L_mV - voltage_mV
        + gamma * magnesium_block * (p.E_E_mV - voltage_mV)
    )
    return scaled_drift_mV / p.tau_m_ms


def find_voltage_equilibria(gamma, parameters=DEFAULT_PARAMETERS):
    """Return voltage roots and a Boolean stability mask for one ``gamma``."""
    p = parameters
    epsilon = 1e-8
    grid = np.linspace(p.E_L_mV, p.E_E_mV - epsilon, 5001)
    drift = voltage_drift(grid, gamma, p)
    crossings = np.flatnonzero(drift[:-1] * drift[1:] < 0.0)
    roots = np.asarray([
        brentq(voltage_drift, grid[i], grid[i + 1], args=(gamma, p))
        for i in crossings
    ])
    delta_mV = 1e-4
    slopes = (
        voltage_drift(roots + delta_mV, gamma, p)
        - voltage_drift(roots - delta_mV, gamma, p)
    ) / (2.0 * delta_mV)
    return roots, slopes < 0.0


def find_voltage_drift_extrema(gamma, parameters=DEFAULT_PARAMETERS):
    """Return the local-minimum and local-maximum voltages of the phase curve."""
    p = parameters

    def drift_derivative(voltage_mV):
        magnesium_block = 1.0 / (
            1.0 + p.A * np.exp(-p.B_per_mV * voltage_mV)
        )
        block_derivative = (
            p.B_per_mV * magnesium_block * (1.0 - magnesium_block)
        )
        return (
            -1.0
            + gamma
            * (
                block_derivative * (p.E_E_mV - voltage_mV)
                - magnesium_block
            )
        ) / p.tau_m_ms

    epsilon = 1e-8
    grid = np.linspace(p.E_L_mV + epsilon, p.E_E_mV - epsilon, 2001)
    derivative = drift_derivative(grid)
    crossings = np.flatnonzero(derivative[:-1] * derivative[1:] < 0.0)
    if len(crossings) != 2:
        raise ValueError(f"expected two voltage-drift extrema, found {len(crossings)}")
    return tuple(
        brentq(drift_derivative, grid[i], grid[i + 1]) for i in crossings
    )


def _plot_voltage_phase_line(axis, gamma, parameters):
    """Plot the 1D voltage vector field for a fixed interior ``gamma``."""
    p = parameters
    # Stop before the excitatory reversal potential: the large negative drift
    # there compresses the three bistable zero crossings visually.
    phase_voltage_max = p.E_E_mV - 10.0
    voltage = np.linspace(p.E_L_mV, phase_voltage_max, 2000)
    drift = voltage_drift(voltage, gamma, p)
    roots, stable = find_voltage_equilibria(gamma, p)

    axis.axhline(0.0, color="0.35", lw=1.0)
    axis.plot(voltage, drift, color="black", lw=2.2)
    for root, is_stable in zip(roots, stable):
        axis.scatter(
            root, 0.0, s=75, facecolor="black" if is_stable else "white",
            edgecolor="black", linewidth=1.7, zorder=4,
            label=("stable" if is_stable else "unstable") + " equilibrium",
        )

    equilibrium_label_offsets = {3: (15, 13)}
    for index, root in enumerate(roots, start=1):
        horizontal_offset, voltage_label_offset = equilibrium_label_offsets.get(
            index, (0, 13)
        )
        fp_horizontal_offset = -10 if index == 3 else 0
        axis.annotate(
            rf"$\mathrm{{FP}}{index}$",
            xy=(root, 0.0),
            xytext=(fp_horizontal_offset, -15),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=LABEL_FONT_SIZE,
            fontweight="bold",
            zorder=5,
        )
        axis.annotate(
            rf"$V_{index}$",
            xy=(root, 0.0),
            xytext=(horizontal_offset, voltage_label_offset),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=LABEL_FONT_SIZE,
            zorder=5,
        )

    # Identify the local minimum and maximum of the nullcline curve, then put
    # their voltage labels directly below the corresponding x-axis positions.
    extrema = find_voltage_drift_extrema(gamma, p)
    for index, extremum_voltage in enumerate(extrema, start=1):
        extremum_drift = voltage_drift(extremum_voltage, gamma, p)
        axis.scatter(
            extremum_voltage, extremum_drift, s=35, color="black", zorder=4
        )
        axis.plot(
            [extremum_voltage, extremum_voltage],
            [extremum_drift, 0.0],
            color="black",
            lw=1.0,
            ls=":",
            zorder=2,
        )
        axis.annotate(
            rf"$V_{{\mathrm{{Bif}},{index}}}$",
            xy=(extremum_voltage, 0.0),
            xytext=(0, 13),
            textcoords="offset points",
            ha="center",
            va="bottom",
            color="black",
            fontsize=LABEL_FONT_SIZE,
            annotation_clip=True,
        )

    boundaries = np.r_[p.E_L_mV, roots, phase_voltage_max]
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        midpoint = 0.5 * (left + right)
        direction = np.sign(voltage_drift(midpoint, gamma, p))
        half_length = min(2.4, 0.14 * (right - left))
        axis.annotate(
            "", xy=(midpoint + direction * half_length, 0.0),
            xytext=(midpoint - direction * half_length, 0.0),
            arrowprops=dict(
                arrowstyle="->,head_length=0.4,head_width=0.4",
                color="0.45",
                lw=2.2,
            ),
            zorder=3,
        )

    handles, labels = axis.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    axis.legend(
        unique.values(), unique.keys(), loc="best", fontsize=LEGEND_FONT_SIZE
    )
    axis.set_xlabel(r"membrane voltage $V$ [mV]")
    axis.set_ylabel(r"voltage change $\dot V$ [mV/ms]")
    axis.set_title(rf"1D phase line at $\gamma={gamma:.3f}$")
    axis.set_xlim(p.E_L_mV, phase_voltage_max)
    axis.set_ylim(-2.0, 2.0)
    return roots, stable


def _plot_bifurcation_phase_lines(axis, bifurcation_points, parameters):
    """Overlay both folds and the remaining simple equilibrium at each fold."""
    p = parameters
    phase_voltage_max = p.E_E_mV - 10.0
    voltage = np.linspace(p.E_L_mV, phase_voltage_max, 2000)
    axis.axhline(0.0, color="0.35", lw=1.0)
    for index, point in enumerate(bifurcation_points, start=1):
        drift = voltage_drift(voltage, point.gamma, p)
        axis.plot(
            voltage,
            drift,
            **gamma_bifurcation_style(index),
            lw=2.2,
            label=rf"$\gamma_{{\mathrm{{bif}},{index}}}={point.gamma:.2f}$",
        )
        # A saddle node is stable from its outer side and unstable from its
        # inward side.  Fill the outward-facing semicircle and leave the
        # inward-facing semicircle hollow: right at the upper-voltage fold,
        # left at the lower-voltage fold.
        outward_fill_style = "right" if index == 1 else "left"
        axis.plot(
            point.voltage_mV,
            0.0,
            marker="o",
            markersize=8,
            markeredgecolor="black",
            markeredgewidth=1.2,
            markerfacecolor="black",
            markerfacecoloralt="white",
            fillstyle=outward_fill_style,
            linestyle="None",
            label="_nolegend_",
            zorder=4,
        )
        voltage_bifurcation_index = 3 - index
        axis.annotate(
            rf"$V_{{\mathrm{{bif}},{voltage_bifurcation_index}}}$",
            (point.voltage_mV, 0.0),
            xytext=(0, 10 if index == 1 else -18),
            textcoords="offset points",
            ha="center",
            color="black",
            fontsize=LABEL_FONT_SIZE,
        )

        # At either saddle node, one stable equilibrium remains separate from
        # the coincident fold pair: V1 at gamma_bif,1 and V3 at gamma_bif,2.
        roots, stable = find_voltage_equilibria(point.gamma, p)
        simple_candidates = np.flatnonzero(
            np.abs(roots - point.voltage_mV) > 1e-3
        )
        if simple_candidates.size != 1:
            raise ValueError(
                "expected one simple equilibrium away from the bifurcation "
                f"at gamma={point.gamma:.8g}, found roots {roots}"
            )
        simple_index = int(simple_candidates[0])
        simple_voltage = float(roots[simple_index])
        simple_label_index = {1: 1, 2: 3}[index]
        axis.scatter(
            simple_voltage,
            0.0,
            s=55,
            facecolor="black" if stable[simple_index] else "white",
            edgecolor="black",
            linewidth=1.2,
            zorder=4,
        )
        axis.annotate(
            rf"$V_{simple_label_index}$",
            (simple_voltage, 0.0),
            xytext=(15, 13) if simple_label_index == 3 else (0, 10),
            textcoords="offset points",
            ha="center",
            color="black",
            fontsize=LABEL_FONT_SIZE,
        )
    axis.set_xlabel(r"membrane voltage $V$ [mV]")
    axis.set_ylabel(r"voltage change $\dot V$ [mV/ms]")
    axis.set_title("NMDA nullcline at the two bifurcations")
    axis.set_xlim(p.E_L_mV, phase_voltage_max)
    axis.set_ylim(-2.0, 2.0)
    axis.legend(loc="best", fontsize=LEGEND_FONT_SIZE)


def gaussian_s_statistics(parameters=DEFAULT_PARAMETERS):
    """Return the analytical mean and standard deviation of aggregate s."""
    p = parameters
    s_0 = (
        p.n_nmda
        * p.r_e_per_ms
        * p.alpha_nmda_per_ms
        * p.w_nmda
        * p.tau_nmda_rise_ms
        * p.tau_nmda_decay_ms
    )
    variance = (
        p.n_nmda
        * p.r_e_per_ms
        * p.alpha_nmda_per_ms**2
        * p.w_nmda**2
        * p.tau_nmda_rise_ms**2
        * p.tau_nmda_decay_ms**2
        / (2.0 * (p.tau_nmda_decay_ms + p.tau_nmda_rise_ms))
    )
    return float(s_0), float(np.sqrt(variance))


def _normal_density(values, mean, sigma):
    return np.exp(-0.5 * ((values - mean) / sigma) ** 2) / (
        np.sqrt(2.0 * np.pi) * sigma
    )


def _plot_gamma_distribution_regimes(axis, bifurcation_points, parameters):
    """Plot the analytical Gaussian gamma density across all regimes."""
    p = parameters
    s_0, sigma_s = gaussian_s_statistics(p)
    gamma_per_s = p.g_nmda_max_nS / (p.n_nmda * p.g_L_nS)
    analytical_gamma_mean = gamma_per_s * s_0
    analytical_gamma_sigma = gamma_per_s * sigma_s
    gamma_bifurcation_1, gamma_bifurcation_2 = sorted(
        point.gamma for point in bifurcation_points
    )
    lower = 0.0
    upper = analytical_gamma_mean + 4.5 * analytical_gamma_sigma
    gamma_values = np.linspace(lower, upper, 2000)

    axis.axvspan(
        lower, gamma_bifurcation_1, color="tab:blue", alpha=0.08,
        label="monostable Down",
    )
    axis.axvspan(
        gamma_bifurcation_1, gamma_bifurcation_2, **bistability_region_style(),
        label="bistable",
    )
    axis.axvspan(
        gamma_bifurcation_2, upper, color="tab:orange", alpha=0.08,
        label="monostable Up",
    )
    axis.plot(
        gamma_values,
        _normal_density(
            gamma_values, analytical_gamma_mean, analytical_gamma_sigma
        ),
        color="tab:red",
        lw=2.4,
        label=(
            rf"Analytical Normal: $\gamma_0={analytical_gamma_mean:.2f}$, "
            rf"$\sigma_\gamma={analytical_gamma_sigma:.2f}$"
        ),
    )
    for index, value in enumerate(
        (gamma_bifurcation_1, gamma_bifurcation_2), start=1
    ):
        axis.axvline(
            value,
            **gamma_bifurcation_style(index),
            lw=1.8,
            label=rf"$\gamma_{{\mathrm{{bif}},{index}}}={value:.2f}$",
        )
    axis.set_ylim(bottom=0.0)
    axis.set_xlabel(r"dimensionless NMDA activation $\gamma$")
    axis.set_ylabel("probability density")
    axis.set_title(r"Analytical Normal $\gamma$ distribution and equilibrium regimes")
    axis.legend(loc="upper right", fontsize=LEGEND_FONT_SIZE)


def plot_gamma_bifurcation(
    output_path=OUTPUT_PATH, parameters=DEFAULT_PARAMETERS, show_plot=True,
    phase_gamma=None, return_figure=False,
):
    """Save the bifurcation branches and an interior 1D voltage phase line."""
    p = parameters
    bifurcation_1, bifurcation_2 = find_bifurcation_points(p)
    low_fold_voltage = bifurcation_2.voltage_mV
    high_fold_voltage = bifurcation_1.voltage_mV

    voltage = np.linspace(p.E_L_mV, p.E_E_mV - 0.75, 5000)
    gamma = gamma_at_equilibrium(voltage, p)
    low_branch = voltage <= low_fold_voltage
    middle_branch = (voltage >= low_fold_voltage) & (voltage <= high_fold_voltage)
    high_branch = voltage >= high_fold_voltage

    if phase_gamma is None:
        phase_gamma = 0.5 * (bifurcation_1.gamma + bifurcation_2.gamma)
    if not bifurcation_1.gamma < phase_gamma < bifurcation_2.gamma:
        raise ValueError("phase_gamma must lie strictly inside the bistable region")

    figure, axes = plt.subplots(2, 2, figsize=(14.5, 11.5))
    phase_axis = axes[0, 0]
    axis = axes[0, 1]
    bifurcation_phase_axis = axes[1, 0]
    s_distribution_axis = axes[1, 1]
    bifurcation_phase_axis.sharex(phase_axis)
    bifurcation_phase_axis.sharey(phase_axis)
    axis.axvspan(0.0, bifurcation_1.gamma, color="tab:blue", alpha=0.08,
                 label="monostable Down region")
    axis.axvspan(bifurcation_1.gamma, bifurcation_2.gamma,
                 **bistability_region_style(), label="bistable region")
    axis.axvspan(bifurcation_2.gamma, 10.5, color="tab:orange", alpha=0.08,
                 label="monostable Up region")
    axis.plot(gamma[low_branch], voltage[low_branch], color="tab:blue", lw=2.5,
              label="stable Down equilibrium")
    axis.plot(gamma[middle_branch], voltage[middle_branch], color="black", lw=2.2,
              ls="-.", label="unstable equilibrium")
    axis.plot(gamma[high_branch], voltage[high_branch], color="tab:orange", lw=2.5,
              label="stable Up equilibrium")
    for index, point in enumerate((bifurcation_1, bifurcation_2), start=1):
        axis.scatter(point.gamma, point.voltage_mV, s=55, color="black", zorder=4)
        axis.axvline(point.gamma, color="0.35", lw=1.0, ls=":")
        offset = (8, 10) if index == 1 else (8, -30)
        voltage_bifurcation_index = 3 - index
        axis.annotate(
            rf"$\gamma_{{\mathrm{{bif}},{index}}}={point.gamma:.2f}$"
            + "\n"
            + rf"$V_{{\mathrm{{bif}},{voltage_bifurcation_index}}}={point.voltage_mV:.2f}\,\mathrm{{mV}}$",
            (point.gamma, point.voltage_mV),
            xytext=offset,
            textcoords="offset points",
            fontsize=LABEL_FONT_SIZE,
        )

    axis.set_xlim(0.0, 10.5)
    axis.set_ylim(p.E_L_mV, -5.0)
    axis.set_xlabel(r"dimensionless NMDA activation $\gamma$")
    axis.set_ylabel(r"equilibrium voltage $V$ [mV]")
    axis.set_title("NMDA equilibrium bifurcation diagram")
    axis.legend(loc="lower right", fontsize=LEGEND_FONT_SIZE)
    _plot_voltage_phase_line(phase_axis, phase_gamma, p)
    _plot_bifurcation_phase_lines(
        bifurcation_phase_axis,
        (bifurcation_1, bifurcation_2),
        p,
    )
    s_distribution_axis.sharex(axis)
    _plot_gamma_distribution_regimes(
        s_distribution_axis,
        (bifurcation_1, bifurcation_2),
        p,
    )
    for plot_axis in axes.flat:
        plot_axis.xaxis.label.set_size(LABEL_FONT_SIZE)
        plot_axis.yaxis.label.set_size(LABEL_FONT_SIZE)
        plot_axis.tick_params(axis="both", labelsize=TICK_FONT_SIZE)
    axis.set_xlim(0.0, 10.5)
    figure.tight_layout()

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_path, dpi=240, bbox_inches="tight")
    if show_plot:
        plt.show()
    else:
        plt.close(figure)
    if return_figure:
        return figure, axes, phase_gamma
    return output_path, (bifurcation_1, bifurcation_2)


if __name__ == "__main__":
    saved_path, points = plot_gamma_bifurcation()
    print(f"Saved {saved_path}")
    for index, point in enumerate(points, start=1):
        print(
            f"gamma_bif,{index} = {point.gamma:.10f}, "
            f"V_bif,{index} = {point.voltage_mV:.10f} mV"
        )
