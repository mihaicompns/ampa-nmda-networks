"""Bifurcation diagram for the dimensionless total NMDA activation gamma."""

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq


@dataclass(frozen=True)
class ModelParameters:
    A: float = 0.25
    B_per_mV: float = 0.08
    E_L_mV: float = -70.0
    E_E_mV: float = 0.0


@dataclass(frozen=True)
class BifurcationPoint:
    gamma: float
    voltage_mV: float


DEFAULT_PARAMETERS = ModelParameters()
OUTPUT_PATH = Path(__file__).resolve().parent / "gamma_bifurcation_diagram.png"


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


def plot_gamma_bifurcation(
    output_path=OUTPUT_PATH, parameters=DEFAULT_PARAMETERS, show_plot=True
):
    """Save the stable and unstable equilibrium branches versus gamma."""
    p = parameters
    bifurcation_1, bifurcation_2 = find_bifurcation_points(p)
    low_fold_voltage = bifurcation_2.voltage_mV
    high_fold_voltage = bifurcation_1.voltage_mV

    voltage = np.linspace(p.E_L_mV, p.E_E_mV - 0.75, 5000)
    gamma = gamma_at_equilibrium(voltage, p)
    low_branch = voltage <= low_fold_voltage
    middle_branch = (voltage >= low_fold_voltage) & (voltage <= high_fold_voltage)
    high_branch = voltage >= high_fold_voltage

    figure, axis = plt.subplots(figsize=(9.2, 6.4))
    axis.axvspan(
        bifurcation_1.gamma,
        bifurcation_2.gamma,
        color="tab:purple",
        alpha=0.09,
        label="bistable region",
    )
    axis.plot(gamma[low_branch], voltage[low_branch], color="tab:blue", lw=2.5,
              label="stable equilibrium")
    axis.plot(gamma[middle_branch], voltage[middle_branch], color="tab:red", lw=2.2,
              ls="--", label="unstable equilibrium")
    axis.plot(gamma[high_branch], voltage[high_branch], color="tab:blue", lw=2.5)

    for index, point in enumerate((bifurcation_1, bifurcation_2), start=1):
        axis.scatter(point.gamma, point.voltage_mV, s=55, color="black", zorder=4)
        axis.axvline(point.gamma, color="0.35", lw=1.0, ls=":")
        offset = (8, 10) if index == 1 else (8, -30)
        axis.annotate(
            rf"$\gamma_{{\mathrm{{bif}},{index}}}={point.gamma:.4f}$"
            + "\n"
            + rf"$V_{{\mathrm{{bif}},{index}}}={point.voltage_mV:.2f}\,\mathrm{{mV}}$",
            (point.gamma, point.voltage_mV),
            xytext=offset,
            textcoords="offset points",
        )

    axis.set_xlim(0.0, 10.5)
    axis.set_ylim(p.E_L_mV, -5.0)
    axis.set_xlabel(r"dimensionless NMDA activation $\gamma$")
    axis.set_ylabel(r"equilibrium voltage $V^*$ [mV]")
    axis.set_title("NMDA equilibrium bifurcation diagram")
    axis.legend(loc="lower right")
    figure.tight_layout()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=240, bbox_inches="tight")
    if show_plot:
        plt.show()
    else:
        plt.close(figure)
    return output_path, (bifurcation_1, bifurcation_2)


if __name__ == "__main__":
    saved_path, points = plot_gamma_bifurcation()
    print(f"Saved {saved_path}")
    for index, point in enumerate(points, start=1):
        print(
            f"gamma_bif,{index} = {point.gamma:.10f}, "
            f"V_bif,{index} = {point.voltage_mV:.10f} mV"
        )
