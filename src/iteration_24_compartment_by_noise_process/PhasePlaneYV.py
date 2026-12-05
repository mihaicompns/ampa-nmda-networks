import unittest
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from scipy.integrate import cumulative_trapezoid, solve_ivp
from scipy.interpolate import PchipInterpolator

plt.rcParams.update({'font.size': 14})

L, E, A, B = -70, 0, .25, .08
tau, tL = 50, 10


def sig(V): return 1 / (1 + A * np.exp(-B * V))


def req(V): return (V - L) / (-V * sig(V))


def br(V): return 1 - (V - L) * (B * (1 - sig(V)) + 1 / V)


def compute_phase_plane_coordinates(number_of_points=5000):
    """Build the coordinates and vector field used by the 2D phase portrait."""
    folds = [brentq(br, -65, -45), brentq(br, -45, -20)]
    rho = np.mean([req(voltage) for voltage in folds])
    roots = np.array([
        brentq(lambda voltage: req(voltage) - rho, left, right)
        for left, right in zip([L, *folds], [*folds, -1])
    ])
    voltage = np.linspace(-68, -17, number_of_points)
    y = cumulative_trapezoid(
        1 / (-voltage * sig(voltage)), voltage, initial=0
    )
    unshifted_voltage_to_y = PchipInterpolator(voltage, y)
    y -= unshifted_voltage_to_y(roots[1])
    voltage_to_y = PchipInterpolator(voltage, y)
    y_to_voltage = PchipInterpolator(y, voltage)
    time_scale_ratio = tau / tL

    def normalized_drift(value):
        return rho - req(value)

    def normalized_damping(value):
        return (1 / np.sqrt(time_scale_ratio)
                + np.sqrt(time_scale_ratio) * br(value))

    return {
        'rho': rho,
        'roots_mV': roots,
        'voltage_mV': voltage,
        'y': y,
        'voltage_to_y': voltage_to_y,
        'y_to_voltage': y_to_voltage,
        'normalized_drift': normalized_drift,
        'normalized_damping': normalized_damping,
    }


def compute_saddle_separatrix(
        *, backward_time=100.0, saddle_offset=1e-5, velocity_limit=3.0,
        max_step=0.02):
    r"""Trace both branches of the saddle's stable manifold backward in time.

    This integrates the exact plotted system
    ``dy/ds=v, dv/ds=h(V(y))-gamma(V(y))*v``.  The two initial conditions
    are displaced from the saddle along its forward-time stable eigenvector.
    """
    phase_plane = compute_phase_plane_coordinates()
    roots = phase_plane['roots_mV']
    voltage_to_y = phase_plane['voltage_to_y']
    y_to_voltage = phase_plane['y_to_voltage']
    normalized_drift = phase_plane['normalized_drift']
    normalized_damping = phase_plane['normalized_damping']
    y_min, y_max = phase_plane['y'][[0, -1]]
    saddle_voltage = roots[1]
    saddle_y = float(voltage_to_y(saddle_voltage))

    voltage_delta = 1e-4
    drift_delta = (
        normalized_drift(saddle_voltage + voltage_delta)
        - normalized_drift(saddle_voltage - voltage_delta)
    )
    y_delta = (
        voltage_to_y(saddle_voltage + voltage_delta)
        - voltage_to_y(saddle_voltage - voltage_delta)
    )
    drift_derivative = float(drift_delta / y_delta)
    jacobian = np.array([
        [0.0, 1.0],
        [drift_derivative, -normalized_damping(saddle_voltage)],
    ])
    eigenvalues, eigenvectors = np.linalg.eig(jacobian)
    stable_index = np.flatnonzero(eigenvalues.real < 0.0)
    if stable_index.size != 1:
        raise RuntimeError('The middle fixed point does not have one stable direction')
    stable_index = stable_index.item()
    stable_eigenvector = eigenvectors[:, stable_index].real
    stable_eigenvector /= np.linalg.norm(stable_eigenvector)

    def vector_field(_time, state):
        y_value, velocity = state
        voltage = float(y_to_voltage(np.clip(y_value, y_min, y_max)))
        return np.array([
            velocity,
            normalized_drift(voltage)
            - normalized_damping(voltage) * velocity,
        ])

    def boundary_event(_time, state):
        y_value, velocity = state
        return min(
            y_value - y_min, y_max - y_value,
            velocity_limit + velocity, velocity_limit - velocity,
        )

    boundary_event.terminal = True
    boundary_event.direction = 0
    saddle = np.array([saddle_y, 0.0])
    branches = []
    for sign in (-1.0, 1.0):
        initial_state = saddle + sign * saddle_offset * stable_eigenvector
        solution = solve_ivp(
            vector_field, (0.0, -backward_time), initial_state,
            events=boundary_event, max_step=max_step, rtol=1e-9, atol=1e-11,
        )
        if not solution.success:
            raise RuntimeError(solution.message)
        branches.append(solution.y.T)

    return {
        'branches': branches,
        'saddle': saddle,
        'stable_eigenvalue': float(eigenvalues[stable_index].real),
        'stable_eigenvector': stable_eigenvector,
        'jacobian': jacobian,
        'phase_plane': phase_plane,
    }


def create_nmda_phase_portrait(output_path='nmda_phase_portrait.png', *, show_plot=True):
    """Compute, save, and optionally display the deterministic NMDA phase portrait."""
    phase_plane = compute_phase_plane_coordinates()
    rho = phase_plane['rho']
    roots = phase_plane['roots_mV']
    V = phase_plane['voltage_mV']
    u = phase_plane['y']
    ui = phase_plane['voltage_to_y']
    inv = phase_plane['y_to_voltage']
    x = np.linspace(u[0], u[-1], 29)
    h = phase_plane['normalized_drift']
    gamma = phase_plane['normalized_damping']
    xx, ww = np.meshgrid(x, np.linspace(-3, 3, 19))
    vv = inv(xx)
    du = ww
    dw = h(vv) - gamma(vv) * ww
    speed = np.hypot(du, dw)
    du = np.divide(du, speed, out=np.zeros_like(du), where=speed > 0)
    dw = np.divide(dw, speed, out=np.zeros_like(dw), where=speed > 0)

    fig = plt.figure(figsize=(10.0, 7.2), layout='constrained')
    grid = fig.add_gridspec(
        2, 2, height_ratios=[1, 2], width_ratios=[.18, 1]
    )
    label_1d = fig.add_subplot(grid[0, 0])
    label_2d = fig.add_subplot(grid[1, 0])
    a = fig.add_subplot(grid[0, 1])
    b = fig.add_subplot(grid[1, 1], sharex=a)
    for label_axis, label in ((label_1d, '1D'), (label_2d, '2D')):
        label_axis.text(
            .5, .5, label, ha='center', va='center', fontsize=30,
            fontweight='bold', rotation=0,
        )
        label_axis.set_axis_off()
    fig.suptitle('Deterministic NMDA dynamics', fontsize=20, fontweight='bold')
    a.plot(u, h(V), color='#235789', lw=2.6)
    a.axhline(0, color='#657786', lw=.8)
    a.set_ylabel('Normalized drift\n' r'$h(y)$', rotation=90)
    b.quiver(xx, ww, du, dw, color='#9aabb8', angles='xy', scale_units='xy', scale=3.5,
             pivot='mid', width=.0024, headwidth=3.5, headlength=4)
    b.axhline(0, color='#657786', lw=1, label=r'$\dot y=0$')
    n = np.divide(h(V), gamma(V), out=np.full_like(V, np.nan), where=np.abs(gamma(V)) > .025)
    n[abs(n) > 3] = np.nan
    b.plot(u, n, '--', color='#7851a9', lw=1.6, label=r'$\dot v=0$')
    for root, color, name in zip(
            roots, ['#007b6c', '#bc4936', '#007b6c'], ['Down', 'Saddle', 'Up']):
        pos = ui(root)
        for ax in (a, b):
            ax.scatter(pos, 0, color=color, s=45, zorder=6, edgecolor='white', linewidth=.7)
        b.annotate(
            f'{name}\n{root:.1f} mV', (pos, 0), xytext=(0, 14), textcoords='offset points',
            ha='center', color=color, fontsize=11,
            bbox=dict(facecolor='white', edgecolor='none', alpha=.9, pad=2),
        )
    b.legend(loc='lower right', framealpha=.95)
    b.set(xlabel='Normalized coordinate\n'r'$y$', ylim=(-3, 3), xlim=(u[0], u[-1]))
    b.set_ylabel('Normalized velocity\n' r'$v$', rotation=90)
    sec = a.secondary_xaxis(
        'top',
        functions=(lambda value: inv(np.clip(value, x[0], x[-1])),
                   lambda value: ui(np.clip(value, V[0], V[-1]))),
    )
    sec.set_xticks([-65, -55, -45, -35, -25, -20])
    sec.set_xlabel('Membrane voltage V (mV)')
    for ax in (a, b):
        ax.spines[['top', 'right']].set_visible(False)

    output_path = Path(output_path)
    fig.savefig(output_path, dpi=175)
    print(rho, roots)
    if show_plot:
        plt.show()
    return rho, roots, fig, (a, b), output_path


def create_phase_portrait_with_separatrix(
        output_path='nmda_phase_portrait_with_separatrix.png', *, show_plot=True):
    """Overlay the numerically traced basin separatrix on the 2D phase plane."""
    rho, roots, figure, axes, output_path = create_nmda_phase_portrait(
        output_path=output_path, show_plot=False
    )
    separatrix = compute_saddle_separatrix()
    phase_axis = axes[1]
    for branch_index, branch in enumerate(separatrix['branches']):
        phase_axis.plot(
            branch[:, 0], branch[:, 1], color='#e07a1f', lw=2.8, zorder=5,
            label='Saddle stable manifold (separatrix)'
            if branch_index == 0 else None,
        )
    phase_axis.legend(loc='lower right', framealpha=.95)
    figure.savefig(output_path, dpi=175)
    if show_plot:
        plt.show()
    return separatrix, figure, axes, output_path


def compute_voltage_and_y_nullclines(number_of_points=5000):
    r"""Compute voltage drift, its matching Y-nullcline, and V-to-Y map.

    The lower integration limit is ``V_0=E_L``. The normalization is the
    same as in the phase portrait: ``Y/(N C_m/gbar_NMDA)`` and
    ``h/(N g_L/gbar_NMDA)``. For the voltage panel, ``z=0`` and ``s_0`` is
    chosen midway between the two fold values, inside the bistable regime.
    """
    if number_of_points < 2:
        raise ValueError('number_of_points must be at least 2')

    voltage = np.linspace(L, E - 1.0, number_of_points)
    magnesium_inverse = 1.0 + A * np.exp(-B * voltage)
    normalized_y = -cumulative_trapezoid(
        magnesium_inverse / (voltage - E), voltage, initial=0.0
    )
    folds = np.array([brentq(br, -65, -45), brentq(br, -45, -20)])
    normalized_s0 = np.mean([req(fold) for fold in folds])
    normalized_h = (
        normalized_s0 + (voltage - L) * magnesium_inverse / (voltage - E)
    )
    normalized_voltage_drift = (
        -(voltage - L) - normalized_s0 * sig(voltage) * (voltage - E)
    )
    voltage_roots = np.array([
        brentq(
            lambda value: -(value - L)
            - normalized_s0 * sig(value) * (value - E),
            left,
            right,
        )
        for left, right in zip([L, *folds], [*folds, E - 1.0])
    ])
    return {
        'voltage_mV': voltage,
        'normalized_y': normalized_y,
        'normalized_h': normalized_h,
        'normalized_s0': normalized_s0,
        'normalized_voltage_drift': normalized_voltage_drift,
        'voltage_roots_mV': voltage_roots,
    }


def create_voltage_and_y_nullclines(
        output_path='voltage_and_y_nullclines.png', *, show_plot=True):
    """Save voltage drift, h against V and Y, and the V-to-Y map."""
    result = compute_voltage_and_y_nullclines()
    voltage = result['voltage_mV']
    normalized_y = result['normalized_y']

    figure, axes = plt.subplots(4, 1, figsize=(9.0, 14.0), layout='constrained')
    figure.suptitle(
        r'NMDA nullclines and the $V\mapsto Y(V)$ transformation',
        fontsize=20,
        fontweight='bold',
    )

    axes[0].plot(
        voltage, result['normalized_voltage_drift'], color='black', lw=2.2
    )
    axes[0].axhline(0.0, color='#657786', lw=0.9)
    axes[0].scatter(
        result['voltage_roots_mV'], np.zeros(3), s=55, color='#d94343',
        edgecolor='black', linewidth=0.8, zorder=4,
    )
    axes[0].set(
        ylabel=r'$C_m\dot V/g_L$ [mV]',
        title=(r'Voltage drift at $z=0$: zeros are the $V$-nullcline '
               rf'($s_0/(Ng_L/\bar g_{{\rm NMDA}})={result["normalized_s0"]:.3f}$)'),
    )

    axes[1].sharex(axes[0])
    axes[1].plot(voltage, result['normalized_h'], color='#7851a9', lw=2.6)
    axes[1].axhline(0.0, color='#657786', lw=0.9)
    axes[1].scatter(
        result['voltage_roots_mV'], np.zeros(3), s=55, color='#d94343',
        edgecolor='black', linewidth=0.8, zorder=4,
    )
    axes[1].set(
        xlabel=r'$V$ [mV]',
        ylabel=r'$h(Y)/(Ng_L/\bar g_{\rm NMDA})$',
        title=(r'The same fixed points expressed as $h(Y(V))$ against $V$, with '
               rf'$s_0/(Ng_L/\bar g_{{\rm NMDA}})={result["normalized_s0"]:.3f}$'),
    )

    axes[2].plot(normalized_y, result['normalized_h'], color='#7851a9', lw=2.6)
    axes[2].axhline(0.0, color='#657786', lw=0.9)
    fixed_point_y = np.interp(
        result['voltage_roots_mV'], voltage, normalized_y
    )
    axes[2].scatter(
        fixed_point_y, np.zeros(3), s=55, color='#d94343',
        edgecolor='black', linewidth=0.8, zorder=4,
    )
    axes[2].set(
        xlabel=r'$Y/(NC_m/\bar g_{\rm NMDA})$',
        ylabel=r'$h(Y)/(Ng_L/\bar g_{\rm NMDA})$',
        title=r'Transformed nullcline $h(Y)$',
    )

    axes[3].plot(voltage, normalized_y, color='#007b6c', lw=2.6)
    axes[3].set(
        xlabel=r'$V$ [mV]',
        ylabel=r'$Y(V)/(NC_m/\bar g_{\rm NMDA})$',
        title=r'Coordinate transformation $V\mapsto Y(V)$, $V_0=E_L$',
    )

    for axis in axes:
        axis.spines[['top', 'right']].set_visible(False)

    output_path = Path(output_path)
    figure.savefig(output_path, dpi=175, bbox_inches='tight')
    if show_plot:
        plt.show()
    return result, figure, axes, output_path


class PhasePlaneYVRunnables(unittest.TestCase):
    """Manual PyCharm runnables for the deterministic NMDA phase plane."""

    def test_create_and_show_nmda_phase_portrait(self):
        rho, roots, _, _, output_path = create_nmda_phase_portrait(show_plot=True)
        self.assertTrue(output_path.is_file())
        self.assertGreater(output_path.stat().st_size, 0)
        self.assertTrue(np.isfinite(rho))
        self.assertEqual(3, len(roots))
        self.assertTrue(np.all(np.isfinite(roots)))

    def test_create_and_show_voltage_and_y_nullclines(self):
        result, _, _, output_path = create_voltage_and_y_nullclines(show_plot=True)
        self.assertTrue(output_path.is_file())
        self.assertGreater(output_path.stat().st_size, 0)
        self.assertTrue(np.all(np.isfinite(result['normalized_y'])))
        self.assertTrue(np.all(np.diff(result['normalized_y']) > 0.0))
        self.assertEqual(3, len(result['voltage_roots_mV']))
        self.assertTrue(np.all(np.diff(result['voltage_roots_mV']) > 0.0))
        np.testing.assert_allclose(
            np.interp(
                result['voltage_roots_mV'],
                result['voltage_mV'],
                result['normalized_h'],
            ),
            0.0,
            atol=2e-6,
        )
        np.testing.assert_allclose(
            -(result['voltage_roots_mV'] - L)
            - result['normalized_s0'] * sig(result['voltage_roots_mV'])
            * (result['voltage_roots_mV'] - E),
            0.0,
            atol=1e-10,
        )
        self.assertEqual(0.0, result['normalized_y'][0])

    def test_compute_and_show_saddle_separatrix(self):
        separatrix, _, _, output_path = create_phase_portrait_with_separatrix(
            show_plot=True
        )
        self.assertTrue(output_path.is_file())
        self.assertGreater(output_path.stat().st_size, 0)
        self.assertLess(separatrix['stable_eigenvalue'], 0.0)
        self.assertEqual(2, len(separatrix['branches']))
        for branch in separatrix['branches']:
            self.assertGreater(len(branch), 100)
            self.assertTrue(np.all(np.isfinite(branch)))
            self.assertGreater(
                np.linalg.norm(branch[-1] - separatrix['saddle']),
                np.linalg.norm(branch[0] - separatrix['saddle']),
            )
        np.testing.assert_allclose(
            separatrix['jacobian'] @ separatrix['stable_eigenvector'],
            separatrix['stable_eigenvalue']
            * separatrix['stable_eigenvector'],
            rtol=1e-10,
            atol=1e-12,
        )


if __name__ == '__main__':
    unittest.main()
