import unittest
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from brian2 import Hz, kHz, ms
from matplotlib.collections import PathCollection
from scipy.optimize import brentq
from scipy.integrate import cumulative_trapezoid, solve_ivp
from scipy.interpolate import PchipInterpolator

plt.rcParams.update({'font.size': 14})

L, E, A, B = -70, 0, .25, .08
tau, tL = 50, 10


def sig(V): return 1 / (1 + A * np.exp(-B * V))


def req(V): return (V - L) / (-V * sig(V))


def br(V): return 1 - (V - L) * (B * (1 - sig(V)) + 1 / V)


def _fixed_point_marker_style(index, color):
    """Return filled stable-node or hollow saddle marker styling."""
    if index == 1:
        return {
            'facecolors': 'none', 'edgecolors': color, 'linewidths': 2.0,
        }
    return {
        'facecolors': color, 'edgecolors': 'white', 'linewidths': .7,
    }


def compute_phase_plane_coordinates(
        number_of_points=5000, *, tau_d=tau, tau_r=tL,
        voltage_limits=(-68.0, -17.0),
        reference_tau_d=tau, reference_rho=None):
    """Build the fixed-input-rate phase plane, where ``s0`` scales with tau_D."""
    if tau_d <= 0.0 or tau_r <= 0.0:
        raise ValueError('tau_d and tau_r must be positive')
    if voltage_limits[0] >= voltage_limits[1] or voltage_limits[1] >= E:
        raise ValueError(
            'voltage_limits must increase and remain below the NMDA reversal potential'
        )
    folds = [brentq(br, -65, -45), brentq(br, -45, -20)]
    if reference_rho is None:
        reference_rho = np.mean([req(voltage) for voltage in folds])
    if reference_tau_d <= 0.0:
        raise ValueError('reference_tau_d must be positive')
    rho = float(reference_rho) * tau_d / reference_tau_d

    roots = []
    for left, right in zip([L, *folds], [*folds, -1.0]):
        f_left = req(left) - rho
        f_right = req(right) - rho
        if np.isclose(f_left, 0.0, atol=1e-12):
            roots.append(left)
        if f_left * f_right < 0.0:
            roots.append(brentq(lambda value: req(value) - rho, left, right))
    if np.isclose(req(-1.0) - rho, 0.0, atol=1e-12):
        roots.append(-1.0)
    roots = np.array(sorted(set(roots)))
    voltage = np.linspace(*voltage_limits, number_of_points)
    y = cumulative_trapezoid(
        1 / (-voltage * sig(voltage)), voltage, initial=0
    )
    unshifted_voltage_to_y = PchipInterpolator(voltage, y)
    y -= unshifted_voltage_to_y(roots[1] if len(roots) == 3 else roots[0])
    voltage_to_y = PchipInterpolator(voltage, y)
    y_to_voltage = PchipInterpolator(y, voltage)
    time_scale_ratio = tau_d / tau_r

    def normalized_drift(value):
        return rho - req(value)

    def normalized_damping(value):
        return (1 / np.sqrt(time_scale_ratio)
                + np.sqrt(time_scale_ratio) * br(value))

    return {
        'tau_d': float(tau_d),
        'tau_r': float(tau_r),
        'reference_tau_d': float(reference_tau_d),
        'reference_rho': float(reference_rho),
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
        *, tau_d=tau, tau_r=tL, phase_plane=None, backward_time=100.0,
        saddle_offset=1e-5, velocity_limit=3.0, max_step=0.02):
    r"""Trace both branches of the saddle's stable manifold backward in time.

    This integrates the exact plotted system
    ``dy/ds=v, dv/ds=h(V(y))-gamma(V(y))*v``.  The two initial conditions
    are displaced from the saddle along its forward-time stable eigenvector.

    Algorithm outline:

    - Locate the middle fixed point, which is the saddle in the bistable regime.
    - Evaluate the 2D system's Jacobian at the saddle.
    - Select and normalize the eigenvector associated with the negative
      (forward-time stable) eigenvalue.
    - Initialize one point on each side of the saddle along that eigenvector.
    - Integrate both points backward in time, turning the stable manifold into
      a repelling trajectory that traces the two separatrix branches.
    - Stop each branch when limits of integrations reached
    """
    if phase_plane is None:
        phase_plane = compute_phase_plane_coordinates(
            tau_d=tau_d, tau_r=tau_r
        )
    roots = phase_plane['roots_mV']
    if len(roots) != 3:
        return {
            'branches': [], 'saddle': None, 'stable_eigenvalue': None,
            'stable_eigenvector': None, 'jacobian': None,
            'phase_plane': phase_plane,
        }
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


def create_nmda_phase_portrait(
        output_path='nmda_phase_portrait.png', *, tau_d=tau, tau_r=tL,
        show_plot=True, reference_tau_d=tau,
        reference_rho=None):
    """Compute, save, and optionally display the deterministic NMDA phase portrait."""
    phase_plane = compute_phase_plane_coordinates(
        tau_d=tau_d, tau_r=tau_r,
        reference_tau_d=reference_tau_d, reference_rho=reference_rho,
    )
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
    for index, (root, color, name) in enumerate(zip(
            roots, ['#007b6c', '#bc4936', '#007b6c'],
            ['Down', 'Saddle', 'Up'])):
        pos = ui(root)
        for ax in (a, b):
            ax.scatter(
                pos, 0, s=45, zorder=6,
                **_fixed_point_marker_style(index, color),
            )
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


def _draw_nmda_2d_phase_plane(axis, result, *, show_legend=True):
    """Draw one precomputed deterministic NMDA phase plane."""
    y = result['y']
    voltage = result['voltage_mV']
    y_to_voltage = result['y_to_voltage']
    voltage_to_y = result['voltage_to_y']
    drift = result['normalized_drift']
    damping = result['normalized_damping']
    velocity_limits = result['velocity_limits']
    y_grid, velocity_grid = np.meshgrid(
        np.linspace(y[0], y[-1], 29), np.linspace(*velocity_limits, 25)
    )
    grid_voltage = y_to_voltage(y_grid)
    dy = velocity_grid
    d_velocity = drift(grid_voltage) - damping(grid_voltage) * velocity_grid
    speed = np.hypot(dy, d_velocity)
    arrow_dy = np.divide(dy, speed, out=np.zeros_like(dy), where=speed > 0.0)
    arrow_d_velocity = np.divide(
        d_velocity, speed, out=np.zeros_like(d_velocity), where=speed > 0.0
    )
    axis.quiver(
        y_grid, velocity_grid, arrow_dy, arrow_d_velocity,
        color='#9aabb8', angles='xy', scale_units='xy', scale=3.5,
        pivot='mid', width=.0024, headwidth=3.5, headlength=4,
    )
    axis.axhline(0.0, color='#657786', lw=1.0, label=r'$\dot y=0$')
    velocity_nullcline = np.divide(
        drift(voltage), damping(voltage),
        out=np.full_like(voltage, np.nan),
        where=np.abs(damping(voltage)) > .025,
    )
    velocity_nullcline[
        (velocity_nullcline < velocity_limits[0])
        | (velocity_nullcline > velocity_limits[1])
    ] = np.nan
    axis.plot(
        y, velocity_nullcline, '--', color='#7851a9', lw=1.8,
        label=r'$\dot v=0$',
    )
    for branch_index, branch in enumerate(result['separatrix']['branches']):
        axis.plot(
            branch[:, 0], branch[:, 1], ':', color='#e07a1f', lw=2.8,
            zorder=5, label='Separatrix' if branch_index == 0 else None,
        )
    for index, (root, color) in enumerate(zip(
            result['roots_mV'], ['#007b6c', '#bc4936', '#007b6c'])):
        axis.scatter(
            voltage_to_y(root), 0.0, s=48, zorder=6,
            **_fixed_point_marker_style(index, color),
        )
    axis.set(
        xlim=(y[0], y[-1]), ylim=velocity_limits,
        xlabel=r'Normalized coordinate $y$',
        ylabel=r'Normalized velocity $v$',
        title=rf'$\tau_D={result["tau_d"]:g}$',
    )
    axis.spines[['top', 'right']].set_visible(False)
    if show_legend:
        axis.legend(loc='lower right', framealpha=.95, fontsize=9)


def _draw_nmda_2d_voltage_phase_plane(axis, result, *, show_legend=True):
    """Draw one deterministic NMDA phase plane directly against voltage."""
    voltage = result['voltage_mV']
    drift = result['normalized_drift']
    damping = result['normalized_damping']
    velocity_limits = result['velocity_limits']
    voltage_grid, velocity_grid = np.meshgrid(
        np.linspace(voltage[0], voltage[-1], 29),
        np.linspace(*velocity_limits, 25),
    )

    # dy/dV = 1 / (-V sigma(V)), so dV/ds = -V sigma(V) dy/ds.
    d_voltage = -voltage_grid * sig(voltage_grid) * velocity_grid
    d_velocity = drift(voltage_grid) - damping(voltage_grid) * velocity_grid
    speed = np.hypot(d_voltage, d_velocity)
    arrow_d_voltage = np.divide(
        d_voltage, speed, out=np.zeros_like(d_voltage), where=speed > 0.0
    )
    arrow_d_velocity = np.divide(
        d_velocity, speed, out=np.zeros_like(d_velocity), where=speed > 0.0
    )
    axis.quiver(
        voltage_grid, velocity_grid, arrow_d_voltage, arrow_d_velocity,
        color='#9aabb8', angles='xy', scale_units='xy', scale=3.5,
        pivot='mid', width=.0024, headwidth=3.5, headlength=4,
    )
    axis.axhline(0.0, color='#657786', lw=1.0, label=r'$\dot V=0$')
    velocity_nullcline = np.divide(
        drift(voltage), damping(voltage),
        out=np.full_like(voltage, np.nan),
        where=np.abs(damping(voltage)) > .025,
    )
    velocity_nullcline[
        (velocity_nullcline < velocity_limits[0])
        | (velocity_nullcline > velocity_limits[1])
    ] = np.nan
    axis.plot(
        voltage, velocity_nullcline, '--', color='#7851a9', lw=1.8,
        label=r'$\dot v=0$',
    )
    for branch_index, branch in enumerate(result['separatrix']['branches']):
        axis.plot(
            result['y_to_voltage'](branch[:, 0]), branch[:, 1], ':',
            color='#e07a1f', lw=2.8, zorder=5,
            label='Separatrix' if branch_index == 0 else None,
        )
    for index, (root, color) in enumerate(zip(
            result['roots_mV'], ['#007b6c', '#bc4936', '#007b6c'])):
        axis.scatter(
            root, 0.0, s=48, zorder=6,
            **_fixed_point_marker_style(index, color),
        )
    axis.set(
        xlim=(voltage[0], voltage[-1]), ylim=velocity_limits,
        xlabel=r'Membrane voltage $V$ (mV)',
        ylabel=r'Normalized velocity $v$',
        title=rf'$\tau_D={result["tau_d"]:g}$',
    )
    axis.spines[['top', 'right']].set_visible(False)
    if show_legend:
        axis.legend(loc='lower right', framealpha=.95, fontsize=9)


def create_nmda_phase_portraits(
        tau_d_values=(0.2, 1.0, 10.0, 30.0),
        output_path='nmda_phase_portraits.png', *, tau_r=tL, show_plot=True,
        figure_title='Deterministic NMDA dynamics',
        voltage_limits=(-68.0, -17.0),
        velocity_limits=(-3.0, 3.0),
        reference_tau_d=tau, reference_rho=None):
    """Create a 2-by-2 comparison of deterministic NMDA dynamics by tau_D."""

    if velocity_limits[0] >= velocity_limits[1]:
        raise ValueError('velocity_limits must be strictly increasing')
    figure, axes_grid = plt.subplots(
        2, 2, figsize=(12.0, 9.0), sharex=True, sharey=True,
        layout='constrained',
    )
    figure.suptitle(figure_title, fontsize=20, fontweight='bold')
    results = []
    axes = list(axes_grid.flat)
    for index, (axis, tau_d) in enumerate(zip(axes, tau_d_values)):
        result = compute_phase_plane_coordinates(
            tau_d=tau_d, tau_r=tau_r, voltage_limits=voltage_limits,
            reference_tau_d=reference_tau_d,
            reference_rho=reference_rho,
        )
        result['velocity_limits'] = tuple(velocity_limits)
        result['separatrix'] = compute_saddle_separatrix(
            tau_d=tau_d, tau_r=tau_r, phase_plane=result,
            velocity_limit=max(abs(value) for value in velocity_limits),
        )
        results.append(result)
        _draw_nmda_2d_voltage_phase_plane(
            axis, result, show_legend=index == 0
        )
    output_path = Path(output_path)
    figure.savefig(output_path, dpi=175, bbox_inches='tight')
    if show_plot:
        plt.show()
    return results, figure, axes, output_path


def create_nmda_phase_portrais_additive_noise_transformation(
        tau_d_values=(0.2, 1.0, 10.0, 30.0),
        output_path='nmda_phase_portraits_additive_noise_transformation.png',
        *, tau_r=tL, show_plot=True,
        voltage_limits=(-68.0, -17.0), velocity_limits=(-3.0, 3.0),
        reference_tau_d=tau, reference_rho=None):
    r"""Plot the NMDA phase portraits after the additive-noise transform.

    In the module's normalized units (``E_E=E=0``), the transformation is

    ``y(V) = -integral[(1 + A exp(-B V')) / (V' - E_E)] dV'``

    and its deterministic drift is

    ``h(y(V)) = rho - (V-E_L)(1 + A exp(-B V)) / (E_E-V)``.

    ``compute_phase_plane_coordinates`` implements the integral, its monotone
    inverse ``V(y)``, and ``h``.  This named runnable exposes that transformed
    system explicitly and retains the tau_D-specific separatrices.

    The misspelling ``portrais`` is retained in the public name requested by
    the plotting workflow.  The correctly spelled alias below is equivalent.
    """
    if velocity_limits[0] >= velocity_limits[1]:
        raise ValueError('velocity_limits must be strictly increasing')
    figure, axes_grid = plt.subplots(
        2, 2, figsize=(12.0, 9.0), sharex=True, sharey=True,
        layout='constrained',
    )
    figure.suptitle(
        'NMDA dynamics in additive-noise coordinate $y$',
        fontsize=20, fontweight='bold',
    )
    results = []
    axes = list(axes_grid.flat)
    for index, (axis, tau_d) in enumerate(zip(axes, tau_d_values)):
        result = compute_phase_plane_coordinates(
            tau_d=tau_d, tau_r=tau_r, voltage_limits=voltage_limits,
            reference_tau_d=reference_tau_d,
            reference_rho=reference_rho,
        )
        result['velocity_limits'] = tuple(velocity_limits)
        result['separatrix'] = compute_saddle_separatrix(
            tau_d=tau_d, tau_r=tau_r, phase_plane=result,
            velocity_limit=max(abs(value) for value in velocity_limits),
        )
        results.append(result)
        _draw_nmda_2d_phase_plane(axis, result, show_legend=index == 0)
    output_path = Path(output_path)
    figure.savefig(output_path, dpi=175, bbox_inches='tight')
    if show_plot:
        plt.show()
    return results, figure, axes, output_path


def create_nmda_phase_portraits_additive_noise_transformation(
        tau_d_values=(0.2, 1.0, 10.0, 30.0),
        output_path='nmda_phase_portraits_additive_noise_transformation.png',
        *, tau_r=tL, show_plot=True, **kwargs):
    """Correctly spelled alias for the additive-noise phase portraits."""
    return create_nmda_phase_portrais_additive_noise_transformation(
        tau_d_values=tau_d_values,
        output_path=output_path,
        tau_r=tau_r,
        show_plot=show_plot,
        **kwargs,
    )


def compute_nmda_diffusion_phase_plane(
        tau_d, *, voltage_limits=(-100.0, -1.0), z_limits=(-20.0, 20.0),
        grid_shape=(29, 19), nullcline_points=1000,
        leak_rate=232.08683164176994 * Hz,
        nmda_rate=105.78918548771668 * Hz,
        n_inputs=10, r_e=25.0 * Hz, tau_rise=2.04109144 * ms,
        alpha=0.46920177 * kHz, w_x=1.0, saddle_offset=1e-6):
    r"""Compute the deterministic ``(V,z)`` diffusion phase plane.

    Time is measured in ms, voltage in mV, and ``z`` is the centered NMDA
    activation.  The fixed-input-rate normalization is used:

    ``C_x = alpha w_x tau_r``, ``s_0 = C_x N r_e tau_D`` and
    ``D_s = N r_e C_x**2 tau_D**2 / 2``.

    The public time and rate parameters are Brian2 quantities.  They are
    converted here to ms and inverse ms for the numerical phase plane.

    ``leak_rate`` is ``g_L/C_m`` and ``nmda_rate`` is ``gbar/C_m``, both in
    inverse ms.  The stochastic forcing determines ``D_s`` but vanishes from
    the deterministic phase-plane vector field.
    """
    tau_d_ms = float(tau_d / ms)
    r_e_hz = float(r_e / Hz)
    r_e_per_ms = float(r_e / kHz)
    tau_rise_ms = float(tau_rise / ms)
    alpha_per_ms = float(alpha / kHz)
    leak_per_ms = float(leak_rate / kHz)
    nmda_per_ms = float(nmda_rate / kHz)
    if tau_d_ms <= 0.0:
        raise ValueError('tau_d must be positive')
    if (n_inputs <= 0 or r_e_hz <= 0.0 or tau_rise_ms <= 0.0
            or alpha_per_ms <= 0.0 or w_x <= 0.0):
        raise ValueError('N, r_e, tau_rise, alpha, and w_x must be positive')
    if grid_shape[0] < 2 or grid_shape[1] < 2:
        raise ValueError('both grid dimensions must be at least 2')
    if voltage_limits[0] >= voltage_limits[1] or z_limits[0] >= z_limits[1]:
        raise ValueError('phase-plane limits must be strictly increasing')

    c_x = alpha_per_ms * w_x * tau_rise_ms
    s_0 = c_x * n_inputs * r_e_per_ms * tau_d_ms
    d_s = n_inputs * r_e_per_ms * c_x ** 2 * tau_d_ms ** 2 / 2.0

    def f(voltage):
        voltage = np.asarray(voltage)
        return (
            -leak_per_ms * (voltage - L)
            -nmda_per_ms * s_0 * sig(voltage) * (voltage - E)
        )

    def g(voltage):
        voltage = np.asarray(voltage)
        return -nmda_per_ms * sig(voltage) * (voltage - E)

    voltage_grid, z_grid = np.meshgrid(
        np.linspace(*voltage_limits, grid_shape[0]),
        np.linspace(*z_limits, grid_shape[1]),
    )
    d_voltage = f(voltage_grid) + g(voltage_grid) * z_grid
    d_z = -z_grid / tau_d_ms
    speed = np.hypot(d_voltage, d_z)
    arrow_d_voltage = np.divide(
        d_voltage, speed, out=np.zeros_like(d_voltage), where=speed > 0.0
    )
    arrow_d_z = np.divide(
        d_z, speed, out=np.zeros_like(d_z), where=speed > 0.0
    )

    root_grid = np.linspace(*voltage_limits, 10001)
    root_values = f(root_grid)
    roots = []
    for left, right, f_left, f_right in zip(
            root_grid[:-1], root_grid[1:], root_values[:-1], root_values[1:]):
        if np.isclose(f_left, 0.0, atol=1e-12):
            roots.append(left)
        elif f_left * f_right < 0.0:
            roots.append(brentq(f, left, right))
    if np.isclose(root_values[-1], 0.0, atol=1e-12):
        roots.append(root_grid[-1])
    roots = np.array(sorted(set(np.round(roots, 12))))
    fixed_points = np.column_stack((roots, np.zeros_like(roots)))

    nullcline_voltage = np.linspace(*voltage_limits, nullcline_points)
    nullcline_g = g(nullcline_voltage)
    z_voltage_nullcline = np.divide(
        -f(nullcline_voltage), nullcline_g,
        out=np.full_like(nullcline_voltage, np.nan),
        where=np.abs(nullcline_g) > 1e-12,
    )

    separatrix_branches = []
    stable_eigenvalue = None
    stable_eigenvector = None
    if len(roots) == 3:
        saddle_voltage = roots[1]
        voltage_delta = 1e-4
        f_prime = float(
            (f(saddle_voltage + voltage_delta)
             - f(saddle_voltage - voltage_delta))
            / (2.0 * voltage_delta)
        )
        jacobian = np.array([
            [f_prime, float(g(saddle_voltage))],
            [0.0, -1.0 / tau_d_ms],
        ])
        eigenvalues, eigenvectors = np.linalg.eig(jacobian)
        stable_indices = np.flatnonzero(eigenvalues.real < 0.0)
        # The middle voltage root supplies one unstable and one stable mode.
        stable_index = stable_indices[np.argmin(eigenvalues[stable_indices].real)]
        stable_eigenvalue = float(eigenvalues[stable_index].real)
        stable_eigenvector = eigenvectors[:, stable_index].real
        stable_eigenvector /= np.linalg.norm(stable_eigenvector)

        def vector_field(_time, state):
            voltage, z_value = state
            return np.array([
                f(voltage) + g(voltage) * z_value,
                -z_value / tau_d_ms,
            ])

        def boundary_event(_time, state):
            voltage, z_value = state
            return min(
                voltage - voltage_limits[0], voltage_limits[1] - voltage,
                z_value - z_limits[0], z_limits[1] - z_value,
            )

        boundary_event.terminal = True
        boundary_event.direction = 0
        saddle = np.array([saddle_voltage, 0.0])
        for sign in (-1.0, 1.0):
            solution = solve_ivp(
                vector_field, (0.0, -25.0 * tau_d_ms),
                saddle + sign * saddle_offset * stable_eigenvector,
                events=boundary_event, max_step=min(tau_d_ms / 40.0, 0.1),
                rtol=1e-9, atol=1e-11,
            )
            if not solution.success:
                raise RuntimeError(solution.message)
            separatrix_branches.append(solution.y.T)

    return {
        'tau_d': tau_d_ms, 'tau_d_quantity': tau_d,
        's_0': float(s_0), 'd_s': float(d_s),
        'n_inputs': int(n_inputs),
        'r_e': r_e, 'r_e_hz': r_e_hz, 'r_e_per_ms': r_e_per_ms,
        'tau_rise_quantity': tau_rise, 'tau_rise': tau_rise_ms,
        'alpha_quantity': alpha, 'alpha': alpha_per_ms,
        'w_x': float(w_x), 'c_x': float(c_x),
        'leak_rate_quantity': leak_rate, 'leak_rate': leak_per_ms,
        'nmda_rate_quantity': nmda_rate, 'nmda_rate': nmda_per_ms,
        'f': f, 'g': g, 'voltage_grid': voltage_grid, 'z_grid': z_grid,
        'd_voltage': d_voltage, 'd_z': d_z,
        'arrow_d_voltage': arrow_d_voltage, 'arrow_d_z': arrow_d_z,
        'nullcline_voltage': nullcline_voltage,
        'z_voltage_nullcline': z_voltage_nullcline,
        'fixed_points': fixed_points,
        'separatrix_branches': separatrix_branches,
        'stable_eigenvalue': stable_eigenvalue,
        'stable_eigenvector': stable_eigenvector,
        'voltage_limits': tuple(voltage_limits), 'z_limits': tuple(z_limits),
    }


def _draw_nmda_diffusion_phase_plane(axis, result, *, show_legend=True):
    """Draw one diffusion-approximation phase plane in ``(V,z)``."""
    axis.quiver(
        result['voltage_grid'], result['z_grid'], result['arrow_d_voltage'],
        result['arrow_d_z'], color='#9aabb8', angles='uv', scale_units='width',
        scale=50.0, pivot='mid', width=.0024, headwidth=3.5, headlength=4,
    )
    axis.axhline(0.0, color='#657786', lw=1.0, label=r'$\dot z=0$')
    axis.plot(
        result['nullcline_voltage'], result['z_voltage_nullcline'],
        '--', color='#7851a9',
        lw=1.8, label=r'$\dot V=0:\ z=-f(V)/g(V)$',
    )
    for branch_index, branch in enumerate(result['separatrix_branches']):
        axis.plot(
            branch[:, 0], branch[:, 1], '-', color='#e07a1f', lw=2.8,
            zorder=5, label='Separatrix' if branch_index == 0 else None,
        )
    for index, (point, color) in enumerate(zip(
            result['fixed_points'], ['#007b6c', '#bc4936', '#007b6c'])):
        axis.scatter(
            *point, s=48, zorder=6,
            **_fixed_point_marker_style(index, color),
        )
    axis.set(
        xlim=result['voltage_limits'], ylim=result['z_limits'],
        xlabel=r'Membrane voltage $V$ (mV)', ylabel=r'NMDA fluctuation $z$',
    )
    axis.set_title(
        rf'$\tau_D={result["tau_d"]:.2f}\,\mathrm{{ms}}$, '
        rf'$s_0={result["s_0"]:.2f}$, '
        rf'$D_s={result["d_s"]:.2f}\,\mathrm{{ms}}$',
        fontsize=11,
    )
    axis.spines[['top', 'right']].set_visible(False)
    if show_legend:
        axis.legend(loc='lower left', framealpha=.95, fontsize=9)


def create_nmda_diffusion_phase_portraits(
        tau_d_values=(20.0 * ms, 70.0 * ms, 100.0 * ms, 200.0 * ms),
        output_path='nmda_diffusion_phase_portraits.png', *, show_plot=True,
        voltage_limits=(-100.0, -1.0), z_limits=(-20.0, 20.0), **parameters):
    """Create a four-panel ``(V,z)`` diffusion-approximation comparison."""
    if len(tau_d_values) != 4:
        raise ValueError('tau_d_values must contain exactly four values')
    figure, axes_grid = plt.subplots(
        2, 2, figsize=(13.0, 10.0), sharex=True, sharey=True,
    )
    figure.subplots_adjust(top=.80, hspace=.30, wspace=.10)
    figure.suptitle(
        'NMDA diffusion approximation in $(V,z)$',
        fontsize=20, fontweight='bold', y=.98,
    )
    axes = list(axes_grid.flat)
    results = []
    for index, (axis, tau_d) in enumerate(zip(axes, tau_d_values)):
        result = compute_nmda_diffusion_phase_plane(
            tau_d, voltage_limits=voltage_limits, z_limits=z_limits,
            **parameters,
        )
        results.append(result)
        _draw_nmda_diffusion_phase_plane(
            axis, result, show_legend=index == 0
        )
    configuration = results[0]
    figure.text(
        .5, .925,
        (
            rf'$N={configuration["n_inputs"]:.2f}$, '
            rf'$r_e={configuration["r_e_hz"]:.2f}\,\mathrm{{Hz}}$, '
            rf'$\alpha={configuration["alpha"] * 1000.0:.2f}\,\mathrm{{Hz}}$, '
            rf'$w_x={configuration["w_x"]:.2f}$, '
            rf'$\tau_r={configuration["tau_rise"]:.2f}\,\mathrm{{ms}}$, '
            rf'$C_x={configuration["c_x"]:.2f}$' '\n'
            rf'$g_L/C_m={configuration["leak_rate"]:.2f}\,\mathrm{{ms}}^{{-1}}$, '
            rf'$\bar g/C_m={configuration["nmda_rate"]:.2f}\,\mathrm{{ms}}^{{-1}}$, '
            rf'$E_L={L:.2f}\,\mathrm{{mV}}$, '
            rf'$E_E={E:.2f}\,\mathrm{{mV}}$, '
            rf'$A={A:.2f}$, $B={B:.2f}\,\mathrm{{mV}}^{{-1}}$'
        ),
        ha='center', va='top', fontsize=9,
    )
    output_path = Path(output_path)
    figure.savefig(output_path, dpi=175, bbox_inches='tight')
    if show_plot:
        plt.show()
    return results, figure, axes, output_path


def create_nmda_diffusion_phase_portraits_by_input_rate(
        r_e_values=(18.0 * Hz, 19.0 * Hz, 20.0 * Hz, 21.0 * Hz),
        tau_d=70.0 * ms,
        output_path='nmda_diffusion_phase_portraits_by_input_rate.png', *,
        show_plot=True, voltage_limits=(-100.0, -1.0),
        z_limits=(-20.0, 20.0), **parameters):
    """Create four ``(V,z)`` phase planes while varying input rate.

    ``tau_d`` and all other biophysical parameters are held fixed.  Each
    Brian2 rate quantity changes both ``s_0`` and ``D_s`` through the
    fixed-input-rate normalization.
    """
    if len(r_e_values) != 4:
        raise ValueError('r_e_values must contain exactly four values')
    figure, axes_grid = plt.subplots(
        2, 2, figsize=(13.0, 10.0), sharex=True, sharey=True,
    )
    figure.subplots_adjust(top=.80, hspace=.30, wspace=.10)
    figure.suptitle(
        'NMDA diffusion approximation across input rates',
        fontsize=20, fontweight='bold', y=.98,
    )
    axes = list(axes_grid.flat)
    results = []
    for index, (axis, r_e) in enumerate(zip(axes, r_e_values)):
        result = compute_nmda_diffusion_phase_plane(
            tau_d, r_e=r_e, voltage_limits=voltage_limits,
            z_limits=z_limits, **parameters,
        )
        results.append(result)
        _draw_nmda_diffusion_phase_plane(
            axis, result, show_legend=index == 0,
        )
        axis.set_title(
            rf'$r_e={result["r_e_hz"]:.2f}\,\mathrm{{Hz}}$, '
            rf'$s_0={result["s_0"]:.2f}$, '
            rf'$D_s={result["d_s"]:.2f}\,\mathrm{{ms}}$',
            fontsize=11,
        )

    configuration = results[0]
    figure.text(
        .5, .925,
        (
            rf'$\tau_D={configuration["tau_d"]:.2f}\,\mathrm{{ms}}$, '
            rf'$N={configuration["n_inputs"]:.2f}$, '
            rf'$\alpha={configuration["alpha"] * 1000.0:.2f}\,\mathrm{{Hz}}$, '
            rf'$w_x={configuration["w_x"]:.2f}$, '
            rf'$\tau_r={configuration["tau_rise"]:.2f}\,\mathrm{{ms}}$, '
            rf'$C_x={configuration["c_x"]:.2f}$' '\n'
            rf'$g_L/C_m={configuration["leak_rate"]:.2f}\,\mathrm{{ms}}^{{-1}}$, '
            rf'$\bar g/C_m={configuration["nmda_rate"]:.2f}\,\mathrm{{ms}}^{{-1}}$, '
            rf'$E_L={L:.2f}\,\mathrm{{mV}}$, '
            rf'$E_E={E:.2f}\,\mathrm{{mV}}$, '
            rf'$A={A:.2f}$, $B={B:.2f}\,\mathrm{{mV}}^{{-1}}$'
        ),
        ha='center', va='top', fontsize=9,
    )
    output_path = Path(output_path)
    figure.savefig(output_path, dpi=175, bbox_inches='tight')
    if show_plot:
        plt.show()
    return results, figure, axes, output_path


def compute_nmda_diffusion_additive_noise_phase_plane(
        tau_d, *, y_limits=None, reference_voltage=L, **parameters):
    r"""Transform the diffusion phase plane from ``(V,z)`` to ``(y,z)``.

    The coordinate is constructed from ``Y'(V)=1/g(V)`` and uses the common
    convention ``Y(reference_voltage)=0``.  The reference therefore does not
    move with input rate.  Hence the deterministic transformed system is exactly
    ``dy/dt = h(y) + z`` and ``dz/dt = -z/tau_D``, with
    ``h(Y(V)) = f(V)/g(V)``.
    """
    result_vz = compute_nmda_diffusion_phase_plane(tau_d, **parameters)
    voltage_limits = result_vz['voltage_limits']
    transform_voltage = np.linspace(*voltage_limits, 5000)
    transform_g = result_vz['g'](transform_voltage)
    if np.any(np.abs(transform_g) <= 1e-12):
        raise ValueError('g(V) must be nonzero throughout voltage_limits')
    transform_y = cumulative_trapezoid(
        1.0 / transform_g, transform_voltage, initial=0.0,
    )
    reference_voltage = float(reference_voltage)
    if not voltage_limits[0] <= reference_voltage <= voltage_limits[1]:
        raise ValueError('reference_voltage must lie inside voltage_limits')
    unshifted_voltage_to_y = PchipInterpolator(
        transform_voltage, transform_y,
    )
    transform_y -= float(unshifted_voltage_to_y(reference_voltage))
    voltage_to_y = PchipInterpolator(transform_voltage, transform_y)
    y_to_voltage = PchipInterpolator(transform_y, transform_voltage)
    if y_limits is None:
        y_limits = (float(transform_y[0]), float(transform_y[-1]))
    y_limits = tuple(float(limit) for limit in y_limits)
    if y_limits[0] >= y_limits[1]:
        raise ValueError('y_limits must be strictly increasing')
    if y_limits[0] < transform_y[0] or y_limits[1] > transform_y[-1]:
        raise ValueError(
            'y_limits must lie inside the transformed voltage interval'
        )

    y_grid, z_grid = np.meshgrid(
        np.linspace(*y_limits, result_vz['voltage_grid'].shape[1]),
        np.linspace(*result_vz['z_limits'], result_vz['z_grid'].shape[0]),
    )
    grid_voltage = y_to_voltage(y_grid)
    h_grid = result_vz['f'](grid_voltage) / result_vz['g'](grid_voltage)
    d_y = h_grid + z_grid
    d_z = -z_grid / result_vz['tau_d']
    speed = np.hypot(d_y, d_z)
    arrow_d_y = np.divide(
        d_y, speed, out=np.zeros_like(d_y), where=speed > 0.0,
    )
    arrow_d_z = np.divide(
        d_z, speed, out=np.zeros_like(d_z), where=speed > 0.0,
    )

    nullcline_voltage = result_vz['nullcline_voltage']
    nullcline_y = voltage_to_y(nullcline_voltage)
    h_nullcline = (
        result_vz['f'](nullcline_voltage)
        / result_vz['g'](nullcline_voltage)
    )
    z_y_nullcline = -h_nullcline
    voltage_fixed_points = result_vz['fixed_points'].copy()
    fixed_points = np.column_stack((
        voltage_to_y(voltage_fixed_points[:, 0]),
        voltage_fixed_points[:, 1],
    ))
    separatrix_branches = [
        np.column_stack((
            voltage_to_y(np.clip(branch[:, 0], *voltage_limits)),
            branch[:, 1],
        ))
        for branch in result_vz['separatrix_branches']
    ]
    return {
        **result_vz,
        'voltage_fixed_points': voltage_fixed_points,
        'fixed_points': fixed_points,
        'transform_voltage': transform_voltage,
        'transform_y': transform_y,
        'voltage_to_y': voltage_to_y,
        'y_to_voltage': y_to_voltage,
        'reference_voltage': reference_voltage,
        'y_limits': y_limits,
        'y_grid': y_grid,
        'z_grid': z_grid,
        'h_grid': h_grid,
        'd_y': d_y,
        'd_z': d_z,
        'arrow_d_y': arrow_d_y,
        'arrow_d_z': arrow_d_z,
        'nullcline_y': nullcline_y,
        'h_nullcline': h_nullcline,
        'z_y_nullcline': z_y_nullcline,
        'separatrix_branches': separatrix_branches,
    }


def _draw_nmda_diffusion_additive_noise_phase_plane(
        axis, result, *, show_legend=True):
    """Draw one transformed diffusion phase plane in ``(y,z)``."""
    axis.quiver(
        result['y_grid'], result['z_grid'], result['arrow_d_y'],
        result['arrow_d_z'], color='#9aabb8', angles='uv', scale_units='width',
        scale=50.0, pivot='mid', width=.0024, headwidth=3.5, headlength=4,
    )
    axis.axhline(0.0, color='#657786', lw=1.0, label=r'$\dot z=0$')
    visible = (
        np.isfinite(result['z_y_nullcline'])
        & (result['nullcline_y'] >= result['y_limits'][0])
        & (result['nullcline_y'] <= result['y_limits'][1])
        & (result['z_y_nullcline'] >= result['z_limits'][0])
        & (result['z_y_nullcline'] <= result['z_limits'][1])
    )
    axis.plot(
        result['nullcline_y'][visible], result['z_y_nullcline'][visible],
        '--', color='#7851a9', lw=1.8,
        label=r'$\dot y=0:\ z=-h(y)$',
    )
    for branch_index, branch in enumerate(result['separatrix_branches']):
        axis.plot(
            branch[:, 0], branch[:, 1], '-', color='#e07a1f', lw=2.8,
            zorder=5, label='Separatrix' if branch_index == 0 else None,
        )
    for index, (point, color) in enumerate(zip(
            result['fixed_points'], ['#007b6c', '#bc4936', '#007b6c'])):
        axis.scatter(
            *point, s=48, zorder=6,
            **_fixed_point_marker_style(index, color),
        )
    axis.set(
        xlim=result['y_limits'], ylim=result['z_limits'],
        xlabel=r'Additive-noise coordinate $y$ (ms)',
        ylabel=r'NMDA fluctuation $z$',
    )
    voltage_axis = axis.secondary_xaxis(
        'top', functions=(result['y_to_voltage'], result['voltage_to_y']),
    )
    voltage_axis.set_xlabel(r'Equivalent membrane voltage $V$ (mV)', fontsize=9)
    voltage_axis.tick_params(labelsize=8)
    axis.spines[['top', 'right']].set_visible(False)
    if show_legend:
        axis.legend(loc='lower left', framealpha=.95, fontsize=9)


def create_nmda_diffusion_additive_noise_phase_portraits(
        r_e_values=(17.0 * Hz, 18.0 * Hz, 19.0 * Hz, 20.0 * Hz),
        tau_d=70.0 * ms,
        output_path='nmda_diffusion_additive_noise_phase_portraits.png', *,
        show_plot=True, voltage_limits=(-100.0, -1.0),
        y_limits=None, z_limits=(-7.5, 7.5), reference_voltage=L,
        **parameters):
    """Compare four input rates after the multiplicative-noise transform."""
    if len(r_e_values) != 4:
        raise ValueError('r_e_values must contain exactly four values')
    figure, axes_grid = plt.subplots(
        2, 2, figsize=(13.0, 10.0), sharex=True, sharey=True,
    )
    figure.subplots_adjust(top=.80, hspace=.30, wspace=.10)
    figure.suptitle(
        'NMDA diffusion approximation in additive-noise coordinates',
        fontsize=20, fontweight='bold', y=.98,
    )
    axes = list(axes_grid.flat)
    results = []
    for index, (axis, r_e) in enumerate(zip(axes, r_e_values)):
        result = compute_nmda_diffusion_additive_noise_phase_plane(
            tau_d, r_e=r_e, voltage_limits=voltage_limits,
            y_limits=y_limits, z_limits=z_limits,
            reference_voltage=reference_voltage, **parameters,
        )
        results.append(result)
        _draw_nmda_diffusion_additive_noise_phase_plane(
            axis, result, show_legend=index == 0,
        )
        axis.set_title(
            rf'$r_e={result["r_e_hz"]:.2f}\,\mathrm{{Hz}}$, '
            rf'$s_0={result["s_0"]:.2f}$, '
            rf'$D_s={result["d_s"]:.2f}\,\mathrm{{ms}}$',
            fontsize=11,
        )
    configuration = results[0]
    figure.text(
        .5, .925,
        (
            rf'$\tau_D={configuration["tau_d"]:.2f}\,\mathrm{{ms}}$, '
            rf'$N={configuration["n_inputs"]:.2f}$, '
            rf'$\alpha={configuration["alpha"] * 1000.0:.2f}\,\mathrm{{Hz}}$, '
            rf'$w_x={configuration["w_x"]:.2f}$, '
            rf'$\tau_r={configuration["tau_rise"]:.2f}\,\mathrm{{ms}}$, '
            rf'$C_x={configuration["c_x"]:.2f}$' '\n'
            rf'$g_L/C_m={configuration["leak_rate"]:.2f}\,\mathrm{{ms}}^{{-1}}$, '
            rf'$\bar g/C_m={configuration["nmda_rate"]:.2f}\,\mathrm{{ms}}^{{-1}}$, '
            rf'$E_L={L:.2f}\,\mathrm{{mV}}$, '
            rf'$E_E={E:.2f}\,\mathrm{{mV}}$, '
            rf'$A={A:.2f}$, $B={B:.2f}\,\mathrm{{mV}}^{{-1}}$'
        ),
        ha='center', va='top', fontsize=9,
    )
    output_path = Path(output_path)
    figure.savefig(output_path, dpi=175, bbox_inches='tight')
    if show_plot:
        plt.show()
    return results, figure, axes, output_path


def compute_nmda_normalized_diffusion_phase_plane(
        tau_d, *, x_limits=None, **parameters):
    r"""Compute the dimensionless NMDA diffusion phase plane in ``(X,z)``.

    With ``tau_m=C_m/g_L`` and ``T=t/tau_m``, the normalized coordinate is

    ``X(V) = tau_m**-1 * integral[V_0, V] du/g(u)``.

    ``V_0`` is the middle (saddle) fixed point in the bistable regime.  In a
    monostable panel, where no middle fixed point exists, the unique fixed
    point is used as the origin.  The deterministic normalized system is

    ``dX/dT = H(X) + z`` and ``dz/dT = -z/tau_hat``,

    where ``H(X(V))=f(V)/g(V)``, ``tau_hat=tau_D/tau_m`` and
    ``D_hat=D_s/tau_m``.
    """
    result_vz = compute_nmda_diffusion_phase_plane(tau_d, **parameters)
    voltage_limits = result_vz['voltage_limits']
    voltage_fixed_points = result_vz['fixed_points'].copy()
    if len(voltage_fixed_points) == 3:
        reference_voltage = float(voltage_fixed_points[1, 0])
        reference_fixed_point_kind = 'middle saddle'
    elif len(voltage_fixed_points) == 1:
        reference_voltage = float(voltage_fixed_points[0, 0])
        reference_fixed_point_kind = 'unique'
    else:
        raise ValueError(
            'normalized coordinate requires either one or three fixed points'
        )

    tau_m = 1.0 / result_vz['leak_rate']
    tau_hat = result_vz['tau_d'] / tau_m
    d_hat = result_vz['d_s'] / tau_m
    transform_voltage = np.linspace(*voltage_limits, 5000)
    transform_g = result_vz['g'](transform_voltage)
    if np.any(np.abs(transform_g) <= 1e-12):
        raise ValueError('g(V) must be nonzero throughout voltage_limits')
    transform_x = cumulative_trapezoid(
        1.0 / (tau_m * transform_g), transform_voltage, initial=0.0,
    )
    unshifted_voltage_to_x = PchipInterpolator(
        transform_voltage, transform_x,
    )
    transform_x -= float(unshifted_voltage_to_x(reference_voltage))
    voltage_to_x = PchipInterpolator(transform_voltage, transform_x)
    x_to_voltage = PchipInterpolator(transform_x, transform_voltage)

    if x_limits is None:
        x_limits = (float(transform_x[0]), float(transform_x[-1]))
    x_limits = tuple(float(limit) for limit in x_limits)
    if x_limits[0] >= x_limits[1]:
        raise ValueError('x_limits must be strictly increasing')
    if x_limits[0] < transform_x[0] or x_limits[1] > transform_x[-1]:
        raise ValueError(
            'x_limits must lie inside the transformed voltage interval'
        )

    x_grid, z_grid = np.meshgrid(
        np.linspace(*x_limits, result_vz['voltage_grid'].shape[1]),
        np.linspace(*result_vz['z_limits'], result_vz['z_grid'].shape[0]),
    )
    grid_voltage = x_to_voltage(x_grid)
    h_grid = result_vz['f'](grid_voltage) / result_vz['g'](grid_voltage)
    d_x = h_grid + z_grid
    d_z = -z_grid / tau_hat
    speed = np.hypot(d_x, d_z)
    arrow_d_x = np.divide(
        d_x, speed, out=np.zeros_like(d_x), where=speed > 0.0,
    )
    arrow_d_z = np.divide(
        d_z, speed, out=np.zeros_like(d_z), where=speed > 0.0,
    )

    nullcline_voltage = result_vz['nullcline_voltage']
    nullcline_x = voltage_to_x(nullcline_voltage)
    h_nullcline = (
        result_vz['f'](nullcline_voltage)
        / result_vz['g'](nullcline_voltage)
    )
    z_x_nullcline = -h_nullcline
    fixed_points = np.column_stack((
        voltage_to_x(voltage_fixed_points[:, 0]),
        voltage_fixed_points[:, 1],
    ))
    separatrix_branches = [
        np.column_stack((
            voltage_to_x(np.clip(branch[:, 0], *voltage_limits)),
            branch[:, 1],
        ))
        for branch in result_vz['separatrix_branches']
    ]
    return {
        **result_vz,
        'voltage_fixed_points': voltage_fixed_points,
        'fixed_points': fixed_points,
        'tau_m': float(tau_m),
        'tau_hat': float(tau_hat),
        'd_hat': float(d_hat),
        'reference_voltage': reference_voltage,
        'reference_fixed_point_kind': reference_fixed_point_kind,
        'transform_voltage': transform_voltage,
        'transform_x': transform_x,
        'voltage_to_x': voltage_to_x,
        'x_to_voltage': x_to_voltage,
        'x_limits': x_limits,
        'x_grid': x_grid,
        'z_grid': z_grid,
        'h_grid': h_grid,
        'd_x': d_x,
        'd_z': d_z,
        'arrow_d_x': arrow_d_x,
        'arrow_d_z': arrow_d_z,
        'nullcline_x': nullcline_x,
        'h_nullcline': h_nullcline,
        'z_x_nullcline': z_x_nullcline,
        'separatrix_branches': separatrix_branches,
    }


def _draw_nmda_normalized_diffusion_phase_plane(
        axis, result, *, show_legend=True):
    """Draw one normalized NMDA diffusion phase plane in ``(X,z)``."""
    axis.quiver(
        result['x_grid'], result['z_grid'], result['arrow_d_x'],
        result['arrow_d_z'], color='#9aabb8', angles='uv',
        scale_units='width', scale=50.0, pivot='mid', width=.0024,
        headwidth=3.5, headlength=4,
    )
    axis.axhline(0.0, color='#657786', lw=1.0, label=r'$dz/dT=0$')
    axis.plot(
        result['nullcline_x'], result['z_x_nullcline'],
        '--', color='#7851a9', lw=1.8,
        label=r'$dX/dT=0:\ z=-H(X)$',
    )
    for branch_index, branch in enumerate(result['separatrix_branches']):
        axis.plot(
            branch[:, 0], branch[:, 1], '-', color='#e07a1f', lw=2.8,
            zorder=5, label='Separatrix' if branch_index == 0 else None,
        )
    for index, (point, color) in enumerate(zip(
            result['fixed_points'], ['#007b6c', '#bc4936', '#007b6c'])):
        axis.scatter(
            *point, s=48, zorder=6,
            **_fixed_point_marker_style(index, color),
        )
    axis.set(
        xlim=result['x_limits'], ylim=result['z_limits'],
        xlabel=r'Normalized coordinate $X$',
        ylabel=r'NMDA fluctuation $z$',
    )
    voltage_axis = axis.secondary_xaxis(
        'top', functions=(result['x_to_voltage'], result['voltage_to_x']),
    )
    voltage_axis.set_xlabel(r'Equivalent membrane voltage $V$ (mV)', fontsize=9)
    voltage_axis.tick_params(labelsize=8)
    axis.spines[['top', 'right']].set_visible(False)
    if show_legend:
        axis.legend(loc='lower left', framealpha=.95, fontsize=9)


def create_nmda_normalized_diffusion_phase_portraits(
        r_e_values=(17.0 * Hz, 18.0 * Hz, 19.0 * Hz, 20.0 * Hz),
        tau_d=70.0 * ms,
        output_path='nmda_normalized_diffusion_phase_portraits.png', *,
        show_plot=True, voltage_limits=(-75.0, -1.0), x_limits=None,
        z_limits=(-7.5, 7.5), **parameters):
    """Compare four input rates in normalized NMDA diffusion coordinates."""
    if len(r_e_values) != 4:
        raise ValueError('r_e_values must contain exactly four values')
    figure, axes_grid = plt.subplots(
        2, 2, figsize=(13.0, 10.0), sharex=False, sharey=True,
    )
    figure.subplots_adjust(top=.80, hspace=.36, wspace=.12)
    figure.suptitle(
        'NMDA normalized diffusion approximation',
        fontsize=20, fontweight='bold', y=.98,
    )
    axes = list(axes_grid.flat)
    results = []
    for index, (axis, r_e) in enumerate(zip(axes, r_e_values)):
        result = compute_nmda_normalized_diffusion_phase_plane(
            tau_d, r_e=r_e, voltage_limits=voltage_limits,
            x_limits=x_limits, z_limits=z_limits, **parameters,
        )
        results.append(result)
        _draw_nmda_normalized_diffusion_phase_plane(
            axis, result, show_legend=index == 0,
        )
        axis.set_title(
            rf'$r_e={result["r_e_hz"]:.2f}\,\mathrm{{Hz}}$, '
            rf'$s_0={result["s_0"]:.2f}$, '
            rf'$\widehat{{\tau}}={result["tau_hat"]:.2f}$, '
            rf'$\widehat{{D}}={result["d_hat"]:.2f}$',
            fontsize=11,
        )

    configuration = results[0]
    figure.text(
        .5, .925,
        (
            rf'$\tau_D={configuration["tau_d"]:.2f}\,\mathrm{{ms}}$, '
            rf'$\tau_m={configuration["tau_m"]:.2f}\,\mathrm{{ms}}$, '
            rf'$N={configuration["n_inputs"]:.2f}$, '
            rf'$\alpha={configuration["alpha"] * 1000.0:.2f}\,\mathrm{{Hz}}$, '
            rf'$w_x={configuration["w_x"]:.2f}$, '
            rf'$\tau_r={configuration["tau_rise"]:.2f}\,\mathrm{{ms}}$' '\n'
            rf'$g_L/C_m={configuration["leak_rate"]:.2f}\,\mathrm{{ms}}^{{-1}}$, '
            rf'$\bar g/C_m={configuration["nmda_rate"]:.2f}\,\mathrm{{ms}}^{{-1}}$, '
            rf'$E_L={L:.2f}\,\mathrm{{mV}}$, '
            rf'$E_E={E:.2f}\,\mathrm{{mV}}$, '
            rf'$A={A:.2f}$, $B={B:.2f}\,\mathrm{{mV}}^{{-1}}$'
        ),
        ha='center', va='top', fontsize=9,
    )
    output_path = Path(output_path)
    figure.savefig(output_path, dpi=175, bbox_inches='tight')
    if show_plot:
        plt.show()
    return results, figure, axes, output_path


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


def create_nmda_yvu_phase_portrait(
        output_path='nmda_yvu_phase_portrait.png', *, sigma_z=1.0,
        tau_d=tau, tau_r=tL, show_plot=True, rotated_output_path=None):
    r"""Plot the transformed deterministic NMDA dynamics in ``(y, v, u)``.

    The plotted drift is

    ``dy/dt = h(y) + sigma_z*v``,
    ``dv/dt = u/sqrt(tau_d*tau_r)``, and
    ``du/dt = -v/sqrt(tau_d*tau_r) - (1/tau_d + 1/tau_r)*u``.

    The additive white-noise term in ``du/dt`` is not part of the deterministic
    vector field, so it is not represented by an arrow.  ``sigma_z`` is in the
    same normalized units as ``h`` and defaults to one when only the geometry
    of the transformed system is required.  A second image, rotated by 90
    degrees about the viewing axis, is also saved so that intersections hidden
    by the first perspective remain visible.
    """
    if sigma_z <= 0.0:
        raise ValueError('sigma_z must be positive')
    if tau_d <= 0.0 or tau_r <= 0.0:
        raise ValueError('tau_d and tau_r must be positive')

    phase_plane = compute_phase_plane_coordinates()
    y_values = phase_plane['y']
    voltage = phase_plane['voltage_mV']
    drift = phase_plane['normalized_drift']
    coupling_rate = 1.0 / np.sqrt(tau_d * tau_r)
    damping_rate = 1.0 / tau_d + 1.0 / tau_r

    # A sparse regular grid keeps the 3D direction field legible.
    y_grid, v_grid, u_grid = np.meshgrid(
        np.linspace(y_values[0], y_values[-1], 13),
        np.linspace(-3.0, 3.0, 9),
        np.linspace(-3.0, 3.0, 7),
        indexing='ij',
    )
    voltage_grid = phase_plane['y_to_voltage'](y_grid)
    dy = drift(voltage_grid) + sigma_z * v_grid
    dv = coupling_rate * u_grid
    du = -coupling_rate * v_grid - damping_rate * u_grid

    figure = plt.figure(figsize=(12.0, 9.0), layout='constrained')
    axis = figure.add_subplot(111, projection='3d')
    axis.quiver(
        y_grid, v_grid, u_grid, dy, dv, du, normalize=True, length=0.55,
        color='#718896', alpha=0.42, linewidth=0.65,
    )

    # dy/dt=0: v=-h(y)/sigma_z, extruded along u.
    nullcline_y = np.linspace(y_values[0], y_values[-1], 250)
    nullcline_voltage = phase_plane['y_to_voltage'](nullcline_y)
    nullcline_v = -drift(nullcline_voltage) / sigma_z
    nullcline_u = np.linspace(-3.0, 3.0, 17)
    surface_y, surface_u = np.meshgrid(nullcline_y, nullcline_u)
    surface_v = np.broadcast_to(nullcline_v, surface_y.shape)
    visible = np.abs(surface_v) <= 3.0
    axis.plot_surface(
        surface_y, np.where(visible, surface_v, np.nan), surface_u,
        color='#235789', alpha=0.24, linewidth=0,
    )

    # dv/dt=0: u=0.
    surface_y, surface_v = np.meshgrid(
        np.linspace(y_values[0], y_values[-1], 25),
        np.linspace(-3.0, 3.0, 17),
    )
    axis.plot_surface(
        surface_y, surface_v, np.zeros_like(surface_y),
        color='#007b6c', alpha=0.16, linewidth=0,
    )

    # du/dt=0: u=-(coupling_rate/damping_rate)*v.
    surface_u = -(coupling_rate / damping_rate) * surface_v
    axis.plot_surface(
        surface_y, surface_v, surface_u,
        color='#7851a9', alpha=0.18, linewidth=0,
    )

    # Pairwise null-surface intersections.  Draw these after the translucent
    # surfaces so their geometry remains visible in the 3D projection.
    intersection_visible = np.abs(nullcline_v) <= 3.0
    intersection_y = nullcline_y[intersection_visible]
    intersection_v = nullcline_v[intersection_visible]

    # dy=dv=0: u=0 and v=-h(y)/sigma_z.
    intersection_yv = np.column_stack((
        intersection_y,
        intersection_v,
        np.zeros_like(intersection_y),
    ))
    axis.plot(
        *intersection_yv.T, color='#f28e2b', lw=4.0, zorder=10,
        label=r'$\dot y=\dot v=0$',
    )

    # dy=du=0: v=-h(y)/sigma_z and u=-(coupling/damping)*v.
    intersection_yu = np.column_stack((
        intersection_y,
        intersection_v,
        -(coupling_rate / damping_rate) * intersection_v,
    ))
    axis.plot(
        *intersection_yu.T, color='#e15759', lw=4.0, zorder=11,
        label=r'$\dot y=\dot u=0$',
    )

    # dv=du=0 implies u=v=0, leaving the y direction free.
    intersection_vu = np.column_stack((
        nullcline_y,
        np.zeros_like(nullcline_y),
        np.zeros_like(nullcline_y),
    ))
    axis.plot(
        *intersection_vu.T, color='#111111', lw=3.2, ls='--', zorder=12,
        label=r'$\dot v=\dot u=0$',
    )

    fixed_point_y = phase_plane['voltage_to_y'](phase_plane['roots_mV'])
    colors = ['#007b6c', '#bc4936', '#007b6c']
    names = ['Down', 'Saddle', 'Up']
    for index, (y_fixed, voltage_fixed, color, name) in enumerate(zip(
            fixed_point_y, phase_plane['roots_mV'], colors, names)):
        axis.scatter(
            y_fixed, 0.0, 0.0, s=70, depthshade=False,
            **_fixed_point_marker_style(index, color),
        )
        axis.text(
            y_fixed, 0.12, 0.12, f'{name}\n{voltage_fixed:.1f} mV',
            color=color, fontsize=10,
        )

    # Proxy artists provide an unambiguous legend for translucent surfaces.
    axis.plot([], [], [], color='#235789', lw=7, alpha=.45,
              label=r'$\dot y=0$')
    axis.plot([], [], [], color='#007b6c', lw=7, alpha=.4,
              label=r'$\dot v=0$')
    axis.plot([], [], [], color='#7851a9', lw=7, alpha=.4,
              label=r'$\dot u=0$')
    axis.set(
        xlabel='Normalized coordinate y', ylabel=r'$v=\hat z$',
        zlabel=r'$u=(\hat X-\rho\hat z)/\sqrt{1-\rho^2}$',
        xlim=(y_values[0], y_values[-1]), ylim=(-3.0, 3.0),
        zlim=(-3.0, 3.0),
        title='NMDA deterministic drift in decorrelated $(y,v,u)$ coordinates',
    )
    axis.view_init(elev=25, azim=-58)
    axis.legend(loc='upper left', framealpha=.95)

    output_path = Path(output_path)
    figure.savefig(output_path, dpi=175, bbox_inches='tight')

    # Save the identical geometry from a second viewpoint, rotated by 90
    # degrees around the vertical axis.  Restore the original camera before
    # displaying/returning the figure so existing callers retain their view.
    if rotated_output_path is None:
        rotated_output_path = output_path.with_name(
            f'{output_path.stem}_rotated_90{output_path.suffix}'
        )
    else:
        rotated_output_path = Path(rotated_output_path)
    axis.view_init(elev=25, azim=32)
    axis.set_title(
        'NMDA deterministic drift in decorrelated $(y,v,u)$ coordinates\n'
        r'View rotated by $90^\circ$'
    )
    figure.savefig(rotated_output_path, dpi=175, bbox_inches='tight')
    axis.view_init(elev=25, azim=-58)
    axis.set_title(
        'NMDA deterministic drift in decorrelated $(y,v,u)$ coordinates'
    )
    if show_plot:
        plt.show()
    return {
        'dy': dy,
        'dv': dv,
        'du': du,
        'fixed_point_y': np.asarray(fixed_point_y),
        'coupling_rate': coupling_rate,
        'damping_rate': damping_rate,
        'sigma_z': sigma_z,
        'rotated_output_path': rotated_output_path,
        'phase_plane': phase_plane,
        'null_surface_intersections': {
            'dy_dv': intersection_yv,
            'dy_du': intersection_yu,
            'dv_du': intersection_vu,
        },
    }, figure, axis, output_path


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
    for index, root in enumerate(result['voltage_roots_mV']):
        axes[0].scatter(
            root, 0.0, s=55, zorder=4,
            **_fixed_point_marker_style(index, '#d94343'),
        )
    axes[0].set(
        ylabel=r'$C_m\dot V/g_L$ [mV]',
        title=(r'Voltage drift at $z=0$: zeros are the $V$-nullcline '
               rf'($s_0/(Ng_L/\bar g_{{\rm NMDA}})={result["normalized_s0"]:.3f}$)'),
    )

    axes[1].sharex(axes[0])
    axes[1].plot(voltage, result['normalized_h'], color='#7851a9', lw=2.6)
    axes[1].axhline(0.0, color='#657786', lw=0.9)
    for index, root in enumerate(result['voltage_roots_mV']):
        axes[1].scatter(
            root, 0.0, s=55, zorder=4,
            **_fixed_point_marker_style(index, '#d94343'),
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
    for index, y_fixed in enumerate(fixed_point_y):
        axes[2].scatter(
            y_fixed, 0.0, s=55, zorder=4,
            **_fixed_point_marker_style(index, '#d94343'),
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


def compute_hanggi_phase_plane(
        tau_value, *, x_limits=(-2.0, 2.0), epsilon_limits=(-2.0, 2.0),
        grid_shape=(29, 19), nullcline_points=500, saddle_offset=1e-7):
    r"""Compute the deterministic phase plane of Hänggi et al. (1989).

    The dimensionless deterministic system from Eq. (2.1) is

    ``dx/dt = x - x**3 + epsilon`` and
    ``d epsilon/dt = -epsilon/tau``.

    In addition to the vector field, this function traces the two branches of
    the saddle's stable manifold (the basin separatrix) backward in time.  The
    exact stable eigenvector at the origin has slope
    ``d epsilon/dx = -(1 + 1/tau)``, as in Eq. (2.6) of the paper.

    ``tau_value`` must be strictly positive.  At exactly ``tau=0`` the OU
    equation becomes the algebraic constraint ``epsilon=0`` and there is no
    two-dimensional phase plane.
    """
    if tau_value <= 0.0:
        raise ValueError('tau_value must be positive for the 2D Hanggi system')
    if grid_shape[0] < 2 or grid_shape[1] < 2:
        raise ValueError('both grid dimensions must be at least 2')
    if x_limits[0] >= x_limits[1] or epsilon_limits[0] >= epsilon_limits[1]:
        raise ValueError('phase-plane limits must be strictly increasing')

    x_grid, epsilon_grid = np.meshgrid(
        np.linspace(*x_limits, grid_shape[0]),
        np.linspace(*epsilon_limits, grid_shape[1]),
    )
    dx = x_grid - x_grid ** 3 + epsilon_grid
    d_epsilon = -epsilon_grid / tau_value
    speed = np.hypot(dx, d_epsilon)
    arrow_dx = np.divide(dx, speed, out=np.zeros_like(dx), where=speed > 0.0)
    arrow_d_epsilon = np.divide(
        d_epsilon, speed, out=np.zeros_like(d_epsilon), where=speed > 0.0
    )

    x_nullcline = np.linspace(*x_limits, nullcline_points)
    epsilon_nullcline = x_nullcline ** 3 - x_nullcline
    stable_slope = -(1.0 + 1.0 / tau_value)
    stable_eigenvector = np.array([1.0, stable_slope])
    stable_eigenvector /= np.linalg.norm(stable_eigenvector)

    def vector_field(_time, state):
        x_value, epsilon_value = state
        return np.array([
            x_value - x_value ** 3 + epsilon_value,
            -epsilon_value / tau_value,
        ])

    def boundary_event(_time, state):
        x_value, epsilon_value = state
        return min(
            x_value - x_limits[0], x_limits[1] - x_value,
            epsilon_value - epsilon_limits[0],
            epsilon_limits[1] - epsilon_value,
        )

    boundary_event.terminal = True
    boundary_event.direction = 0
    # Backward growth along the stable direction occurs at rate 1/tau.  This
    # horizon gives at least exp(25) amplification for every requested tau.
    backward_time = 25.0 * tau_value
    separatrix_branches = []
    for sign in (-1.0, 1.0):
        initial_state = sign * saddle_offset * stable_eigenvector
        solution = solve_ivp(
            vector_field, (0.0, -backward_time), initial_state,
            events=boundary_event, max_step=max(tau_value / 40.0, 1e-4),
            rtol=1e-9, atol=1e-11,
        )
        if not solution.success:
            raise RuntimeError(solution.message)
        separatrix_branches.append(solution.y.T)

    return {
        'tau': float(tau_value),
        'x_grid': x_grid,
        'epsilon_grid': epsilon_grid,
        'dx': dx,
        'd_epsilon': d_epsilon,
        'arrow_dx': arrow_dx,
        'arrow_d_epsilon': arrow_d_epsilon,
        'x_nullcline': x_nullcline,
        'epsilon_nullcline': epsilon_nullcline,
        'separatrix_branches': separatrix_branches,
        'separatrix_slope_at_saddle': stable_slope,
        'stable_eigenvector': stable_eigenvector,
        'fixed_points': np.array([[-1.0, 0.0], [0.0, 0.0], [1.0, 0.0]]),
        'x_limits': tuple(x_limits),
        'epsilon_limits': tuple(epsilon_limits),
    }


def _draw_hanggi_phase_plane(axis, result, *, show_legend=True):
    """Draw one precomputed Hänggi phase plane in the module's house style."""
    axis.quiver(
        result['x_grid'], result['epsilon_grid'], result['arrow_dx'],
        result['arrow_d_epsilon'], color='#9aabb8', angles='uv',
        scale_units='width', scale=50.0, pivot='mid', width=.0024,
        headwidth=3.5, headlength=4,
    )
    axis.axhline(
        0.0, color='#657786', lw=1.0, label=r'$\dot\epsilon=0$'
    )
    axis.plot(
        result['x_nullcline'], result['epsilon_nullcline'],
        '--', color='#7851a9', lw=1.8,
        label=r'$\dot x=0:\ \epsilon_T=x^3-x$',
    )
    for branch_index, branch in enumerate(result['separatrix_branches']):
        axis.plot(
            branch[:, 0], branch[:, 1], '-', color='#e07a1f', lw=2.8,
            zorder=5, label='Separatrix' if branch_index == 0 else None,
        )
    for index, (point, color) in enumerate(zip(
            result['fixed_points'], ['#007b6c', '#bc4936', '#007b6c'])):
        axis.scatter(
            *point, s=48, zorder=6,
            **_fixed_point_marker_style(index, color),
        )
    axis.set(
        xlim=result['x_limits'], ylim=result['epsilon_limits'],
        xlabel=r'$x$', ylabel=r'$\epsilon$',
        title=rf'$\tau={result["tau"]:g}$',
    )
    axis.spines[['top', 'right']].set_visible(False)
    if show_legend:
        axis.legend(loc='upper left', framealpha=.95, fontsize=9)


def create_hanggi_phase_portrait(
        tau_value, output_path=None, *, show_plot=True,
        x_limits=(-2.0, 2.0), epsilon_limits=(-2.0, 2.0)):
    """Compute and save one Hänggi phase plane for a given positive ``tau``."""
    result = compute_hanggi_phase_plane(
        tau_value, x_limits=x_limits, epsilon_limits=epsilon_limits
    )
    figure, axis = plt.subplots(figsize=(8.0, 6.4), layout='constrained')
    figure.suptitle(
        'Deterministic Hänggi bistable dynamics', fontsize=20,
        fontweight='bold',
    )
    _draw_hanggi_phase_plane(axis, result)
    if output_path is None:
        output_path = f'hanggi_phase_portrait_tau_{tau_value:g}.png'
    output_path = Path(output_path)
    figure.savefig(output_path, dpi=175, bbox_inches='tight')
    if show_plot:
        plt.show()
    return result, figure, axis, output_path


def create_hanggi_phase_portraits(
        tau_values=(0.2, 1.0, 10.0, 30.0),
        output_path='hanggi_phase_portraits.png', *, show_plot=True,
        x_limits=(-2.0, 2.0), epsilon_limits=(-2.0, 2.0)):
    """Create a 2-by-2 comparison of the Hänggi phase plane across four taus."""
    if len(tau_values) != 4:
        raise ValueError('tau_values must contain exactly four values')
    figure, axes_grid = plt.subplots(
        2, 2, figsize=(12.0, 9.0), sharex=True, sharey=True,
        layout='constrained',
    )
    figure.suptitle(
        'Deterministic Hänggi bistable dynamics', fontsize=20,
        fontweight='bold',
    )
    results = []
    axes = list(axes_grid.flat)
    for index, (axis, tau_value) in enumerate(zip(axes, tau_values)):
        result = compute_hanggi_phase_plane(
            tau_value, x_limits=x_limits, epsilon_limits=epsilon_limits
        )
        results.append(result)
        _draw_hanggi_phase_plane(axis, result, show_legend=index == 0)
    output_path = Path(output_path)
    figure.savefig(output_path, dpi=175, bbox_inches='tight')
    if show_plot:
        plt.show()
    return results, figure, axes, output_path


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

    def test_create_and_show_nmda_yvu_phase_portrait(self):
        result, _, _, output_path = create_nmda_yvu_phase_portrait(
            show_plot=True
        )
        self.assertTrue(output_path.is_file())
        self.assertGreater(output_path.stat().st_size, 0)
        rotated_output_path = result['rotated_output_path']
        self.assertTrue(rotated_output_path.is_file())
        self.assertGreater(rotated_output_path.stat().st_size, 0)
        self.assertTrue(np.all(np.isfinite(result['dy'])))
        self.assertTrue(np.all(np.isfinite(result['dv'])))
        self.assertTrue(np.all(np.isfinite(result['du'])))
        self.assertEqual(3, len(result['fixed_point_y']))
        np.testing.assert_allclose(
            result['phase_plane']['normalized_drift'](
                result['phase_plane']['roots_mV']
            ),
            0.0,
            atol=1e-10,
        )
        self.assertAlmostEqual(1.0 / np.sqrt(tau * tL),
                               result['coupling_rate'])
        self.assertAlmostEqual(1.0 / tau + 1.0 / tL,
                               result['damping_rate'])
        intersections = result['null_surface_intersections']
        for curve in intersections.values():
            self.assertGreater(len(curve), 2)
            self.assertTrue(np.all(np.isfinite(curve)))
        phase_plane = result['phase_plane']
        for names, curve in intersections.items():
            curve_voltage = phase_plane['y_to_voltage'](curve[:, 0])
            curve_dy = (phase_plane['normalized_drift'](curve_voltage)
                        + result['sigma_z'] * curve[:, 1])
            curve_dv = result['coupling_rate'] * curve[:, 2]
            curve_du = (-result['coupling_rate'] * curve[:, 1]
                        - result['damping_rate'] * curve[:, 2])
            drifts = {'dy': curve_dy, 'dv': curve_dv, 'du': curve_du}
            for drift_name in names.split('_'):
                np.testing.assert_allclose(
                    drifts[drift_name], 0.0, atol=1e-10
                )

    def test_compute_hanggi_phase_plane(self):
        result = compute_hanggi_phase_plane(tau_value=10.0)
        self.assertEqual(2, len(result['separatrix_branches']))
        np.testing.assert_allclose(
            result['fixed_points'], [[-1.0, 0.0], [0.0, 0.0], [1.0, 0.0]]
        )
        self.assertAlmostEqual(-1.1, result['separatrix_slope_at_saddle'])
        for branch in result['separatrix_branches']:
            self.assertGreater(len(branch), 20)
            self.assertTrue(np.all(np.isfinite(branch)))
            self.assertLess(np.linalg.norm(branch[0]), np.linalg.norm(branch[-1]))
        np.testing.assert_allclose(
            result['epsilon_nullcline'],
            result['x_nullcline'] ** 3 - result['x_nullcline'],
        )

    def test_create_hanggi_phase_portraits(self):
        result, figure, axes, output_path = create_hanggi_phase_portraits(
            tau_values=(0.2, 1.0, 10.0, 100.0), show_plot=True
        )
        self.assertTrue(output_path.is_file())
        self.assertGreater(output_path.stat().st_size, 0)
        self.assertEqual(4, len(result))
        self.assertEqual(4, len(axes))
        plt.close(figure)

    def test_compute_nmda_diffusion_phase_plane(self):
        result = compute_nmda_diffusion_phase_plane(tau_d=50.0 * ms)
        np.testing.assert_allclose(
            result['d_voltage'],
            result['f'](result['voltage_grid'])
            + result['g'](result['voltage_grid']) * result['z_grid'],
        )
        np.testing.assert_allclose(result['d_z'], -result['z_grid'] / 50.0)
        np.testing.assert_allclose(
            result['z_voltage_nullcline'],
            -result['f'](result['nullcline_voltage'])
            / result['g'](result['nullcline_voltage']),
        )
        self.assertAlmostEqual(
            result['s_0'], result['c_x'] * result['n_inputs']
            * result['r_e_per_ms'] * result['tau_d'],
        )
        self.assertAlmostEqual(
            result['d_s'], result['n_inputs']
            * result['r_e_per_ms'] * result['c_x'] ** 2
            * result['tau_d'] ** 2 / 2.0,
        )
        self.assertAlmostEqual(
            result['c_x'],
            result['alpha'] * result['w_x'] * result['tau_rise'],
        )
        np.testing.assert_allclose(
            result['f'](result['fixed_points'][:, 0]), 0.0, atol=1e-9
        )
        np.testing.assert_allclose(result['fixed_points'][:, 1], 0.0)
        self.assertEqual(3, len(result['fixed_points']))
        self.assertEqual(2, len(result['separatrix_branches']))
        self.assertLess(result['stable_eigenvalue'], 0.0)

    def test_create_nmda_diffusion_phase_portraits(self):
        tau_rise = 2.04109144 * ms
        alpha = 0.46920177 * kHz
        w_x = 1.0
        r_e = 19.0 * Hz
        n_inputs = 10
        results, figure, axes, output_path = (
            create_nmda_diffusion_phase_portraits(
                tau_d_values=(
                    20.0 * ms, 70.0 * ms, 100.0 * ms, 200.0 * ms
                ),
                tau_rise=tau_rise, alpha=alpha, w_x=w_x,
                r_e=r_e, n_inputs=n_inputs, z_limits=(-5.0, 5.0),
                show_plot=True,
            )
        )
        self.assertTrue(output_path.is_file())
        self.assertGreater(output_path.stat().st_size, 0)
        self.assertEqual(4, len(results))
        self.assertEqual(4, len(axes))
        self.assertEqual(r_e, results[0]['r_e'])
        self.assertEqual(tau_rise, results[0]['tau_rise_quantity'])
        self.assertEqual(alpha, results[0]['alpha_quantity'])
        subtitle = figure.texts[-1].get_text()
        for result, axis in zip(results, axes):
            self.assertEqual(r'Membrane voltage $V$ (mV)', axis.get_xlabel())
            self.assertEqual(r'NMDA fluctuation $z$', axis.get_ylabel())
            self.assertIn(rf'{result["s_0"]:.2f}', axis.get_title())
            self.assertIn(rf'{result["d_s"]:.2f}', axis.get_title())
            markers = [
                artist for artist in axis.collections
                if isinstance(artist, PathCollection)
            ]
            self.assertEqual(len(result['fixed_points']), len(markers))
            if len(markers) == 3:
                self.assertEqual(0, markers[1].get_facecolors().size)
                self.assertEqual(2, len(result['separatrix_branches']))
        plt.close(figure)

    def test_create_nmda_diffusion_phase_portraits_around_bifurcation(self):
        tau_rise = 2.04109144 * ms
        alpha = 0.46920177 * kHz
        w_x = 1.0
        r_e = 19.0 * Hz
        n_inputs = 10
        results, figure, axes, output_path = (
            create_nmda_diffusion_phase_portraits(
                tau_d_values=(
                    68.0 * ms, 69.0 * ms, 70.0 * ms, 71.0 * ms
                ),
                tau_rise=tau_rise, alpha=alpha, w_x=w_x,
                r_e=r_e, n_inputs=n_inputs, z_limits=(-5.0, 5.0),
                show_plot=True,
            )
        )
        self.assertTrue(output_path.is_file())
        self.assertGreater(output_path.stat().st_size, 0)
        self.assertEqual(4, len(results))
        self.assertEqual(4, len(axes))
        self.assertEqual(r_e, results[0]['r_e'])
        self.assertEqual(tau_rise, results[0]['tau_rise_quantity'])
        self.assertEqual(alpha, results[0]['alpha_quantity'])
        subtitle = figure.texts[-1].get_text()
        for result, axis in zip(results, axes):
            self.assertEqual(r'Membrane voltage $V$ (mV)', axis.get_xlabel())
            self.assertEqual(r'NMDA fluctuation $z$', axis.get_ylabel())
            self.assertIn(rf'{result["s_0"]:.2f}', axis.get_title())
            self.assertIn(rf'{result["d_s"]:.2f}', axis.get_title())
            markers = [
                artist for artist in axis.collections
                if isinstance(artist, PathCollection)
            ]
            self.assertEqual(len(result['fixed_points']), len(markers))
            if len(markers) == 3:
                self.assertEqual(0, markers[1].get_facecolors().size)
                self.assertEqual(2, len(result['separatrix_branches']))
        plt.close(figure)

    def test_create_nmda_diffusion_phase_portraits_by_input_rate(self):

        for tau_D in [50, 60, 70, 80, 90, 100]:
            input_rates = (17*Hz, 18.0 * Hz, 19.0 * Hz, 20.0 * Hz)
            results, figure, axes, output_path = (
                create_nmda_diffusion_phase_portraits_by_input_rate(
                    r_e_values=input_rates,
                    tau_d=tau_D * ms,
                    tau_rise=2.04109144 * ms,
                    alpha=0.46920177 * kHz,
                    w_x=1.0,
                    n_inputs=10,
                    voltage_limits=(-75.0, -1.0),
                    z_limits=(-7.5, 7.5),
                    show_plot=True,
                )
            )
            self.assertTrue(output_path.is_file())
            self.assertGreater(output_path.stat().st_size, 0)
            self.assertEqual(4, len(results))
            self.assertEqual(4, len(axes))
            np.testing.assert_allclose(
                [result['r_e_hz'] for result in results],
                [float(rate / Hz) for rate in input_rates],
            )
            self.assertTrue(all(result['tau_d'] == tau_D for result in results))
            bifurcation_index = [float(rate / Hz) for rate in input_rates].index(19.0)
            for result, axis in zip(results, axes):
                self.assertIn(
                    rf'$r_e={result["r_e_hz"]:.2f}\,\mathrm{{Hz}}$',
                    axis.get_title(),
                )
            self.assertIn(r'$\tau_D=', figure.texts[-1].get_text())
            plt.close(figure)

    def test_create_nmda_diffusion_additive_noise_phase_portraits(self):

        for tau_D in [50, 60, 70, 80, 90, 100]:
            input_rates = (17*Hz, 18.0 * Hz, 19.0 * Hz, 20.0 * Hz)
            results, figure, axes, output_path = (
                create_nmda_diffusion_additive_noise_phase_portraits(
                    r_e_values=input_rates,
                    tau_d=tau_D * ms,
                    tau_rise=2.04109144 * ms,
                    alpha=0.46920177 * kHz,
                    w_x=1.0,
                    n_inputs=10,
                    voltage_limits=(-75.0, -1.0),
                    z_limits=(-7.5, 7.5),
                    output_path=(
                        'nmda_diffusion_additive_noise_phase_portraits_'
                        f'tau_d_{tau_D:.0f}_ms.png'
                    ),
                    show_plot=True,
                )
            )
            self.assertTrue(output_path.is_file())
            self.assertEqual(4, len(results))
            self.assertEqual(4, len(axes))
            for result, axis in zip(results, axes):
                voltage = result['y_to_voltage'](result['y_grid'])
                np.testing.assert_allclose(
                    result['d_y'],
                    result['f'](voltage) / result['g'](voltage)
                    + result['z_grid'],
                )
                np.testing.assert_allclose(
                    result['h_nullcline'],
                    result['f'](result['nullcline_voltage'])
                    / result['g'](result['nullcline_voltage']),
                )
                self.assertEqual(
                    r'Additive-noise coordinate $y$ (ms)',
                    axis.get_xlabel(),
                )
            plt.close(figure)

    def test_create_nmda_normalized_diffusion_phase_portraits(self):

        for tau_D in [50, 60, 70, 80, 90, 100]:
            input_rates = (17 * Hz, 18.0 * Hz, 19.0 * Hz, 20.0 * Hz)
            results, figure, axes, output_path = (
                create_nmda_normalized_diffusion_phase_portraits(
                    r_e_values=input_rates,
                    tau_d=tau_D * ms,
                    tau_rise=2.04109144 * ms,
                    alpha=0.46920177 * kHz,
                    w_x=1.0,
                    n_inputs=10,
                    voltage_limits=(-75.0, -1.0),
                    z_limits=(-7.5, 7.5),
                    output_path=(
                        'nmda_normalized_diffusion_phase_portraits_'
                        f'tau_d_{tau_D:.0f}_ms.png'
                    ),
                    show_plot=True,
                )
            )
            self.assertTrue(output_path.is_file())
            self.assertEqual(4, len(results))
            self.assertEqual(4, len(axes))
            for result, axis in zip(results, axes):
                voltage = result['x_to_voltage'](result['x_grid'])
                np.testing.assert_allclose(
                    result['d_x'],
                    result['f'](voltage) / result['g'](voltage)
                    + result['z_grid'],
                )
                np.testing.assert_allclose(
                    result['d_z'], -result['z_grid'] / result['tau_hat'],
                )
                self.assertAlmostEqual(
                    0.0,
                    float(result['voltage_to_x'](
                        result['reference_voltage']
                    )),
                    places=10,
                )
                np.testing.assert_allclose(
                    result['fixed_points'][:, 0],
                    result['voltage_to_x'](
                        result['voltage_fixed_points'][:, 0]
                    ),
                )
                self.assertAlmostEqual(
                    result['tau_d'] / result['tau_m'],
                    result['tau_hat'],
                )
                self.assertAlmostEqual(
                    result['d_s'] / result['tau_m'], result['d_hat'],
                )
                self.assertEqual(r'Normalized coordinate $X$', axis.get_xlabel())
            plt.close(figure)

    def test_create_nmda_phase_portraits(self):
        results, figure, axes, output_path = create_nmda_phase_portraits(
            tau_d_values=(20, 70, 100.0, 200.), show_plot=True
        )
        self.assertTrue(output_path.is_file())
        self.assertGreater(output_path.stat().st_size, 0)
        self.assertEqual(4, len(results))
        self.assertEqual(4, len(axes))
        for axis, result in zip(axes, results):
            self.assertEqual(r'Membrane voltage $V$ (mV)', axis.get_xlabel())
            fixed_point_markers = [
                artist for artist in axis.collections
                if isinstance(artist, PathCollection)
            ]
            self.assertEqual(len(result['roots_mV']), len(fixed_point_markers))
            self.assertGreater(fixed_point_markers[0].get_facecolors().size, 0)
            np.testing.assert_allclose(
                [marker.get_offsets()[0, 0] for marker in fixed_point_markers],
                result['roots_mV'],
            )
            if len(fixed_point_markers) == 3:
                self.assertEqual(0, fixed_point_markers[1].get_facecolors().size)
                self.assertGreater(
                    fixed_point_markers[2].get_facecolors().size, 0
                )
        np.testing.assert_allclose(
            [result['tau_d'] for result in results],
            [20.0, 70.0, 100.0, 200.0],
        )
        for result in results:
            separatrix = result['separatrix']
            expected_branches = 2 if len(result['roots_mV']) == 3 else 0
            self.assertEqual(expected_branches, len(separatrix['branches']))
            if expected_branches == 0:
                continue
            self.assertLess(separatrix['stable_eigenvalue'], 0.0)
            for branch in separatrix['branches']:
                self.assertGreater(len(branch), 20)
                self.assertTrue(np.all(np.isfinite(branch)))
                self.assertGreater(
                    np.linalg.norm(branch[-1] - separatrix['saddle']),
                    np.linalg.norm(branch[0] - separatrix['saddle']),
                )
        plt.close(figure)

    def test_create_nmda_phase_portrais_additive_noise_transformation(self):
        results, figure, axes, output_path = (
            create_nmda_phase_portrais_additive_noise_transformation(
                tau_d_values=(0.2, 1.0, 10.0, 30.0), show_plot=True
            )
        )
        self.assertTrue(output_path.is_file())
        self.assertGreater(output_path.stat().st_size, 0)
        self.assertEqual(4, len(results))
        self.assertEqual(4, len(axes))
        for axis, result in zip(axes, results):
            self.assertEqual(r'Normalized coordinate $y$', axis.get_xlabel())
            voltage = result['voltage_mV']
            expected_h = result['rho'] - (
                (voltage - L) * (1.0 + A * np.exp(-B * voltage))
                / (E - voltage)
            )
            np.testing.assert_allclose(
                result['normalized_drift'](voltage), expected_h
            )
            self.assertTrue(np.all(np.diff(result['y']) > 0.0))
            np.testing.assert_allclose(
                result['y_to_voltage'](result['y']), voltage,
                rtol=0.0, atol=1e-10,
            )
        plt.close(figure)

    def test_look_for_bifurcation_in_phase_plane(self):
        results, figure, axes, output_path = create_nmda_phase_portraits(
            #tau_d_values=(30, 33, 36, 40),
            tau_d_values=(300, 330, 360, 400),
            output_path='nmda_phase_portraits_bifurcation_wide_velocity.png',
            reference_tau_d=350.0,
            velocity_limits=(-20.0, 20.0),
            show_plot=True,
        )
        self.assertEqual([1, 3, 3, 1], [len(r['roots_mV']) for r in results])
        plt.close(figure)

    def test_fixed_input_rate_tau_d_moves_fixed_points(self):
        low = compute_phase_plane_coordinates(
            tau_d=330.0, reference_tau_d=350.0,
        )
        high = compute_phase_plane_coordinates(
            tau_d=360.0, reference_tau_d=350.0,
        )
        self.assertGreater(high['rho'], low['rho'])
        self.assertGreater(high['roots_mV'][0], low['roots_mV'][0])
        self.assertLess(high['roots_mV'][1], low['roots_mV'][1])
        self.assertGreater(high['roots_mV'][2], low['roots_mV'][2])


if __name__ == '__main__':
    unittest.main()
