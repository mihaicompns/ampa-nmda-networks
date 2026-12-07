import unittest
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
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
        voltage_limits=(-68.0, -17.0)):
    """Build the coordinates and vector field used by the 2D phase portrait."""
    if tau_d <= 0.0 or tau_r <= 0.0:
        raise ValueError('tau_d and tau_r must be positive')
    if voltage_limits[0] >= voltage_limits[1] or voltage_limits[1] >= E:
        raise ValueError(
            'voltage_limits must increase and remain below the NMDA reversal potential'
        )
    folds = [brentq(br, -65, -45), brentq(br, -45, -20)]
    rho = np.mean([req(voltage) for voltage in folds])
    roots = np.array([
        brentq(lambda voltage: req(voltage) - rho, left, right)
        for left, right in zip([L, *folds], [*folds, -1])
    ])
    voltage = np.linspace(*voltage_limits, number_of_points)
    y = cumulative_trapezoid(
        1 / (-voltage * sig(voltage)), voltage, initial=0
    )
    unshifted_voltage_to_y = PchipInterpolator(voltage, y)
    y -= unshifted_voltage_to_y(roots[1])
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
        show_plot=True):
    """Compute, save, and optionally display the deterministic NMDA phase portrait."""
    phase_plane = compute_phase_plane_coordinates(tau_d=tau_d, tau_r=tau_r)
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


def create_nmda_phase_portraits(
        tau_d_values=(0.2, 1.0, 10.0, 30.0),
        output_path='nmda_phase_portraits.png', *, tau_r=tL, show_plot=True,
        figure_title='Deterministic NMDA dynamics',
        voltage_limits=(-68.0, -17.0), show_voltage_axis=False,
        velocity_limits=(-3.0, 3.0)):
    """Create a 2-by-2 comparison of deterministic NMDA dynamics by tau_D."""
    if len(tau_d_values) != 4:
        raise ValueError('tau_d_values must contain exactly four values')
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
            tau_d=tau_d, tau_r=tau_r, voltage_limits=voltage_limits
        )
        result['velocity_limits'] = tuple(velocity_limits)
        result['separatrix'] = compute_saddle_separatrix(
            tau_d=tau_d, tau_r=tau_r, phase_plane=result,
            velocity_limit=max(abs(value) for value in velocity_limits),
        )
        results.append(result)
        _draw_nmda_2d_phase_plane(axis, result, show_legend=index == 0)
        if show_voltage_axis:
            secondary_axis = axis.secondary_xaxis(
                'top',
                functions=(result['y_to_voltage'], result['voltage_to_y']),
            )
            secondary_axis.set_xticks([-100.0, -70.0, -40.0, -10.0, -1.0])
            secondary_axis.set_xlabel(r'Membrane voltage $V$ (mV)')
            axis.set_title(rf'$\tau_D={tau_d:g}$', y=.88)
    output_path = Path(output_path)
    figure.savefig(output_path, dpi=175, bbox_inches='tight')
    if show_plot:
        plt.show()
    return results, figure, axes, output_path


def create_nmda_phase_portrais_additive_noise_transformation(
        tau_d_values=(0.2, 1.0, 10.0, 30.0),
        output_path='nmda_phase_portraits_additive_noise_transformation.png',
        *, tau_r=tL, show_plot=True):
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
    return create_nmda_phase_portraits(
        tau_d_values=tau_d_values,
        output_path=output_path,
        tau_r=tau_r,
        show_plot=show_plot,
        figure_title='NMDA dynamics in additive-noise coordinate $y$',
    )


def create_nmda_phase_portraits_additive_noise_transformation(
        tau_d_values=(0.2, 1.0, 10.0, 30.0),
        output_path='nmda_phase_portraits_additive_noise_transformation.png',
        *, tau_r=tL, show_plot=True):
    """Correctly spelled alias for the additive-noise phase portraits."""
    return create_nmda_phase_portrais_additive_noise_transformation(
        tau_d_values=tau_d_values,
        output_path=output_path,
        tau_r=tau_r,
        show_plot=show_plot,
    )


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
        result['arrow_d_epsilon'], color='#9aabb8', angles='xy',
        scale_units='xy', scale=3.5, pivot='mid', width=.0024,
        headwidth=3.5, headlength=4,
    )
    axis.axhline(
        0.0, color='#657786', lw=1.0, label=r'$\dot\epsilon=0$'
    )
    visible = (
        (result['epsilon_nullcline'] >= result['epsilon_limits'][0])
        & (result['epsilon_nullcline'] <= result['epsilon_limits'][1])
    )
    axis.plot(
        result['x_nullcline'][visible], result['epsilon_nullcline'][visible],
        '--', color='#7851a9', lw=1.8,
        label=r'$\dot x=0:\ \epsilon_T=x^3-x$',
    )
    for branch_index, branch in enumerate(result['separatrix_branches']):
        axis.plot(
            branch[:, 0], branch[:, 1], ':', color='#e07a1f', lw=2.8,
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
            tau_values=(0.2, 1.0, 10.0, 30.0), show_plot=True
        )
        self.assertTrue(output_path.is_file())
        self.assertGreater(output_path.stat().st_size, 0)
        self.assertEqual(4, len(result))
        self.assertEqual(4, len(axes))
        plt.close(figure)

    def test_create_nmda_phase_portraits(self):
        results, figure, axes, output_path = create_nmda_phase_portraits(
            tau_d_values=(20, 70, 100.0, 200.), show_plot=True
        )
        self.assertTrue(output_path.is_file())
        self.assertGreater(output_path.stat().st_size, 0)
        self.assertEqual(4, len(results))
        self.assertEqual(4, len(axes))
        for axis in axes:
            fixed_point_markers = [
                artist for artist in axis.collections
                if isinstance(artist, PathCollection)
            ]
            self.assertEqual(3, len(fixed_point_markers))
            self.assertGreater(fixed_point_markers[0].get_facecolors().size, 0)
            self.assertEqual(0, fixed_point_markers[1].get_facecolors().size)
            self.assertGreater(fixed_point_markers[2].get_facecolors().size, 0)
        np.testing.assert_allclose(
            [result['tau_d'] for result in results],
            [0.2, 1.0, 10.0, 30.0],
        )
        for result in results:
            separatrix = result['separatrix']
            self.assertEqual(2, len(separatrix['branches']))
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
        for result in results:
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
            velocity_limits=(-20.0, 20.0),
            show_plot=True,
        )
        plt.close(figure)


if __name__ == '__main__':
    unittest.main()
