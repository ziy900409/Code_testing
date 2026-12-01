"""Object-oriented figures from archived values; no show(), source reads or inference."""
import numpy as np
from matplotlib.figure import Figure


def trial_figure(result, title, unit):
    fig = Figure(figsize=(5, 5), layout='constrained')
    ax = fig.subplots()
    xy, geometry = result['xy'], result['geometry']
    ax.scatter(xy[:, 0], xy[:, 1], s=2, alpha=.2, color='#666666', rasterized=True)
    v, center = geometry['vertices'], geometry['center']
    ax.plot(v[:, 0], v[:, 1], color='#0072B2', linewidth=1.5)
    ax.scatter(*center, marker='+', color='#D55E00')
    for i in range(2):
        ends = center + np.array([-1, 1])[:, None] * geometry['semiaxes'][i] * geometry['eigenvectors'][:, i]
        ax.plot(ends[:, 0], ends[:, 1], color='#D55E00', linewidth=.8)
    ax.set(xlabel=f'Relative X ({unit})', ylabel=f'Relative Y ({unit})',
           title=f'{title}\nReported area={result["reported_area"]:.6g} {unit}²')
    ax.set_aspect('equal', adjustable='box')
    return fig


def condition_figure(table, task, unit):
    fig = Figure(figsize=(6, 4), layout='constrained')
    ax = fig.subplots()
    x = np.arange(4)
    for values in table['matrix']:
        ax.plot(x, values, 'o-', alpha=.55, linewidth=.7, markersize=3)
    ax.set_xticks(x, table['conditions'])
    ax.set(xlabel='Condition', ylabel=f'Mean trial ellipse area ({unit}²)', title=task)
    return fig


def participant_overview(items, title, unit):
    fig = Figure(figsize=(12, 3.5), layout='constrained')
    axes = fig.subplots(1, 4, sharex=True, sharey=True)
    colors = ['#0072B2', '#D55E00', '#009E73', '#CC79A7']
    for ax, condition, color in zip(axes, ['I', 'B', 'HS', 'DA'], colors):
        for item in items:
            if item['condition'] != condition:
                continue
            v = item['result']['geometry']['vertices']
            ax.plot(v[:, 0], v[:, 1], linewidth=1, alpha=.7, color=color)
        ax.set(title=condition, xlabel=f'Relative X ({unit})')
        ax.set_aspect('equal', adjustable='box')
    axes[0].set_ylabel(f'Relative Y ({unit})')
    fig.suptitle(title)
    return fig
