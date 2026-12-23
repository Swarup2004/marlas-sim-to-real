"""Draw the figures of the docs again from the logs: python scripts/make_figures.py"""
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'docs/figures'
BLUE, ORANGE, GREEN = '#2a78d6', '#eb6834', '#1baf7a'
INK, GREY = '#0b0b0b', '#52514e'

# map: live MARLAS flight, its plan, simple rule flight
FLIGHTS = {
    'A': ('2026-11-10_193216', '2026-11-10_193136', '2026-11-10_193753'),
    'B': ('2026-11-10_190532', '2026-11-10_190451', '2026-11-10_190720'),
    'C': ('2026-11-10_194046', '2026-11-10_194005', '2026-11-10_195226'),
}


def cell_centre(cell):
    return (cell[0] - 2) * 0.5, (cell[1] - 2) * 0.5


def clean(ax):
    ax.tick_params(colors=GREY)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)


def draw_flight(ax, title, stamp, plan_file):
    plan = json.loads((ROOT / plan_file).read_text())
    field = np.array(plan['field'])
    # rows go along +x and columns along +y, the picture wants [y, x]
    ax.imshow(field.T, origin='lower', extent=[-1.25, 1.25, -1.25, 1.25], cmap='Greys', vmin=0, vmax=1.6 * field.max())
    for k in np.arange(-1.25, 1.26, 0.5):
        ax.axvline(k, color='white', lw=2, zorder=1)
        ax.axhline(k, color='white', lw=2, zorder=1)
    cells = {tuple(c) for path in plan['paths'] for c in path}
    for c in cells:
        x, y = cell_centre(c)
        ax.add_patch(plt.Rectangle((x - 0.25, y - 0.25), 0.5, 0.5, fill=False, ec=GREY, lw=1, ls=(0, (2, 2)), zorder=2))
    offsets = [(-9, 7), (7, -12), (7, 7)]            # so the move numbers do not cover each other
    for k, colour in enumerate((BLUE, ORANGE, GREEN)):
        with open(next((ROOT / 'flights').glob(f'{stamp}_cf{k + 1}_team_r{k}.csv'))) as f:
            track = np.array([[float(r['x']), float(r['y'])] for r in csv.DictReader(f) if float(r['z']) > 0.15])
        ax.plot(track[:, 0], track[:, 1], color=colour, lw=2, zorder=4)
        points = [cell_centre(c) for c in plan['paths'][k]]
        ax.scatter(*zip(*points[1:]), s=60, color=colour, ec='white', lw=2, zorder=5)
        ax.scatter(*points[0], s=110, marker='s', color=colour, ec='white', lw=2, zorder=5)
        ax.annotate(f'cf{k + 1}', points[0], xytext=(0, -18), textcoords='offset points', ha='center', weight='bold', zorder=7)
        numbers = {}
        for i, p in enumerate(points[1:], 1):
            numbers.setdefault(p, []).append(str(i))
        for p, text in numbers.items():
            ax.annotate(','.join(text), p, xytext=offsets[k], textcoords='offset points', ha='center',
                        fontsize=8.5, color=colour, weight='bold', zorder=6)
    value = sum(field[c] for c in cells) / field.sum()
    ax.set_title(f'{title}\n{len(cells)} cells, {100 * value:.1f}% of the map value', fontsize=11, loc='left')
    ax.set(xlim=(-1.3, 1.3), ylim=(-1.3, 1.3), xlabel='x (m), right', ylabel='y (m), forward (nose)')
    ax.tick_params(colors=GREY)
    for s in ax.spines.values():
        s.set_visible(False)


def flights():
    for name, (live, live_plan, simple) in FLIGHTS.items():
        fig, axes = plt.subplots(1, 2, figsize=(11, 5.6))
        draw_flight(axes[0], 'Live MARLAS', live, f'flights/{live_plan}_live_plan.json')
        draw_flight(axes[1], 'Simple rule', simple, f'plans/live_map{name}_simple_rule.json')
        fig.suptitle(f'Map {name}, real flights seen from above, 1 m height, 10 Nov 2026', x=0.06, ha='left')
        fig.text(0.06, 0.012, 'Square = start, dot = cell centre (number = move). Darker = more value. '
                 'Dashed = visited cell. Lines = measured track.', fontsize=8.5, color=GREY)
        fig.tight_layout(rect=[0, 0.05, 1, 0.97])
        fig.savefig(OUT / f'topview_map{name}.png', dpi=130)
        plt.close(fig)


def level1_training():
    """Score and close passes of runs 6 and 7 on the validation maps."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for name, colour, label in (('level1_run6', BLUE, 'run 6 (from nothing)'), ('level1_run7', ORANGE, 'run 7 (warm start)')):
        with open(ROOT / f'policies/{name}/log.csv') as f:
            log = list(csv.DictReader(f))
        u = [int(r['update']) for r in log]
        axes[0].plot(u, [100 * float(r['val_score']) for r in log], color=colour, lw=2, label=label)
        first = [r for r in log if int(r['update']) <= 400]
        axes[1].plot([int(r['update']) for r in first], [100 * float(r['close_pass_share']) for r in first],
                     color=colour, lw=2, marker='o', ms=4, label=label)
    axes[1].plot([0, 20], [100, 45], color=ORANGE, lw=2, ls=':')
    axes[1].annotate('100% right after\nthe warm start', (0, 100), xytext=(35, 88), color=GREY, fontsize=9)
    axes[0].set(title='Value collected (%)', xlabel='update', ylim=(50, 100))
    axes[1].set(title='Maps with a pass under 0.35 m (%), first 400 updates', xlabel='update', ylim=(-2, 104))
    for ax in axes:
        ax.title.set_fontsize(10.5)
        ax.grid(axis='y', color='#e6e5e1', lw=0.8)
        ax.legend(frameon=False, loc='lower right' if ax is axes[0] else 'center right', fontsize=9)
        clean(ax)
    fig.tight_layout()
    fig.savefig(OUT / 'level1_training.png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    flights()
    level1_training()
    print('figures written to docs/figures/')
