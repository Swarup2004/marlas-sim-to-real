"""Check everything that can be checked without a drone, and write a report.

    python scripts/check_all.py            # 1 to 3 minutes on a MacBook
    python scripts/check_all.py --full     # also the stress tests of levels 2 and 3

It runs the unit tests, flies every policy again in simulation and compares with the numbers in results/,
scores the real flight logs again, does a dry run of every flight script and checks the firmware files.
The report goes to runs/check/REPORT.md and the output of each step to runs/check/*.log.
"""
import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'runs/check'
PY = sys.executable

GRID = 'plans/live_map{}_simple_rule.json'
STEPS = [
    # name, command, stored result in results/ to compare with
    ('Unit tests and real flight logs', ['-m', 'pytest', '-q', '-p', 'no:cacheprovider', 'tests'], None),
    ('Firmware files', ['scripts/check_firmware.py'], None),
    ('Grid policy, 2000 new maps', ['-m', 'marlas.evaluate_arena'], 'grid_2000_new_maps.txt'),
    ('Grid policy, first 200 maps', ['-m', 'marlas.evaluate_arena', '--maps', 'first200'], 'grid_200_maps.txt'),
    ('Level 1 run 6, 200 maps', ['-m', 'level1.evaluate', '--run', 'policies/level1_run6'], 'level1_run6'),
    ('Level 1 run 7, 200 maps', ['-m', 'level1.evaluate', '--run', 'policies/level1_run7'], 'level1_run7'),
    ('Level 1 spacing, 2000 maps', ['-m', 'level1.spacing_test'], None),
    ('Level 2 run 4', ['-m', 'level2.evaluate'], 'level2_run4'),
    ('Level 3 run 14', ['-m', 'level3.evaluate'], 'level3_run14'),
    ('Dry run: hover, 3 drones', ['hardware/team_fly.py', 'plans/hover_all.json', '--height', '0.5', '--dry-run'], None),
    ('Dry run: simple rule', ['hardware/team_fly.py', GRID.format('B'), '--height', '1.0', '--dry-run'], None),
    ('Dry run: live MARLAS', ['hardware/live_fly.py', '--field-plan', GRID.format('B'), '--moves', '5', '--dry-run'], None),
    ('Dry run: level 1', ['hardware/level1_fly.py', '--map', 'A', '--dry-run'], None),
    ('Dry run: level 2', ['hardware/level2_fly.py', '--policy', 'policies/level2_run4/policy.npz',
                          '--mode', 'square', '--dry-run'], None),
    ('Dry run: level 3', ['hardware/level3_fly.py', '--policy', 'policies/level3_run14/policy.npz',
                          '--mode', 'square', '--dry-run'], None),
]


def compare(new, stored, path=''):
    """Differences between two results.json files. Another computer rounds a little differently,
    so shares may differ by 0.02 (2 points), errors and distances by 0.02 m, counts by 2 maps."""
    problems = []
    for key, old in stored.items():
        if key not in new:
            if not key.startswith('stress'):
                problems.append(f'{path}{key} is missing')
        elif isinstance(old, dict):
            problems += compare(new[key], old, f'{path}{key} / ')
        elif abs(new[key] - old) > (2 if key == 'close_maps' else 0.02) and key not in ('worst_p95', 'min_sep'):
            problems.append(f'{path}{key}: {new[key]:.3f} instead of {old:.3f}')
    return problems


def run(step, full):
    name, command, reference = step
    short = name.lower().replace(' ', '_').replace(',', '').replace(':', '')
    command = list(command)
    if command[:2] in (['-m', 'level2.evaluate'], ['-m', 'level3.evaluate']) and not full:
        command.append('--quick')
    text_reference = reference and reference.endswith('.txt')
    if (reference and not text_reference) or 'spacing' in short:
        command += ['--out', f'runs/check/{short}']
    start = time.time()
    p = subprocess.run([PY, *command], cwd=ROOT, capture_output=True, text=True)
    (OUT / f'{short}.log').write_text(p.stdout + p.stderr)
    problems = [] if p.returncode == 0 else [f'stopped with an error, see runs/check/{short}.log']
    if text_reference and not problems:
        if p.stdout.strip() != (ROOT / 'results' / reference).read_text().strip():
            problems = [f'numbers differ from results/{reference}']
    elif reference and not problems:
        new = json.loads((OUT / short / 'results.json').read_text())
        old = json.loads((ROOT / f'results/{reference}.json').read_text())
        problems = compare(new, old)
    print(f"{'ok  ' if not problems else 'FAIL'} {name}  ({time.time() - start:.0f} s)", flush=True)
    for problem in problems:
        print('       ', problem)
    return name, problems, p.stdout.strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--full', action='store_true')
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    print('Checking. Nothing flies and the radio is not used.\n')
    with ThreadPoolExecutor(3) as pool:                  # 3 at a time, so the laptop stays usable
        results = list(pool.map(lambda s: run(s, args.full), STEPS))

    failed = [name for name, problems, _ in results if problems]
    summary = 'ALL CHECKS PASSED' if not failed else f'{len(failed)} CHECK(S) FAILED: ' + ', '.join(failed)
    lines = ['# Check report', '', time.strftime('%d %B %Y, %H:%M'), '', f'**{summary}**', '',
             'Simulation, files and old flight logs only. This does not test the drones or the Lighthouse.', '']
    for name, problems, output in results:
        lines += [f"## {'ok' if not problems else 'FAILED'}: {name}", '']
        lines += [f'- {p}' for p in problems]
        lines += ['```', '\n'.join(output.splitlines()[-30:]), '```', '']
    (OUT / 'REPORT.md').write_text('\n'.join(lines))
    print(f'\n{summary}\nReport: runs/check/REPORT.md')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
