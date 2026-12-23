"""MARLAS (Pan, Manjanna, Hsieh, arXiv 2207.07751) rebuilt from the paper for this project.

No public code exists, so every choice the paper leaves open is collected in ASSUMPTIONS
below. Report them with any result.

Everything the scripts write goes to runs/ (not tracked by git).
"""
from pathlib import Path

# Settings the paper states (training section).
PAPER = {
    'n_robots': 5,
    'map_size': (30, 30),
    'horizon': 200,           # H, steps per episode (the sampling budget)
    'gamma': 0.9,             # discount
    'comm_radius': 10,        # d_cr, cells; sensing radius = communication radius
    'avoid_radius': 2,        # d0, cells; collision avoidance switches on inside this
    'beta_col': -2.0,         # collision penalty per robot sharing a cell
    'batch_trajectories': 40,  # M, trajectories per policy update
    'hidden': (128, 128),     # two tanh layers, softmax over 8 moves
}

# Choices the paper does not state. Change them here, and say so in the report.
ASSUMPTIONS = {
    'visited_value': -0.1,    # "set to a negative value" once sampled; the value is not given
    'boundary': 'stay',       # a move off the map leaves the robot where it is
    'start_cell_consumed': True,  # the start cell's data is taken at reset, with no reward
    'gmm_components': (3, 6),  # training field: 3-6 Gaussian blobs (count not given)
    'gmm_sigma': (2.0, 6.0),  # blob widths in cells (not given)
    'history_len': 50,        # l; the paper uses 50 (and 2) in its communication tests, training value not given
    'p_false_negative': 0.05,  # chance a robot in range is not seen (rate not given)
    'p_false_positive': 0.0,  # seeing a robot that is not there: left out
    'range_metric': 'euclidean',  # distance used for the sensing/communication radius
    'starts_known': True,     # every robot knows all start cells at t = 0
    'feature_levels': (1, 3, 9),  # block sides in cells; each level is 3 x 3 blocks around the robot
    'learning_rate': 1e-3,    # Adam; not given
    'team_reward': True,      # each robot is trained on the team's mean reward per step ("averaged across robots")
    'avoid_in_training': True,  # the repulsion / random-move overrides also run during training (masked out of the gradient)
}


def check_out_dir(out):
    """Make the output folder and return it. Refuses to write into the folders that hold the code and results."""
    root = Path(__file__).resolve().parent.parent
    out = Path(out).expanduser().resolve()
    if out == root or (root in out.parents and out.relative_to(root).parts[0] != 'runs'):
        raise SystemExit(f'Write results to runs/..., not to {out}')
    out.mkdir(parents=True, exist_ok=True)
    return out
