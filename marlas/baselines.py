"""Simple baselines to compare MARLAS against.

random_policy and greedy_policy see the true current field (what has been sampled by anyone),
which is more than a MARLAS robot knows, so they are generous comparisons. belief_greedy is
the fair one: it knows exactly what a MARLAS robot knows (its TeamKnowledge).
"""
import numpy as np

from marlas.env import MOVES


def random_policy(env, rng):
    return rng.integers(0, len(MOVES), size=env.n)


def greedy_policy(env, rng):
    """Each robot moves to its most valuable neighbouring cell (ties broken at random);
    cells a teammate already claimed this step count as used up."""
    actions = np.zeros(env.n, dtype=int)
    claimed = set()
    for i in rng.permutation(env.n):
        best, choices = -np.inf, []
        for a, (dr, dc) in enumerate(MOVES):
            r, c = env.pos[i, 0] + dr, env.pos[i, 1] + dc
            if not (0 <= r < env.h and 0 <= c < env.w):
                continue
            v = env.visited_value if (r, c) in claimed else env.field[r, c]
            if v > best:
                best, choices = v, [a]
            elif v == best:
                choices.append(a)
        actions[i] = rng.choice(choices)
        dr, dc = MOVES[actions[i]]
        claimed.add((env.pos[i, 0] + dr, env.pos[i, 1] + dc))
    return actions


def belief_greedy(env, team, rng):
    """Each robot moves to the neighbouring cell its own reward-map belief rates highest
    (ties at random). No shared claims: robots can't see each other's choices."""
    actions = np.zeros(env.n, dtype=int)
    for i in range(env.n):
        best, choices = -np.inf, []
        for a, (dr, dc) in enumerate(MOVES):
            r, c = env.pos[i, 0] + dr, env.pos[i, 1] + dc
            if not (0 <= r < env.h and 0 <= c < env.w):
                continue
            v = team.reward[i, r, c]
            if v > best:
                best, choices = v, [a]
            elif v == best:
                choices.append(a)
        actions[i] = rng.choice(choices)
    return actions


def run_episode(env, policy, rng, starts=None):
    """Run one episode; returns rewards (T, n) and the robots' paths."""
    env.reset(starts)
    rewards, done = [], False
    while not done:
        _, r, done = env.step(policy(env, rng))
        rewards.append(r)
    return np.array(rewards), env.paths
