"""Small Python implementation of Izhikevich's polygroup simulation."""
from dataclasses import dataclass
from itertools import combinations

import numpy as np


@dataclass
class Group:
    anchors: tuple
    anchor_times: tuple
    firings: list
    edges: list
    longest_path: int


def simulate_group(sim, anchors, anchor_times, steps=150, recent_window=10):
    """Simulate a silent network after timed anchor spikes.

    This follows polygroup.m: anchors inject current 1000, the membrane starts
    at -70 mV, and an edge records a recent positive presynaptic PSP associated
    with a later postsynaptic firing. Edge rows are (pre_time, pre_neuron,
    psp_arrival, post_neuron, post_time), all times are one-based like MATLAB.
    """
    anchors, anchor_times = tuple(map(int, anchors)), tuple(map(int, anchor_times))
    if len(anchors) != len(anchor_times) or not anchors:
        raise ValueError("anchors and anchor_times must be nonempty and equal length")
    if any(x < 0 or x >= sim.n for x in anchors):
        raise ValueError("anchor neuron index out of range")
    if any(x < 0 or x >= steps for x in anchor_times):
        raise ValueError("anchor time must be in [0, steps)")

    v = np.full(sim.n, -70.0)
    u = .2 * v
    last_fired = np.full(sim.n, -steps, dtype=np.int32)
    current = np.zeros((sim.n, steps + sim.dmax + 1), dtype=np.float64)
    for neuron, time in zip(anchors, anchor_times):
        current[neuron, time] += 1000.0

    firings, edges = [], []
    for t in range(1, steps + 1):
        inp = current[:, t-1]
        v += .5 * ((.04*v + 5)*v + 140 - u + inp)
        v += .5 * ((.04*v + 5)*v + 140 - u + inp)
        u += sim.a * (.2*v - u)
        fired = np.flatnonzero(v >= 30)
        for post in fired:
            v[post] = -65
            u[post] += sim.d[post]
            last_fired[post] = t
            firings.append((t, int(post)))

            for dd in range(sim.dmax):
                syns = sim.delays[post, dd, :sim.delays_length[post, dd]]
                targets = sim.post[post, syns]
                np.add.at(current[:, t + dd], targets, sim.s[post, syns])

            for j, pre in enumerate(sim.I_pre[post]):
                syn = sim.pre_syn[post][j]
                arrival = int(last_fired[pre] + sim.D_pre[post][j] + 1)
                if (arrival < t and arrival > t - recent_window and
                        sim.s[pre, syn] > 0):
                    edges.append((int(last_fired[pre]), int(pre), arrival,
                                  int(post), t))

    path_length = np.zeros(sim.n, dtype=np.int32)
    for _, pre, _, post, _ in edges:
        path_length[post] = max(path_length[post], path_length[pre] + 1)
    return Group(anchors, anchor_times, firings, edges, int(path_length.max(initial=0)))


def find_polychronous_groups(sim, anchor_width=3, steps=150,
                             min_group_path=7, sm=10.0):
    """Enumerate strong excitatory anchor sets and retain useful groups."""
    threshold = .95 * sm
    groups = []
    for mother in range(sim.ne):
        candidates = []
        for j, pre in enumerate(sim.I_pre[mother]):
            syn = sim.pre_syn[mother][j]
            if pre < sim.ne and sim.s[pre, syn] > threshold:
                candidates.append((pre, sim.D_pre[mother][j]))
        for selected in combinations(candidates, anchor_width):
            anchors = tuple(x[0] for x in selected)
            times = tuple(sim.dmax - 1 - x[1] for x in selected)
            group = simulate_group(sim, anchors, times, steps=steps)
            useful = [sum(edge[1] == anchor for edge in group.edges) for anchor in anchors]
            if group.longest_path >= min_group_path and all(x >= 2 for x in useful):
                groups.append(group)
    return groups
