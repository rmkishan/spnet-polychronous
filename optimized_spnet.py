"""Full-size SPNET runner using the same timestep implementation as the harness."""
import numpy as np

try:  # Support both direct execution and package-style import.
    from .spnet_core import Network, Spnet
except ImportError:
    from spnet_core import Network, Spnet


def build_network(rng=None):
    rng = np.random if rng is None else rng
    ne, ni, m, dmax = 800, 200, 100, 20
    n = ne + ni
    post = np.empty((n, m), dtype=np.int32)
    for i in range(n):
        targets = np.arange(n if i < ne else ne)
        if i < ne:
            targets = targets[targets != i]
        post[i] = rng.choice(targets, size=m, replace=False)
    delays = np.zeros((n, dmax, m), dtype=np.int32)
    lengths = np.zeros((n, dmax), dtype=np.int32)
    lengths[:ne] = m // dmax
    delays[:ne, :, :m//dmax] = np.arange(m, dtype=np.int32).reshape(dmax, m//dmax)
    lengths[ne:, 0] = m
    delays[ne:, 0, :] = np.arange(m)
    a = np.r_[np.full(ne, .02), np.full(ni, .1)]
    recovery = np.r_[np.full(ne, 8), np.full(ni, 2)]
    s = np.r_[np.full((ne, m), 6), np.full((ni, m), -5)]
    v = np.full(n, -65)
    return Network(ne, post, delays, lengths, a, recovery, s, v, .2*v)


def main():
    n, duration_seconds = 1000, 24 * 60 * 60
    sim = Spnet(build_network())
    for sec in range(duration_seconds):
        for _ in range(1000):
            external = np.zeros(n, dtype=np.float32)
            external[np.random.randint(0, n)] = 20.0
            sim.step(external)
        print(f"sec {sec}, firing rate = {len(sim.firings)/n:.2f}")
        sim.finish_second()


if __name__ == "__main__":
    main()
