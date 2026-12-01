"""Small configurable SPNET stepper, preserving the C++ timestep order."""
from dataclasses import dataclass
import numpy as np


@dataclass
class Network:
    ne: int
    post: np.ndarray
    delays: np.ndarray
    delays_length: np.ndarray
    a: np.ndarray
    d: np.ndarray
    s: np.ndarray
    v: np.ndarray
    u: np.ndarray


class Spnet:
    def __init__(self, net, buffer_capacity=100000):
        self.post = np.asarray(net.post, dtype=np.int32)
        self.delays = np.asarray(net.delays, dtype=np.int32)
        self.delays_length = np.asarray(net.delays_length, dtype=np.int32)
        self.a = np.asarray(net.a, dtype=np.float32).copy()
        self.d = np.asarray(net.d, dtype=np.float32).copy()
        self.s = np.asarray(net.s, dtype=np.float32).copy()
        self.sd = np.zeros_like(self.s)
        self.v = np.asarray(net.v, dtype=np.float32).copy()
        self.u = np.asarray(net.u, dtype=np.float32).copy()
        self.ne = net.ne
        self.m = self.post.shape[1]
        self.n = len(self.v)
        self.dmax = self.delays.shape[1]
        self.ltp = np.zeros((self.n, 1001 + self.dmax), dtype=np.float32)
        self.ltd = np.zeros(self.n, dtype=np.float32)
        self.inputs = np.zeros(self.n, dtype=np.float32)
        self.capacity = buffer_capacity
        self.firings = [(-self.dmax, 0)]
        self.last_fired = []
        self.t = 0
        self._build_pre()

    def _build_pre(self):
        self.N_pre = np.zeros(self.n, dtype=np.int32)
        self.I_pre = [[] for _ in range(self.n)]
        self.D_pre = [[] for _ in range(self.n)]
        self.pre_syn = [[] for _ in range(self.n)]
        for pre in range(self.ne):
            for syn, target in enumerate(self.post[pre]):
                self.I_pre[target].append(pre)
                self.pre_syn[target].append(syn)
                self.D_pre[target].append(next(dd for dd in range(self.dmax)
                    if syn in self.delays[pre, dd, :self.delays_length[pre, dd]]))
        for target in range(self.n):
            self.N_pre[target] = len(self.I_pre[target])

    def step(self, external):
        """Advance one C++ timestep; external is the predetermined input vector."""
        t = self.t % 1000
        self.inputs = np.asarray(external, dtype=np.float32).copy()
        fired = np.flatnonzero(self.v >= 30).tolist()
        for i in fired:
            self.v[i] = -65
            self.u[i] += self.d[i]
            self.ltp[i, t + self.dmax] = .1
            self.ltd[i] = .12
            for j, pre in enumerate(self.I_pre[i]):
                syn = self.pre_syn[i][j]
                self.sd[pre, syn] += self.ltp[pre, t + self.dmax - self.D_pre[i][j] - 1]
        self.last_fired = fired
        # Preserve optimized_spnet.py's overflow policy (drop the batch).
        if len(self.firings) + len(fired) >= self.capacity:
            self.firings = self.firings[:1]
        else:
            self.firings.extend((t, i) for i in fired)
        k = len(self.firings) - 1
        while k > 0 and t - self.firings[k][0] < self.dmax:
            age = t - self.firings[k][0]
            pre = self.firings[k][1]
            syns = self.delays[pre, age, :self.delays_length[pre, age]]
            targets = self.post[pre, syns]
            np.add.at(self.inputs, targets, self.s[pre, syns])
            if pre < self.ne:
                self.sd[pre, syns] -= self.ltd[targets]
            k -= 1
        # Two sequential half steps, as in spnet.cpp (float32 state).
        self.v += np.float32(.5) * ((np.float32(.04)*self.v+5)*self.v+140-self.u+self.inputs)
        self.v += np.float32(.5) * ((np.float32(.04)*self.v+5)*self.v+140-self.u+self.inputs)
        self.u += self.a * (np.float32(.2)*self.v-self.u)
        self.ltp[:, t+self.dmax+1] = np.float32(.95)*self.ltp[:, t+self.dmax]
        self.ltd *= np.float32(.95)
        self.t += 1
        return fired

    def finish_second(self, sm=10.0):
        """Apply the original end-of-second LTP and firing-buffer rollover."""
        self.ltp[:, :self.dmax+1] = self.ltp[:, 1000:1001+self.dmax]
        k = len(self.firings) - 1
        while k > 0 and (1000 - self.firings[k][0] < self.dmax):
            k -= 1
        if len(self.firings) - k > 1:
            kept = self.firings[k+1:]
            self.firings = [(-self.dmax, 0)] + [(t-1000, i) for t, i in kept]
        else:
            self.firings = [(-self.dmax, 0)]
        self.s[:self.ne] += np.float32(.01) + self.sd[:self.ne]
        self.sd[:self.ne] *= np.float32(.9)
        self.s[:self.ne] = np.clip(self.s[:self.ne], 0.0, sm)

    def snapshot(self):
        return {k: getattr(self, k) for k in ('post','delays','delays_length','N_pre','I_pre','D_pre','v','u','inputs','ltp','ltd','s','sd')}

