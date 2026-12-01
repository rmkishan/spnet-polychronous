# SPNET

A Python implementation of Izhikevich's spiking neural network with delayed
synapses and STDP, alongside the original C++ reference and MATLAB source.
`optimized_spnet.py` is the full-size runner; `spnet_core.py` contains the
shared timestep implementation used by the runner and the small deterministic
comparison harness.

## Run

From this directory, run the lightweight checks with:

```sh
python3 -m pytest -q
```

The full simulation is intentionally an explicit action because it runs for a
simulated day:

```sh
python3 optimized_spnet.py
```

## Polychronous groups

`polychronous.py` contains a compact timed-anchor simulation and an exhaustive
strong-anchor search based on `polychron.m.txt` and `polygroup.m.txt`. A group
simulation accepts zero-based Python neuron indices and anchor input steps;
reported firing and edge times use one-based simulation steps. Edges are
reported as `(pre_time, pre_neuron, PSP_arrival, post_neuron, post_time)`.
The detector is a starting implementation intended for small controlled
examples; it has not been validated against the MATLAB implementation on a
large saved network.

For a manually selected anchor set:

```python
import numpy as np
from optimized_spnet import build_network
from spnet_core import Spnet
from polychronous import simulate_group

sim = Spnet(build_network(np.random.default_rng(7)))
group = simulate_group(sim, anchors=[0, 1, 2], anchor_times=[0, 5, 11])
print(group.firings, group.edges, group.longest_path)
```

`find_polychronous_groups` enumerates strong anchor combinations using the
reference thresholds and path/usefulness criteria; exhaustive search can be
expensive on the full 1000-neuron network.

## Reference and scope

`spnet.cpp` is the primary SPNET reference. Its ordered excitatory delay
assignment is used by the Python network builder; `spnet.m.txt` assigns those
delays randomly. The deterministic C++/Python smoke comparison and its current
limits are described in [`VALIDATION.md`](VALIDATION.md). Random generators
are not expected to produce identical networks or input sequences.

The repository retains the earlier Python experiments and C++ artifacts for
reference. Polychronous-group detection is separate from the STDP simulation.
