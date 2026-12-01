# Deterministic SPNET validation (phase 1)

Run from this directory:

```sh
python3 -m pytest -q tests/test_validation.py
g++ -std=c++17 validation_reference.cpp -o /tmp/spnet-reference
/tmp/spnet-reference
```

`validation_reference.cpp` is a compact C++ stepper transcribed in the timestep
order of `spnet.cpp`; the test compiles and runs it, then compares its trace to
`spnet_core.Spnet` on the same four-neuron fixture. The fixture uses three
excitatory neurons, one inhibitory neuron, explicit connections and delays,
specified weights and states, and four zero-input timesteps. The first neuron
starts above threshold, so the run exercises reset, firing history, delayed
propagation, LTP/LTD decay, and derivative updates.

`optimized_spnet.py` now has a main guard, so importing it does not start the
24-hour run. It builds the full-size network and delegates all timesteps and
second-boundary updates to `spnet_core.Spnet`, the same stepper used by tests.

The current test compares connectivity, delay layout and presynaptic mapping,
then compares fired indices, input current, voltage, recovery, full LTP/LTD,
weights, derivatives, and firing-buffer contents after each of four steps.
Python tests also exercise a second-boundary weight update. The cross-language
trace does not yet cross a one-second boundary or compare overflow behavior.

The two implementations intentionally use C++ `float` and NumPy `float32`
state, with test tolerances for minor arithmetic-order differences. Random
generation is not involved. This is a short harness smoke test, not model
validation or a full simulation comparison.
