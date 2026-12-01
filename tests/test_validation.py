import sys
import subprocess
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spnet_core import Network, Spnet
from polychronous import find_polychronous_groups


def fixture():
    # 3 excitatory, 1 inhibitory; two synapses each, D=2.
    post = np.array([[1, 2], [2, 3], [0, 1], [0, 1]], dtype=np.int32)
    delays = np.zeros((4, 2, 2), dtype=np.int32)
    delays[0, 0, 0], delays[0, 1, 0] = 0, 1
    delays[1, 0, 0], delays[1, 1, 0] = 0, 1
    delays[2, 0, 0], delays[2, 1, 0] = 0, 1
    delays[3, 0, :] = [0, 1]
    lengths = np.array([[1, 1], [1, 1], [1, 1], [2, 0]], dtype=np.int32)
    s = np.array([[6, 6], [6, 6], [6, 6], [-5, -5]], dtype=np.float32)
    v = np.array([30, -65, -65, -65], dtype=np.float32)
    return Network(3, post, delays, lengths, np.array([.02]*3+[.1]),
                   np.array([8]*3+[2]), s, v, np.array([-13]*4))


def test_fixture_structure_and_step_are_deterministic():
    sim = Spnet(fixture())
    assert sim.N_pre.tolist() == [1, 2, 2, 1]
    assert sim.I_pre == [[2], [0, 2], [0, 1], [1]]
    assert sim.D_pre == [[0], [0, 1], [1, 0], [1]]
    assert sim.step(np.zeros(4, dtype=np.float32)) == [0]
    assert sim.last_fired == [0]
    assert sim.firings[-1] == (0, 0)
    assert sim.inputs.tolist() == [0.0, 6.0, 0.0, 0.0]
    assert sim.ltp[0, 3] == np.float32(.095)
    assert np.isclose(sim.ltd[0], .114, rtol=1e-6, atol=1e-7)


def test_comparator_reports_first_difference():
    expected = np.array([1., 2.])
    actual = np.array([1., 2.01])
    mismatch = np.flatnonzero(~np.isclose(expected, actual, rtol=1e-6, atol=1e-6))
    assert mismatch.tolist() == [1]


def test_second_rollover_and_weight_update():
    sim = Spnet(fixture())
    sim.sd[0, 0] = 0.5
    sim.sd[3, 0] = -0.5
    sim.finish_second()
    assert sim.s[0, 0] == np.float32(6.51)
    assert sim.s[3, 0] == np.float32(-5.0)  # inhibitory weights are not updated
    assert sim.sd[0, 0] == np.float32(.45)
    assert sim.firings == [(-2, 0)]


def test_polychronous_group_records_timed_causal_chain():
    net = fixture()
    # Two strong anchors converge on two neurons with different delays.
    net.post[0] = [3, 2]
    net.post[1] = [2, 3]
    net.delays[0, 0, :] = 0
    net.delays[0, 1, :] = [0, 1]
    net.delays_length[0] = [0, 2]
    net.delays[1, 0, :] = [0, 1]
    net.delays[1, 1, :] = 0
    net.delays_length[1] = [2, 0]
    net.s[0] = 15
    net.s[1] = 15
    groups = find_polychronous_groups(
        Spnet(net), anchor_width=2, steps=30, min_group_path=1)
    assert len(groups) == 1
    group = groups[0]
    assert group.anchors == (0, 1)
    assert group.anchor_times == (0, 1)
    assert (5, 2) in group.firings and (5, 3) in group.firings
    assert group.edges == [
        (1, 0, 3, 2, 5), (2, 1, 3, 2, 5),
        (1, 0, 3, 3, 5), (2, 1, 3, 3, 5),
    ]
    assert group.longest_path == 1


def assert_float_match(name, expected, actual, rtol=2e-6, atol=2e-6):
    expected = np.asarray(expected, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    close = np.isclose(expected, actual, rtol=rtol, atol=atol)
    if not np.all(close):
        idx = tuple(np.argwhere(~close)[0])
        abs_err = np.abs(expected-actual)
        rel_err = abs_err / np.maximum(np.abs(expected), np.finfo(float).tiny)
        raise AssertionError(
            f"{name} mismatch at {idx}: C++={expected[idx]} Python={actual[idx]}; "
            f"max_abs={abs_err.max()} max_rel={rel_err.max()}")


def test_cpp_and_python_deterministic_trace(tmp_path):
    root = Path(__file__).resolve().parents[1]
    exe = tmp_path / "spnet-reference"
    subprocess.run(["g++", "-std=c++17", str(root / "validation_reference.cpp"), "-o", str(exe)], check=True)
    cpp_lines = subprocess.check_output([str(exe)], text=True).splitlines()
    static = cpp_lines[0].split(',')
    net = fixture()
    cursor = 1
    cpp_post = np.array([int(x) for x in static[cursor:cursor+8]]).reshape(4, 2); cursor += 8
    cpp_dl = np.array([int(x) for x in static[cursor:cursor+8]]).reshape(4, 2); cursor += 8
    cpp_delays = np.array([int(x) for x in static[cursor:cursor+16]]).reshape(4, 2, 2); cursor += 16
    cpp_a = np.array([float(x) for x in static[cursor:cursor+4]]); cursor += 4
    cpp_d = np.array([float(x) for x in static[cursor:cursor+4]]); cursor += 4
    cpp_s = np.array([float(x) for x in static[cursor:cursor+8]]); cursor += 8
    cpp_v = np.array([float(x) for x in static[cursor:cursor+4]]); cursor += 4
    cpp_u = np.array([float(x) for x in static[cursor:cursor+4]]); cursor += 4
    triples = [tuple(map(int, static[i:i+4])) for i in range(cursor, len(static), 4)]
    sim = Spnet(fixture())
    np.testing.assert_array_equal(cpp_post, net.post)
    np.testing.assert_array_equal(cpp_dl, net.delays_length)
    np.testing.assert_array_equal(cpp_delays, net.delays)
    assert_float_match('initial a', cpp_a, net.a)
    assert_float_match('initial d', cpp_d, net.d)
    assert_float_match('initial s', cpp_s, net.s.ravel())
    assert_float_match('initial v', cpp_v, net.v)
    assert_float_match('initial u', cpp_u, net.u)
    python_triples = [(target, pre, sim.D_pre[target][j], sim.pre_syn[target][j])
                      for target in range(sim.n) for j, pre in enumerate(sim.I_pre[target])]
    assert triples == python_triples
    for t, line in enumerate(cpp_lines[1:]):
        tok = line.split(','); assert tok[0] == 'T' and int(tok[1]) == t
        sections = {}; pos = 2
        while pos < len(tok):
            label = tok[pos]; pos += 1
            if label == 'F':
                count = int(tok[pos]); pos += 1
                sections[label] = [int(x) for x in tok[pos:pos+count]]; pos += count
            elif label == 'BUF':
                count = int(tok[pos]); pos += 1
                sections[label] = [tuple(map(int, tok[i:i+2])) for i in range(pos, pos+count*2, 2)]
                pos += count*2
            else:
                size = {'I':4,'V':4,'U':4,'LTD':4,'SD':8,'SYN':8,'LTP':4*(1001+2)}[label]
                sections[label] = np.array([float(x) for x in tok[pos:pos+size]])
                pos += size
        fired = sim.step(np.zeros(4, dtype=np.float32))
        assert fired == sections['F']
        assert sim.firings == sections['BUF']
        assert_float_match('I', sections['I'], sim.inputs)
        assert_float_match('v', sections['V'], sim.v, atol=2e-5)
        assert_float_match('u', sections['U'], sim.u, atol=2e-5)
        assert_float_match('LTD', sections['LTD'], sim.ltd)
        assert_float_match('sd', sections['SD'], sim.sd.ravel())
        assert_float_match('s', sections['SYN'], sim.s.ravel())
        assert_float_match('LTP', sections['LTP'], sim.ltp.ravel(), atol=2e-7)

