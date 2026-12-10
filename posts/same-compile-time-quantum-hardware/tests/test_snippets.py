"""Offline test of matched_budget_hardware.py (the post's three Reproduce steps), end to end with no network:

- the 4colors compile returns the input circuit unchanged (tests/canned.py);
- `QiskitRuntimeService().least_busy(...)` returns Qiskit's offline fake device FakeFez (no IBM account);
- `SamplerV2` returns FIXED, hand-written counts (no QPU, no simulation).

Qiskit's own level 3 compile (the script's comparison arm) runs locally as printed. Nothing is sent anywhere."""
import random
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parents[1]

_rng = random.Random(48)
SECRET = "".join(_rng.choice("01") for _ in range(47))   # the script's hidden string


class _Pub:
    def __init__(self, counts):
        self._counts = counts

    def join_data(self):
        return SimpleNamespace(get_counts=lambda: dict(self._counts))


class FixedSampler:
    """Hand-written counts per hardware job, in the order the script runs its jobs."""
    jobs = []          # one list of counts dicts per sampler.run call
    runs = []

    def __init__(self, mode=None):
        self.mode = mode
        self.options = SimpleNamespace(dynamical_decoupling=SimpleNamespace(enable=False))

    def run(self, pubs, shots=None):
        FixedSampler.runs.append({"pubs": list(pubs), "shots": shots, "dd": self.options.dynamical_decoupling.enable})
        counts = FixedSampler.jobs[len(FixedSampler.runs) - 1](list(pubs))
        return SimpleNamespace(result=lambda: [_Pub(c) for c in counts])


def _bv_counts(k):
    """Four PUBs of 2000 shots: k[i] shots read the hidden string, the rest read all zeros."""
    return lambda pubs: [{SECRET: ki, "0" * 47: 2000 - ki} for ki in k]


def _mirror_counts(k):
    """Four mirror PUBs of 2000 shots: k[i] shots come back to all zeros on the measured qubits."""
    def counts(pubs):
        out = []
        for c, ki in zip(pubs, k):
            n = c.cregs[-1].size
            out.append({"0" * n: ki, "1" + "0" * (n - 1): 2000 - ki})
        return out
    return counts


@pytest.fixture
def offline_ibm(monkeypatch):
    import qiskit_ibm_runtime
    from qiskit_ibm_runtime.fake_provider import FakeFez

    fez = FakeFez()

    class OfflineService:
        def least_busy(self, **kw):
            assert kw == {"operational": True, "simulator": False}
            return fez

    monkeypatch.setattr(qiskit_ibm_runtime, "QiskitRuntimeService", OfflineService)
    monkeypatch.setattr(qiskit_ibm_runtime, "SamplerV2", FixedSampler)
    FixedSampler.runs = []
    return fez


def _run(monkeypatch, capsys):
    monkeypatch.chdir(HERE)
    ns = runpy.run_path(str(HERE / "matched_budget_hardware.py"), run_name="__main__")
    return ns, capsys.readouterr().out.splitlines()


def test_all_three_steps(canned, offline_ibm, monkeypatch, capsys):
    FixedSampler.jobs = [_bv_counts([1000, 1600, 1040, 1580]), _mirror_counts([200, 1700, 220, 1740])]
    ns, out = _run(monkeypatch, capsys)

    # step 1: the BV circuit, and a budget of Qiskit's time or 1 s
    circuit = ns["circuit"]
    assert ns["secret"] == SECRET and len(SECRET) == 47 and set(SECRET) == {"0", "1"}
    assert circuit.num_qubits == 48 and circuit.count_ops()["cx"] == SECRET.count("1")
    bv, fm = canned.calls
    assert bv["time_budget_s"] == max(ns["qiskit_s"], 1.0) >= 1.0
    assert float(out[1]) == bv["time_budget_s"]
    assert out[3] == str(SECRET.count("1")) and out[4] == "unverified"   # canned answer: the input's CNOTs
    # step 2: one job, each circuit twice, DD on; rates, z and the repeat checks from the fixed counts
    run1 = FixedSampler.runs[0]
    assert run1["shots"] == 2000 and run1["dd"] is True and len(run1["pubs"]) == 4
    assert run1["pubs"][0] is run1["pubs"][2] and run1["pubs"][0] is ns["qiskit_circuit"]
    assert out[5] == "0.51 0.795"
    z = ns["z"]
    assert float(out[6]) == pytest.approx(z(2040, 4000, 3180, 4000)) and float(out[6]) > 3
    assert [float(v) for v in out[7].split()] == pytest.approx([abs(z(1000, 2000, 1040, 2000)),
                                                                abs(z(1600, 2000, 1580, 2000))])
    assert z(5, 10, 5, 10) == 0 and z(0, 10, 0, 10) == 0.0               # equal arms; no spread
    # step 3: two mirrors, run twice each, scored on returns to all zeros
    assert fm["n_qubits"] == 16 and fm["time_budget_s"] >= 1.0
    run2 = FixedSampler.runs[1]
    assert len(run2["pubs"]) == 4 and run2["pubs"][0] is run2["pubs"][2]
    m_ours, zeros = ns["pubs"][1]
    assert zeros == "0" * 16 and m_ours.cregs[-1].size == 16
    assert out[8] == "0.105 0.86"
    assert float(out[9]) == pytest.approx(z(420, 4000, 3440, 4000))


def test_mirrors_use_device_gates_and_measure_the_used_qubits(canned, offline_ibm, monkeypatch, capsys):
    """Both mirrors hold only the device's own gates and measure exactly the qubits their gates touch."""
    FixedSampler.jobs = [_bv_counts([5, 5, 5, 5]), _mirror_counts([5, 5, 5, 5])]
    ns, _ = _run(monkeypatch, capsys)
    for m, zeros in ns["pubs"]:
        gates = [inst for inst in m.data if inst.operation.name != "measure"]
        used = sorted({m.find_bit(q).index for inst in gates for q in inst.qubits})
        measured = sorted(m.find_bit(inst.qubits[0]).index for inst in m.data if inst.operation.name == "measure")
        assert measured == used and len(zeros) == len(used) >= 16
        assert {i.operation.name for i in gates} <= set(offline_ibm.target.operation_names)


def test_stops_without_a_circuit(canned, offline_ibm, monkeypatch):
    from fourcolors.quantum import compiler

    def no_circuit(circuit, target=None, time_budget_s=None, **kw):
        res = canned.compile(circuit, target, time_budget_s, **kw)
        res.circuit, res.status, res.reason = None, "stopped", {"code": "time_limit"}
        return res

    monkeypatch.setattr(compiler, "compile", no_circuit)
    monkeypatch.chdir(HERE)
    with pytest.raises(SystemExit, match="no circuit: stopped"):
        runpy.run_path(str(HERE / "matched_budget_hardware.py"), run_name="__main__")
    assert FixedSampler.runs == []
