"""Offline test of ibm_hardware_examples.py (the post's two Reproduce examples), end to end with no network:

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
    ns = runpy.run_path(str(HERE / "ibm_hardware_examples.py"), run_name="__main__")
    return ns, capsys.readouterr().out.splitlines()


def test_both_examples(canned, offline_ibm, monkeypatch, capsys):
    FixedSampler.jobs = [_mirror_counts([200, 1700, 220, 1740])]
    ns, out = _run(monkeypatch, capsys)

    # example 1: the BV circuit compiled once with a 3 s budget
    circuit = ns["circuit"]
    assert ns["secret"] == SECRET and len(SECRET) == 47 and set(SECRET) == {"0", "1"}
    assert circuit.num_qubits == 48 and circuit.count_ops()["cx"] == SECRET.count("1")
    bv, fm = canned.calls
    assert bv["time_budget_s"] == 3 and bv["n_qubits"] == 48
    assert out[:3] == [str(SECRET.count("1")), "0.0", "unverified"]    # canned: the input's CNOTs, billed 0
    # example 2: the feature map at Qiskit's time or 1 s, two mirrors run twice each, DD on
    assert fm["n_qubits"] == 16 and fm["time_budget_s"] >= 1.0
    run, = FixedSampler.runs
    assert run["shots"] == 2000 and run["dd"] is True and len(run["pubs"]) == 4
    assert run["pubs"][0] is run["pubs"][2] and run["pubs"][1] is run["pubs"][3]
    assert out[3] == "0.105 0.86"
    p_q, p_o = 0.105, 0.86
    z = (p_o - p_q) / (((p_q * (1 - p_q) + p_o * (1 - p_o)) / 4000) ** 0.5)
    assert float(out[4]) == pytest.approx(z) and z > 3
    for m, zeros in ns["pubs"]:
        gates = [inst for inst in m.data if inst.operation.name != "measure"]
        used = sorted({m.find_bit(q).index for inst in gates for q in inst.qubits})
        measured = sorted(m.find_bit(inst.qubits[0]).index for inst in m.data if inst.operation.name == "measure")
        assert measured == used and len(zeros) == len(used) >= 16
        assert {i.operation.name for i in gates} <= set(offline_ibm.target.operation_names)


def test_example1_stops_without_a_circuit(canned, offline_ibm, monkeypatch):
    from fourcolors.quantum import compiler

    def no_circuit(circuit, target=None, time_budget_s=None, **kw):
        res = canned.compile(circuit, target, time_budget_s, **kw)
        res.circuit, res.status, res.reason = None, "stopped", {"code": "time_limit"}
        return res

    monkeypatch.setattr(compiler, "compile", no_circuit)
    monkeypatch.chdir(HERE)
    with pytest.raises(SystemExit, match="no circuit: stopped"):
        runpy.run_path(str(HERE / "ibm_hardware_examples.py"), run_name="__main__")
    assert FixedSampler.runs == []


def test_equal_extreme_rates_give_z_zero(canned, offline_ibm, monkeypatch, capsys):
    FixedSampler.jobs = [_mirror_counts([2000, 2000, 2000, 2000])]   # every shot returns: both rates are 1
    ns, out = _run(monkeypatch, capsys)
    assert out[3] == "1.0 1.0" and float(out[4]) == 0.0
