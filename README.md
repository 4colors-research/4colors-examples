# 4colors examples: QUBO optimization and quantum circuit compilation in Python

Runnable examples, tutorials and blog-post companion code for the
**4colors Optimizer for QUBO** and the **4colors Quantum Compiler**, used through the public
[`fourcolors`](https://pypi.org/project/fourcolors/) Python package and the 4colors HTTP API.

<!-- Badges: owner to confirm each target before publishing. The Codespaces and CI badges work once the repo exists. -->
[![PyPI](https://img.shields.io/pypi/v/fourcolors?label=fourcolors)](https://pypi.org/project/fourcolors/)
[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/4colors-research/4colors-examples)
[![Tests](https://github.com/4colors-research/4colors-examples/actions/workflows/tests.yml/badge.svg)](https://github.com/4colors-research/4colors-examples/actions/workflows/tests.yml)
[![Docs](https://img.shields.io/badge/docs-docs.4colors--research.com-2a78d6)](https://docs.4colors-research.com/?utm_source=github&utm_medium=examples&utm_campaign=readme&utm_content=badge)

Every example is a small folder you can read in five minutes and run in one command. Every example sends its
model to the 4colors service, so it needs an API key.

## Quickstart

1. Start a free trial at [account.4colors-research.com](https://account.4colors-research.com/account/?utm_source=github&utm_medium=examples&utm_campaign=readme&utm_content=readme-trial) and copy your key.
2. Run the examples:

```bash
git clone https://github.com/4colors-research/4colors-examples
cd 4colors-examples
pip install -r requirements.txt

export FOURCOLORS_API_KEY=...            # the key from step 1, or FOURCOLORS_KEY_FILE=/path/to/file
python quickstart/qubo/quickstart.py        # 4colors Optimizer for QUBO
python quickstart/compiler/quickstart.py    # 4colors Quantum Compiler
bash quickstart/platform/hello.sh           # the same API with curl, no Python
```

Docs: [docs.4colors-research.com](https://docs.4colors-research.com/?utm_source=github&utm_medium=examples&utm_campaign=readme&utm_content=quickstart).

## Gallery

Every example, by product: quickstarts first, then tutorials, then blog-post code. An example that uses several
products is listed under each. Browse by area in [domains/](domains/).

<!-- gallery:products:start -->
### 4colors Optimizer for QUBO

[Docs](https://docs.4colors-research.com/qubo/?utm_source=github&utm_medium=examples&utm_campaign=qubo&utm_content=gallery-section) · Needs: `fourcolors[optimizer]>=1.0.0`

| Example | Kind | Products | Level | Domains | Links |
|---|---|---|---|---|---|
| [Quickstart: solve a QUBO](quickstart/qubo/) | quickstart | Optimizer for QUBO | beginner | getting-started | [docs](https://docs.4colors-research.com/quickstart-qubo/?utm_source=github&utm_medium=examples&utm_campaign=quickstart-qubo&utm_content=gallery) |
| [The API without Python](tutorials/platform/http-without-python/) | tutorial | API (HTTP), Optimizer for QUBO, Quantum Compiler | beginner | getting-started | [docs](https://docs.4colors-research.com/tutorials/http-without-python/?utm_source=github&utm_medium=examples&utm_campaign=http-without-python&utm_content=gallery) |
| [Large QUBO models: upload once, reuse](tutorials/qubo/large-models/) | tutorial | Optimizer for QUBO | intermediate | graphs | [docs](https://docs.4colors-research.com/tutorials/qubo-large-models/?utm_source=github&utm_medium=examples&utm_campaign=qubo-large-models&utm_content=gallery) |
| [Max-Cut on a large graph](tutorials/qubo/maxcut/) | tutorial | Optimizer for QUBO | beginner | graphs | [docs](https://docs.4colors-research.com/tutorials/qubo-maxcut/?utm_source=github&utm_medium=examples&utm_campaign=qubo-maxcut&utm_content=gallery) · [notebook](tutorials/qubo/maxcut/maxcut.ipynb) |
| [Aircraft loading, quantum and classical](posts/aircraft-loading/) | post | Optimizer for QUBO | intermediate |  |  |
| [When to use more than a graph cut for binary images](posts/binary-image-denoising/) | post | Optimizer for QUBO | intermediate |  | [post](https://4colors-research.com/insights/binary-image-denoising/?utm_source=github&utm_medium=examples&utm_campaign=binary-image-denoising&utm_content=gallery) |
| [Schedule EV charging under a site power cap with exact rows](posts/binary-models-for-ev-charging/) | post | Optimizer for QUBO | intermediate |  | [post](https://4colors-research.com/insights/binary-models-for-ev-charging/?utm_source=github&utm_medium=examples&utm_campaign=binary-models-for-ev-charging&utm_content=gallery) |
| [How to benchmark binary optimizers on the original objective](posts/binary-optimizer-benchmarking/) | post | Optimizer for QUBO | intermediate |  | [post](https://4colors-research.com/explore/binary-optimizer-benchmarking/?utm_source=github&utm_medium=examples&utm_campaign=binary-optimizer-benchmarking&utm_content=gallery) |
| [The binary paint-shop problem: fewer color changes in a fixed sequence](posts/binary-paint-shop-model/) | post | Optimizer for QUBO, Quantum Compiler | intermediate |  | [post](https://4colors-research.com/insights/binary-paint-shop-model/?utm_source=github&utm_medium=examples&utm_campaign=binary-paint-shop-model&utm_content=gallery) |
| [RNA folding as a binary stem-selection problem](posts/binary-rna-stem-selection/) | post | Optimizer for QUBO | intermediate |  | [post](https://4colors-research.com/insights/binary-rna-stem-selection/?utm_source=github&utm_medium=examples&utm_campaign=binary-rna-stem-selection&utm_content=gallery) |
| [Split a power grid for parallel simulation: balanced partitioning with exact rows](posts/domain-ene-2/) | post | Optimizer for QUBO | intermediate |  |  |
| [Rebalance every morning: warm-start today's portfolio from yesterday's](posts/domain-fin-2/) | post | Optimizer for QUBO | intermediate |  |  |
| [The neutral-atom problem at a million atoms: maximum independent set on unit-disk graphs](posts/domain-gr-2/) | post | Optimizer for QUBO | intermediate |  |  |
| [Traffic flow, eight years on: route assignment for 10,000 cars from OpenStreetMap](posts/domain-log-3/) | post | Optimizer for QUBO | intermediate |  |  |
| [Pick the k best features: feature selection as a QUBO, with credit scoring as the example](posts/domain-ml-1/) | post | Optimizer for QUBO | intermediate |  |  |
| [What "hardware-native" costs you](posts/hardware-native-cost/) | post | Optimizer for QUBO | intermediate |  |  |
| [Group Pauli measurements by their compatibility](posts/pauli-measurement-grouping/) | post | Optimizer for QUBO, Quantum Compiler | intermediate |  | [post](https://4colors-research.com/insights/pauli-measurement-grouping/?utm_source=github&utm_medium=examples&utm_campaign=pauli-measurement-grouping&utm_content=gallery) |
| [D-Wave's published knapsack benchmark compared with a classical QUBO solver](posts/published-qubo-showcases/) | post | Optimizer for QUBO | intermediate |  | [post](https://4colors-research.com/insights/published-qubo-showcases/?utm_source=github&utm_medium=examples&utm_campaign=published-qubo-showcases&utm_content=gallery) |
| [QAOA circuit design: encoding choices change the workload](posts/qaoa-encoding-choices/) | post | Quantum Compiler, Optimizer for QUBO | intermediate |  | [post](https://4colors-research.com/insights/qaoa-encoding-choices/?utm_source=github&utm_medium=examples&utm_campaign=qaoa-encoding-choices&utm_content=gallery) |
| [Solve it, then compile it: an honest reference for QAOA](posts/qaoa-solve-then-compile/) | post | Optimizer for QUBO, Quantum Compiler | intermediate |  |  |
| [A qLDPC code end to end: bound its distance, compile its syndrome round onto its own chip](posts/qldpc-end-to-end/) | post | Optimizer for QUBO, Quantum Compiler | intermediate |  |  |
| [Denoise a 1440p image with one QUBO](posts/qubo-4k-denoise/) | post | Optimizer for QUBO | intermediate |  |  |
| [When QUBO density matters more than variable count](posts/qubo-density-and-representation/) | post | Optimizer for QUBO | intermediate |  | [post](https://4colors-research.com/insights/qubo-density-and-representation/?utm_source=github&utm_medium=examples&utm_campaign=qubo-density-and-representation&utm_content=gallery) |
| [Six million spins, one upload: a 3D spin glass on the standard plan](posts/qubo-huge-spin-glass/) | post | Optimizer for QUBO | intermediate |  |  |
| [When linear constraints should remain linear](posts/qubo-linear-constraints/) | post | Optimizer for QUBO | intermediate |  | [post](https://4colors-research.com/explore/qubo-linear-constraints/?utm_source=github&utm_medium=examples&utm_campaign=qubo-linear-constraints&utm_content=gallery) |
| [A good answer to a million-variable QUBO while you wait: first answer, then twice as close](posts/qubo-million-anytime/) | post | Optimizer for QUBO | intermediate |  |  |
| [MIMO detection as a QUBO: from QuAMax to a classical solver, measured in milliseconds](posts/qubo-mimo-detection/) | post | Optimizer for QUBO | intermediate |  |  |
| [Model N-queens, Sudoku and map coloring with exact constraints](posts/qubo-puzzles/) | post | Optimizer for QUBO | intermediate |  | [post](https://4colors-research.com/explore/qubo-puzzles/?utm_source=github&utm_medium=examples&utm_campaign=qubo-puzzles&utm_content=gallery) |
| [Cutting a road network in two](posts/qubo-road-network/) | post | Optimizer for QUBO | intermediate |  |  |
| [Run the QUBO solver comparison yourself](posts/qubo-solver-showdown/) | post | Optimizer for QUBO | intermediate |  |  |
| [Structure wins: knapsack, number partitioning and constraint detection](posts/qubo-structure-wins/) | post | Optimizer for QUBO | intermediate |  |  |
| [When a previous solution helps a new optimization search](posts/qubo-warm-starts/) | post | Optimizer for QUBO | intermediate |  | [post](https://4colors-research.com/explore/qubo-warm-starts/?utm_source=github&utm_medium=examples&utm_campaign=qubo-warm-starts&utm_content=gallery) |
| [The referee: re-scoring a published QPU benchmark with a real optimum](posts/referee-qpu-benchmark/) | post | Optimizer for QUBO | intermediate |  |  |
| [Establish a classical reference before spending QPU time](posts/selecting-quantum-optimization-experiments/) | post | Optimizer for QUBO, Quantum Compiler | intermediate |  | [post](https://4colors-research.com/explore/selecting-quantum-optimization-experiments/?utm_source=github&utm_medium=examples&utm_campaign=selecting-quantum-optimization-experiments&utm_content=gallery) |
| [Ten graph optimization models with exact constraints](posts/ten-graph-optimization-models/) | post | Optimizer for QUBO | intermediate |  | [post](https://4colors-research.com/explore/ten-graph-optimization-models/?utm_source=github&utm_medium=examples&utm_campaign=ten-graph-optimization-models&utm_content=gallery) |
| [More jobs or more seconds? Spending a search budget on a 3D spin glass](posts/three-dimensional-spin-glasses/) | post | Optimizer for QUBO | intermediate |  | [post](https://4colors-research.com/insights/three-dimensional-spin-glasses/?utm_source=github&utm_medium=examples&utm_campaign=three-dimensional-spin-glasses&utm_content=gallery) |
| [Model a traveling salesperson tour with exact rows](posts/traveling-salesperson-formulations/) | post | Optimizer for QUBO | intermediate |  | [post](https://4colors-research.com/insights/traveling-salesperson-formulations/?utm_source=github&utm_medium=examples&utm_campaign=traveling-salesperson-formulations&utm_content=gallery) |
| [When should you stop an optimization search?](posts/when-to-stop-an-optimization-search/) | post | Optimizer for QUBO | intermediate |  | [post](https://4colors-research.com/insights/when-to-stop-an-optimization-search/?utm_source=github&utm_medium=examples&utm_campaign=when-to-stop-an-optimization-search&utm_content=gallery) |

### 4colors Quantum Compiler

[Docs](https://docs.4colors-research.com/compiler/?utm_source=github&utm_medium=examples&utm_campaign=compiler&utm_content=gallery-section) · Needs: `fourcolors>=1.0.2`

| Example | Kind | Products | Level | Domains | Links |
|---|---|---|---|---|---|
| [Quickstart: compile a circuit](quickstart/compiler/) | quickstart | Quantum Compiler | beginner | getting-started, quantum-circuits | [docs](https://docs.4colors-research.com/quickstart-compiler/?utm_source=github&utm_medium=examples&utm_campaign=quickstart-compiler&utm_content=gallery) |
| [Compile for your own device](tutorials/compiler/custom-target/) | tutorial | Quantum Compiler | intermediate | quantum-circuits, qaoa | [docs](https://docs.4colors-research.com/tutorials/compiler-custom-target/?utm_source=github&utm_medium=examples&utm_campaign=compiler-custom-target&utm_content=gallery) |
| [Time budgets for the compiler](tutorials/compiler/time-budgets/) | tutorial | Quantum Compiler | beginner | quantum-circuits | [docs](https://docs.4colors-research.com/tutorials/compiler-time-budgets/?utm_source=github&utm_medium=examples&utm_campaign=compiler-time-budgets&utm_content=gallery) |
| [The API without Python](tutorials/platform/http-without-python/) | tutorial | API (HTTP), Optimizer for QUBO, Quantum Compiler | beginner | getting-started | [docs](https://docs.4colors-research.com/tutorials/http-without-python/?utm_source=github&utm_medium=examples&utm_campaign=http-without-python&utm_content=gallery) |
| [Approximate QFT: decide which rotations to keep](posts/approximate-quantum-fourier-transforms/) | post | Quantum Compiler | intermediate |  | [post](https://4colors-research.com/insights/approximate-quantum-fourier-transforms/?utm_source=github&utm_medium=examples&utm_campaign=approximate-quantum-fourier-transforms&utm_content=gallery) |
| [Why circuit families matter in compiler benchmarks](posts/benchmarking-quantum-circuit-families/) | post | Quantum Compiler | intermediate |  | [post](https://4colors-research.com/explore/benchmarking-quantum-circuit-families/?utm_source=github&utm_medium=examples&utm_campaign=benchmarking-quantum-circuit-families&utm_content=gallery) |
| [The binary paint-shop problem: fewer color changes in a fixed sequence](posts/binary-paint-shop-model/) | post | Optimizer for QUBO, Quantum Compiler | intermediate |  | [post](https://4colors-research.com/insights/binary-paint-shop-model/?utm_source=github&utm_medium=examples&utm_campaign=binary-paint-shop-model&utm_content=gallery) |
| [Compile a parameterized quantum circuit once or bind first?](posts/compile-once-bind-many/) | post | Quantum Compiler | intermediate |  | [post](https://4colors-research.com/explore/compile-once-bind-many/?utm_source=github&utm_medium=examples&utm_campaign=compile-once-bind-many&utm_content=gallery) |
| [The biggest circuits: where the service says no, and why](posts/compiler-biggest-circuits/) | post | Quantum Compiler | intermediate |  |  |
| [The edge of the possible: where a compiled circuit stops working on a real chip](posts/compiler-edge-of-possible/) | post | Quantum Compiler | intermediate |  |  |
| [Give it N seconds: a compiler you can watch improve](posts/compiler-give-it-seconds/) | post | Quantum Compiler | intermediate |  |  |
| [Reading compiled quantum circuits gate by gate](posts/inspecting-compiled-circuits/) | post | Quantum Compiler | intermediate |  | [post](https://4colors-research.com/explore/inspecting-compiled-circuits/?utm_source=github&utm_medium=examples&utm_campaign=inspecting-compiled-circuits&utm_content=gallery) |
| [How to measure whether a quantum circuit returns useful answers](posts/measuring-quantum-output-quality/) | post | Quantum Compiler | intermediate |  | [post](https://4colors-research.com/explore/measuring-quantum-output-quality/?utm_source=github&utm_medium=examples&utm_campaign=measuring-quantum-output-quality&utm_content=gallery) |
| [Compile early or compile late?](posts/parametric-compile-late/) | post | Quantum Compiler | intermediate |  |  |
| [The QAOA landscape, before and after noise](posts/parametric-landscape/) | post | Quantum Compiler | intermediate |  |  |
| [Parametric circuits at 150 qubits: compile once, and check it at full size](posts/parametric-large/) | post | Quantum Compiler | intermediate |  |  |
| [Group Pauli measurements by their compatibility](posts/pauli-measurement-grouping/) | post | Optimizer for QUBO, Quantum Compiler | intermediate |  | [post](https://4colors-research.com/insights/pauli-measurement-grouping/?utm_source=github&utm_medium=examples&utm_campaign=pauli-measurement-grouping&utm_content=gallery) |
| [QAOA circuit design: encoding choices change the workload](posts/qaoa-encoding-choices/) | post | Quantum Compiler, Optimizer for QUBO | intermediate |  | [post](https://4colors-research.com/insights/qaoa-encoding-choices/?utm_source=github&utm_medium=examples&utm_campaign=qaoa-encoding-choices&utm_content=gallery) |
| [Solve it, then compile it: an honest reference for QAOA](posts/qaoa-solve-then-compile/) | post | Optimizer for QUBO, Quantum Compiler | intermediate |  |  |
| [The QAOA zoo, priced: what each variant costs in two-qubit gates](posts/qaoa-zoo/) | post | Quantum Compiler | intermediate |  |  |
| [A qLDPC code end to end: bound its distance, compile its syndrome round onto its own chip](posts/qldpc-end-to-end/) | post | Optimizer for QUBO, Quantum Compiler | intermediate |  |  |
| [When relative-phase gates help quantum arithmetic](posts/quantum-arithmetic-relative-phases/) | post | Quantum Compiler | intermediate |  | [post](https://4colors-research.com/insights/quantum-arithmetic-relative-phases/?utm_source=github&utm_medium=examples&utm_campaign=quantum-arithmetic-relative-phases&utm_content=gallery) |
| [How much compilation time does a quantum circuit need?](posts/quantum-compilation-budget-experiments/) | post | Quantum Compiler | intermediate |  | [post](https://4colors-research.com/explore/quantum-compilation-budget-experiments/?utm_source=github&utm_medium=examples&utm_campaign=quantum-compilation-budget-experiments&utm_content=gallery) |
| [Compiler results on IBM Kingston and IBM Fez](posts/quantum-compiler-ibm-hardware-results/) | post | Quantum Compiler | intermediate |  | [post](https://4colors-research.com/insights/quantum-compiler-ibm-hardware-results/?utm_source=github&utm_medium=examples&utm_campaign=quantum-compiler-ibm-hardware-results&utm_content=gallery) |
| [Gate count, depth and the cost of a quantum circuit](posts/quantum-gate-count-and-depth/) | post | Quantum Compiler | intermediate |  | [post](https://4colors-research.com/insights/quantum-gate-count-and-depth/?utm_source=github&utm_medium=examples&utm_campaign=quantum-gate-count-and-depth&utm_content=gallery) |
| [How a hardware graph changes circuit compilation](posts/quantum-hardware-topology/) | post | Quantum Compiler | intermediate |  | [post](https://4colors-research.com/insights/quantum-hardware-topology/?utm_source=github&utm_medium=examples&utm_campaign=quantum-hardware-topology&utm_content=gallery) |
| [Reduce two-qubit depth in Hamiltonian simulation circuits](posts/quantum-magnetic-lattice-circuits/) | post | Quantum Compiler | intermediate |  | [post](https://4colors-research.com/insights/quantum-magnetic-lattice-circuits/?utm_source=github&utm_medium=examples&utm_campaign=quantum-magnetic-lattice-circuits&utm_content=gallery) |
| [Fit more excitation operators within a quantum circuit budget](posts/quantum-observables-and-noise/) | post | Quantum Compiler | intermediate |  | [post](https://4colors-research.com/insights/quantum-observables-and-noise/?utm_source=github&utm_medium=examples&utm_campaign=quantum-observables-and-noise&utm_content=gallery) |
| [Better quantum hardware results with matched compile budgets](posts/same-compile-time-quantum-hardware/) | post | Quantum Compiler | intermediate |  | [post](https://4colors-research.com/insights/same-compile-time-quantum-hardware/?utm_source=github&utm_medium=examples&utm_campaign=same-compile-time-quantum-hardware&utm_content=gallery) |
| [Establish a classical reference before spending QPU time](posts/selecting-quantum-optimization-experiments/) | post | Optimizer for QUBO, Quantum Compiler | intermediate |  | [post](https://4colors-research.com/explore/selecting-quantum-optimization-experiments/?utm_source=github&utm_medium=examples&utm_campaign=selecting-quantum-optimization-experiments&utm_content=gallery) |
| [How much does routing cost in shared-target quantum circuits?](posts/star-shaped-quantum-circuits/) | post | Quantum Compiler | intermediate |  | [post](https://4colors-research.com/insights/star-shaped-quantum-circuits/?utm_source=github&utm_medium=examples&utm_campaign=star-shaped-quantum-circuits&utm_content=gallery) |
| [Swap networks: plan the interaction order before routing](posts/swap-networks-for-quantum-optimization/) | post | Quantum Compiler | intermediate |  | [post](https://4colors-research.com/insights/swap-networks-for-quantum-optimization/?utm_source=github&utm_medium=examples&utm_campaign=swap-networks-for-quantum-optimization&utm_content=gallery) |
| [Read a compiled circuit’s verification result](posts/verifying-compiled-quantum-circuits/) | post | Quantum Compiler | intermediate |  | [post](https://4colors-research.com/explore/verifying-compiled-quantum-circuits/?utm_source=github&utm_medium=examples&utm_campaign=verifying-compiled-quantum-circuits&utm_content=gallery) |
| [When is it worth recompiling a quantum circuit?](posts/when-to-recompile-quantum-circuits/) | post | Quantum Compiler | intermediate |  | [post](https://4colors-research.com/insights/when-to-recompile-quantum-circuits/?utm_source=github&utm_medium=examples&utm_campaign=when-to-recompile-quantum-circuits&utm_content=gallery) |

### 4colors API

[Docs](https://docs.4colors-research.com/platform/?utm_source=github&utm_medium=examples&utm_campaign=platform&utm_content=gallery-section) · Needs: `curl and jq`

| Example | Kind | Products | Level | Domains | Links |
|---|---|---|---|---|---|
| [Quickstart: the API with curl](quickstart/platform/) | quickstart | API (HTTP) | beginner | getting-started | [docs](https://docs.4colors-research.com/tutorials/http-without-python/?utm_source=github&utm_medium=examples&utm_campaign=quickstart-platform&utm_content=gallery) |
| [The API without Python](tutorials/platform/http-without-python/) | tutorial | API (HTTP), Optimizer for QUBO, Quantum Compiler | beginner | getting-started | [docs](https://docs.4colors-research.com/tutorials/http-without-python/?utm_source=github&utm_medium=examples&utm_campaign=http-without-python&utm_content=gallery) |
<!-- gallery:products:end -->

## What is where

| Folder | What it holds |
|---|---|
| [`quickstart/`](quickstart/) | The docs quickstarts, one folder per product: `quickstart/<product>/`. |
| [`tutorials/`](tutorials/) | The docs tutorials as runnable scripts: `tutorials/<product>/<name>/` (`joint/` for tutorials that need several products). A notebook sits in its tutorial's folder. |
| [`posts/`](posts/) | Companion code for blog posts, one folder per post: `posts/<slug>/`, named for the post's URL slug. Folders renamed in December 2026 are listed in [MIGRATION-2026-12.md](MIGRATION-2026-12.md). |
| [`domains/`](domains/) | The same examples indexed by area: finance, puzzles, graphs, quantum circuits, ... |
| [`templates/`](templates/) | Starting points: a dimod sampler, the Qiskit plugin, plain HTTP. |
| [`migrate/`](migrate/) | Moving existing code over: from Qiskit's `transpile`, from dimod samplers. |
| [`benchmarks/`](benchmarks/) | How to compare solvers fairly, and harnesses you can rerun yourself. |
| [`datasets/`](datasets/) | Loaders for public instance sets, with each set's license. No data is stored here. |
| [`shared/`](shared/) | `examplekit.py`: key handling, results files, chart style. |
| [`tools/`](tools/) | Repository tooling: tests runner, layout check, docs sync, gallery builder, leak check, post export, metrics. |
| [`products.json`](products.json) | The products this repository covers. Each has a short name (its slug: `qubo`, `compiler`, `platform`) used in folder names and release tags. |

The code in the docs pages is the code here: each docs snippet is a named region of a script in this repository
(`# region docs:<name>`), and `tools/docs_sync.py` checks that the docs, the notebooks and these scripts match.

## Run the tests

```bash
pip install -r requirements-dev.txt
python tools/test_all.py        # every example's tests, plus the layout, gallery and notebook checks
```

The tests check the code that runs on your side: model builders, decoders, validators and the repository tools.
Where a script is tested end to end, it is fed fixed, hand-written answers (each example's `tests/canned.py`), so
the tests need no key and no network. Nothing in this repository solves or compiles anything in place of the
service: every real answer comes from the 4colors service.

## Contributing

Ideas, fixes and new examples are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md). Look for issues labelled
`good first issue`. Questions go to [Discussions](https://github.com/4colors-research/4colors-examples/discussions).

## Citing

If an example helps your research, see [CITATION.cff](CITATION.cff) (GitHub shows a "Cite this repository" button).

## License

Code: [Apache License 2.0](LICENSE). Prose, figures and notebook text: [CC BY 4.0](LICENSE-docs), attributed as
"4colors examples, 4colors Ltd T/A 4colors Research, CC BY 4.0". See [NOTICE](NOTICE).
Using the 4colors service and the `fourcolors` package is governed by the
[4colors Terms of Service](https://4colors-research.com/terms?utm_source=github&utm_medium=examples&utm_campaign=readme&utm_content=license).
