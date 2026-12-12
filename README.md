# QAMC

QAMC is a model-checking framework for quantum programs with measurement and classical control. Its modeling language describes the operations in a program and which qubits to represent together at each step. Choosing groups that retain the correlations needed for a property can reduce the memory required to check it.

The checker follows measurement branches and applies the operations selected by measurement outcomes or classical variables. It checks assertions at intermediate steps and at the end of execution, reporting the result and the observed values for each assertion.

## Install

Use Python 3.10 or later with `venv` and `pip` installed.

```sh
git clone https://github.com/TheQuantumProgram/QAMC.git
cd QAMC
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
```

## Check a model

```sh
qam-check examples/ghz_ccx_measure_control.qam
```

In this six-qubit example, a measurement determines which gate is applied next. One assertion checks that three qubits give the same measurement result, and the other checks the joint distribution of the two output qubits. Both should report `PASS`. [View the model](examples/ghz_ccx_measure_control.qam).

To include assertions from a separate file, use `qam-check model.qam --properties checks.qprop`.

## Experiments

Instructions for running the paper’s benchmarks and the recorded results are in the [experiment guide](experiment_data/README.md).
