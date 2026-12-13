"""Trace-level execution on definition-layer QAM models."""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction

from qamc.backend import DensityMatrixBackend, StateVectorBackend
from qamc.ir.enums import BranchKind, SummaryKind
from qamc.ir.model import GateSpec, QAMModel, SystemModel, TransitionClassSpec
from qamc.runtime.anchor_store import AnchorStore
from qamc.runtime.execution_context import ExecutionContext
from qamc.runtime.state_node import StateNode, UnitPayload
from qamc.engine.transition_executor import TransitionExecutor


@dataclass(frozen=True, slots=True)
class _RotationRun:
    """State before a sequence of rotations about the same generator."""

    gate: GateSpec
    angle: Fraction
    source_ids: list[str]


def _advance_rotation(
    run: _RotationRun | None, transition: TransitionClassSpec, system: SystemModel,
    source_ids: list[str],
) -> _RotationRun | None:
    gate = transition.gate
    name = gate.name.upper()
    if name not in {"P", "CP", "RBS", "ID", "NOOP"} or gate.is_measurement():
        return None
    if len(transition.branches) != 1:
        return None
    branch, = transition.branches
    if branch.kind is not BranchKind.DETERMINISTIC or branch.action_gate is not None:
        return None
    units = system.state_class(transition.source_class).units
    if units != system.state_class(branch.target_class).units:
        return None
    if name in {"ID", "NOOP"}:
        return run
    operands = set(gate.all_qargs())
    # A step that takes a marginal of the operands can lose information.
    # The next rotation must then use the actual intermediate payloads.
    if len(gate.params) != 1 or any(
        operands.intersection(unit.qubits) and not operands.issubset(unit.qubits) for unit in units
    ):
        return None
    # Sum the parsed binary angles exactly. Only a zero sum cancels the
    # rotation; a small nonzero angle can create a reachable branch.
    angle = Fraction(float(gate.params[0]))
    if run is not None and (name, gate.controls, gate.targets, gate.extra_qargs) == (
        run.gate.name.upper(), run.gate.controls, run.gate.targets, run.gate.extra_qargs
    ):
        return _RotationRun(gate, run.angle + angle, run.source_ids)
    return _RotationRun(gate, angle, source_ids)


class TraceExecutor:
    """Executes one definition-layer trace into a runtime transition model."""

    def __init__(
        self,
        *,
        backend: DensityMatrixBackend | None = None,
        transition_executor: TransitionExecutor | None = None,
    ) -> None:
        self._custom_execution = backend is not None or transition_executor is not None
        self._backend = backend or DensityMatrixBackend()
        self._transition_executor = transition_executor or TransitionExecutor(backend=self._backend)
        self._standard_unitaries = transition_executor is None and type(self._backend) in (DensityMatrixBackend, StateVectorBackend)

    def run(self, model: QAMModel, execution_id: str | None = None) -> ExecutionContext:
        if model.system_model.defaults.default_summary_kind is SummaryKind.GROVER_SUBSPACE:
            if self._custom_execution:
                raise ValueError("Grover subspace execution uses its own backend and transition rules.")
            from qamc.engine.grover_subspace import run_grover_subspace
            return run_grover_subspace(model, execution_id)
        execution = (
            model.execution(execution_id)
            if execution_id is not None
            else next(iter(model.executions.values()))
        )
        trace = model.trace(execution.trace_id)
        context = ExecutionContext(
            system_model=model.system_model,
            trace=trace,
            execution=execution,
            anchors=AnchorStore(
                anchor_kind={anchor_id: anchor.kind.value for anchor_id, anchor in trace.anchors.items()}
            ),
        )

        root_node = self.initialize_root_node(context)
        context.add_node(root_node)
        context.anchors.bind(execution.initial_binding.anchor_id, [root_node.id])

        rotation = None
        for index, step in enumerate(trace.steps):
            source_node_ids = context.anchors.nodes_of(step.source_anchor)
            if not source_node_ids:
                rotation = None
                context.anchors.bind(step.target_anchor, [])
                continue

            transition = model.system_model.transition_class(step.transition_class)
            inputs = None
            if self._standard_unitaries:
                if index and trace.steps[index - 1].target_anchor != step.source_anchor:
                    rotation = None
                rotation = _advance_rotation(rotation, transition, context.system_model, source_node_ids)
                if (rotation is not None and rotation.source_ids != source_node_ids
                        and transition.gate.name.upper() not in {"ID", "NOOP"}):
                    # Each intermediate node retains its own payloads and records.
                    # Recompute only this step's output from the start of the run.
                    inputs = rotation.source_ids
                    combined = (replace(rotation.gate, params=(float(rotation.angle),))
                                if rotation.angle else GateSpec("NOOP"))
                    transition = replace(transition, gate=combined)

            produced_node_ids: list[str] = []
            for branch_index, node_id in enumerate(source_node_ids):
                source_node = context.node(node_id)
                if inputs is not None:
                    initial = context.node(inputs[branch_index])
                    source_node = source_node.copy_with(unit_payloads=initial.unit_payloads)
                outcomes = self._transition_executor.execute(
                    context=context,
                    source_node=source_node,
                    transition=transition,
                )
                produced_node_ids.extend(outcome.target_node.id for outcome in outcomes)
            context.anchors.bind(step.target_anchor, produced_node_ids)

        return context

    def initialize_root_node(self, context: ExecutionContext) -> StateNode:
        binding = context.execution.initial_binding
        state_class = context.system_model.state_class(binding.state_class_id)
        payloads = self._initial_payloads(context, state_class.id)
        return StateNode(
            id=context.new_node_id(),
            state_class_id=state_class.id,
            active_qubits=tuple(dict.fromkeys(state_class.active_unit_qubits())),
            program_classical=dict(binding.program_values),
            measurement_classical=dict(binding.measurement_values),
            unit_payloads=payloads,
            reach_probability=1.0,
        )

    def _initial_payloads(self, context: ExecutionContext, state_class_id: str) -> dict[str, UnitPayload]:
        state_class = context.system_model.state_class(state_class_id)
        payload_initializer = context.execution.initial_binding.payload_initializer
        payloads: dict[str, UnitPayload] = {}
        for unit_spec in state_class.units:
            summary_kind = unit_spec.resolved_summary_kind(context.system_model.defaults).value
            payloads[unit_spec.id] = self._backend.initialize_unit_payload(
                unit_id=unit_spec.id,
                summary_kind=summary_kind,
                qubits=unit_spec.qubits,
                initializer=payload_initializer,
            )
        return payloads
