"""Taskforge: deterministic synthetic tau2 training tasks (no LLM involved).

Templates are written from each domain's policy document and the train split
only. Each template samples real entities from the domain database and emits
a tau2 ``Task`` with structured user instructions and a gold action sequence;
the expected final state is whatever those actions produce in tau2's own
environment (see the ``taskforge`` skill and D-018).
"""
