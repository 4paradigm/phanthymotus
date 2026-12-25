"""Run each bundle’s standalone pytest suite through the actual isolated solver gate."""
from pathlib import Path

import pytest


@pytest.mark.parametrize("kind, name, version", [
    *(("control", "tron2_bottle_grasp", v) for v in ("v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v18", "v19", "v20", "v21")),
    *(("perception", "tron2_bottle_locator", v) for v in ("v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17")),
])
def test_reference_solver(kind, name, version, monkeypatch):
    refs = Path(__file__).resolve().parent
    monkeypatch.syspath_prepend(str(refs.parents[3]))
    from perception.utils.solver_runtime import SolverRuntime

    worker = SolverRuntime(refs, kind)
    assert worker.execute("validate", name, version) == {"version": version}
