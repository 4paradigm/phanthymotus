"""Plan only. Execution still belongs to a driver with a safety guard."""
from solver_runtime import SolverCard


class SolverRunnerPlugin(SolverCard):
    def run(self, solver: str, args: dict) -> dict:
        response = self.runtime.execute("run", solver, inputs=args.get("inputs", {}))
        result = response["result"]
        if solver == "tron2_bottle_grasp" and result.get("mode") == "extract":
            steps = result.get("extract_plan")
            if result.get("pose_type") != "fallen" or not isinstance(steps, list) or not steps:
                raise ValueError("missing fallen bottle extraction plan")
        elif not any(isinstance(result.get(k), (list, dict)) and result[k]
                     for k in ("plan", "target")):
            raise ValueError("control solver must return a nonempty plan or target")
        return response
