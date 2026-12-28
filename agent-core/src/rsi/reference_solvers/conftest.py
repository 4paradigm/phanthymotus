# Both workers intentionally import top-level solver and test_solver modules.
# Exercise each snapshot in its isolated interpreter via test_isolated_reference_solver_chain.
collect_ignore_glob = ["*/v*/test_solver.py"]
