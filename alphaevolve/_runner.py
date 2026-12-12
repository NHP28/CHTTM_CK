"""Child process entry point: load one candidate file, call run_packing, dump the raw result.

Started by sandbox.run_program with `python -I`, so neither the project folder nor
the user's environment is importable from the candidate.
"""
import importlib.util
import json
import sys
import time


def main():
    path, out, n, budget = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
    spec = importlib.util.spec_from_file_location('candidate', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    start = time.perf_counter()
    centers, radii = module.run_packing(n, budget)
    seconds = time.perf_counter() - start
    import numpy as np
    payload = {'centers': np.asarray(centers, dtype=float).tolist(),
               'radii': np.asarray(radii, dtype=float).tolist(), 'seconds': seconds}
    with open(out, 'w', encoding='utf-8') as handle:
        json.dump(payload, handle)


if __name__ == '__main__':
    main()
