"""Prompt sampler (paper section 2.2): task, optional expert context, prior programs, current program.

Ablation switches change only this file's output:
  include_context=False  -> "No context in the prompt"  (drop the human-written hints)
  inspirations=[]        -> used by "No evolution"      (no prior programs are shown)
"""
from __future__ import annotations

from .diffs import evolve_block
from .sandbox import ALLOWED_IMPORTS

SYSTEM = ('You improve a Python program by proposing precise code edits. '
          'An automatic evaluator runs every edited program and scores it. Reply with code edits only.')

TASK = """# Task
The function `construct_packing(n, time_budget)` must return `(centers, radii)` describing n circles
inside the unit square [0, 1] x [0, 1]. The evaluator calls it with n = {n} and time_budget = {budget:g} seconds
and gives the score

    score = sum of all radii        (higher is better)

The score is 0 if the program crashes, runs longer than time_budget, or returns an invalid packing.
A packing is valid when, with tolerance 1e-9:
- centers has shape (n, 2) and radii has shape (n,), all values finite, every radius > 0;
- every circle is inside the square: r_i <= x_i <= 1 - r_i and r_i <= y_i <= 1 - r_i;
- no two circles overlap: distance(c_i, c_j) >= r_i + r_j for all i != j.
The program is also run once with time_budget = 1 second and must still return a valid packing."""

CONTEXT = """# Expert context
- For n = 26 the best published value before AlphaEvolve was 2.634; AlphaEvolve reports 2.635.
- Good packings mix large and small circles; equal radii on a regular grid are far from optimal.
- This is a constrained optimisation over 3n variables (x_i, y_i, r_i) with a linear objective.
  A strong approach is: build several structured starting layouts (hexagonal rows, rings,
  larger circles in the corners and along the edges), then refine each with a constrained
  optimiser such as scipy.optimize.minimize(method='SLSQP') using analytic gradients, keep the best,
  and finally shrink radii slightly so that every constraint holds exactly.
- Use the whole time budget: restart from perturbed copies of the best layout until time runs out,
  but always keep a valid packing ready to return."""

RULES = """# Rules
- Allowed imports: {imports}. No file, network or process access.
- Keep the signature `construct_packing(n, time_budget)`; helper functions are welcome.
- Check `time.perf_counter()` and return before time_budget is used up."""

FORMAT = """# Answer format
Only the code between `# EVOLVE-BLOCK-START` and `# EVOLVE-BLOCK-END` can be changed. Do not repeat
the marker lines, the module docstring or `run_packing` in your answer.
Describe your idea in one or two sentences, then answer in ONE of these two ways.

(a) Small change: one or more blocks of exactly this form, where the SEARCH part is copied
character for character (including indentation) from between the markers of the current program:

<<<<<<< SEARCH
lines copied from the current program
=======
new lines that replace them
>>>>>>> REPLACE

(b) Large change: the complete new code that goes between the markers, in one ```python fenced block
(imports, helper functions and `construct_packing`)."""


def _describe(program):
    if program.valid:
        return f'score {program.score:.6f} (valid, radius std {program.radius_std:.4f})'
    return f'score 0 (invalid: {program.error[:300]})'


def build(parent, inspirations, n, time_budget, include_context=True):
    """Return the chat messages for one LLM proposal."""
    parts = [TASK.format(n=n, budget=time_budget)]
    if include_context:
        parts.append(CONTEXT)
    parts.append(RULES.format(imports=', '.join(sorted(ALLOWED_IMPORTS))))
    if inspirations:
        shown = ['# Other programs found earlier (for ideas; do not edit these)']
        for program in inspirations:
            shown.append(f'## Program {program.id}: {_describe(program)}\n```python\n{evolve_block(program.code)}\n```')
        parts.append('\n\n'.join(shown))
    feedback = parent.meta.get('stdout_tail', '').strip()
    current = [f'# Current program (edit this one): {_describe(parent)}', f'```python\n{parent.code}\n```']
    if feedback:
        current.append('Printed output of the last run:\n' + feedback[-300:])
    parts.append('\n'.join(current))
    parts.append(FORMAT)
    return [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': '\n\n'.join(parts)}]
