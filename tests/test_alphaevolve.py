import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from alphaevolve import analysis, controller, diffs, evaluator, prompts, sandbox
from alphaevolve.circle_packing import validate
from alphaevolve.database import Program, ProgramDatabase
from alphaevolve.llm import LLMUnavailable

SEED = controller.SEED_PROGRAM.read_text(encoding='utf-8')
WEAK_SEED = SEED.replace('r = 0.5 / k', 'r = 0.3 / k')
BETTER = '<<<<<<< SEARCH\n    r = 0.3 / k\n=======\n    r = 0.5 / k\n>>>>>>> REPLACE'
WORSE = 'Idea.\n<<<<<<< SEARCH\n    r = 0.3 / k\n=======\n    r = 0.2 / k\n>>>>>>> REPLACE\n'


class ScriptedLLM:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), 0

    def describe(self):
        return {'fast_model': 'scripted'}

    def complete(self, messages, rng):
        self.calls += 1
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return {'text': reply, 'model': 'scripted', 'usage': {'total_tokens': 7}, 'finish_reason': 'stop'}


class VerifierTests(unittest.TestCase):
    def test_accepts_a_tangent_packing_and_reports_the_sum(self):
        result = validate([[0.25, 0.25], [0.75, 0.25], [0.25, 0.75], [0.75, 0.75]], [0.25] * 4, 4)
        self.assertTrue(result['valid'])
        self.assertAlmostEqual(result['sum_radii'], 1.0)

    def test_rejects_every_kind_of_broken_packing(self):
        cases = {'overlap': ([[0.3, 0.5], [0.6, 0.5]], [0.2, 0.2]),
                 'leaves': ([[0.1, 0.5], [0.7, 0.5]], [0.2, 0.2]),
                 'not positive': ([[0.2, 0.5], [0.7, 0.5]], [0.2, 0.0]),
                 'non-finite': ([[0.2, 0.5], [0.7, 0.5]], [0.2, float('nan')]),
                 'shape': ([[0.2, 0.5]], [0.2])}
        for expected, (centers, radii) in cases.items():
            result = validate(centers, radii, 2)
            self.assertFalse(result['valid'], expected)
            self.assertIn(expected, result['reason'])
            self.assertEqual(result['sum_radii'], 0.0)


class ExactCheckTests(unittest.TestCase):
    def test_exact_arithmetic_accepts_tangent_circles_and_counts_overlaps(self):
        centers, radii = [[0.25, 0.25], [0.75, 0.25]], [0.25, 0.25]
        good = analysis.exact_check(centers, radii)
        self.assertTrue(good['valid'])
        self.assertEqual((good['pairs_checked'], good['overlapping_pairs'], good['sum_radii']), (1, 0, 0.5))
        bad = analysis.exact_check([[0.25, 0.25], [0.7, 0.25]], radii)
        self.assertFalse(bad['valid'])
        self.assertEqual(bad['overlapping_pairs'], 1)
        self.assertFalse(analysis.exact_check([[0.2, 0.25]], [0.25])['inside_square'])


class DiffTests(unittest.TestCase):
    def test_search_replace_edits_only_the_evolve_block(self):
        child, kind = diffs.apply_response(WEAK_SEED, BETTER)
        self.assertEqual(kind, 'diff')
        self.assertIn('r = 0.5 / k', child)
        self.assertTrue(child.endswith(WEAK_SEED.split(diffs.END)[1]))
        outside = '<<<<<<< SEARCH\n    return construct_packing(n, time_budget)\n=======\n    return None\n>>>>>>> REPLACE'
        with self.assertRaisesRegex(ValueError, 'not found'):
            diffs.apply_response(WEAK_SEED, outside)

    def test_trailing_whitespace_is_tolerated_and_rewrites_are_accepted(self):
        child, _ = diffs.apply_response(WEAK_SEED, BETTER.replace('r = 0.3 / k\n=', 'r = 0.3 / k   \n='))
        self.assertIn('r = 0.5 / k', child)
        rewrite = '```python\nimport numpy as np\n\ndef construct_packing(n, time_budget):\n    return np.zeros((n, 2)), np.ones(n)\n```'
        child, kind = diffs.apply_response(WEAK_SEED, rewrite)
        self.assertEqual(kind, 'rewrite')
        self.assertIn('np.ones(n)', child)
        self.assertIn('def run_packing', child)
        with self.assertRaisesRegex(ValueError, 'neither'):
            diffs.apply_response(WEAK_SEED, 'I think larger circles would help.')

    def test_whole_file_answers_are_reduced_to_the_evolve_block(self):
        # Seen with gemini-2.5-flash-lite: the SEARCH part restates the entire file.
        new_file = WEAK_SEED.replace('r = 0.3 / k', 'r = 0.45 / k').replace('def run_packing', 'def run_packing_renamed')
        whole = f'<<<<<<< SEARCH\n{WEAK_SEED}=======\n{new_file}>>>>>>> REPLACE'
        unterminated = f'Idea.\n<<<<<<< SEARCH\n{WEAK_SEED}=======\n"""Doc."""\nimport numpy as np\n\n' \
                       'def construct_packing(n, time_budget):\n    return np.zeros((n, 2)), np.ones(n) * 0.45\n\n' \
                       'def run_packing(n=26, time_budget=10.0):\n    return None\n```\n'
        for response in (whole, unterminated):
            child, kind = diffs.apply_response(WEAK_SEED, response)
            self.assertEqual(kind, 'rewrite')
            self.assertIn('0.45', child)
            self.assertEqual(child.split(diffs.END)[1], WEAK_SEED.split(diffs.END)[1])
            self.assertEqual(child.split(diffs.START)[0], WEAK_SEED.split(diffs.START)[0])
            self.assertEqual((child.count('def run_packing'), child.count(diffs.START)), (1, 1))


class SandboxTests(unittest.TestCase):
    def test_screen_blocks_code_outside_the_allowed_subset(self):
        sandbox.screen(SEED)
        for snippet in ['import os', 'from subprocess import run', 'x = open("a")', 'y = np.__class__', 'np.save("a", 1)']:
            with self.assertRaises(ValueError, msg=snippet):
                sandbox.screen(SEED.replace('import numpy as np', 'import numpy as np\n' + snippet, 1))
        with self.assertRaisesRegex(ValueError, 'run_packing'):
            sandbox.screen('x = 1')

    def test_evaluator_scores_the_seed_and_stops_bad_programs_early(self):
        result = evaluator.evaluate(SEED, 26, 1.0)
        self.assertTrue(result['valid'])
        self.assertAlmostEqual(result['score'], 26 / 12)
        self.assertEqual(len(result['construction']['radii']), 26)
        crash = evaluator.evaluate(SEED.replace('radii = np.full(n, r)', 'radii = np.full(n, r) / 0 + undefined'), 26, 1.0)
        self.assertEqual((crash['valid'], crash['score'], crash['stage']), (False, 0.0, 'smoke'))
        overlap = evaluator.evaluate(SEED.replace('r = 0.5 / k', 'r = 0.5 / k\n    r = r * 1.01'), 26, 1.0)
        self.assertFalse(overlap['valid'])
        with patch.object(sandbox, 'GRACE', 0.5):
            slow = evaluator.evaluate(SEED.replace('radii = np.full(n, r)', 'radii = np.full(n, r)\n    while True: pass'), 26, 1.0)
        self.assertIn('timeout', slow['error'])


class DatabaseTests(unittest.TestCase):
    def program(self, identifier, score, island=0, valid=True, size=100, std=0.0):
        return Program(id=identifier, code='', parent_id=None, island=island, iteration=identifier,
                       valid=valid, score=score, block_size=size, radius_std=std)

    def test_cells_keep_their_best_program_and_invalid_programs_never_become_parents(self):
        database = ProgramDatabase(islands=2)
        database.add(self.program(0, 1.0), all_islands=True)
        self.assertFalse(database.add(self.program(1, 0.5)))
        self.assertTrue(database.add(self.program(2, 2.0)))
        self.assertTrue(database.add(self.program(3, 1.5, size=5000, std=0.04)))
        database.add(self.program(4, 0.0, valid=False))
        self.assertEqual([p.id for p in database.elites(0)], [2, 3])
        rng = np.random.default_rng(0)
        for _ in range(20):
            parent, others = database.sample(0, rng)
            self.assertIn(parent.id, {2, 3})
            self.assertNotIn(parent.id, [p.id for p in others])
        self.assertEqual([p.id for p in database.elites(1)], [0])
        self.assertEqual(database.migrate(), 1)
        self.assertEqual(database.elites(1)[0].id, 2)
        self.assertEqual(database.best().id, 2)


class ControllerTests(unittest.TestCase):
    def config(self, **changes):
        return controller.RunConfig(**{'n': 5, 'iterations': 3, 'time_budget': 1.0, 'islands': 2, **changes})

    def test_run_records_every_sample_and_resumes_without_repeating_requests(self):
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / 'run'
            first = ScriptedLLM([WORSE, LLMUnavailable('HTTP 429')])
            with self.assertRaises(LLMUnavailable):
                controller.run(self.config(), run_dir, first, progress=lambda _: None, seed_code=WEAK_SEED)
            self.assertFalse((run_dir / 'summary.json').exists())
            second = ScriptedLLM(['no edit here', BETTER])
            summary = controller.run(self.config(), run_dir, second, progress=lambda _: None)
            self.assertEqual((first.calls, second.calls), (2, 2))
            self.assertEqual(summary['llm_samples'], 3)
            self.assertEqual(summary['outcomes'], {'valid': 2, 'failed_edit': 1})
            self.assertAlmostEqual(summary['initial_score'], 5 * 0.1)
            self.assertAlmostEqual(summary['best_score'], 5 / 6)
            self.assertEqual(summary['best_program'], 3)
            self.assertEqual(summary['curve'], sorted(summary['curve']))
            self.assertEqual(summary['improved_over_parent'], 1)
            construction = json.loads((run_dir / 'best_construction.json').read_text())
            self.assertTrue(validate(construction['centers'], construction['radii'], 5)['valid'])
            with self.assertRaisesRegex(ValueError, 'different configuration'):
                controller.run(self.config(seed=9), run_dir, ScriptedLLM([]), progress=lambda _: None)
            longer = controller.run(self.config(iterations=4), run_dir, ScriptedLLM([WORSE]), progress=lambda _: None)
            self.assertEqual((longer['llm_samples'], longer['curve'][:4]), (4, summary['curve']))

    def test_ablation_modes_change_the_prompt(self):
        with tempfile.TemporaryDirectory() as directory:
            for mode in ('no_evolution', 'no_context', 'full'):
                run_dir = Path(directory) / mode
                controller.run(self.config(mode=mode), run_dir, ScriptedLLM([BETTER, WORSE, WORSE]),
                               progress=lambda _: None, seed_code=WEAK_SEED)
                prompt = json.loads((run_dir / 'prompts' / '0003.json').read_text(encoding='utf-8'))
                text = prompt['messages'][1]['content']
                self.assertEqual('# Expert context' in text, mode != 'no_context')
                if mode == 'no_evolution':
                    self.assertEqual((prompt['parent'], prompt['inspirations']), (0, []))
                    self.assertNotIn('Other programs found earlier', text)
                else:
                    # Iteration 3 returns to island 0, where program 1 replaced the seed in its cell.
                    self.assertEqual(prompt['parent'], 1)

    def test_study_skips_finished_runs_and_report_reverifies_the_best_construction(self):
        smaller = '<<<<<<< SEARCH\n    r = 0.5 / k\n=======\n    r = 0.4 / k\n>>>>>>> REPLACE'
        options = {'n': 5, 'iterations': 2, 'time_budget': 1.0, 'islands': 2}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(controller, 'ARTIFACTS', root / 'artifacts'), \
                    patch.object(analysis, 'ARTIFACTS', root / 'artifacts'), \
                    patch.object(analysis, 'RESULTS', root / 'results'):
                controller.study('t', ['full', 'no_evolution'], [0], ScriptedLLM([smaller] * 4),
                                 progress=lambda _: None, **options)
                controller.study('t', ['full', 'no_evolution'], [0], ScriptedLLM([]), progress=lambda _: None, **options)
                summary = analysis.report('t')
                self.assertEqual([m['mode'] for m in summary['modes']], ['full', 'no_evolution'])
                self.assertAlmostEqual(summary['modes'][0]['max'], 5 / 6)
                self.assertEqual(summary['runs'][0]['failures'], {'edit': 0, 'screen': 0, 'smoke': 0, 'full': 0})
                for name in ('summary.json', 'report.md', 'curves.png', 'best_packing.png'):
                    self.assertTrue((root / 'results' / 't' / name).exists(), name)
                stored = root / 'artifacts' / 't' / 'full_s0' / 'programs' / '0000.json'
                data = json.loads(stored.read_text(encoding='utf-8'))
                data['construction']['radii'][0] = 0.4
                stored.write_text(json.dumps(data), encoding='utf-8')
                with self.assertRaisesRegex(AssertionError, 're-verification'):
                    analysis.report('t')

    def test_prompt_shows_parent_feedback(self):
        parent = Program(id=4, code=SEED, parent_id=0, island=0, iteration=4, valid=False, score=0.0,
                         error='circles 1 and 2 overlap by 1.0e-03')
        text = prompts.build(parent, [], 26, 10.0)[1]['content']
        self.assertIn('circles 1 and 2 overlap', text)
        self.assertIn('<<<<<<< SEARCH', text)


if __name__ == '__main__':
    unittest.main()
