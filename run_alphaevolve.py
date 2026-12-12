"""CLI for the circle-packing experiment (AlphaEvolve paper, appendix B.12).

  python -B -X utf8 run_alphaevolve.py baseline --budgets 10 60
  python -B -X utf8 run_alphaevolve.py study --name main --seeds 0 1 2 --iterations 60
  python -B -X utf8 run_alphaevolve.py report --name main
  python -B -X utf8 run_alphaevolve.py rescale --name main --budgets 60
"""
import argparse
import json
import os
from pathlib import Path

from alphaevolve import analysis, controller, evaluator
from alphaevolve.llm import LLMClient, LLMUnavailable
from datacenter import providers


def baseline(args):
    rows = []
    for program in ('circle_packing', 'slsqp_baseline'):
        code = (Path(controller.__file__).parent / 'seeds' / f'{program}.py').read_text(encoding='utf-8')
        for budget in ([args.budgets[0]] if program == 'circle_packing' else args.budgets):
            result = evaluator.evaluate(code, args.n, budget)
            rows.append({'program': program, 'n': args.n, 'time_budget': budget, 'valid': result['valid'],
                         'score': result['score'], 'seconds': result['seconds'], 'error': result['error']})
            print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    controller.write_json(analysis.RESULTS / 'baselines.json', {'source_sha256': controller.source_hash(), 'rows': rows})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('action', choices=['baseline', 'run', 'study', 'report', 'rescale'])
    parser.add_argument('--name', default='main', help='study name (folder under artifacts/alphaevolve)')
    parser.add_argument('--n', type=int, default=26)
    parser.add_argument('--mode', choices=list(controller.MODES), default='full')
    parser.add_argument('--modes', nargs='+', choices=list(controller.MODES), default=list(controller.MODES))
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    parser.add_argument('--iterations', type=int, default=60, help='LLM samples per run')
    parser.add_argument('--time-budget', type=float, default=10.0, help='seconds each program may run')
    parser.add_argument('--islands', type=int, default=3)
    parser.add_argument('--strong-probability', type=float, default=0.0,
                        help='share of samples sent to ALPHA_LLM_MODEL_STRONG')
    parser.add_argument('--budgets', nargs='+', type=float, default=[10.0, 60.0])
    parser.add_argument('--model', default=None, help='override ALPHA_LLM_MODEL for this command')
    parser.add_argument('--key-index', type=int, default=0, help='which key of ALPHA_LLM_API_KEYS to start with')
    args = parser.parse_args()

    if args.action == 'baseline':
        return baseline(args)
    if args.action == 'rescale':
        analysis.rescale(args.name, args.budgets, progress=lambda message: print(message, flush=True))
        return None
    if args.action == 'report':
        summary = analysis.report(args.name)
        print(json.dumps({'modes': [{k: m[k] for k in ('mode', 'mean', 'sd', 'max')} for m in summary['modes']],
                          'comparison': summary['comparison']}, ensure_ascii=False, indent=2))
        return None

    options = {'n': args.n, 'iterations': args.iterations, 'time_budget': args.time_budget,
               'islands': args.islands, 'strong_probability': args.strong_probability}
    if args.model:
        os.environ['ALPHA_LLM_MODEL'] = args.model
    # Optional key pool: ALPHA_LLM_API_KEYS=key1,key2,... in .env.local. When one key has used up its
    # daily quota (HTTP 429 after all retries) the run continues with the next key. Keys are never printed.
    providers.load_env()
    pool = [key.strip() for key in os.environ.get('ALPHA_LLM_API_KEYS', '').split(',') if key.strip()]
    position = args.key_index % len(pool) if pool else 0
    modes, seeds = (args.modes, args.seeds) if args.action == 'study' else ([args.mode], [args.seed])
    for used in range(max(1, len(pool))):
        if pool:
            os.environ['ALPHA_LLM_API_KEY'] = pool[(position + used) % len(pool)]
        llm = LLMClient(strong_probability=args.strong_probability)
        try:
            summaries = controller.study(args.name, modes, seeds, llm, progress=lambda message: print(message, flush=True), **options)
            break
        except LLMUnavailable as exc:
            if 'HTTP 429' in str(exc) and used + 1 < len(pool):
                print(f'Key số {(position + used) % len(pool)} hết hạn mức; chuyển sang key kế tiếp.', flush=True)
                continue
            print(f'Dừng: {exc}. Kết quả đã lưu; chạy lại đúng lệnh này để tiếp tục.', flush=True)
            raise SystemExit(2)
    for summary in summaries:
        cfg = summary['configuration']
        print(json.dumps({'mode': cfg['mode'], 'seed': cfg['seed'], 'best_score': summary['best_score'],
                          'valid_fraction': summary['valid_fraction']}, ensure_ascii=False))
    return None


if __name__ == '__main__':
    main()
