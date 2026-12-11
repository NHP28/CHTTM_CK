"""Check local LLM settings without displaying credentials.

Default is read-only and does not contact a provider. --probe explicitly makes
one small generation proposal (up to three HTTP attempts for 429/503); its output
is connection evidence, not a study.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from datacenter import providers
from datacenter.simulator import Priority


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe',action='store_true',help='Make one API proposal, up to three HTTP attempts for 429/503, to validate the response contract')
    args=parser.parse_args()
    cfg=providers.public_settings()
    print(json.dumps(cfg,ensure_ascii=False))
    if not cfg.get('configured'):
        print('Điền ALPHA_LLM_MODEL và ALPHA_LLM_API_KEY trong .env.local; không gửi key vào chat.')
        return 1
    if args.probe:
        response=providers.propose([{'role':'system','content':
            'Return only JSON with expression and rationale. Use an arithmetic CPU/RAM machine priority expression with variables a and b. No markdown.'},
            {'role':'user','content':'Return the simple baseline expression -(a+b) and a short rationale.'}])
        expression,_=providers.parse_proposal(response['text']);Priority(expression)
        print(json.dumps({'connection_probe_passed':True,'model':response['model'],
                          'usage':response['usage'],'study_result':False},ensure_ascii=False))
    return 0


if __name__=='__main__':
    try:sys.exit(main())
    except (ValueError,RuntimeError,KeyError,TypeError) as exc:
        print('Lỗi cấu hình/probe: '+str(exc));sys.exit(1)
