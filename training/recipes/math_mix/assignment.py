CONTRACT = '\nRespond in the following format:\n<reasoning>\n...\n</reasoning>\n<answer>\n...\n</answer>\n\n\nYou are a math expert. You will be given a question to solve. Solve it step by step. Wrap the final answer in a \\boxed{}. '
RUBRIC = '18a8f6e4fe5fb7730ab2a92963827d4c994483e10aaa3c7ec22ae58c11aad906'

import hashlib
import json
import math
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parent
def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def write(path, obj):
    tmp=path.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False))
    tmp.replace(path)

PACKAGE_FILE = ROOT / 'r004.json'

def package():
    rules=json.loads(PACKAGE_FILE.read_text())
    if digest(rules)!=RUBRIC: raise ValueError('Wrong rubric digest')
    return rules

JUDGE_KEYS = {'D02','D03','D04','D05','D06'}
# Fingerprint the raw five-dimensional requests separately from the total reward.
JUDGE_VERSION = digest([RUBRIC,CONTRACT,'math','D02-D06','Math-Verify-0.9.0-D01-binary-v1'])
FORMULA = "0.45*C + 0.55*P - 0.15*(1-C)*(1-P)"
VERSION = digest([JUDGE_VERSION, FORMULA, 'normalized D02-D06 only', 'unscaled-v1'])

def process_score(ratings, weights):
    """Normalize applicable process dimensions only. D01 has no path into P."""
    if set(ratings)!=JUDGE_KEYS:
        raise ValueError('Expected only process ratings D02-D06')
    active=[(weights[k],v) for k,v in sorted(ratings.items()) if v is not None]
    if not all(type(v) is int and 0<=v<=4 for _,v in active):
        raise ValueError('Invalid rating')
    if not active:
        return None
    return sum(w*v for w,v in active)/(4*sum(w for w,v in active))

def mixed_reward(correct, process):
    if type(correct) is not int or correct not in (0,1) or not 0<=process<=1:
        raise ValueError('Invalid C or P')
    penalty=0.15*(1-correct)*(1-process)
    total=0.45*correct + 0.55*process - penalty
    return dict(correct=correct, process=process, penalty=penalty, score=total)

def check_judge(job, reply):
    if (job['version']!=VERSION or reply['version']!=VERSION or reply['input_sha256']!=digest(job)
            or len(job['items'])!=len(reply['rows'])):
        raise ValueError('Wrong scoring batch')
    for item,row in zip(job['items'],reply['rows'],strict=True):
        if set(item)!={'question','answer'} or digest(item)!=row['item_sha256']:
            raise ValueError('Wrong response order or nonpublic input')
        if not item['answer'].strip():
            if row.get('reason')!='empty':raise ValueError('Expected empty marker')
            continue
        if set(row['ratings'])!=JUDGE_KEYS or set(row['evidence'])!=JUDGE_KEYS or 'score' in row:
            raise ValueError('The judge must return only D02-D06')
        if row['ratings']!={k:v[0] for k,v in row['evidence'].items()}:
            raise ValueError('Evidence does not match scores')
        if not all(v is None or (type(v) is int and 0<=v<=4) for v in row['ratings'].values()):
            raise ValueError('Invalid dimension score')
        if not row['model'].startswith(package()['api']['model']):
            raise ValueError('Wrong judge model')
    return reply['rows']

def combine(job,reply,checks):
    judge_rows=check_judge(job,reply)
    weights=package()['weights']
    rows=[]
    for item,row,outcome in zip(job['items'],judge_rows,checks,strict=True):
        if outcome['item_sha256']!=digest(item):raise ValueError('Displaced verifier outcome')
        if outcome['verdict'] not in {'yes','no','no_final','ambiguous','unparsed','timeout'}:
            raise ValueError('Missing Math-Verify verdict')
        # Retain the original group replacement policy for empty or wholly ungraded answers.
        if not item['answer'].strip() or all(v is None for v in row['ratings'].values()):
            rows.append(dict(row,score=None,math_verify=outcome))
            continue
        c=int(outcome['verdict']=='yes')
        p=process_score(row['ratings'],weights)
        # Preserve D01 for audit tools only. The optimizer sees one unscaled score.
        ratings={'D01':4*c,**row['ratings']}
        rows.append(dict(row,ratings=ratings,math_verify=outcome,**mixed_reward(c,p)))
    return dict(reply,rows=rows)

def send(folder,job,golds):
    from math_verify_client import check
    write(folder/'input.json',job)
    write(ROOT/'pending.json',dict(folder=str(folder.relative_to(ROOT)),digest=digest(job)))
    # The SSH client sees only input.json and returns judge.json, never reference labels.
    checks=[dict(check(item['answer'],gold),item_sha256=digest(item))
            for item,gold in zip(job['items'],golds,strict=True)]
    write(folder/'math_verify.json',checks)
    dest=folder/'judge.json'
    start=time.monotonic()
    while not dest.exists():
        if (ROOT/'stop.request').exists(): raise RuntimeError('Stopped while awaiting R004')
        if time.monotonic()-start>1800: raise TimeoutError('No validated R004 result for 30 minutes')
        time.sleep(1)
    result=combine(job,json.loads(dest.read_bytes()),checks)
    write(folder/'result.json',result)
    return result['rows']

def serve():
    import sys,select
    last=0
    while not (ROOT/'done.json').exists() and not (ROOT/'stop.request').exists():
        if time.monotonic()-last>15:
            print(json.dumps({'ping':VERSION}),flush=True)
            if not select.select([sys.stdin],[],[],35)[0] or sys.stdin.readline().strip()!=VERSION:
                raise ConnectionError('No worker heartbeat')
            write(ROOT/'logs/judge-online.json',dict(version=VERSION,at=time.time()))
            last=time.monotonic()
        p=ROOT/'pending.json'
        if p.exists():
            ticket=json.loads(p.read_bytes())
            folder=(ROOT/ticket['folder']).resolve()
            if not folder.is_relative_to(ROOT/'runs') and folder!=ROOT/'preflight': raise ValueError('Bad request path')
            if (folder/'input.json').is_file() and not (folder/'judge.json').exists():
                job=json.loads((folder/'input.json').read_bytes())
                if digest(job)!=ticket['digest']: raise ValueError('Invalid input')
                print(json.dumps(job,ensure_ascii=False),flush=True)
                line=sys.stdin.readline()
                if not line: raise ConnectionError('Judge disconnected')
                reply=json.loads(line)
                check_judge(job,reply)
                if json.loads(p.read_bytes())==ticket and not (folder/'judge.json').exists():
                    write(folder/'judge.json',reply)
                continue
        time.sleep(1)

if __name__=='__main__':
    import sys
    if sys.argv[1]=='serve':
        serve()
    elif sys.argv[1]=='probe':
        folder=ROOT/'preflight'
        folder.mkdir(exist_ok=True)
        q='Simplify the positive square root of 18.'
        items=[dict(question=q,answer=r'<reasoning>Since 18=9\cdot 2, the positive square root is 3\sqrt{2}.</reasoning><answer>\boxed{'+v+'}</answer>') for v in [r'3\sqrt{2}',r'4\sqrt{2}']]
        rows=send(folder,dict(items=items,step=0,version=VERSION),[r'\sqrt{18}']*2)
        print([(r['score'],r['ratings']) for r in rows])
        assert [r['ratings']['D01'] for r in rows]==[4,0]
        assert all(set(r['evidence'])==JUDGE_KEYS for r in rows)
        for row in rows:
            expected=(.45+.55*row['process']) if row['correct'] else (-.15+.70*row['process'])
            assert abs(row['score']-expected)<1e-12
        write(folder/'passed.json',dict(version=VERSION,passed=True,ratings=[r['ratings'] for r in rows]))
