CONTRACT = '\nRespond in the following format:\n<reasoning>\n...\n</reasoning>\n<answer>\n...\n</answer>\n\n\nYou are a math expert. You will be given a question to solve. Solve it step by step. Wrap the final answer in a \\boxed{}. '
VERSION = '18a8f6e4fe5fb7730ab2a92963827d4c994483e10aaa3c7ec22ae58c11aad906'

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
    if digest(rules)!=VERSION: raise ValueError('Wrong rubric digest')
    return rules

def score(ratings, weights):
    if set(ratings)!=set(weights): raise ValueError('Incomplete R004')
    scored=[(weights[k],v) for k,v in sorted(ratings.items()) if v is not None]
    if not all(type(v) is int and 0<=v<=4 for _,v in scored): raise ValueError('Invalid rating')
    if not scored: return None
    return sum(w*v/4 for w,v in scored)/sum(w for w,v in scored)

def check(job,reply):
    if reply['version']!=VERSION or reply['input_sha256']!=digest(job) or len(job['items'])!=len(reply['rows']):
        raise ValueError('Wrong scoring batch')
    weights=package()['weights']
    for item,row in zip(job['items'],reply['rows'],strict=True):
        if digest(item)!=row['item_sha256']: raise ValueError('Wrong response order')
        if not item['answer'].strip():
            if row['score'] is not None: raise ValueError('Empty response should have no reward')
        else:
            s=score(row['ratings'],weights)
            if s is None:
                if row['score'] is not None: raise ValueError('Missing rating')
            elif not math.isclose(row['score'],s,abs_tol=1e-10): raise ValueError('Non-rubric reward')
    return reply['rows']

def send(folder,job):
    write(folder/'input.json',job)
    folder.resolve().relative_to(ROOT/'runs')
    write(ROOT/'pending.json',dict(folder=str(folder.relative_to(ROOT)),digest=digest(job)))
    dest=folder/'result.json'
    start=time.monotonic()
    while not dest.exists():
        if (ROOT/'stop.request').exists(): raise RuntimeError('Stopped while awaiting R004')
        if time.monotonic()-start>1800: raise TimeoutError('No validated R004 result for 30 minutes')
        time.sleep(1)
    return check(job,json.loads(dest.read_bytes()))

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
            if (folder/'input.json').is_file() and not (folder/'result.json').exists():
                job=json.loads((folder/'input.json').read_bytes())
                if digest(job)!=ticket['digest']: raise ValueError('Invalid input')
                print(json.dumps(job,ensure_ascii=False),flush=True)
                line=sys.stdin.readline()
                if not line: raise ConnectionError('Judge disconnected')
                reply=json.loads(line)
                check(job,reply)
                if json.loads(p.read_bytes())==ticket and not (folder/'result.json').exists():
                    write(folder/'result.json',reply)
                continue
        time.sleep(1)

if __name__=='__main__':
    import sys
    if sys.argv[1]=='serve': serve()
    elif sys.argv[1]=='probe':
        folder=ROOT/'runs'/'preflight'
        folder.mkdir(exist_ok=True)
        q='A classroom has 7 rows of 5 chairs each. If 8 chairs are taken away, how many chairs remain?'
        items=[dict(question=q,answer=f'<reasoning>There are 7 times 5 = 35 chairs. Removing 8 leaves 35 - 8 = {n}.</reasoning>\n<answer>\\boxed{{{n}}}</answer>') for n in [27,43]]
        rows=send(folder,dict(items=items,step=0,version=VERSION))
        print([(r['score'],r['ratings']) for r in rows])
        assert rows[0]['score']>rows[1]['score']
