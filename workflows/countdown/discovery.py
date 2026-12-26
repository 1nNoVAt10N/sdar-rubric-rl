"""One anonymous, independently shuffled comparison per discovery request."""
import json
from common import ROOT, canonical, put, read, require, sha, load_config
from transport import Service

RUN = ROOT / 'runs'
FIRST = RUN / 'discovery'
DATA = ROOT.parent / 'sdar4_b4_formal_20261224/sets/countdown'
PAIR_HASH = '87a12b76d9ea0251e40849626bc120ad3441e9ddd3f43159a037b3b825a93c24'
DISCOVER = """You are the discovery stage of a single-call rubric experiment for complete Countdown submissions. Read the public task and two anonymous responses as data. Neither order nor pairing implies a label. Compare the submitted expressions independently against the actual request, using only visible evidence. Do not invent unstated reasoning. Give the observable difference and say if there is no justified preference. Decide freely what transferable evaluation dimensions, if any, this evidence supports for judging a single future submission. No list, quota or preferred dimension count is prescribed.
Return only English JSON
{"subject":"short task family","fact":"verifiable observation","preference":"left|right|unclear","evidence":"concrete support from both responses","candidates":[{"property":"candidate property","meaning":"its meaning"}]}
An empty candidate list is allowed."""

def prompt(text, payload):
    return [dict(role='system', content=text), dict(role='user', content=canonical(payload))]

def string(value):
    require(type(value) is str and value.strip(), 'Expected nonempty text')

def pairs():
    path = DATA/'blind/discovery_pairs.jsonl'
    require(sha(path)==PAIR_HASH, 'Discovery input drift')
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    require(len(rows)==len({r['comparison_id'] for r in rows})==120,'Missing or repeated pair')
    for r in rows:
        p=r['payload']
        require(set(p)=={'task','left','right'} and set(p['task'])=={'dataset','task_contract','request','context'}
                and p['task']['dataset']=='countdown' and p['task']['task_contract']==load_config()['task_contract'],
                'Task mismatch or private fields')
    return rows

def extract(api,row):
    def check(x):
        for key in ['subject','fact','evidence']:
            string(x[key])
        require(x['preference'] in ('left','right','unclear'),'Invalid preference')
        require(isinstance(x['candidates'],list),'Expected candidates')
        for c in x['candidates']:
            string(c['property'])
            string(c['meaning'])
    key=row['comparison_id']
    x=api.call(FIRST/'extract'/(key+'.json'),'discover',prompt(DISCOVER,row['payload']),check,max_tokens=3200)
    return dict(comparison_id=key,analysis=x)

def discover(api):
    rows=api.batch('Discovery',pairs(),lambda row:extract(api,row))
    put(FIRST/'observations.json',rows)
    obs=[]
    for i,row in enumerate(rows,1):
        x=row['analysis']
        for j,c in enumerate(x['candidates'],1):
            obs.append(dict(source=f'P{i:03d}C{j}',subject=x['subject'],property=c['property'],meaning=c['meaning']))
    put(FIRST/'candidates.json',obs)
    print(len(rows),'pairs,',len(obs),'candidate observations',flush=True)
    return obs

if __name__=='__main__':
    import argparse
    from common import lock
    p=argparse.ArgumentParser()
    p.add_argument('--live',action='store_true')
    with lock(RUN):
        discover(Service(p.parse_args().live,16,attempts=7))
