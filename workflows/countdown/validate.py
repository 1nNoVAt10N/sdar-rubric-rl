"""Post-selection only. Reuse a pointwise judgment across views by full public task and verbatim response."""
import argparse
import json
import random
from collections import Counter
from fractions import Fraction
from statistics import mean

from common import ROOT, digest, lock, public, put, read, require, sha
from discovery import DATA, RUN
from evaluate import batch, panel, scalar, stats
from experiment import REPORT, DEST, bundle, protocol
from metrics import h, rankings
from transcript import transcript
from transport import Service

HOLD = RUN / 'assessment'
SEAL = HOLD / 'plan.json'
SEED = 20261224
DRAWS = 20000
VIEWS = ('m100','validation','ww','fixed','ww6')


def lock_plan():
    sel=read(REPORT/'selection.json')
    require(sel['protocol']==digest(protocol()) and sel['package']==digest(read(DEST/'rubric.json')),
            'Selection no longer valid')
    tags=list(dict.fromkeys(['r001',sel['selected']]))
    for t in tags:
        require(digest(bundle(RUN/t))==sel['versions'][t],'Changed scoring package')
    plan=dict(versions={t:sel['versions'][t] for t in tags},selected=sel['selected'],seed=SEED,draws=DRAWS,
              selection=digest(sel),eval_code=sha(ROOT/'validate.py'),views=list(VIEWS))
    put(SEAL,plan)
    return plan


def deduplicate():
    """Pin M100 first. Later matches point to that receipt, including repeats of a natural draw."""
    known={}
    jobs={}
    aliases={}
    for name in VIEWS:
        for q in panel(name,True):
            for r in q['responses']:
                key=digest([public(q),r['response_text']])
                rid=r['response_id']
                if key not in known:
                    known[key]=rid
                    if name!='m100':
                        qid=q['question_id']
                        job=jobs.setdefault(qid,dict(public(q),question_id=qid,responses=[]))
                        job['responses'].append(r)
                require(aliases.setdefault(rid,known[key])==known[key],'ID maps to multiple submissions')
    require(len(known)==1217 and sum(len(q['responses']) for q in jobs.values())==902,'Bad reuse')
    return list(jobs.values()),aliases


def by_pair(a,b):
    if a is None or b is None:
        return 'missing'
    return {1:'wins',0.5:'ties',0:'reversals'}[h(a-b)]


def rank_counts(statuses):
    counts=Counter(statuses)
    n=sum(counts.values())
    return dict(questions=n,pairs=n,R=(counts['wins']+.5*counts['ties'])/n if n else None,
                **{k:counts[k] for k in ('wins','ties','reversals','missing')})


def wrong_pairs(rows,scores,raw,mon_ids):
    details=[]
    for q in rows:
        pair,=q['pairs']
        a,b=pair['a'],pair['b']
        x,y=raw[a],raw[b]
        require(pair['kind']=='WW' and not x['strict'] and not y['strict']
                and x['can_finish'] and not y['can_finish'],'Non-WW comparison')
        target=int(q['request'].split('Target: ')[1])
        da,db=abs(Fraction(x['value'])-target),abs(Fraction(y['value'])-target)
        details.append(dict(qid=q['question_id'],a=a,b=b,in_monitor=q['question_id'] in mon_ids,
                            ranking=by_pair(scores[a],scores[b]),nearest=by_pair(-da,-db),
                            gap_a=str(da),gap_b=str(db)))
    return dict(**rank_counts([d['ranking'] for d in details]),
                nearest=rank_counts([d['nearest'] for d in details]),
                farther_but_reachable=rank_counts([d['ranking'] for d in details if d['nearest']=='reversals']),
                outside_m100=rank_counts([d['ranking'] for d in details if not d['in_monitor']])),details


def group(q,scores,mon_ids):
    r=q['responses']
    require(len(r)==6 and [t['draw'] for t in r]==list(range(6)),'Incomplete group')
    points=[scores[t['response_id']] for t in r]
    valid=all(p is not None for p in points)
    top=[i for i,p in enumerate(points) if abs(p-max(points))<=1e-12] if valid else []
    n=sum(x['label'] for x in r)
    return dict(qid=q['question_id'],in_monitor=q['question_id'] in mon_ids,stratum=q['stratum'],
                solved=n,legal=sum(t['eligible'] for t in r),random=n/6,oracle=int(n>0),scores=points,
                top=top,selected=mean(r[i]['label'] for i in top) if top else 0,
                invalid_top=mean(not r[i]['eligible'] for i in top) if top else 0,
                spread=max(points)-min(points) if valid else None,missing=not valid)


def groups_summary(groups):
    wrong=[g for g in groups if not g['solved']]
    return dict(questions=len(groups),draws=6*len(groups),correct=sum(g['solved'] for g in groups),
                legal=sum(g['legal'] for g in groups),random=mean(g['random'] for g in groups),
                any_success=sum(g['oracle'] for g in groups),oracle=mean(g['oracle'] for g in groups),
                selected=mean(g['selected'] for g in groups),invalid_top=mean(g['invalid_top'] for g in groups),
                tied_top=sum(len(g['top'])>1 for g in groups),missing=sum(g['missing'] for g in groups),
                all_wrong=len(wrong),wrong_with_spread=sum((g['spread'] or 0)>1e-12 for g in wrong),
                success_histogram=dict(sorted(Counter(str(g['solved']) for g in groups).items())))


def interval(values):
    require(values,'No bootstrap population')
    rng=random.Random(SEED)
    n=len(values)
    samples=sorted(sum(rng.choices(values,k=n))/n for _ in range(DRAWS))
    return [samples[int((DRAWS-1)*p)] for p in (.025,.975)]


def assessment(api,tag,jobs,aliases,raw):
    pkg=bundle(RUN/tag)
    directory=HOLD/tag
    extra=batch(api,directory/'all',jobs,pkg['dimensions'])
    source=read(RUN/tag/'m100/ratings.json')
    require(set(extra).isdisjoint(source) and set(extra)|set(source)==set(aliases.values()),'Receipt coverage')
    ratings={**source,**extra}
    mapped={r:ratings[k] for r,k in aliases.items()}
    scores=scalar(mapped,pkg['weights'])
    equal=scalar(mapped,dict.fromkeys(pkg['weights'],1/len(pkg['weights'])))
    put(directory/'scores.json',scores)
    mon_ids={q['question_id'] for q in panel('m100')}
    require({k:scores[k] for k in source}==read(RUN/tag/'scores.json'),'Monitor scores changed')
    result={}
    reserve=panel('validation')
    require(len(reserve)==68 and not mon_ids.intersection(q['question_id'] for q in reserve),'Split')
    result['validation']=dict(**stats(reserve,scores),equal=stats(reserve,equal))
    question_map={k:v['R_effective'] for k,v in rankings(reserve,scores)['question_scores'].items()}
    put(directory/'question_scores.json',question_map)
    result['validation']['ci95']=interval(list(question_map.values()))
    baseline=read(HOLD/'r001/question_scores.json')
    delta=[v-baseline[k] for k,v in question_map.items()]
    result['validation']['versus_initial']=dict(delta=mean(delta),ci95=interval(delta) if tag!='r001' else None)
    for view in ('ww','ww6'):
        result[view],detail=wrong_pairs(panel(view),scores,raw,mon_ids)
        result[view]['equal']=wrong_pairs(panel(view),equal,raw,mon_ids)[0]['R']
        put(directory/(view+'.json'),detail)
    fixed=panel('fixed')
    groups=[group(q,scores,mon_ids) for q in fixed]
    put(directory/'groups.json',groups)
    result['fixed']=dict(**groups_summary(groups),
                         equal=groups_summary([group(q,equal,mon_ids) for q in fixed]),
                         outside_m100=groups_summary([g for g in groups if not g['in_monitor']]),
                         lift_vs_random_ci95=interval([g['selected']-g['random'] for g in groups]))
    print(tag,'reserve',result['validation']['R'],'ww',result['ww']['R'],
          'ww6',result['ww6']['R'],'top',result['fixed']['selected'],flush=True)
    return result


def run(api):
    transcript()
    plan=lock_plan()
    jobs,aliases=deduplicate()
    put(HOLD/'aliases.json',aliases)
    raw={r['job_id']:r['verification'] for r in map(json.loads,(DATA/'raw/all_samples.jsonl').read_text().splitlines())}
    results={k:{} for k in VIEWS[1:]}
    for tag in plan['versions']:
        for k,v in assessment(api,tag,jobs,aliases,raw).items():
            results[k][tag]=v
    require(lock_plan()==plan,'Validation drift')
    put(REPORT/'validation.json',dict(plan=digest(plan),results=results))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--live',action='store_true')
    p.add_argument('--workers',type=int,default=16)
    a=p.parse_args()
    with lock(RUN):
        run(Service(a.live,a.workers,timeout=85,attempts=7))
