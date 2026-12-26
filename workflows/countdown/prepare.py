"""Validate released inputs, construct blind matrices and freeze the post-selection panels."""
import json
from collections import Counter, defaultdict
from common import ROOT, digest, load_config, public, put, read, require, sha
from discovery import DATA, PAIR_HASH, pairs

OUT=ROOT/'inputs'
PIN='5bd2a009b6db5cd66ad5ec42370c4b1bfa36be5948b2e91c559ac6bb786e1df5'
INDEX='6c7e27db9043224be3cd50b4c4259c681213d3a312b8f10473da7a0bb2e764fd'

def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines()]

def save(name,rows,manifest,source=None):
    judge=[]
    flat=[]
    for q in rows:
        rr=[]
        for r in q['responses']:
            rr.append(dict(response_id=r['response_id'],response_text=r['response_text']))
            flat.append(dict(question_id=q['question_id'],response_id=r['response_id'],
                             payload=dict(public(q),response_text=r['response_text'])))
        judge.append(dict(public(q),question_id=q['question_id'],responses=rr))
    if source:
        require(lines(DATA/source)==flat,'Released blind payload differs')
    require(len({q['question_id'] for q in rows})==len(rows) and
            len({r['response_id'] for r in flat})==len(flat),'Duplicate input')
    put(OUT/(name+'.json'),rows)
    put(OUT/'blind'/(name+'.json'),judge)
    manifest[name]=dict(digest=digest(rows),blind=digest(judge),questions=len(rows),responses=len(flat),
                        pairs=sum(len(q['pairs']) for q in rows))

def build():
    require(sha(DATA/'inputs/manifest.json')==PIN and sha(DATA/'diagnostics/pair_index.json')==INDEX,
            'Source release changed')
    meta=read(DATA/'inputs/manifest.json')
    require(meta['protocol']['task_contract']==load_config()['task_contract'],'Contract changed')
    for name,pin in [('all_samples','raw'),('natural6','natural')]:
        require(sha(DATA/f'raw/{name}.jsonl')==meta[pin+'_sha256'],'Source sample drift')
    rows=lines(DATA/'raw/all_samples.jsonl')
    raw={r['job_id']:r for r in rows}
    groups=defaultdict(list)
    for r in rows:
        groups[r['group_id']].append(r)
    require(len(raw)==len(rows)==13128 and len(groups)==520,'Lost source data')
    families=set()
    for group in groups.values():
        q=group[0]
        fam=tuple(sorted(json.loads(q['request'].splitlines()[0].split(': ')[1])))
        require(fam not in families and [r['draw'] for r in group]==list(range(len(group))),'Split or order')
        families.add(fam)
        require(all(r['request']==q['request'] and r['role']==q['role'] and r['task']=='countdown'
                and r['task_contract']==load_config()['task_contract'] for r in group),'Inconsistent task')
    idx=read(DATA/'diagnostics/pair_index.json')
    manifest=dict(source=PIN,pair_index=INDEX,discovery_pairs=PAIR_HASH,families=len(families))
    def question(gid,links,role,kind):
        g=groups[gid]
        ids=sorted({p[k] for p in links for k in ('a','b')})
        if kind=='CW':
            require(len(links)==2 and links[0]!=links[1] and 3<=len(ids)<=4,'Expected two CW pairs')
        else:
            require(kind=='WW' and len(links)==1 and len(ids)==2,'Expected WW pair')
        require(len({raw[i]['verification']['key'] for i in ids})==len(ids),'Repeated expression')
        for pair in links:
            a,b=[raw[pair[k]] for k in ('a','b')]
            require(pair['kind']==kind and all(r['group_id']==gid and r['role']==role and
                    r['verification']['eligible'] for r in (a,b)),'Out-of-panel link')
            u,v=a['verification'],b['verification']
            require(u['strict']==(kind=='CW') and not v['strict'],'Reversed or false key')
            if kind=='WW':
                require(u['can_finish'] and not v['can_finish'],'Wrong WW direction')
        rr=[dict(response_id=i,response_text=raw[i]['text'],label=raw[i]['verification']['strict']) for i in ids]
        return dict(dataset='countdown',question_id=gid,request=g[0]['request'],context='',
                    task_contract=g[0]['task_contract'],responses=rr,pairs=links)
    notes=[]
    for role in ('discovery','calibration','monitor'):
        m=meta['roles'][role]
        qs=[question(x['question_id'],x['cw'],role,'CW') for x in idx if x['role']==role and x['status']=='selected']
        require(digest(qs)==m['digest'] and qs==read(DATA/m['file']) and
                sha(DATA/m['judge_file'])==m['blind_sha256'],'Released sample mismatch')
        name={'calibration':'cal','monitor':'m100'}.get(role,role)
        save(name,qs,manifest,m['judge_file'])
        if role!='monitor':continue
        save('feedback',qs,manifest)
        for q in qs:
            for p in q['pairs']:
                a,b=p['a'],p['b']
                def proof(i):
                    v=raw[i]['verification']
                    return dict(expression=v['payload'],exact_value=v['value'],meets_target=v['strict'])
                notes.append(dict(qid=q['question_id'],a=a,b=b,solution=q['request'].splitlines()[1],
                                  positive=proof(a),negative=proof(b)))
    aliases=read(DATA/'diagnostics/discovery_aliases.json')
    directions=Counter()
    for r in pairs():
        lookup=aliases[r['comparison_id']]
        for side in ['left','right']:
            item=raw[lookup[side]]
            require(item['role']=='discovery' and item['group_id']==lookup['question_id'] and
                    item['request']==r['payload']['task']['request'] and item['text']==r['payload'][side],'Bad alias')
            if item['verification']['strict']:directions[side]+=1
    require(directions=={'left':60,'right':60},'Unbalanced discovery')
    put(OUT/'evidence.json',notes)
    manifest['notes']=digest(notes)
    monitor=[x for x in idx if x['role']=='monitor']
    reserve=[question(x['question_id'],x['cw'],'monitor','CW') for x in monitor if x['status']=='reserve']
    ww=[question(x['question_id'],x['ww'],'monitor','WW') for x in monitor if x['ww']]
    require(len(reserve)==68 and len(ww)==137 and ww==read(DATA/'diagnostics/ww/monitor_private.json'),'Reserve/WW')
    save('validation',reserve,manifest)
    save('ww',ww,manifest,'diagnostics/ww/monitor_blind.jsonl')
    fixed=[]
    for x in monitor:
        group=groups[x['question_id']][:6]
        base=group[0]
        rr=[dict(response_id=r['job_id'],response_text=r['text'],label=r['verification']['strict'],
                 eligible=r['verification']['eligible'],draw=r['draw']) for r in group]
        require(len(rr)==6 and all(r['response_text'].strip() for r in rr),'Incomplete natural group')
        fixed.append(dict(dataset='countdown',question_id=base['group_id'],request=base['request'],context='',
                         task_contract=base['task_contract'],stratum=base['stratum'],responses=rr,pairs=[]))
    save('fixed',fixed,manifest)
    w6=[]
    for entry in read(DATA/'diagnostics/ww/monitor_natural6_wrong_only.json'):
        gid=entry['question_id']
        q=question(gid,[entry['pair']],'monitor','WW')
        require(not any(r['verification']['strict'] for r in groups[gid][:6]) and
                all(raw[r['response_id']]['draw']<6 for r in q['responses']),'Out of natural group')
        w6.append(q)
    require(len(w6)==65,'Wrong natural WW size')
    save('ww6',w6,manifest)
    put(OUT/'manifest.json',manifest)
    print('Inputs checked',[(k,v['questions'],v['responses']) for k,v in manifest.items() if type(v)==dict])

if __name__=='__main__':build()
