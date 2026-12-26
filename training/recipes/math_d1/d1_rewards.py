"""Original SDAR d1 math reward on the same 16 x 6 sequence batches."""
from pathlib import Path
from collections import defaultdict
import json, hashlib, os
import torch
from math_reward import compute_score

ROOT=Path(__file__).resolve().parent
def write(p,obj):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False))
    tmp.replace(p)

def labels():
    raw=(ROOT/'inputs/train_gold.json').read_bytes()
    meta=json.loads((ROOT/'inputs/data.json').read_bytes())
    assert hashlib.sha256(raw).hexdigest()==meta['label_hash']
    return json.loads(raw)

def checked_score(label, prompt, text, index):
    assert index==label['index'] and hashlib.sha256(prompt.encode()).hexdigest()==label['prompt_sha']
    row=compute_score('math',text,label['gold'])
    assert row['acc'] in (0,1) and row['format'] in (.25,.50,.75,1.)
    assert row['score']==2*row['acc']+row['format']
    return row

class OriginalD1RewardManager:
    def __init__(self,config,tokenizer,validation):
        assert config.algorithm.name=='d1' and not config.algorithm.use_kl_in_reward
        assert config.reward_model.reward_manager=='d1_original' and not config.reward_model.enable
        assert not config.reward_model.launch_reward_fn_async
        assert not config.reward_model.reward_kwargs.overlong_buffer_cfg.enable
        assert not config.algorithm.norm_adv_by_std_in_grpo
        self.validation=validation
        self.size=int(config.actor_rollout_ref.rollout.n)
        self.tokenizer=tokenizer
        if not validation:
            from d1_groups import Backfill
            self.backfill=Backfill(int(config.data.train_batch_size))
            self.gold=labels()
            print('Original SDAR d1 math reward: local correctness + format, train labels',len(self.gold),flush=True)
        self.output=Path(config.trainer.default_local_dir).parent/'rewards'/('validation' if validation else 'train')
        self.output.mkdir(parents=True,exist_ok=True)
        self.next_batch=max((int(p.name) for p in self.output.iterdir() if p.is_dir() and p.name.isdigit()),default=0)+1

    @staticmethod
    def lengths(data):
        width=data.batch['prompts'].shape[1]
        mask=data.batch['attention_mask'][:,width:]
        lengths=mask.sum(-1).long()
        if (lengths<=0).any() or not torch.equal(mask.bool(),torch.arange(mask.size(1),device=mask.device)[None,:]<lengths[:,None]):
            raise ValueError('Expected a nonempty contiguous response mask')
        return lengths

    def __call__(self,data,return_dict=False,rollout_step=None):
        if self.validation: raise ValueError('Training rewards are restricted to MATH train')
        responses=data.batch['responses']
        meta=data.non_tensor_batch
        groups=defaultdict(list)
        items=[]; rows=[]
        for i,length in enumerate(self.lengths(data).tolist()):
            extra=meta['extra_info'][i]; idx=int(extra['index'])
            prompt=meta['reward_prompt'][i]
            assert meta['data_source'][i]=='math' and extra['split']=='train' and meta['reward_model'][i]['ground_truth']==''
            ids=responses[i,:length]
            answer=self.tokenizer.decode(ids[ids<len(self.tokenizer)],skip_special_tokens=True)
            items.append(dict(index=idx,answer=answer))
            rows.append(checked_score(self.gold[idx],prompt,answer,idx))
            groups[str(meta['uid'][i])].append(dict(index=i,source_index=idx))
        assert all(len(g)==self.size==6 and len({x['source_index'] for x in g})==1 for g in groups.values())
        folder=self.output/f'{self.next_batch:06d}'
        folder.mkdir()
        self.next_batch+=1
        data.save_to_disk(str(folder/'native_rollout.pkl'))
        write(folder/'groups.json',list(groups.values()))
        write(folder/'input.json',dict(items=items,step=int(rollout_step)))
        write(folder/'result.json',dict(rows=rows))
        data,rows=self.backfill.collect(rollout_step,data,list(groups.values()),rows,folder)
        if data is None:return {'skip_batch':True}
        responses=data.batch['responses']
        lengths=self.lengths(data)
        scores=torch.tensor([r['score'] for r in rows],dtype=torch.float32,device=responses.device)
        assert len(scores)==len(data)==96 and torch.isfinite(scores).all() and scores.min()>=.25 and scores.max()<=3
        terminal=torch.zeros_like(responses,dtype=torch.float32)
        terminal.scatter_(1,(lengths-1)[:,None],scores[:,None])
        assert torch.equal(terminal.sum(-1),scores)
        spread=scores.reshape(-1,self.size).std(-1)
        extras={k:[r[k] for r in rows] for k in ['score','acc','format']}
        stats=dict(n=len(rows),mean=scores.mean().item(),min=scores.min().item(),max=scores.max().item(),
                   correct=sum(extras['acc']),format_mean=sum(extras['format'])/len(rows),
                   distinct_groups=int((spread>1e-6).sum()),mean_group_std=spread.mean().item(),
                   length_cap=int((lengths==responses.shape[1]).sum()))
        print('d1 local terminal reward',stats,flush=True)
        write(folder/'stats.json',stats)
        return dict(reward_tensor=terminal,reward_extra_info=extras,scored_batch=data) if return_dict else terminal
