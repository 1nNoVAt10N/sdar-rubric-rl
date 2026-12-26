"""d1 manager for R004. D01 from an isolated verifier, D02-D06 from the original judge."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import torch
from assignment import ROOT, CONTRACT, VERSION, package, send, write

class RubricRewardManager:
    def __init__(self,config,tokenizer,validation):
        assert config.algorithm.name=='d1' and not config.algorithm.use_kl_in_reward
        assert not config.reward_model.launch_reward_fn_async
        assert not config.reward_model.reward_kwargs.overlong_buffer_cfg.enable
        assert not config.algorithm.norm_adv_by_std_in_grpo
        assert config.reward_model.judge_provider=='r004_mix_unscaled'
        assert config.reward_model.reward_manager=='rubric' and not config.reward_model.enable
        package()
        self.validation=validation
        self.size=int(config.actor_rollout_ref.rollout.n)
        self.tokenizer=tokenizer
        if not validation:
            from rubric_backfill import Backfill
            from math_verify_client import start_worker
            labels=(ROOT/'inputs/train_gold.json').read_bytes()
            metadata=json.loads((ROOT/'inputs/data.json').read_bytes())
            assert hashlib.sha256(labels).hexdigest()==metadata['label_hash']
            self.gold=json.loads(labels)
            assert len(self.gold)==metadata['train']['rows']
            start_worker()
            self.backfill=Backfill(int(config.data.train_batch_size))
        self.output=Path(config.trainer.default_local_dir).parent/'rubric'/('validation' if validation else 'train')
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
        if self.validation: raise ValueError('The training judge is restricted to MATH train')
        responses=data.batch['responses']
        meta=data.non_tensor_batch
        groups=defaultdict(list)
        items=[]
        golds=[]
        for i,length in enumerate(self.lengths(data).tolist()):
            extra=meta['extra_info'][i]
            prompt=meta['reward_prompt'][i]
            assert extra['split']=='train' and prompt.startswith(CONTRACT+'\n\n')
            assert meta['data_source'][i]=='math' and meta['reward_model'][i]['ground_truth']==''
            idx=int(extra['index'])
            label=self.gold[idx]
            assert label['index']==idx and label['prompt_sha']==hashlib.sha256(prompt.encode()).hexdigest()
            golds.append(label['gold'])
            ids=responses[i,:length]
            answer=self.tokenizer.decode(ids[ids<len(self.tokenizer)],skip_special_tokens=True)
            items.append(dict(question=prompt[len(CONTRACT)+2:],answer=answer))
            groups[str(meta['uid'][i])].append(dict(index=i,source_index=int(extra['index'])))
        assert all(len(g)==self.size==6 and len({items[x['index']]['question'] for x in g})==1 for g in groups.values())
        folder=self.output/f'{self.next_batch:06d}'
        folder.mkdir()
        self.next_batch+=1
        data.save_to_disk(str(folder/'native_rollout.pkl'))
        write(folder/'groups.json',list(groups.values()))
        rows=send(folder,dict(items=items,step=int(rollout_step),version=VERSION),golds)
        for group in groups.values():
            if any(rows[x['index']]['score'] is None for x in group):
                for x in group: rows[x['index']]=None
        data,rows=self.backfill.collect(rollout_step,data,list(groups.values()),rows,folder)
        if data is None: return {'skip_batch':True}
        responses=data.batch['responses']
        lengths=self.lengths(data)
        scores=torch.tensor([r['score'] for r in rows],dtype=torch.float32,device=responses.device)
        assert len(scores)==len(data)==96 and torch.isfinite(scores).all() and scores.min()>=-0.15 and scores.max()<=1
        terminal=torch.zeros_like(responses,dtype=torch.float32)
        terminal.scatter_(1,(lengths-1)[:,None],scores[:,None])
        assert torch.equal(terminal.sum(-1),scores)
        spread=scores.reshape(-1,self.size).std(-1)
        assert all(r['ratings']['D01'] in (0,4) for r in rows)
        stats=dict(correct=sum(r['correct'] for r in rows),
                   negative=int((scores<0).sum()),
                   process_mean=sum(r['process'] for r in rows)/len(rows),
                   penalty_mean=sum(r['penalty'] for r in rows)/len(rows),
                   verdicts=dict(Counter(r['math_verify']['verdict'] for r in rows)),
                   n=len(rows),mean=scores.mean().item(),min=scores.min().item(),max=scores.max().item(),
                   distinct_groups=int((spread>1e-6).sum()),mean_group_std=spread.mean().item(),
                   length_cap=int((lengths==responses.shape[1]).sum()))
        print('R004 mixed terminal reward (unscaled)',stats,flush=True)
        write(folder/'stats.json',stats)
        extras={'score':scores.tolist()}
        for name in package()['weights']:
            extras[name]=[r['ratings'][name] for r in rows]
        for name in ('correct','process','penalty'):
            extras[name]=[r[name] for r in rows]
        return dict(reward_tensor=terminal,reward_extra_info=extras,scored_batch=data) if return_dict else terminal
