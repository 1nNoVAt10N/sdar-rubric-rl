"""d1 manager for frozen R004. One scalar per complete response, no reference label."""
from collections import defaultdict
from pathlib import Path
import torch
from assignment import CONTRACT, VERSION, package, send, write

class RubricRewardManager:
    def __init__(self,config,tokenizer,validation):
        assert config.algorithm.name=='d1' and not config.algorithm.use_kl_in_reward
        assert not config.reward_model.launch_reward_fn_async
        assert not config.reward_model.reward_kwargs.overlong_buffer_cfg.enable
        assert not config.algorithm.norm_adv_by_std_in_grpo
        assert config.reward_model.judge_provider=='r004'
        package()
        self.validation=validation
        self.size=int(config.actor_rollout_ref.rollout.n)
        self.tokenizer=tokenizer
        if not validation:
            from rubric_backfill import Backfill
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
        if self.validation: raise ValueError('The training judge is restricted to GSM8K train')
        responses=data.batch['responses']
        meta=data.non_tensor_batch
        groups=defaultdict(list)
        items=[]
        for i,length in enumerate(self.lengths(data).tolist()):
            extra=meta['extra_info'][i]
            prompt=meta['reward_prompt'][i]
            assert extra['split']=='train' and prompt.startswith(CONTRACT+'\n\n')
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
        rows=send(folder,dict(items=items,step=int(rollout_step),version=VERSION))
        for group in groups.values():
            if any(rows[x['index']]['score'] is None for x in group):
                for x in group: rows[x['index']]=None
        data,rows=self.backfill.collect(rollout_step,data,list(groups.values()),rows,folder)
        if data is None: return {'skip_batch':True}
        responses=data.batch['responses']
        lengths=self.lengths(data)
        scores=torch.tensor([r['score'] for r in rows],dtype=torch.float32,device=responses.device)
        assert len(scores)==len(data)==96 and torch.isfinite(scores).all() and scores.min()>=0 and scores.max()<=1
        terminal=torch.zeros_like(responses,dtype=torch.float32)
        terminal.scatter_(1,(lengths-1)[:,None],scores[:,None])
        assert torch.equal(terminal.sum(-1),scores)
        spread=scores.reshape(-1,self.size).std(-1)
        stats=dict(n=len(rows),mean=scores.mean().item(),min=scores.min().item(),max=scores.max().item(),
                   distinct_groups=int((spread>1e-6).sum()),mean_group_std=spread.mean().item(),
                   length_cap=int((lengths==responses.shape[1]).sum()))
        print('R004 terminal reward',stats,flush=True)
        write(folder/'stats.json',stats)
        extras={'score':scores.tolist()}
        for name in package()['weights']:extras[name]=[r['ratings'][name] for r in rows]
        return dict(reward_tensor=terminal,reward_extra_info=extras,scored_batch=data) if return_dict else terminal
