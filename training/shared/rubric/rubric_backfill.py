"""Assemble same-policy R004 groups without score imputation."""
import json
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np
from verl import DataProto


class Backfill:
    def __init__(self, target):
        self.target = target
        self.groups = []
        self.policy_step = None
        self.carry = None

    def inputs(self, loader):
        source = iter(loader)
        carry = self.carry
        while True:
            count = self.target - len(self.groups)
            while carry is None or len(carry) < count:
                try:
                    nxt = DataProto.from_single_dict(next(source))
                except StopIteration:
                    break
                carry = nxt if carry is None else DataProto.concat([carry, nxt])
            if carry is None:
                return
            take = min(count, len(carry))
            draw, carry = carry[:take], (carry[take:] if len(carry) > take else None)
            self.carry = carry
            yield draw

    def collect(self, step, data, groups, rows, folder):
        if self.groups and step != self.policy_step:
            raise RuntimeError("Buffered trajectories belong to an older policy")
        self.policy_step = step
        before = len(self.groups)
        for group in groups:
            indices = [x["index"] for x in group]
            scores = [rows[i] for i in indices]
            if all(x is None for x in scores):
                continue
            if any(x is None for x in scores):
                raise ValueError("Partially resolved R004 group after validation")
            selected = data.select_idxs(np.asarray(indices, dtype=np.int64))
            self.groups.append((selected, scores, (folder.name, indices)))
        total = len(self.groups)
        if total > self.target:
            raise ValueError("Selected more groups than the remaining deficit")
        admitted = {"rollout_step":step, "draw":len(groups), "previous":before,
                    "added":total-before, "buffered":total, "target":self.target,
                    "picked":[source for _, _, source in self.groups]}
        (folder / "admission.json").write_text(json.dumps(admitted))
        print(f"R004 step {step} draw {folder.name}: kept {total-before}/{len(groups)}, bank {total}/{self.target}", flush=True)
        if total != self.target:
            return None, None
        packed = DataProto.concat([g for g, _, _ in self.groups])
        packed.meta_info = dict(packed.meta_info)
        result = [r for _, scores, _ in self.groups for r in scores]
        self.groups = []
        return packed, result
