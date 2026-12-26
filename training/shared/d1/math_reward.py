import re
from upstream.math500_utils import last_boxed_only_string, remove_boxed, is_equiv

def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    tag = re.search(r"<answer>(.*?)</answer>", solution_str, flags=re.S)
    region = tag.group(1) if tag else solution_str
    format_reward = (0.75 if tag else 0.25) + (0.25 if r"\boxed" in region else 0)
    box = last_boxed_only_string(solution_str)
    try:
        pred = remove_boxed(box) if box else None
    except (AssertionError, TypeError, ValueError):
        pred = None
    correct = bool(pred is not None and ground_truth and is_equiv(pred, ground_truth))
    return {"score": 2.0 * correct + format_reward, "acc": int(correct), "format": format_reward}
