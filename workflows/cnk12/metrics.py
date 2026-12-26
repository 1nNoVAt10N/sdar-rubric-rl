"""Question-clustered R/S metrics and a transparent frozen RS weighting rule."""

import statistics
from collections import Counter, defaultdict


def vector(result):
    if result is None:
        return {}
    return {
        s["dimension_id"]: s["score"] / 4 if s["status"] == "scored" else None for s in result["scores"]
    }


def h(value):
    return 1.0 if value > 1e-12 else 0.0 if value < -1e-12 else 0.5


def mean(values):
    return statistics.mean(values) if values else None


def cw_pairs(q):
    eligible = {r["response_id"] for r in q["responses"]}
    return [
        (p["a"], p["b"])
        for p in q["pairs"]
        if p["kind"] == "CW" and p["a"] in eligible and p["b"] in eligible
    ]


def rankings(questions, values):
    by_source = defaultdict(list)
    details = {}
    planned = valid = wins = ties = reverse = 0
    for q in questions:
        pairs = cw_pairs(q)
        if not pairs:
            continue
        scores = []
        for a, b in pairs:
            aa, bb = values.get(a), values.get(b)
            planned += 1
            if aa is None or bb is None:
                continue
            v = h(aa - bb)
            scores.append(v)
            valid += 1
            wins += v == 1
            ties += v == 0.5
            reverse += v == 0
        row = {
            "question_id": q["question_id"],
            "dataset": q["dataset"],
            "planned_pairs": len(pairs),
            "valid_pairs": len(scores),
            "R_effective": sum(scores) / len(pairs),
            "R_conditional": mean(scores),
        }
        details[q["question_id"]] = row
        by_source[q["dataset"]].append(row)
    source_values = {
        s: {
            "questions": len(rows),
            "R_effective": mean([x["R_effective"] for x in rows]),
            "R_conditional": mean([x["R_conditional"] for x in rows if x["R_conditional"] is not None]),
        }
        for s, rows in by_source.items()
    }
    represented = {q["dataset"] for q in questions}
    complete_sources = represented <= set(source_values)
    conditional_complete = complete_sources and all(
        source_values[s]["R_conditional"] is not None for s in represented
    )
    return {
        "R_effective": mean([source_values[s]["R_effective"] for s in sorted(represented)])
        if complete_sources
        else None,
        "R_conditional": mean([source_values[s]["R_conditional"] for s in sorted(represented)])
        if conditional_complete
        else None,
        "cw_questions": len(details),
        "planned_pairs": planned,
        "valid_pairs": valid,
        "pair_coverage": valid / planned if planned else None,
        "wins": wins,
        "ties": ties,
        "reversals": reverse,
        "by_dataset": source_values,
        "question_scores": details,
    }


def dimension_metrics(rubric, questions, judgments, repeats):
    output = {}
    excluded = {
        r["response_id"]: {
            row["dimension_id"]
            for row in (judgments.get(r["response_id"]) or {}).get("scores", [])
            if row["status"] == "not_applicable"
        }
        for q in questions
        for r in q["responses"]
    }
    for d in rubric["dimensions"]:
        did = d["dimension_id"]
        # Only explicitly inapplicable observations leave the planned denominator.
        # An undelivered Judge slot remains a planned, missing observation.
        qs = []
        for q in questions:
            eligible = [r for r in q["responses"] if did not in excluded[r["response_id"]]]
            if eligible:
                qs.append({**q, "responses": eligible})
        rows = [r for q in qs for r in q["responses"]]
        values = {r["response_id"]: vector(judgments.get(r["response_id"])).get(did) for r in rows}
        ranges = []
        switches = 0
        planned_repeats = 0
        for r in rows:
            rid = r["response_id"]
            if rid not in repeats:
                continue
            planned_repeats += 1
            triple = [values[rid]] + [vector(x).get(did) for x in repeats[rid]]
            if len(triple) != 3:
                raise RuntimeError("Three actual repeat slots required")
            if all(x is not None for x in triple):
                ranges.append(max(triple) - min(triple))
            elif any(x is not None for x in triple):
                switches += 1
        rank = rankings(qs, values)
        output[did] = {
            **rank,
            "S": 1 - statistics.mean(ranges) if ranges else None,
            "planned_repeat_responses": planned_repeats,
            "valid_three_repeat_responses": len(ranges),
            "numeric_unknown_switches": switches,
            "numeric_responses": sum(v is not None for v in values.values()),
            "planned_applicable_responses": len(rows),
            "score_coverage": sum(v is not None for v in values.values()) / len(rows) if rows else None,
            "V": None,
            "V_status": "not_measured_no_independent_process_labels",
        }
    return output


def weighted_result(result, weights):
    if result is None:
        return None, None
    applicable = scored = total = 0.0
    for item in result["scores"]:
        weight = weights[item["dimension_id"]]
        if item["status"] != "not_applicable":
            applicable += weight
        if item["status"] == "scored":
            scored += weight
            total += weight * item["score"] / 4
    return (total / scored if scored else None, scored / applicable if applicable else None)


def coverage_sample(questions, local, count):
    """Plan before seeing any score. Prefer first hits, then second hits, etc."""
    if not 0 < count <= len(questions):
        raise ValueError("Invalid calibration repeat budget")
    sources = {
        q["question_id"]: {s for d in local[q["question_id"]]["dimensions"] for s in d["source_ids"]}
        for q in questions
    }
    ordered = sorted(sources)
    hits, selected = Counter(), []
    for k in range(count):

        def priority(qid):
            bins = Counter(hits[s] for s in sources[qid])
            return tuple(bins[i] for i in range(k + 1))

        qid = max(ordered, key=priority)
        ordered.remove(qid)
        selected.append(qid)
        hits.update(sources[qid])
    return dict(
        question_ids=selected,
        covered_questions=dict(hits),
        missed_active=sorted(set().union(*sources.values()) - set(hits)),
    )


def calibration_weights(rubric, reports, n0, stability_prior_responses=0):
    # A zero prior reproduces archived v3 results. Never turn an imputation into a measured S.
    prior = stability_prior_responses
    if prior < 0:
        raise ValueError("Negative stability prior size")
    measured = (
        [(m["S"], m["valid_three_repeat_responses"]) for m in reports.values() if m["S"] is not None]
        if prior
        else []
    )
    total_observed = sum(n for _, n in measured)
    pooled = sum(s * n for s, n in measured) / total_observed if total_observed else None
    evidence = {}
    gains = {}
    for dimension in rubric["dimensions"]:
        did = dimension["dimension_id"]
        m = reports[did]
        n = sum(q["valid_pairs"] > 0 for q in m["question_scores"].values())
        r, stability, coverage = m["R_conditional"], m["S"], m["pair_coverage"]
        effective = stability
        if prior:
            k = m["valid_three_repeat_responses"] if stability is not None else 0
            # If the entire panel is missing S, use a common neutral multiplier.
            effective = (
                (k * (stability or 0) + prior * pooled) / (k + prior) if pooled is not None else 1.0
            )
        shrunk = 0.5 + n / (n + n0) * (r - 0.5) if r is not None else None
        gain = (
            (coverage or 0) * effective * max(0, 2 * shrunk - 1)
            if shrunk is not None and effective is not None
            else 0
        )
        evidence[did] = dict(
            R_conditional=r,
            S=stability,
            valid_cw_questions=n,
            pair_coverage=coverage,
            R_shrunk=shrunk,
            gain=gain,
        )
        if prior:
            status = "shrunken_observed" if k else ("pooled" if pooled is not None else "neutral")
            reason = (
                "no_valid_pairs"
                if not n or r is None
                else "no_ranking_gain"
                if r <= 0.5
                else "no_coverage"
                if not coverage
                else "zero_stability"
                if effective == 0
                else None
            )
            evidence[did].update(
                S_used=effective, S_source=status, repeat_responses=k, zero_gain_reason=reason
            )
        gains[did] = gain
    total = sum(gains.values())
    equal = {did: 1 / len(gains) for did in gains}
    weights = {did: g / total for did, g in gains.items()} if total else equal.copy()
    method = "conditional_R_with_pair_coverage_and_repeat_stability"
    if prior:
        method = "conditional_R_with_pair_coverage_and_pooled_stability"
    return dict(
        method=method if total else "equal_fallback",
        **(dict(pooled_S=pooled, stability_prior_responses=prior) if prior else {}),
        weights=weights,
        equal_weights=equal,
        n0=n0,
        evidence=evidence,
        effective_dimension_count=1 / sum(w * w for w in weights.values()),
        positive_weight_dimensions=sum(w > 0 for w in weights.values()),
        training_only_calibration_labels=True,
        V_used=False,
    )


def aggregate(rubric, q, result, weights):
    return weighted_result(result, weights)[0]


def aggregate_report(rubric, questions, judgments, repeats, orders, weights):
    values = {
        r["response_id"]: aggregate(rubric, q, judgments.get(r["response_id"]), weights)
        for q in questions
        for r in q["responses"]
    }
    reversed_rubric = {**rubric, "dimensions": list(reversed(rubric["dimensions"]))}
    rank = rankings(questions, values)
    ranges = []
    order_deltas = []
    switches = 0
    for q in questions:
        for row in q["responses"]:
            rid = row["response_id"]
            base = values[rid]
            if rid in repeats:
                vals = [base] + [aggregate(rubric, q, x, weights) for x in repeats[rid]]
                if all(x is not None for x in vals):
                    ranges.append(max(vals) - min(vals))
                elif any(x is not None for x in vals):
                    switches += 1
            if rid in orders:
                value = aggregate(reversed_rubric, q, orders[rid], weights)
                if base is not None and value is not None:
                    order_deltas.append(abs(base - value))
    rank.update(
        S_aggregate=1 - statistics.mean(ranges) if ranges else None,
        valid_three_repeat_responses=len(ranges),
        repeat_numeric_unknown_switches=switches,
        order_mean_absolute_change=mean(order_deltas),
        order_comparisons=len(order_deltas),
        numeric_responses=sum(v is not None for v in values.values()),
        planned_responses=len(values),
        score_coverage=sum(v is not None for v in values.values()) / len(values),
        scores=values,
        V=None,
        process_quality_truth_available=False,
    )
    coverage = [weighted_result(x, weights)[1] for x in judgments.values()]
    rank["mean_scored_weight_coverage"] = mean([v for v in coverage if v is not None])
    return rank


def _check_monitor_panel(current, best):
    """Only compare rankings computed on the same nonempty question panel."""
    a = current["question_scores"]
    b = best["question_scores"]
    if not a or set(a) != set(b):
        raise RuntimeError("Monitoring CW question panel changed")
    for qid in a:
        if a[qid]["dataset"] != b[qid]["dataset"]:
            raise RuntimeError("Source changed")


def select_round(current, best, config):
    """Promote a material gain in weighted R if coverage and stability hold up."""
    score = current["R_effective"]
    if score is None:
        raise RuntimeError("Primary R is unavailable; cannot count a completed scientific round")
    if best is None:
        return {
            "improved": True,
            "reason": "initial_baseline",
            "delta": None,
            "guardrails": {},
        }
    _check_monitor_panel(current, best)
    delta = score - best["R_effective"]
    # All three thresholds are inclusive. Allow for floating-point subtraction.
    epsilon = 1e-12
    tolerance = config["regression_tolerance"] + epsilon
    checks = {
        "numeric_coverage": current["score_coverage"] >= best["score_coverage"] - tolerance,
        "aggregate_stability": current["S_aggregate"] is not None
        and (best["S_aggregate"] is None or current["S_aggregate"] >= best["S_aggregate"] - tolerance),
    }
    enough_gain = delta >= config["min_delta"] - epsilon
    improved = enough_gain and all(checks.values())
    reason = "material_improvement" if improved else "guardrail_regression"
    if not enough_gain:
        reason = "insufficient_gain"
    return {
        "improved": improved,
        "reason": reason,
        "delta": delta,
        "guardrails": checks,
    }
