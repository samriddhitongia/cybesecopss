"""
CyberSecOps Ultra v4 — Deterministic Graders

Upgrades over v3:
  - Adaptive weights: weights shift based on task difficulty and attacker pressure
  - Risk-aware scoring: penalizes hesitation proportional to final risk_score
  - Prioritization reward: ordered correctness > unordered correctness
  - LCS-based ordering score (v3 preserved, tuned)
  - Uncertainty resolution bonus: rewarded for using threat_hunt/scan_host
  - All graders return (float score, dict breakdown) for interpretability
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _coverage(actions_taken: List[str], solution: List[str]) -> float:
    if not solution:
        return 1.0
    taken = set(actions_taken)
    solved = sum(1 for a in set(solution) if a in taken)
    return solved / len(set(solution))


def _ordering_score(actions_taken: List[str], optimal_order: List[str]) -> float:
    """LCS ratio between agent action sequence and optimal order."""
    if not optimal_order:
        return 1.0
    relevant = [a for a in actions_taken if a in set(optimal_order)]
    if not relevant:
        return 0.0
    n, m = len(relevant), len(optimal_order)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if relevant[i - 1] == optimal_order[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    return dp[n][m] / m


def _fp_penalty(actions_taken: List[str], fp_actions: List[str]) -> float:
    count = sum(1 for a in actions_taken if a in fp_actions)
    return min(count * 0.08, 0.25)


def _early_bonus(stage_reached: int, steps: int, half_budget: int) -> float:
    if stage_reached == 0 and steps <= half_budget:
        return 0.10
    return 0.0


def _forensics_bonus(actions_taken: List[str]) -> float:
    """Bonus for forensics-before-destructive sequencing."""
    forensics_idx = next((i for i, a in enumerate(actions_taken) if a == "collect_forensics"), None)
    destructive_idx = next(
        (i for i, a in enumerate(actions_taken) if a in ("isolate_host", "restore_backup")), None
    )
    if forensics_idx is not None and destructive_idx is not None and forensics_idx < destructive_idx:
        return 0.08
    return 0.0


def _uncertainty_resolution_bonus(actions_taken: List[str], hidden_ioc_count: int) -> float:
    """Bonus for using discovery actions on tasks with hidden IOCs."""
    if hidden_ioc_count > 0 and "threat_hunt" in actions_taken:
        return 0.06
    if "scan_host" in actions_taken:
        return 0.02
    return 0.0


def _risk_hesitation_penalty(final_risk: float, actions_taken: List[str]) -> float:
    """
    Penalizes agents that chose ignore/analyze_logs heavily when risk was high.
    Adaptive: penalty scales with final risk.
    """
    passive_count = sum(1 for a in actions_taken if a in ("ignore", "analyze_logs"))
    total = len(actions_taken)
    if total == 0:
        return 0.0
    passive_ratio = passive_count / total
    if final_risk > 0.7 and passive_ratio > 0.4:
        return round(min(0.15, passive_ratio * final_risk * 0.3), 4)
    return 0.0


def _adaptive_weights(difficulty: str, stage_reached: int, attacker_escalated: bool) -> Dict[str, float]:
    """
    Adaptive scoring weights based on:
    - difficulty: harder tasks weight ordering and coverage more
    - stage_reached: lower is better (higher weight for early containment)
    - attacker_escalated: if attacker escalated, speed matters more
    """
    base = {
        "easy":   {"coverage": 0.45, "ordering": 0.20, "efficiency": 0.10},
        "medium": {"coverage": 0.40, "ordering": 0.25, "efficiency": 0.10},
        "hard":   {"coverage": 0.35, "ordering": 0.30, "efficiency": 0.10},
    }
    weights = dict(base.get(difficulty, base["medium"]))
    if attacker_escalated:
        weights["efficiency"] += 0.05
        weights["coverage"] -= 0.05
    return weights


# ---------------------------------------------------------------------------
# Unified grader
# ---------------------------------------------------------------------------

def grade_with_breakdown(
    task_id: str,
    actions_taken: List[str],
    stage_reached: int,
    steps_taken: int,
    budget: int,
    difficulty: str = "medium",
    false_positive_actions: Optional[List[str]] = None,
    optimal_ordering: Optional[List[List[str]]] = None,
    solution: Optional[List[str]] = None,
    final_risk_score: float = 0.0,
    hidden_ioc_count: int = 0,
    attacker_escalated: bool = False,
) -> Tuple[float, Dict[str, float]]:
    """
    Unified adaptive grader. Returns (score, breakdown_dict).

    All task-specific graders route through this function.
    Weights adapt based on difficulty, attacker pressure, and performance.
    """
    if false_positive_actions is None:
        false_positive_actions = []
    if optimal_ordering is None:
        optimal_ordering = [[]]
    if solution is None:
        solution = []

    flat_optimal = optimal_ordering[0] if optimal_ordering else []
    weights = _adaptive_weights(difficulty, stage_reached, attacker_escalated)

    cov = _coverage(actions_taken, solution)
    ord_score = _ordering_score(actions_taken, flat_optimal)
    fp = _fp_penalty(actions_taken, false_positive_actions)
    early = _early_bonus(stage_reached, steps_taken, budget // 2)
    forensics = _forensics_bonus(actions_taken)
    uncertainty = _uncertainty_resolution_bonus(actions_taken, hidden_ioc_count)
    hesitation = _risk_hesitation_penalty(final_risk_score, actions_taken)

    # Efficiency score
    if steps_taken <= budget:
        efficiency = weights["efficiency"] * (1.0 - steps_taken / max(budget, 1))
    else:
        over_budget_ratio = (steps_taken - budget) / max(budget, 1)
        efficiency = -min(0.15, over_budget_ratio * 0.2)

    # Timeliness: stage_reached=0 means excellent, higher = worse
    if stage_reached == 0:
        timeliness = 0.10
    elif stage_reached == 1:
        timeliness = 0.05
    else:
        timeliness = 0.0

    raw = (
        weights["coverage"] * cov
        + weights["ordering"] * ord_score
        + timeliness
        + efficiency
        + early
        + forensics
        + uncertainty
        - fp
        - hesitation
    )

    # Risk-aware adjustment: high final risk = score penalty
    risk_penalty = 0.0
    if final_risk_score > 0.6:
        risk_penalty = (final_risk_score - 0.6) * 0.3
        raw -= risk_penalty

    score = round(max(0.0, min(1.0, raw)), 4)

    breakdown = {
        "coverage": round(weights["coverage"] * cov, 4),
        "ordering": round(weights["ordering"] * ord_score, 4),
        "timeliness": round(timeliness, 4),
        "efficiency": round(efficiency, 4),
        "early_containment": round(early, 4),
        "forensics_bonus": round(forensics, 4),
        "uncertainty_resolution": round(uncertainty, 4),
        "fp_penalty": round(-fp, 4),
        "hesitation_penalty": round(-hesitation, 4),
        "risk_penalty": round(-risk_penalty, 4),
        "raw": round(raw + risk_penalty, 4),  # raw before risk adjustment
        "final": score,
    }

    return score, breakdown


def grade(
    task_id: str,
    actions_taken: List[str],
    stage: int,
    steps: int,
    budget: int,
) -> float:
    """Convenience wrapper — returns score only."""
    score, _ = grade_with_breakdown(task_id, actions_taken, stage, steps, budget)
    return score
