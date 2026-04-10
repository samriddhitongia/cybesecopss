"""
CyberSecOps Ultra v4 — POMDP Environment

Architecture upgrades over v3:
  1. POMDP (Partially Observable Markov Decision Process)
     - Agent observes noisy, incomplete world state
     - Attacker state is hidden (only side-effects visible)
     - risk_confidence field expresses uncertainty

  2. Dynamic Attack Graph
     - Each task defines a graph of attacker progression nodes
     - Attacker agent traverses graph each step
     - Defender containment actions prune graph edges

  3. AttackerAgent Integration
     - Red team agent steps every defender turn
     - Attacker adapts strategy when detected
     - Attacker escalation events create additional reward penalties

  4. Stochastic Outcomes
     - Action outcomes are probabilistic (not deterministic)
     - Noise injection on log relevance scores
     - Sensor confidence varies per telemetry source

  5. Enhanced PBRS
     - Φ(s) = -(risk_score * risk_confidence) [uncertainty-weighted]
     - Hesitation penalty when risk > 0.7 and agent chooses ignore

  6. Time-Decay Log Relevance
     - Log relevance_score decays each step (older = less relevant)
     - Encourages decisive action, not prolonged analysis

  7. Hidden IOC Discovery
     - threat_hunt reveals hidden IOCs (POMDP revelation)
     - deploy_honeypot traps attacker lateral movement

  8. Randomized IOCs/hosts per episode via TaskFactory
"""

from __future__ import annotations

import copy
import random
from typing import Any, Dict, List, Optional, Set, Tuple

from .models import (
    Action, ActionConstraint, AttackerState, CausalStep,
    LogEntry, NetworkFlow, Observation, Reward,
    SystemStatus, ThreatIntel, VulnerabilityAlert,
)
from .tasks import (
    CURRICULUM_ORDER, TASK_IDS, Task, TaskFactory, get_task,
)
from .attacker import AttackerAgent
from .graders import grade_with_breakdown

PBRS_GAMMA = 0.99
DIFFICULTY_RISK_BASE = {"easy": 0.28, "medium": 0.38, "hard": 0.50}

# Actions that reduce POMDP uncertainty
UNCERTAINTY_REDUCING_ACTIONS = {"threat_hunt", "scan_host", "deploy_edr", "deploy_honeypot"}

# Actions that give the attacker agent a detection signal (triggers evasion)
ATTACKER_DETECTION_ACTIONS = {"isolate_host", "block_ip", "deploy_edr", "threat_hunt",
                               "scan_host", "deploy_honeypot", "network_segment"}

# Stochastic outcome probabilities (correct action STILL has some failure rate)
ACTION_SUCCESS_PROB = {
    "easy": 0.95,
    "medium": 0.88,
    "hard": 0.80,
}


class CyberSecEnv:
    """
    CyberSecOps Ultra v4 POMDP Environment.

    Interface (OpenEnv spec):
        reset(task_id?, seed?) -> Observation
        step(action)           -> (Observation, Reward, done, info)
        state()                -> dict
    """

    def __init__(self) -> None:
        self._task: Optional[Task] = None
        self._factory: Optional[TaskFactory] = None
        self._stage: int = 0
        self._step_count: int = 0
        self._actions_taken: List[str] = []
        self._stage_actions_done: Set[str] = set()
        self._ioc_context: Dict[str, str] = {}
        self._done: bool = False
        self._risk_score: float = 0.3
        self._risk_confidence: float = 1.0
        self._causal_chain: List[CausalStep] = []
        self._forensics_collected: bool = False
        self._hidden_iocs_revealed: bool = False
        self._honeypot_deployed: bool = False
        self._rng: random.Random = random.Random(0)
        self._attacker: Optional[AttackerAgent] = None
        self._log_step_ages: List[float] = []  # for time-decay relevance
        self._attacker_escalated_this_episode: bool = False
        self._seed: Optional[int] = None

    # ------------------------------------------------------------------
    # Public Interface
    # ------------------------------------------------------------------

    async def reset(
        self,
        task_id: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> Observation:
        if task_id is None:
            task_id = CURRICULUM_ORDER[0]

        self._seed = seed if seed is not None else random.randint(0, 2**31)
        self._rng = random.Random(self._seed)

        # Build randomized task
        self._factory = TaskFactory(seed=self._seed)
        self._task = self._factory.build(task_id)

        self._stage = 0
        self._step_count = 0
        self._actions_taken = []
        self._stage_actions_done = set()
        self._ioc_context = copy.deepcopy(self._task.ioc_seeds)
        self._done = False
        self._risk_score = DIFFICULTY_RISK_BASE.get(self._task.difficulty, 0.4)
        self._risk_confidence = 0.7 + self._rng.uniform(-0.1, 0.1)  # Start uncertain
        self._causal_chain = []
        self._forensics_collected = False
        self._hidden_iocs_revealed = False
        self._honeypot_deployed = False
        self._attacker_escalated_this_episode = False

        # Initialize attacker agent
        initial_hosts = list(self._task.ioc_seeds.values())[:2]
        self._attacker = AttackerAgent(
            task_id=task_id,
            initial_hosts=initial_hosts,
            attack_graph=self._task.attack_graph,
            seed=self._seed + 1,
        )
        # Give attacker knowledge of possible lateral targets
        all_hosts = [v for k, v in self._task.ioc_seeds.items() if "host" in k]
        self._attacker.state.lateral_targets = all_hosts

        return self._build_observation()

    async def step(self, action: Action) -> Tuple[Observation, Reward, bool, Dict[str, Any]]:
        assert self._task is not None, "Call reset() before step()"

        if self._done:
            return (
                self._build_observation(),
                self._zero_reward(),
                True,
                {"error": "Episode already done"},
            )

        self._step_count += 1
        stage_before = self._stage
        risk_before = self._risk_score
        risk_conf_before = self._risk_confidence

        # ------------------------------------------------------------------
        # 1. Attacker agent steps first (adversarial turn)
        # ------------------------------------------------------------------
        attacker_escalated = False
        attacker_effect = ""
        attacker_risk_delta = 0.0
        if self._attacker is not None:
            att_esc, att_eff, att_risk = self._attacker.step(action.action_type)
            attacker_escalated = att_esc
            attacker_effect = att_eff
            attacker_risk_delta = att_risk
            if attacker_escalated:
                self._attacker_escalated_this_episode = True
                self._risk_score = min(1.0, self._risk_score + att_risk)
                # Attacker escalation reduces risk confidence (harder to know true state)
                self._risk_confidence = max(0.3, self._risk_confidence - 0.05)

        # ------------------------------------------------------------------
        # 2. Apply stochastic noise to action outcome
        # ------------------------------------------------------------------
        success_prob = ACTION_SUCCESS_PROB.get(self._task.difficulty, 0.88)
        action_succeeds = self._rng.random() < success_prob

        # ------------------------------------------------------------------
        # 3. Handle special actions
        # ------------------------------------------------------------------
        causal_effect = ""
        uncertainty_bonus = 0.0

        if action.action_type == "collect_forensics":
            self._forensics_collected = True
            causal_effect = "Forensic artifacts collected — evidence chain preserved"
            self._risk_score = max(0.0, self._risk_score - 0.04)
            self._risk_confidence = min(1.0, self._risk_confidence + 0.08)

        elif action.action_type == "threat_hunt":
            hidden_ioc_count = self._task.hidden_ioc_count
            if hidden_ioc_count > 0 and action_succeeds:
                self._hidden_iocs_revealed = True
                revealed = self._attacker.reveal_hidden_nodes() if self._attacker else []
                causal_effect = (
                    f"Threat hunt revealed {hidden_ioc_count} hidden IOCs across {len(revealed)+1} hosts"
                )
                self._risk_score = max(0.0, self._risk_score - 0.05)
                self._risk_confidence = min(1.0, self._risk_confidence + 0.15)
                uncertainty_bonus = 0.06
            else:
                causal_effect = "Threat hunt completed — no additional IOCs found"
                self._risk_confidence = min(1.0, self._risk_confidence + 0.05)
                uncertainty_bonus = 0.02

        elif action.action_type == "deploy_honeypot":
            self._honeypot_deployed = True
            causal_effect = "Honeypot deployed — will trap next lateral movement attempt"
            self._risk_confidence = min(1.0, self._risk_confidence + 0.10)
            uncertainty_bonus = 0.03
            # Honeypot traps attacker if they try lateral movement
            if self._attacker and self._attacker.state.current_strategy == "lateral_movement":
                self._attacker.state.detected_by_defender = True
                causal_effect += " — attacker lateral movement TRAPPED by honeypot!"

        elif action.action_type == "network_segment":
            causal_effect = "Network segmentation applied — reducing lateral movement surface"
            self._risk_score = max(0.0, self._risk_score - 0.03)
            self._risk_confidence = min(1.0, self._risk_confidence + 0.05)
            uncertainty_bonus = 0.02

        # ------------------------------------------------------------------
        # 4. Check action constraints
        # ------------------------------------------------------------------
        constraint_violated, constraint_penalty = self._check_constraints(action)
        if constraint_violated:
            causal_effect = f"CONSTRAINT VIOLATION: {action.action_type} taken out of order"
            self._risk_score = min(1.0, self._risk_score + 0.04)

        # ------------------------------------------------------------------
        # 5. Evaluate action against solution (stochastic)
        # ------------------------------------------------------------------
        current_solution: List[str] = self._task.solution_per_stage[
            min(self._stage, len(self._task.solution_per_stage) - 1)
        ]
        is_correct = action.action_type in current_solution
        is_fp = action.action_type in self._task.false_positive_actions

        # Stochastic: correct action can occasionally fail
        if is_correct and not action_succeeds:
            is_correct = False
            causal_effect = (
                f"{action.action_type} attempted but failed (network timeout / "
                f"permission denied) — try again or use alternative"
            )

        correctness = efficiency = timeliness = 0.0
        fp_penalty = escalation_penalty = timeout_penalty = 0.0
        completion_bonus = early_bonus = forensics_bonus = ordering_bonus = 0.0
        hesitation_penalty = attacker_escalation_penalty = 0.0

        skip_eval = action.action_type in (
            "collect_forensics", "threat_hunt", "deploy_honeypot", "network_segment"
        )

        if not skip_eval:
            if is_correct:
                correctness = 0.30
                self._actions_taken.append(action.action_type)
                self._stage_actions_done.add(action.action_type)
                self._risk_score = max(0.0, self._risk_score - 0.08)
                self._risk_confidence = min(1.0, self._risk_confidence + 0.04)
                causal_effect = f"{action.action_type} applied → threat vector partially contained"

                # Ordering bonus
                flat_optimal = (self._task.optimal_ordering[0]
                                if self._task.optimal_ordering else [])
                if flat_optimal:
                    expected = next(
                        (i for i, a in enumerate(flat_optimal) if a == action.action_type), None
                    )
                    if expected is not None:
                        actual = len(self._stage_actions_done) - 1
                        if abs(actual - expected) <= 1:
                            ordering_bonus = 0.05

            elif is_fp:
                fp_penalty = -0.25
                self._risk_score = min(1.0, self._risk_score + 0.03)
                causal_effect = f"FALSE POSITIVE: {action.action_type} wasted on benign activity"

            elif action.action_type == "ignore":
                # Hesitation penalty when risk is high
                if self._risk_score > 0.7:
                    hesitation_penalty = -round(0.05 + (self._risk_score - 0.7) * 0.2, 4)
                causal_effect = f"Agent chose to ignore — risk remains at {self._risk_score:.2f}"

            else:
                correctness = -0.20
                self._risk_score = min(1.0, self._risk_score + 0.05)
                causal_effect = (
                    causal_effect or
                    f"{action.action_type} ineffective — wrong action for current threat"
                )

        # Timeliness
        if is_correct and self._stage == 0 and self._step_count <= 3:
            timeliness = 0.05

        # Efficiency
        if self._step_count <= self._task.budget:
            efficiency = 0.02 if is_correct else 0.0
        else:
            efficiency = -0.05

        # Forensics bonus
        if self._forensics_collected and action.action_type in ("isolate_host", "restore_backup"):
            forensics_bonus = 0.08

        # Attacker escalation penalty this step
        if attacker_escalated:
            attacker_escalation_penalty = -0.08

        # ------------------------------------------------------------------
        # 6. Stage resolution
        # ------------------------------------------------------------------
        stage_needed = set(current_solution)
        stage_resolved = stage_needed.issubset(self._stage_actions_done)
        done = False

        if stage_resolved:
            if self._stage == 0:
                completion_bonus = 0.50
                if self._step_count <= max(1, self._task.budget // 2):
                    early_bonus = 0.10
            else:
                completion_bonus = 0.25
            self._risk_score = max(0.0, self._risk_score - 0.25)
            self._risk_confidence = min(1.0, self._risk_confidence + 0.15)
            done = True
        elif not stage_resolved and not is_correct and not is_fp and not skip_eval:
            if self._stage < len(self._task.solution_per_stage) - 1:
                self._stage += 1
                self._stage_actions_done = set()
                escalation_penalty = -0.15
                self._risk_score = min(1.0, self._risk_score + 0.20)
                self._risk_confidence = max(0.3, self._risk_confidence - 0.08)

        # Timeout
        if self._step_count >= self._task.max_steps and not done:
            timeout_penalty = -0.30
            self._risk_score = 1.0
            done = True

        self._done = done

        # ------------------------------------------------------------------
        # 7. PBRS computation (uncertainty-weighted potential)
        # ------------------------------------------------------------------
        potential_before = -(risk_before * risk_conf_before)
        potential_after = -(self._risk_score * self._risk_confidence)
        raw = (
            correctness + timeliness + efficiency + fp_penalty
            + escalation_penalty + timeout_penalty + completion_bonus
            + early_bonus + forensics_bonus + ordering_bonus + constraint_penalty
            + hesitation_penalty + attacker_escalation_penalty + uncertainty_bonus
        )
        total = round(max(-1.0, min(1.0, raw)), 4)
        shaped = round(
            max(-1.0, min(1.0, raw + PBRS_GAMMA * potential_after - potential_before)), 4
        )

        reward = Reward(
            total=total,
            correctness=round(correctness, 4),
            timeliness=round(timeliness, 4),
            efficiency=round(efficiency, 4),
            false_positive_penalty=round(fp_penalty, 4),
            escalation_penalty=round(escalation_penalty, 4),
            timeout_penalty=round(timeout_penalty, 4),
            constraint_violation_penalty=round(constraint_penalty, 4),
            hesitation_penalty=round(hesitation_penalty, 4),
            attacker_escalation_penalty=round(attacker_escalation_penalty, 4),
            ordering_bonus=round(ordering_bonus, 4),
            completion_bonus=round(completion_bonus, 4),
            early_containment_bonus=round(early_bonus, 4),
            forensics_bonus=round(forensics_bonus, 4),
            uncertainty_resolution_bonus=round(uncertainty_bonus, 4),
            potential_before=round(potential_before, 4),
            potential_after=round(potential_after, 4),
            shaped_reward=shaped,
            stage_before=stage_before,
            stage_after=self._stage,
            action_was_correct=is_correct,
            action_was_false_positive=is_fp,
            constraint_violated=constraint_violated,
            attacker_moved=attacker_escalated,
        )

        # Record causal step
        self._causal_chain.append(CausalStep(
            step=self._step_count,
            action_type=action.action_type,
            target=action.target,
            effect=causal_effect,
            risk_delta=round(self._risk_score - risk_before, 4),
            stage_changed=(self._stage != stage_before),
            attacker_response=attacker_effect if attacker_escalated else None,
        ))

        info: Dict[str, Any] = {}
        if done:
            score, breakdown = grade_with_breakdown(
                task_id=self._task.id,
                actions_taken=self._actions_taken,
                stage_reached=self._stage,
                steps_taken=self._step_count,
                budget=self._task.budget,
                difficulty=self._task.difficulty,
                false_positive_actions=self._task.false_positive_actions,
                optimal_ordering=self._task.optimal_ordering,
                solution=current_solution,
                final_risk_score=self._risk_score,
                hidden_ioc_count=self._task.hidden_ioc_count,
                attacker_escalated=self._attacker_escalated_this_episode,
            )
            attacker_final = self._attacker.state if self._attacker else None
            info = {
                "score": score,
                "score_breakdown": breakdown,
                "task_id": self._task.id,
                "actions_taken": list(self._actions_taken),
                "stage_reached": self._stage,
                "steps": self._step_count,
                "risk_score_final": round(self._risk_score, 4),
                "forensics_collected": self._forensics_collected,
                "hidden_iocs_revealed": self._hidden_iocs_revealed,
                "attacker_strategy_final": (
                    attacker_final.current_strategy if attacker_final else None
                ),
                "attacker_exfil_bytes": (
                    attacker_final.exfiltrated_bytes if attacker_final else 0
                ),
                "attacker_escalated": self._attacker_escalated_this_episode,
            }

        return self._build_observation(), reward, done, info

    async def state(self) -> Dict[str, Any]:
        if self._task is None:
            return {"status": "uninitialized"}
        attacker_obs = (
            self._attacker.get_observable_signals() if self._attacker else {}
        )
        return {
            "task_id": self._task.id,
            "task_name": self._task.name,
            "difficulty": self._task.difficulty,
            "stage": self._stage,
            "step": self._step_count,
            "max_steps": self._task.max_steps,
            "budget": self._task.budget,
            "budget_remaining": max(0, self._task.budget - self._step_count),
            "actions_taken": list(self._actions_taken),
            "stage_actions_done": list(self._stage_actions_done),
            "ioc_context": dict(self._ioc_context),
            "risk_score": round(self._risk_score, 4),
            "risk_confidence": round(self._risk_confidence, 4),
            "done": self._done,
            "forensics_collected": self._forensics_collected,
            "hidden_iocs_revealed": self._hidden_iocs_revealed,
            "causal_chain_length": len(self._causal_chain),
            "attacker_activity_score": attacker_obs.get("attacker_activity_score", 0.0),
        }

    async def close(self) -> None:
        pass

    def curriculum_order(self) -> List[str]:
        return list(CURRICULUM_ORDER)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _check_constraints(self, action: Action) -> Tuple[bool, float]:
        for c in self._task.action_constraints:
            if c["action_type"] != action.action_type:
                continue
            for req in c.get("requires", []):
                if req not in self._actions_taken:
                    penalty = -0.10 * c.get("violation_penalty_mult", 1.0)
                    return True, round(penalty, 4)
            for m in c.get("mutex_with", []):
                if m in self._actions_taken:
                    penalty = -0.10 * c.get("violation_penalty_mult", 1.0)
                    return True, round(penalty, 4)
        return False, 0.0

    def _build_observation(self) -> Observation:
        assert self._task is not None
        stage_idx = min(self._stage, len(self._task.stages) - 1)
        stage_data = self._task.stages[stage_idx]

        # Apply time-decay to log relevance scores
        decay = max(0.3, 1.0 - self._step_count * 0.04)

        noise_copy = list(stage_data.logs_noise)
        self._rng.shuffle(noise_copy)
        all_raw = sorted(
            stage_data.logs_malicious + noise_copy,
            key=lambda x: x["timestamp"],
        )

        logs = []
        for r in all_raw:
            entry_data = dict(r)
            # Apply stochastic noise injection
            base_noise = entry_data.get("noise_level", 0.0)
            injected_noise = base_noise + self._rng.uniform(0, 0.1)
            entry_data["noise_level"] = round(min(1.0, injected_noise), 3)
            # Time-decay relevance (only on noise logs)
            if not entry_data.get("is_malicious", True):
                entry_data["relevance_score"] = round(
                    entry_data.get("relevance_score", 1.0) * decay, 3
                )
            logs.append(LogEntry(**{k: v for k, v in entry_data.items()
                                    if k in LogEntry.model_fields}))

        statuses = [SystemStatus(**s) for s in stage_data.system_statuses]
        flows = [NetworkFlow(**f) for f in stage_data.network_flows]

        # Filter hidden IOCs unless revealed
        intel_raw = [t for t in stage_data.threat_intel
                     if not t.get("is_hidden", False) or self._hidden_iocs_revealed]
        intel = [ThreatIntel(**t) for t in intel_raw]

        # Inject honeypot intel if active
        if self._honeypot_deployed:
            intel.append(ThreatIntel(
                ioc="honeypot-trap",
                ioc_type="host",
                threat_actor="Honeypot Detection",
                confidence=1.0,
                tags=["honeypot", "active"],
                mitre_tactic="Discovery",
                mitre_technique="T1016",
                feed_reliability=1.0,
                is_hidden=False,
            ))

        vulns = [VulnerabilityAlert(**v) for v in stage_data.vulnerability_alerts]
        constraints = [ActionConstraint(**c) for c in self._task.action_constraints]
        kill_chain = self._infer_kill_chain(intel)
        threat_conf = max((t.confidence for t in intel), default=0.0)

        # Get attacker observable signals
        attacker_signals = (
            self._attacker.get_observable_signals() if self._attacker else {}
        )

        return Observation(
            task_id=self._task.id,
            task_name=self._task.name,
            difficulty=self._task.difficulty,
            stage=self._stage,
            step=self._step_count,
            budget_remaining=max(0, self._task.budget - self._step_count),
            max_steps=self._task.max_steps,
            logs=logs,
            alerts=stage_data.alerts,
            system_statuses=statuses,
            network_flows=flows,
            threat_intel=intel,
            vulnerability_alerts=vulns,
            ioc_context=dict(self._ioc_context),
            actions_taken_this_episode=list(self._actions_taken),
            allowed_actions=self._allowed_actions(),
            hint=stage_data.hint,
            risk_score=round(self._risk_score, 4),
            risk_confidence=round(self._risk_confidence, 4),
            causal_chain=list(self._causal_chain),
            action_constraints=constraints,
            kill_chain_stage=kill_chain,
            threat_classification_confidence=round(
                threat_conf * self._risk_confidence, 4
            ),
            visible_attack_nodes=attacker_signals.get("visible_attack_nodes", []),
            hidden_nodes_count=attacker_signals.get("hidden_nodes_count", 0),
            attacker_activity_score=attacker_signals.get("attacker_activity_score", 0.0),
        )

    def _infer_kill_chain(self, intel: List[ThreatIntel]) -> Optional[str]:
        tactics = [t.mitre_tactic for t in intel if t.mitre_tactic]
        if not tactics:
            return None
        priority = [
            "Impact", "Exfiltration", "Collection", "Command and Control",
            "Lateral Movement", "Privilege Escalation", "Defense Evasion",
            "Credential Access", "Discovery", "Execution", "Persistence",
            "Initial Access", "Reconnaissance",
        ]
        for tactic in priority:
            if tactic in tactics:
                return tactic
        return tactics[0]

    def _allowed_actions(self) -> List[str]:
        return [
            "analyze_logs", "block_ip", "isolate_host", "reset_credentials",
            "restore_backup", "scan_host", "deploy_edr", "revoke_token",
            "patch_vulnerability", "escalate_incident", "close_incident",
            "quarantine_email", "disable_account", "collect_forensics",
            "threat_hunt", "deploy_honeypot", "network_segment", "ignore",
        ]

    def _zero_reward(self) -> Reward:
        return Reward(
            total=0.0, correctness=0.0, timeliness=0.0, efficiency=0.0,
            false_positive_penalty=0.0, escalation_penalty=0.0,
            timeout_penalty=0.0, completion_bonus=0.0,
            stage_before=self._stage, stage_after=self._stage,
        )
