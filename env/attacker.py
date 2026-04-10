"""
CyberSecOps Ultra v4 — Attacker Agent (Red Team)

The AttackerAgent simulates an adversary operating concurrently with the defender.
It maintains hidden state (POMDP) and adapts strategy based on defender actions.

Key behaviors:
  - Lateral movement: spreads to adjacent hosts based on attack graph
  - Exfiltration: gradually transfers data during low-defender-activity windows
  - Persistence: installs backdoors if not contained within N steps
  - Defense evasion: increases stealth_score when defender takes action
  - Adaptive: changes strategy when detected (pivots, lies low)
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Tuple

from .models import AttackerState


ATTACKER_STRATEGIES = [
    "reconnaissance", "lateral_movement", "exfiltration",
    "persistence", "privilege_escalation", "defense_evasion",
]

# Transition matrix: current_strategy -> likely_next_strategies (weighted)
STRATEGY_TRANSITIONS: Dict[str, List[Tuple[str, float]]] = {
    "reconnaissance":      [("lateral_movement", 0.5), ("reconnaissance", 0.3), ("persistence", 0.2)],
    "lateral_movement":    [("exfiltration", 0.4), ("privilege_escalation", 0.3),
                            ("persistence", 0.2), ("lateral_movement", 0.1)],
    "exfiltration":        [("exfiltration", 0.5), ("defense_evasion", 0.3), ("persistence", 0.2)],
    "persistence":         [("exfiltration", 0.4), ("lateral_movement", 0.3),
                            ("defense_evasion", 0.3)],
    "privilege_escalation":[("lateral_movement", 0.5), ("persistence", 0.3), ("exfiltration", 0.2)],
    "defense_evasion":     [("defense_evasion", 0.4), ("persistence", 0.3),
                            ("exfiltration", 0.2), ("lateral_movement", 0.1)],
}

# Defender actions that trigger attacker awareness (increase stealth, pause activity)
DETECTION_SIGNALS = {
    "isolate_host": 0.8,
    "block_ip": 0.6,
    "deploy_edr": 0.7,
    "threat_hunt": 0.9,
    "scan_host": 0.4,
    "deploy_honeypot": 0.95,
    "network_segment": 0.5,
    "analyze_logs": 0.1,
}


class AttackerAgent:
    """
    Adversarial red team agent that operates each step concurrently with the defender.

    The attacker's true state is hidden from the defender (POMDP). Only observable
    side effects (beacon traffic, log anomalies, host compromise signals) are visible.
    """

    def __init__(
        self,
        task_id: str,
        initial_hosts: List[str],
        attack_graph: Dict[str, List[str]],
        seed: Optional[int] = None,
    ) -> None:
        self._rng = random.Random(seed)
        self._task_id = task_id
        self._attack_graph = attack_graph
        self._state = AttackerState(
            current_strategy="reconnaissance",
            foothold_hosts=list(initial_hosts),
            stealth_score=0.5,
        )
        self._step = 0
        self._paused_steps = 0  # Steps attacker lies low after detection signal

    @property
    def state(self) -> AttackerState:
        return self._state

    def step(self, defender_action: Optional[str]) -> Tuple[bool, str, float]:
        """
        Execute one attacker step, reacting to the defender's action.

        Returns:
            (escalated: bool, effect_description: str, risk_delta: float)
        """
        self._step += 1
        self._state.dwell_time_steps += 1

        # React to defender
        detection_prob = DETECTION_SIGNALS.get(defender_action or "", 0.0)
        if self._rng.random() < detection_prob:
            self._state.detected_by_defender = True
            self._paused_steps = self._rng.randint(1, 3)
            self._state.stealth_score = min(
                1.0, self._state.stealth_score + 0.15
            )

        # Attacker lies low if recently detected
        if self._paused_steps > 0:
            self._paused_steps -= 1
            return False, "Attacker lying low — no new activity observed", 0.0

        # Advance strategy
        escalated, effect, risk_delta = self._execute_strategy(defender_action)

        # Transition strategy probabilistically
        self._state.current_strategy = self._next_strategy()

        return escalated, effect, risk_delta

    def _execute_strategy(self, defender_action: Optional[str]) -> Tuple[bool, str, float]:
        strategy = self._state.current_strategy

        if strategy == "reconnaissance":
            if self._rng.random() < 0.3:
                return False, "Attacker scanning internal network — reconnaissance phase", 0.02
            return False, "Attacker passively monitoring — no detectable activity", 0.0

        elif strategy == "lateral_movement":
            if self._rng.random() < 0.45:
                # Move to a new host
                targets = [h for h in self._state.lateral_targets
                           if h not in self._state.foothold_hosts]
                if targets:
                    new_host = self._rng.choice(targets)
                    self._state.foothold_hosts.append(new_host)
                    self._state.escalation_level = min(3, self._state.escalation_level + 1)
                    return True, f"Attacker moved laterally to {new_host}", 0.10
            return False, "Attacker probing laterally — no new footholds yet", 0.02

        elif strategy == "exfiltration":
            bytes_this_step = self._rng.randint(50_000, 500_000)
            self._state.exfiltrated_bytes += bytes_this_step
            mb = bytes_this_step / 1e6
            if mb > 0.3:
                return True, f"Attacker exfiltrating {mb:.1f} MB of data", 0.07
            return False, f"Attacker staging {mb:.1f} MB for exfiltration", 0.03

        elif strategy == "persistence":
            if self._rng.random() < 0.4:
                mech = self._rng.choice([
                    "scheduled_task", "registry_run_key", "wmi_subscription", "backdoor_service"
                ])
                if mech not in self._state.persistence_mechanisms:
                    self._state.persistence_mechanisms.append(mech)
                    return True, f"Attacker installed {mech} persistence mechanism", 0.08
            return False, "Attacker reinforcing existing access", 0.01

        elif strategy == "privilege_escalation":
            if self._rng.random() < 0.35:
                self._state.escalation_level = min(3, self._state.escalation_level + 1)
                return True, "Attacker escalated privileges (SYSTEM-level access obtained)", 0.12

            return False, "Attacker probing for privilege escalation paths", 0.02

        elif strategy == "defense_evasion":
            self._state.stealth_score = min(1.0, self._state.stealth_score + 0.05)
            return False, "Attacker clearing logs and masking activity", -0.01  # Reduces risk visibility

        return False, "Attacker idle", 0.0

    def _next_strategy(self) -> str:
        transitions = STRATEGY_TRANSITIONS.get(self._state.current_strategy, [])
        if not transitions:
            return "reconnaissance"
        strategies, weights = zip(*transitions)
        return self._rng.choices(list(strategies), weights=list(weights), k=1)[0]

    def get_observable_signals(self) -> Dict[str, Any]:
        """
        Returns observable signals the defender CAN see (indirect evidence of attacker).
        Does NOT expose true attacker state.
        """
        activity_score = 0.0
        if self._state.current_strategy == "exfiltration":
            activity_score = 0.7 + self._rng.uniform(-0.1, 0.1)
        elif self._state.current_strategy == "lateral_movement":
            activity_score = 0.5 + self._rng.uniform(-0.1, 0.1)
        elif self._state.current_strategy == "defense_evasion":
            activity_score = 0.2 + self._rng.uniform(-0.05, 0.05)
        elif self._state.current_strategy == "persistence":
            activity_score = 0.3 + self._rng.uniform(-0.1, 0.1)
        else:
            activity_score = 0.1 + self._rng.uniform(0, 0.1)

        # Paused attacker appears quiet
        if self._paused_steps > 0:
            activity_score *= 0.1

        return {
            "attacker_activity_score": round(max(0.0, min(1.0, activity_score)), 3),
            "visible_attack_nodes": self._visible_nodes(),
            "hidden_nodes_count": len(self._hidden_nodes()),
        }

    def _visible_nodes(self) -> List[str]:
        """Nodes the defender has discovered so far."""
        return list(self._state.foothold_hosts[:2])  # Only first 2 hosts visible

    def _hidden_nodes(self) -> List[str]:
        """Nodes the defender hasn't found yet."""
        return list(self._state.foothold_hosts[2:])

    def reveal_hidden_nodes(self) -> List[str]:
        """Called when defender executes threat_hunt — reveals hidden nodes."""
        hidden = self._hidden_nodes()
        return hidden
