"""
CyberSecOps Ultra v4 — Inference Agent

Upgrades over v3:
  1. Persistent memory: agent retains belief state across steps (not just last 3)
  2. Self-reflection loop: after scoring <0.3, agent re-evaluates its reasoning
  3. Top-K action reasoning: prompt requests ranked alternatives, not just one
  4. Improved fallback: context-aware fallback (not naive analyze_logs)
  5. Belief state tracking: tracks estimated attacker position from observable signals
  6. POMDP-aware prompting: explicitly surfaces uncertainty to the model
  7. Retry with exponential backoff + jitter
  8. Async episode runner with semaphore-controlled parallelism

Environment variables:
  HF_TOKEN       — API key (HuggingFace / OpenAI-compatible)
  API_BASE_URL   — inference endpoint (default: HF Inference Router)
  MODEL_NAME     — model to benchmark (default: Qwen/Qwen2.5-72B-Instruct)
  TASK_ID        — run only a single task
  USE_COT        — "true"/"false" (default: true)
  SEED           — integer seed (default: 42)
  MAX_PARALLEL   — parallel episode workers (default: 1)
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Tuple

from openai import AsyncOpenAI

from env.environment import CyberSecEnv, CURRICULUM_ORDER
from env.tasks import ALL_TASKS
from env.models import Action

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
API_KEY: str = os.environ.get("HF_TOKEN", "")
API_BASE_URL: str = os.environ.get("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME: str = os.environ.get("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")
BENCHMARK: str = "cybersecops_ultra_v4"
SINGLE_TASK: str = os.environ.get("TASK_ID", "")
USE_COT: bool = os.environ.get("USE_COT", "true").lower() == "true"
SEED: int = int(os.environ.get("SEED", "42"))
MAX_PARALLEL: int = int(os.environ.get("MAX_PARALLEL", "1"))

VALID_ACTIONS = {
    "analyze_logs", "block_ip", "isolate_host", "reset_credentials",
    "restore_backup", "scan_host", "deploy_edr", "revoke_token",
    "patch_vulnerability", "escalate_incident", "close_incident",
    "quarantine_email", "disable_account", "collect_forensics",
    "threat_hunt", "deploy_honeypot", "network_segment", "ignore",
}

# ---------------------------------------------------------------------------
# Agent memory / belief state
# ---------------------------------------------------------------------------

@dataclass
class BeliefState:
    """Agent's internal belief about the world state across steps."""
    identified_threats: List[str] = field(default_factory=list)
    confirmed_iocs: List[str] = field(default_factory=list)
    suspected_attacker_strategy: Optional[str] = None
    risk_trend: Deque[float] = field(default_factory=lambda: deque(maxlen=5))
    reflection_notes: List[str] = field(default_factory=list)
    step_scores: Deque[float] = field(default_factory=lambda: deque(maxlen=5))
    actions_tried: List[str] = field(default_factory=list)

    def update(self, obs: Any, reward: Any) -> None:
        self.risk_trend.append(obs.risk_score)
        self.step_scores.append(reward.total)
        self.actions_tried.append(reward.stage_before.__class__.__name__)  # placeholder

    def risk_rising(self) -> bool:
        if len(self.risk_trend) < 3:
            return False
        return list(self.risk_trend)[-1] > list(self.risk_trend)[-3]

    def recent_avg_reward(self) -> float:
        if not self.step_scores:
            return 0.0
        return sum(self.step_scores) / len(self.step_scores)


# ---------------------------------------------------------------------------
# System prompts
# ---------------------------------------------------------------------------

SYSTEM_BASE = """You are an expert cybersecurity SOC analyst (CISSP, GCIH, 15+ years experience).
You operate in a PARTIALLY OBSERVABLE environment — you cannot see the full attacker state.
Use observable signals (logs, flows, threat intel, attacker_activity_score) to infer attacker position.

ALLOWED ACTIONS:
analyze_logs, block_ip, isolate_host, reset_credentials, restore_backup,
scan_host, deploy_edr, revoke_token, patch_vulnerability, escalate_incident,
close_incident, quarantine_email, disable_account, collect_forensics,
threat_hunt, deploy_honeypot, network_segment, ignore

TACTICAL RULES:
- POMDP: attacker_activity_score and hidden_nodes_count hint at unseen threats
- HIGH RISK (>0.7): take containment action immediately — do NOT ignore
- Use threat_hunt on APT/supply_chain to reveal hidden IOCs (raises risk_confidence)
- Use collect_forensics BEFORE isolate_host or restore_backup on complex tasks
- For ransomware: isolate_host → block_ip → restore_backup (strict order)
- For cloud breach: revoke_token is the SINGLE most critical first action
- For insider: disable_account + quarantine_email (NOT isolate_host — over-escalation)
- risk_confidence < 0.5 means high uncertainty — use scan/threat_hunt to clarify
- attacker_activity_score > 0.6 means attacker is moving — act immediately
- Hesitation (repeated ignore/analyze_logs) when risk > 0.7 incurs penalty

NEW ACTIONS:
- deploy_honeypot: traps attacker lateral movement — good when attacker_activity_score > 0.5
- network_segment: reduces lateral movement surface — good for active APT campaigns
"""

SYSTEM_COT = SYSTEM_BASE + """
RESPONSE FORMAT (chain-of-thought):
1. POMDP STATE: What do I know vs not know? (uncertainty assessment)
2. THREAT: What is the active threat? (1 sentence)
3. ATTACKER POSITION: Where is the attacker likely? (use activity_score + kill_chain)
4. KEY SIGNALS: 3 most important malicious signals vs noise
5. CONSTRAINTS: Any prerequisites I must satisfy first?
6. TOP-3 ACTIONS: Rank 3 candidate actions with brief rationale
7. DECISION: Which action is best, and why?

Final line MUST be:
ACTION: <action_type> [target]

Example:
1. POMDP: Know C2 IP from TI. Don't know: attacker's lateral reach (hidden_nodes=2)
2. THREAT: APT29 lateral movement via pass-the-hash
3. ATTACKER: Lateral movement phase (activity_score=0.73), likely on 2+ hosts
4. SIGNALS: • Pass-the-hash event (conf=0.90) • Kerberoasting spike (47 TGS/30s) • C2 beacon (score=0.91)
5. CONSTRAINTS: Must collect_forensics before isolate_host
6. TOP-3: (1) collect_forensics — enables isolation without losing evidence; (2) threat_hunt — reveal hidden nodes; (3) block_ip — cuts C2
7. DECISION: collect_forensics first (constraint satisfied, evidence preserved)
ACTION: collect_forensics
"""

SYSTEM_DIRECT = SYSTEM_BASE + """
RESPONSE FORMAT: Single line only:
  action_type [target]

Examples: block_ip 185.23.44.1 | isolate_host file-server | revoke_token AKIAIOSFODNN7
"""


# ---------------------------------------------------------------------------
# Observation → prompt
# ---------------------------------------------------------------------------

def _obs_to_prompt(obs: Any, belief: BeliefState, use_cot: bool) -> str:
    lines = [
        f"=== TASK: {obs.task_name} ({obs.difficulty.upper()}) ===",
        f"Stage: {obs.stage}/2 | Step: {obs.step}/{obs.max_steps} | "
        f"Budget remaining: {obs.budget_remaining} | "
        f"Risk: {obs.risk_score:.2f} (confidence: {obs.risk_confidence:.0%})",
    ]

    if obs.kill_chain_stage:
        lines.append(f"Kill-chain stage: {obs.kill_chain_stage}")
    if obs.threat_classification_confidence > 0:
        lines.append(f"Threat confidence: {obs.threat_classification_confidence:.0%}")

    # POMDP signals
    lines.append(f"\n[POMDP UNCERTAINTY]")
    lines.append(f"  Attacker activity score: {obs.attacker_activity_score:.2f} "
                 f"({'HIGH — act now' if obs.attacker_activity_score > 0.6 else 'moderate'})")
    lines.append(f"  Visible attack nodes: {obs.visible_attack_nodes or 'none detected'}")
    lines.append(f"  Hidden nodes (unknown to you): {obs.hidden_nodes_count}")
    lines.append(f"  Risk confidence: {obs.risk_confidence:.0%} "
                 f"({'HIGH UNCERTAINTY' if obs.risk_confidence < 0.5 else 'acceptable'})")

    # Alerts
    lines.append("\n[SIEM ALERTS]")
    for a in obs.alerts:
        lines.append(f"  ● {a}")

    # Logs (sorted by malicious_probability desc)
    lines.append("\n[LOG STREAM — sorted by malicious probability]")
    sorted_logs = sorted(obs.logs, key=lambda l: l.malicious_probability, reverse=True)
    for log in sorted_logs[:12]:
        ioc_str = f" [IOCs: {', '.join(log.referenced_iocs)}]" if log.referenced_iocs else ""
        noise_str = f" [noise:{log.noise_level:.1f}]" if log.noise_level > 0.2 else ""
        rel_str = f" [rel:{log.relevance_score:.1f}]" if log.relevance_score < 0.7 else ""
        prob_str = f"p={log.malicious_probability:.2f}"
        lines.append(
            f"  [{log.severity}][{prob_str}] {log.source}: {log.message}"
            f"{ioc_str}{noise_str}{rel_str}"
        )

    # Flows
    flagged = [f for f in obs.network_flows if f.flagged]
    if flagged:
        lines.append("\n[FLAGGED NETWORK FLOWS]")
        for f in flagged[:6]:
            enc_str = " [ENCRYPTED]" if f.is_encrypted else ""
            beacon_str = f" beacon={f.beacon_score:.2f}" if f.beacon_score > 0.5 else ""
            conf_str = f" det_conf={f.detection_confidence:.0%}"
            lines.append(
                f"  {f.src_ip} → {f.dst_ip}:{f.dst_port} ({f.protocol}) "
                f"bytes={f.bytes_out:,} country={f.dst_country}{beacon_str}{enc_str}{conf_str}"
            )

    # Threat intel (non-hidden)
    if obs.threat_intel:
        lines.append("\n[THREAT INTELLIGENCE]")
        for ti in obs.threat_intel:
            actor = f" actor={ti.threat_actor}" if ti.threat_actor else ""
            tactic = f" tactic={ti.mitre_tactic}" if ti.mitre_tactic else ""
            rel = f" feed_rel={ti.feed_reliability:.0%}"
            lines.append(
                f"  {ti.ioc} [{ti.ioc_type}] conf={ti.confidence:.0%}"
                f"{actor}{tactic} tags={','.join(ti.tags)}{rel}"
            )

    # Active vulns
    active = [v for v in obs.vulnerability_alerts if v.actively_exploited]
    if active:
        lines.append("\n[ACTIVELY EXPLOITED VULNERABILITIES]")
        for v in active:
            lines.append(
                f"  {v.cve_id} CVSS={v.cvss} host={v.affected_host} "
                f"exploit_prob={v.exploitation_probability:.0%} → fix: {v.remediation_action}"
            )

    # Compromised hosts
    comp = [s for s in obs.system_statuses if s.status == "compromised"]
    if comp:
        lines.append("\n[COMPROMISED HOSTS]")
        for s in comp:
            procs = f" procs=[{', '.join(s.suspicious_processes[:3])}]" if s.suspicious_processes else ""
            conf = f" tel_conf={s.telemetry_confidence:.0%}"
            lines.append(f"  {s.host}: CPU={s.cpu_pct:.0f}% out={s.outbound_mbps:.1f}Mbps{procs}{conf}")

    # Action constraints
    binding = [c for c in obs.action_constraints if c.requires]
    if binding:
        lines.append("\n[ACTION PREREQUISITES]")
        for c in binding:
            lines.append(f"  {c.action_type} requires: {', '.join(c.requires)} first")

    # Causal chain (last 5)
    if obs.causal_chain:
        lines.append("\n[RECENT ACTIONS & EFFECTS]")
        for step in obs.causal_chain[-5:]:
            att = f" | ATTACKER: {step.attacker_response}" if step.attacker_response else ""
            lines.append(
                f"  Step {step.step}: {step.action_type} → {step.effect} "
                f"(Δrisk={step.risk_delta:+.2f}){att}"
            )

    # Belief state notes
    if belief.reflection_notes:
        lines.append(f"\n[SELF-REFLECTION NOTES]")
        for note in belief.reflection_notes[-3:]:
            lines.append(f"  ⚠ {note}")

    # Risk trend
    if len(belief.risk_trend) >= 2:
        trend = "↑ RISING" if belief.risk_rising() else "↓ falling"
        lines.append(f"\n[RISK TREND] {list(belief.risk_trend)} — {trend}")

    if obs.hint:
        lines.append(f"\n[ANALYST HINT] {obs.hint}")

    if obs.ioc_context:
        lines.append(f"\n[IOC CONTEXT] {obs.ioc_context}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Smart fallback logic
# ---------------------------------------------------------------------------

def _context_aware_fallback(obs: Any, belief: BeliefState) -> Action:
    """
    Non-naive fallback: uses observable context to pick a reasonable action
    rather than blindly returning analyze_logs.
    """
    # High risk + active attacker → containment
    if obs.risk_score > 0.7 and obs.attacker_activity_score > 0.5:
        # Look for compromised hosts to isolate
        comp = [s.host for s in obs.system_statuses if s.status == "compromised"]
        if comp:
            return Action(action_type="isolate_host", target=comp[0],
                          justification="Fallback: isolate highest-risk compromised host")
        # Block highest-confidence TI IP
        ips = [t.ioc for t in obs.threat_intel if t.ioc_type == "ip" and not t.is_hidden]
        if ips:
            return Action(action_type="block_ip", target=ips[0],
                          justification="Fallback: block highest-confidence malicious IP")

    # Hidden nodes + APT → threat hunt
    if obs.hidden_nodes_count > 0:
        return Action(action_type="threat_hunt",
                      justification="Fallback: reveal hidden POMDP nodes")

    # Risk confidence low → scan
    if obs.risk_confidence < 0.5:
        comp = [s.host for s in obs.system_statuses if s.status == "compromised"]
        if comp:
            return Action(action_type="scan_host", target=comp[0],
                          justification="Fallback: reduce uncertainty via scan")

    # Default investigative action
    return Action(action_type="analyze_logs",
                  justification="Fallback: gather more information")


# ---------------------------------------------------------------------------
# LLM call with retry + jitter
# ---------------------------------------------------------------------------

async def _call_llm(
    client: AsyncOpenAI,
    prompt: str,
    use_cot: bool,
    retries: int = 4,
) -> str:
    system = SYSTEM_COT if use_cot else SYSTEM_DIRECT
    for attempt in range(retries):
        try:
            resp = await client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=600 if use_cot else 80,
                temperature=0.05,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            if attempt < retries - 1:
                wait = (2 ** attempt) + random.uniform(0, 0.5)
                await asyncio.sleep(wait)
            else:
                raise
    return ""


def _parse_action(raw: str, obs: Any, belief: BeliefState) -> Action:
    """Parse LLM output → Action. Handles CoT and direct formats."""
    original = raw

    # Extract ACTION: line from CoT
    if "ACTION:" in raw:
        for line in reversed(raw.split("\n")):
            if line.strip().upper().startswith("ACTION:"):
                raw = line.split("ACTION:", 1)[1].strip()
                break

    parts = raw.strip().split(maxsplit=1)
    action_type = parts[0].lower().strip().rstrip(".,:")

    # Fuzzy match
    if action_type not in VALID_ACTIONS:
        for va in VALID_ACTIONS:
            if action_type in va or va in action_type:
                action_type = va
                break
        else:
            return _context_aware_fallback(obs, belief)

    target = parts[1].strip() if len(parts) > 1 else None

    # Extract confidence
    confidence = None
    if target and "confidence=" in target:
        try:
            conf_part = target.split("confidence=")[1].split()[0]
            confidence = float(conf_part)
            target = target.split("confidence=")[0].strip()
        except Exception:
            pass

    # Extract alternatives from CoT
    alternatives = []
    if USE_COT and "TOP-3" in original:
        for line in original.split("\n"):
            if line.strip().startswith("(") and any(va in line for va in VALID_ACTIONS):
                for va in VALID_ACTIONS:
                    if va in line and va != action_type:
                        alternatives.append(va)
                        if len(alternatives) >= 2:
                            break

    return Action(
        action_type=action_type,
        target=target or None,
        justification=original[:300] if USE_COT else None,
        confidence=confidence,
        alternative_actions=alternatives,
    )


# ---------------------------------------------------------------------------
# Self-reflection
# ---------------------------------------------------------------------------

def _maybe_reflect(belief: BeliefState, reward: Any, action: Action) -> None:
    """Update belief state with self-reflection after bad outcomes."""
    if reward.total < -0.1:
        if reward.action_was_false_positive:
            belief.reflection_notes.append(
                f"Action {action.action_type} was a FALSE POSITIVE — avoid on benign signals"
            )
        elif reward.constraint_violated:
            belief.reflection_notes.append(
                f"Action {action.action_type} violated constraint — check prerequisites"
            )
        elif reward.total < -0.15:
            belief.reflection_notes.append(
                f"Action {action.action_type} was wrong — reconsider threat type"
            )
    if reward.hesitation_penalty < -0.01:
        belief.reflection_notes.append(
            f"Penalized for hesitation at risk={belief.risk_trend[-1]:.2f} — take decisive action"
        )


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def log_start(task: str, model: str) -> None:
    print(f"[START] task={task} env={BENCHMARK} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, shaped: float, done: bool,
             correct: bool, confidence: Optional[float], error: str,
             attacker_moved: bool) -> None:
    conf_str = f"{confidence:.2f}" if confidence is not None else "N/A"
    print(
        f"[STEP] step={step} action={action} reward={reward:.4f} shaped={shaped:.4f} "
        f"done={str(done).lower()} correct={str(correct).lower()} "
        f"confidence={conf_str} attacker_moved={str(attacker_moved).lower()} error={error}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float],
            breakdown: Dict[str, float]) -> None:
    rewards_str = ",".join(f"{r:.4f}" for r in rewards)
    bd_str = json.dumps({k: round(v, 4) for k, v in breakdown.items()})
    print(
        f"[END] success={str(success).lower()} steps={steps} "
        f"score={score:.4f} rewards={rewards_str} breakdown={bd_str}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Episode runner
# ---------------------------------------------------------------------------

async def run_episode(
    env: CyberSecEnv,
    task_id: str,
    client: AsyncOpenAI,
    use_cot: bool,
    seed: int = 42,
) -> Dict[str, Any]:
    task = ALL_TASKS[task_id]
    log_start(task_id, MODEL_NAME)

    obs = await env.reset(task_id, seed=seed)
    belief = BeliefState()
    rewards: List[float] = []
    shaped_rewards: List[float] = []
    done = False
    final_info: Dict[str, Any] = {}
    step_n = 0

    while not done and step_n < task.max_steps:
        step_n += 1
        prompt = _obs_to_prompt(obs, belief, use_cot)
        error_msg = ""

        try:
            raw = await _call_llm(client, prompt, use_cot)
            action = _parse_action(raw, obs, belief)
        except Exception as e:
            error_msg = str(e)[:80]
            action = _context_aware_fallback(obs, belief)

        obs, reward, done, info = await env.step(action)
        rewards.append(reward.total)
        shaped_rewards.append(reward.shaped_reward)

        # Update belief state
        belief.risk_trend.append(obs.risk_score)
        belief.step_scores.append(reward.total)
        _maybe_reflect(belief, reward, action)

        if done:
            final_info = info

        log_step(
            step=step_n,
            action=f"{action.action_type}" + (f" {action.target}" if action.target else ""),
            reward=reward.total,
            shaped=reward.shaped_reward,
            done=done,
            correct=reward.action_was_correct,
            confidence=action.confidence,
            error=error_msg,
            attacker_moved=reward.attacker_moved,
        )

    score = final_info.get("score", 0.0)
    breakdown = final_info.get("score_breakdown", {})
    success = score >= task.reward_threshold
    log_end(success, step_n, score, rewards, breakdown)

    return {
        "task_id": task_id,
        "score": score,
        "score_breakdown": breakdown,
        "success": success,
        "steps": step_n,
        "rewards": rewards,
        "shaped_rewards": shaped_rewards,
        "avg_reward": sum(rewards) / max(len(rewards), 1),
        "avg_shaped_reward": sum(shaped_rewards) / max(len(shaped_rewards), 1),
        "attacker_final_strategy": final_info.get("attacker_strategy_final"),
        "attacker_exfil_bytes": final_info.get("attacker_exfil_bytes", 0),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def main() -> None:
    if not API_KEY:
        print(
            "WARNING: HF_TOKEN not set. Running in dry-run mode (no real LLM calls).\n"
            "Set HF_TOKEN to run against a real model.",
            file=sys.stderr,
        )

    client = AsyncOpenAI(api_key=API_KEY or "dummy", base_url=API_BASE_URL)
    semaphore = asyncio.Semaphore(MAX_PARALLEL)
    task_ids = [SINGLE_TASK] if SINGLE_TASK else CURRICULUM_ORDER

    print(f"\n{'='*65}", flush=True)
    print(f"CyberSecOps Ultra v4 Benchmark", flush=True)
    print(f"Model: {MODEL_NAME}", flush=True)
    print(f"CoT: {USE_COT} | Seed: {SEED} | Tasks: {len(task_ids)}", flush=True)
    print(f"{'='*65}\n", flush=True)

    async def run_with_semaphore(task_id: str) -> Optional[Dict[str, Any]]:
        if task_id not in ALL_TASKS:
            print(f"WARNING: Unknown task '{task_id}', skipping.", file=sys.stderr)
            return None
        async with semaphore:
            env = CyberSecEnv()
            try:
                return await run_episode(env, task_id, client, USE_COT, seed=SEED)
            except Exception as e:
                print(f"ERROR on task {task_id}: {e}", file=sys.stderr)
                return None

    results_raw = await asyncio.gather(*[run_with_semaphore(t) for t in task_ids])
    results = [r for r in results_raw if r is not None]

    if not results:
        return

    print(f"\n{'='*65}", flush=True)
    print("BENCHMARK SUMMARY", flush=True)
    print(f"{'='*65}", flush=True)
    for r in results:
        status = "✓ PASS" if r["success"] else "✗ FAIL"
        exfil = f"exfil={r['attacker_exfil_bytes']:,}B"
        print(
            f"  {status} {r['task_id']:<25} "
            f"score={r['score']:.4f} steps={r['steps']} "
            f"avg_shaped={r['avg_shaped_reward']:.4f} {exfil}",
            flush=True,
        )

    avg_score = sum(r["score"] for r in results) / len(results)
    pass_rate = sum(1 for r in results if r["success"]) / len(results)
    avg_shaped = sum(r["avg_shaped_reward"] for r in results) / len(results)
    print(f"\n  avg_score={avg_score:.4f} pass_rate={pass_rate:.0%} "
          f"avg_shaped={avg_shaped:.4f}", flush=True)
    print(f"{'='*65}\n", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
