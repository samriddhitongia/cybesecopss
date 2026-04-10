"""
CyberSecOps Ultra v4 — Typed Models

Upgrades over v3:
  - POMDP: partial observability (hidden attacker state not in observation)
  - Uncertainty fields on all telemetry: malicious_probability, noise_level, relevance_score
  - Probabilistic labeling: malicious_probability (float) replaces binary bool
  - AttackerState model for red-team simulation
  - Semi-realistic log format metadata (Windows Event Log, CloudTrail, CEF)
  - Risk confidence interval for POMDP uncertainty
  - deploy_honeypot + network_segment in action space
"""

from __future__ import annotations
from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Telemetry sub-models
# ---------------------------------------------------------------------------

class LogEntry(BaseModel):
    """Semi-realistic log entry with POMDP uncertainty fields."""
    timestamp: str = Field(..., description="ISO-8601 timestamp")
    source: str
    event_id: Optional[str] = Field(None, description="Windows Event ID / CloudTrail eventName")
    severity: Literal["INFO", "LOW", "MEDIUM", "HIGH", "CRITICAL"]
    message: str
    category: Optional[Literal[
        "auth", "network", "endpoint", "email", "backup",
        "database", "vulnerability", "system", "threat_intel",
        "process", "registry", "file", "cloud"
    ]] = None
    referenced_iocs: List[str] = Field(default_factory=list)
    log_format: Literal["syslog", "windows_event", "cloudtrail", "json_structured", "cef"] = "syslog"
    # POMDP uncertainty
    malicious_probability: float = Field(default=0.5, ge=0.0, le=1.0,
        description="P(malicious) noisy estimate visible to agent. 0.5=unknown.")
    relevance_score: float = Field(default=1.0, ge=0.0, le=1.0,
        description="Temporal relevance weight (decays as episode ages)")
    noise_level: float = Field(default=0.0, ge=0.0, le=1.0,
        description="Injected sensor noise level")
    # Hidden from agent — graders only
    is_malicious: Optional[bool] = Field(None,
        description="Ground-truth label (hidden from agent)")


class SystemStatus(BaseModel):
    host: str
    status: Literal["online", "degraded", "isolated", "compromised", "restored", "patched"]
    cpu_pct: float = Field(..., ge=0, le=100)
    outbound_mbps: float = Field(..., ge=0)
    open_connections: Optional[int] = None
    last_seen: Optional[str] = None
    suspicious_processes: List[str] = Field(default_factory=list)
    telemetry_confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class NetworkFlow(BaseModel):
    src_ip: str
    dst_ip: str
    dst_port: int
    protocol: Literal["TCP","UDP","ICMP","DNS","HTTPS","SMB","RDP","FTP","SSH","WinRM"]
    bytes_out: int
    duration_sec: float
    flagged: bool = False
    reason: Optional[str] = None
    dst_country: Optional[str] = None
    is_internal: bool = True
    beacon_score: float = Field(default=0.0, ge=0.0, le=1.0)
    detection_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    is_encrypted: bool = False


class ThreatIntel(BaseModel):
    ioc: str
    ioc_type: Literal["ip","domain","hash","user","cve","host","email","token","file_path"]
    threat_actor: Optional[str] = None
    confidence: float = Field(..., ge=0.0, le=1.0)
    tags: List[str] = Field(default_factory=list)
    first_seen: Optional[str] = None
    mitre_tactic: Optional[str] = None
    mitre_technique: Optional[str] = None
    feed_reliability: float = Field(default=1.0, ge=0.0, le=1.0)
    is_hidden: bool = Field(default=False,
        description="Hidden IOC — revealed only by threat_hunt action (POMDP)")


class VulnerabilityAlert(BaseModel):
    cve_id: str
    cvss: float = Field(..., ge=0.0, le=10.0)
    affected_host: str
    exploitable_remotely: bool
    patch_available: bool
    description: str
    actively_exploited: bool = False
    remediation_action: Optional[str] = None
    exploitation_probability: float = Field(default=0.5, ge=0.0, le=1.0)


class ActionConstraint(BaseModel):
    action_type: str
    requires: List[str] = Field(default_factory=list)
    mutex_with: List[str] = Field(default_factory=list)
    violation_penalty_mult: float = Field(default=1.0, ge=0.5, le=3.0)


class CausalStep(BaseModel):
    step: int
    action_type: str
    target: Optional[str] = None
    effect: str
    risk_delta: float
    stage_changed: bool = False
    attacker_response: Optional[str] = None


# ---------------------------------------------------------------------------
# Attacker Agent State (Red Team) — POMDP hidden state
# ---------------------------------------------------------------------------

class AttackerState(BaseModel):
    """Internal red team state — NOT exposed in agent observation."""
    current_strategy: str = "reconnaissance"
    foothold_hosts: List[str] = Field(default_factory=list)
    exfiltrated_bytes: int = 0
    persistence_mechanisms: List[str] = Field(default_factory=list)
    dwell_time_steps: int = 0
    detected_by_defender: bool = False
    escalation_level: int = Field(default=0, ge=0, le=3)
    stealth_score: float = Field(default=0.5, ge=0.0, le=1.0)
    lateral_targets: List[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# POMDP Observation
# ---------------------------------------------------------------------------

class Observation(BaseModel):
    """Partial observation. True world state (attacker position, etc.) is hidden."""
    task_id: str
    task_name: str
    difficulty: Literal["easy", "medium", "hard"]
    stage: int = Field(..., ge=0)
    step: int = Field(..., ge=0)
    budget_remaining: int
    max_steps: int

    logs: List[LogEntry]
    alerts: List[str]
    system_statuses: List[SystemStatus]
    network_flows: List[NetworkFlow] = Field(default_factory=list)
    threat_intel: List[ThreatIntel] = Field(default_factory=list)
    vulnerability_alerts: List[VulnerabilityAlert] = Field(default_factory=list)

    ioc_context: Dict[str, str] = Field(default_factory=dict)
    actions_taken_this_episode: List[str] = Field(default_factory=list)
    allowed_actions: List[str]
    hint: Optional[str] = None

    risk_score: float = Field(default=0.0, ge=0.0, le=1.0)
    risk_confidence: float = Field(default=1.0, ge=0.0, le=1.0,
        description="Confidence in risk_score (lower = more uncertain)")

    causal_chain: List[CausalStep] = Field(default_factory=list)
    action_constraints: List[ActionConstraint] = Field(default_factory=list)
    kill_chain_stage: Optional[str] = None
    threat_classification_confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    # Partial attack graph view
    visible_attack_nodes: List[str] = Field(default_factory=list)
    hidden_nodes_count: int = Field(default=0)
    attacker_activity_score: float = Field(default=0.0, ge=0.0, le=1.0)


# ---------------------------------------------------------------------------
# Action
# ---------------------------------------------------------------------------

class Action(BaseModel):
    action_type: Literal[
        "analyze_logs", "block_ip", "isolate_host", "reset_credentials",
        "restore_backup", "scan_host", "deploy_edr", "revoke_token",
        "patch_vulnerability", "escalate_incident", "close_incident",
        "quarantine_email", "disable_account", "collect_forensics",
        "threat_hunt", "deploy_honeypot", "network_segment", "ignore",
    ]
    target: Optional[str] = None
    justification: Optional[str] = None
    confidence: Optional[float] = Field(None, ge=0.0, le=1.0)
    target_type: Optional[Literal["ip","host","user","cve","email","token","none"]] = None
    alternative_actions: List[str] = Field(default_factory=list,
        description="Top-K alternatives the agent considered (for analysis)")

    @field_validator("target")
    @classmethod
    def _strip(cls, v: Optional[str]) -> Optional[str]:
        return v.strip() if v else v


# ---------------------------------------------------------------------------
# Reward — PBRS + risk-aware + hesitation penalty
# ---------------------------------------------------------------------------

class Reward(BaseModel):
    """
    shaped_reward = r(s,a,s') + gamma * Phi(s') - Phi(s)
    Phi(s) = -(risk_score * risk_confidence)  # uncertainty-weighted potential
    gamma = 0.99
    """
    total: float = Field(..., ge=-1.0, le=1.0)

    correctness: float = Field(default=0.0)
    timeliness: float = Field(default=0.0)
    efficiency: float = Field(default=0.0)

    false_positive_penalty: float = Field(default=0.0)
    escalation_penalty: float = Field(default=0.0)
    timeout_penalty: float = Field(default=0.0)
    constraint_violation_penalty: float = Field(default=0.0)
    hesitation_penalty: float = Field(default=0.0,
        description="Penalty for ignoring when risk > 0.7")
    attacker_escalation_penalty: float = Field(default=0.0,
        description="Penalty when attacker escalates this step")

    ordering_bonus: float = Field(default=0.0)
    completion_bonus: float = Field(default=0.0)
    early_containment_bonus: float = Field(default=0.0)
    forensics_bonus: float = Field(default=0.0)
    uncertainty_resolution_bonus: float = Field(default=0.0,
        description="Bonus for actions that reduce POMDP uncertainty")

    potential_before: float = Field(default=0.0)
    potential_after: float = Field(default=0.0)
    shaped_reward: float = Field(default=0.0)

    stage_before: int = Field(default=0)
    stage_after: int = Field(default=0)
    action_was_correct: bool = Field(default=False)
    action_was_false_positive: bool = Field(default=False)
    constraint_violated: bool = Field(default=False)
    attacker_moved: bool = Field(default=False)
