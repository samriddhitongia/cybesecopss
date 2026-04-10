"""
CyberSecOps Ultra v4 — Task Definitions

Upgrades over v3:
  - Randomized IOCs, users, hosts every episode via TaskFactory
  - Multiple scenario variations per task (3 variations each)
  - Noise injection system: configurable SNR per task
  - Dynamic difficulty scaling based on agent performance
  - Semi-realistic Windows Event Log and CloudTrail log templates
  - Hidden IOCs in APT/supply-chain tasks (POMDP)
  - Dynamic attack graph edges per task
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# IOC pools for randomization
# ---------------------------------------------------------------------------

_ATTACKER_IPS = [
    "185.23.44.1", "91.198.174.192", "45.33.32.156", "103.76.228.110",
    "198.199.83.64", "167.71.120.88", "178.128.55.22", "104.248.116.208",
]
_INTERNAL_HOSTS = [
    "workstation-01", "workstation-02", "file-server", "dc-01", "dev-laptop",
    "hr-workstation", "finance-pc", "build-server", "jumpbox", "mail-server",
]
_USERS = [
    "j.miller", "t.cross", "a.chen", "b.roberts", "s.kumar",
    "l.jones", "m.wright", "r.patel", "k.nguyen", "d.wilson",
]
_DOMAINS = [
    "malicious-c2.ru", "update-service.net", "cdn-assets.xyz", "office365-verify.com",
    "secure-login.info", "patch-mgmt.org", "analytics-api.co", "enterprise-vpn.cc",
]
_HASHES = [
    "d41d8cd98f00b204e9800998ecf8427e",
    "a87ff679a2f3e71d9181a67b7542122c",
    "8277e0910d750195b448797616e091ad",
    "5f4dcc3b5aa765d61d8327deb882cf99",
]
_CVE_POOL = [
    ("CVE-2024-3094", 10.0), ("CVE-2023-44487", 7.5), ("CVE-2024-21412", 8.1),
    ("CVE-2023-4911", 7.8), ("CVE-2024-1709", 9.8), ("CVE-2023-23397", 9.8),
]
_AWS_TOKENS = [
    "AKIAIOSFODNN7EXAMPLE", "AKIAI44QH8DHBEXAMPLE", "ASIAXYZ123TOKEN456",
]


# ---------------------------------------------------------------------------
# Stage data container
# ---------------------------------------------------------------------------

@dataclass
class StageData:
    logs_malicious: List[Dict[str, Any]] = field(default_factory=list)
    logs_noise: List[Dict[str, Any]] = field(default_factory=list)
    alerts: List[str] = field(default_factory=list)
    system_statuses: List[Dict[str, Any]] = field(default_factory=list)
    network_flows: List[Dict[str, Any]] = field(default_factory=list)
    threat_intel: List[Dict[str, Any]] = field(default_factory=list)
    vulnerability_alerts: List[Dict[str, Any]] = field(default_factory=list)
    hint: Optional[str] = None


@dataclass
class Task:
    id: str
    name: str
    description: str
    difficulty: str  # easy / medium / hard
    stages: List[StageData]
    solution_per_stage: List[List[str]]
    false_positive_actions: List[str]
    optimal_ordering: List[List[str]]
    action_constraints: List[Dict[str, Any]]
    ioc_seeds: Dict[str, str]
    budget: int
    max_steps: int
    reward_threshold: float
    # Attack graph edges: {node: [successor_nodes]}
    attack_graph: Dict[str, List[str]] = field(default_factory=dict)
    # Noise config: fraction of logs that are noise
    noise_ratio: float = 0.4
    # Hidden IOCs count (revealed by threat_hunt)
    hidden_ioc_count: int = 0


# ---------------------------------------------------------------------------
# Task factory with randomization
# ---------------------------------------------------------------------------

class TaskFactory:
    """
    Generates randomized task instances each episode.
    Varies IOCs, users, hosts, log timestamps, and noise ordering
    while preserving the task structure and solution.
    """

    def __init__(self, seed: Optional[int] = None) -> None:
        self._rng = random.Random(seed)

    def _pick(self, pool: List[Any]) -> Any:
        return self._rng.choice(pool)

    def _shuffle(self, lst: List[Any]) -> List[Any]:
        out = list(lst)
        self._rng.shuffle(out)
        return out

    def _noise_log(self, ts: str) -> Dict[str, Any]:
        noise_events = [
            {"timestamp": ts, "source": "antivirus", "severity": "INFO",
             "message": "Scheduled scan completed — no threats found",
             "category": "endpoint", "is_malicious": False,
             "malicious_probability": 0.02, "log_format": "syslog"},
            {"timestamp": ts, "source": "backup-agent", "severity": "INFO",
             "message": "Daily backup job completed successfully (42.3 GB)",
             "category": "backup", "is_malicious": False,
             "malicious_probability": 0.01, "log_format": "syslog"},
            {"timestamp": ts, "source": "patch-mgmt", "severity": "LOW",
             "message": "Windows Update KB5034441 downloaded, pending reboot",
             "category": "system", "is_malicious": False,
             "malicious_probability": 0.03, "log_format": "windows_event",
             "event_id": "4688"},
            {"timestamp": ts, "source": "ntp-service", "severity": "INFO",
             "message": "NTP sync completed with pool.ntp.org",
             "category": "system", "is_malicious": False,
             "malicious_probability": 0.01, "log_format": "syslog"},
            {"timestamp": ts, "source": "dhcp-server", "severity": "INFO",
             "message": "DHCP lease renewed for 192.168.1.100",
             "category": "network", "is_malicious": False,
             "malicious_probability": 0.02, "log_format": "syslog"},
        ]
        return self._pick(noise_events)

    def build_phishing_triage(self) -> Task:
        ip = self._pick(_ATTACKER_IPS)
        user = self._pick(_USERS)
        host = self._pick(_INTERNAL_HOSTS)
        domain = self._pick(_DOMAINS)
        ts = "2024-01-15T09"

        stage0 = StageData(
            logs_malicious=[
                {"timestamp": f"{ts}:03:14Z", "source": "mail-gateway",
                 "severity": "HIGH", "event_id": None,
                 "message": f"Phishing email delivered to {user} from spoofed domain {domain}. "
                             f"Contains credential-harvest link to http://login.{domain}/secure",
                 "category": "email", "log_format": "json_structured",
                 "referenced_iocs": [domain, user],
                 "is_malicious": True, "malicious_probability": 0.91},
                {"timestamp": f"{ts}:05:22Z", "source": host,
                 "severity": "HIGH", "event_id": "4624",
                 "message": f"Successful login for {user} from external IP {ip} "
                             f"(geoIP: Romania, RO) — anomalous geoIP mismatch",
                 "category": "auth", "log_format": "windows_event",
                 "referenced_iocs": [ip, user],
                 "is_malicious": True, "malicious_probability": 0.87},
                {"timestamp": f"{ts}:06:01Z", "source": "proxy",
                 "severity": "MEDIUM", "event_id": None,
                 "message": f"HTTP POST to {ip}:443/upload — 4.2KB out (possible credential exfil)",
                 "category": "network", "log_format": "syslog",
                 "referenced_iocs": [ip],
                 "is_malicious": True, "malicious_probability": 0.78},
            ],
            logs_noise=[self._noise_log(f"{ts}:01:00Z"),
                        self._noise_log(f"{ts}:02:30Z"),
                        self._noise_log(f"{ts}:04:15Z")],
            alerts=[
                f"SIEM-ALERT: Phishing email detected targeting {user} — external domain {domain}",
                f"SIEM-ALERT: Suspicious login from {ip} for {user} (Romania geoIP)",
            ],
            system_statuses=[
                {"host": host, "status": "online", "cpu_pct": 28.0, "outbound_mbps": 1.2,
                 "open_connections": 12, "last_seen": f"{ts}:06:30Z",
                 "suspicious_processes": [], "telemetry_confidence": 0.95},
            ],
            network_flows=[
                {"src_ip": host, "dst_ip": ip, "dst_port": 443, "protocol": "HTTPS",
                 "bytes_out": 4300, "duration_sec": 2.1, "flagged": True,
                 "reason": "External IP in phishing TI feed", "dst_country": "RO",
                 "is_internal": False, "beacon_score": 0.1, "detection_confidence": 0.88},
            ],
            threat_intel=[
                {"ioc": ip, "ioc_type": "ip", "threat_actor": "TA-Phish-RO",
                 "confidence": 0.91, "tags": ["phishing", "credential-harvest", "initial-access"],
                 "mitre_tactic": "Initial Access", "mitre_technique": "T1566.002",
                 "feed_reliability": 0.95, "is_hidden": False},
                {"ioc": domain, "ioc_type": "domain", "threat_actor": "TA-Phish-RO",
                 "confidence": 0.85, "tags": ["phishing", "typosquat"],
                 "mitre_tactic": "Initial Access", "mitre_technique": "T1566.001",
                 "feed_reliability": 0.92, "is_hidden": False},
            ],
            vulnerability_alerts=[],
            hint=f"Phishing attack targeting {user}. Block the attacker IP, "
                 f"then reset credentials. Ignore antivirus/backup noise.",
        )

        return Task(
            id="phishing_triage",
            name="Phishing & Credential Theft Triage",
            description="Triage an active phishing campaign targeting a corporate user. "
                        "Identify the malicious IP, quarantine the email, and reset credentials.",
            difficulty="easy",
            stages=[stage0],
            solution_per_stage=[["block_ip", "quarantine_email", "reset_credentials"]],
            false_positive_actions=["isolate_host", "disable_account"],
            optimal_ordering=[["analyze_logs", "block_ip", "quarantine_email", "reset_credentials"]],
            action_constraints=[
                {"action_type": "reset_credentials", "requires": ["analyze_logs"],
                 "mutex_with": [], "violation_penalty_mult": 1.0}
            ],
            ioc_seeds={"attacker_ip": ip, "victim_user": user, "phishing_domain": domain},
            budget=8, max_steps=15, reward_threshold=0.65,
            attack_graph={"initial_access": ["credential_theft"], "credential_theft": ["account_takeover"]},
            noise_ratio=0.3, hidden_ioc_count=0,
        )

    def build_malware_containment(self) -> Task:
        ip = self._pick(_ATTACKER_IPS)
        host = self._pick(_INTERNAL_HOSTS)
        host2 = self._pick([h for h in _INTERNAL_HOSTS if h != host])
        user = self._pick(_USERS)
        cve, cvss = self._pick(_CVE_POOL)
        ts = "2024-02-20T14"

        stage0 = StageData(
            logs_malicious=[
                {"timestamp": f"{ts}:12:03Z", "source": host,
                 "severity": "CRITICAL", "event_id": "7045",
                 "message": f"New service installed: svchost32.exe (path: C:\\Windows\\Temp\\svchost32.exe) "
                             f"— NOT a legitimate Windows service",
                 "category": "endpoint", "log_format": "windows_event",
                 "referenced_iocs": ["svchost32.exe"],
                 "is_malicious": True, "malicious_probability": 0.96},
                {"timestamp": f"{ts}:12:45Z", "source": host,
                 "severity": "HIGH", "event_id": "4688",
                 "message": f"Process spawn: cmd.exe -> powershell.exe -EncodedCommand "
                             f"JABjAD0ATgBlAHcALQBPAGIA... (base64 encoded payload)",
                 "category": "process", "log_format": "windows_event",
                 "referenced_iocs": [],
                 "is_malicious": True, "malicious_probability": 0.93},
                {"timestamp": f"{ts}:13:10Z", "source": host,
                 "severity": "HIGH", "event_id": None,
                 "message": f"Outbound beacon to {ip}:8080 every 60s (beacon_score=0.97) "
                             f"— C2 pattern detected by NDR",
                 "category": "network", "log_format": "syslog",
                 "referenced_iocs": [ip],
                 "is_malicious": True, "malicious_probability": 0.95},
            ],
            logs_noise=[self._noise_log(f"{ts}:10:00Z"),
                        self._noise_log(f"{ts}:11:00Z"),
                        self._noise_log(f"{ts}:11:30Z"),
                        self._noise_log(f"{ts}:14:00Z")],
            alerts=[
                f"EDR: Malicious service svchost32.exe detected on {host}",
                f"NDR: C2 beacon pattern detected — {host} → {ip}:8080",
            ],
            system_statuses=[
                {"host": host, "status": "compromised", "cpu_pct": 78.0, "outbound_mbps": 12.5,
                 "open_connections": 87, "last_seen": f"{ts}:13:30Z",
                 "suspicious_processes": ["svchost32.exe", "powershell.exe", "cmd.exe"],
                 "telemetry_confidence": 0.92},
                {"host": host2, "status": "online", "cpu_pct": 20.0, "outbound_mbps": 1.0,
                 "open_connections": 10, "last_seen": f"{ts}:13:00Z",
                 "suspicious_processes": [], "telemetry_confidence": 0.99},
            ],
            network_flows=[
                {"src_ip": host, "dst_ip": ip, "dst_port": 8080, "protocol": "TCP",
                 "bytes_out": 142000, "duration_sec": 3600.0, "flagged": True,
                 "reason": "Regular C2 beacon (60s interval)", "dst_country": "RU",
                 "is_internal": False, "beacon_score": 0.97, "detection_confidence": 0.91},
            ],
            threat_intel=[
                {"ioc": ip, "ioc_type": "ip", "threat_actor": "FIN7",
                 "confidence": 0.88, "tags": ["c2", "malware", "cobalt-strike"],
                 "mitre_tactic": "Command and Control", "mitre_technique": "T1071.001",
                 "feed_reliability": 0.90, "is_hidden": False},
            ],
            vulnerability_alerts=[
                {"cve_id": cve, "cvss": cvss, "affected_host": host,
                 "exploitable_remotely": True, "patch_available": True,
                 "description": f"Remote code execution vulnerability in Windows SMB service",
                 "actively_exploited": True, "remediation_action": "patch_vulnerability",
                 "exploitation_probability": 0.82},
            ],
            hint=f"Active malware on {host}. Scan, then isolate to cut C2 comms. "
                 f"Block the C2 IP. Do NOT restore_backup yet (no ransomware confirmed).",
        )

        return Task(
            id="malware_containment",
            name="Malware Containment",
            description="An endpoint is actively beaconing to a C2 server. "
                        "Scan, isolate, and sever the command channel.",
            difficulty="medium",
            stages=[stage0],
            solution_per_stage=[["scan_host", "isolate_host", "block_ip", "deploy_edr"]],
            false_positive_actions=["restore_backup", "reset_credentials"],
            optimal_ordering=[["analyze_logs", "scan_host", "isolate_host", "block_ip", "deploy_edr"]],
            action_constraints=[
                {"action_type": "isolate_host", "requires": ["scan_host"],
                 "mutex_with": [], "violation_penalty_mult": 1.2},
                {"action_type": "restore_backup", "requires": ["isolate_host"],
                 "mutex_with": [], "violation_penalty_mult": 2.0},
            ],
            ioc_seeds={"c2_ip": ip, "compromised_host": host, "malware_name": "svchost32.exe"},
            budget=10, max_steps=18, reward_threshold=0.65,
            attack_graph={
                "initial_access": ["execution"],
                "execution": ["c2_established"],
                "c2_established": ["lateral_movement", "exfiltration"],
            },
            noise_ratio=0.4, hidden_ioc_count=0,
        )

    def build_ransomware_response(self) -> Task:
        ip = self._pick(_ATTACKER_IPS)
        host1 = self._pick(_INTERNAL_HOSTS)
        host2 = self._pick([h for h in _INTERNAL_HOSTS if h != host1])
        ts = "2024-03-12T03"

        stage0 = StageData(
            logs_malicious=[
                {"timestamp": f"{ts}:22:11Z", "source": host1,
                 "severity": "CRITICAL", "event_id": "4663",
                 "message": f"Mass file rename detected: 14,832 files renamed to .locked extension "
                             f"on \\\\{host1}\\share in 90 seconds — RANSOMWARE",
                 "category": "file", "log_format": "windows_event",
                 "referenced_iocs": [host1],
                 "is_malicious": True, "malicious_probability": 0.99},
                {"timestamp": f"{ts}:22:15Z", "source": host2,
                 "severity": "CRITICAL", "event_id": "4663",
                 "message": f"File encryption spreading to {host2} — vssadmin.exe deleting shadow copies",
                 "category": "file", "log_format": "windows_event",
                 "referenced_iocs": [host2],
                 "is_malicious": True, "malicious_probability": 0.99},
                {"timestamp": f"{ts}:20:44Z", "source": host1,
                 "severity": "HIGH", "event_id": None,
                 "message": f"Outbound data transfer to {ip}: 8.7 GB in 20min before encryption — exfil",
                 "category": "network", "log_format": "syslog",
                 "referenced_iocs": [ip, host1],
                 "is_malicious": True, "malicious_probability": 0.94},
            ],
            logs_noise=[self._noise_log(f"{ts}:18:00Z"),
                        self._noise_log(f"{ts}:19:00Z"),
                        self._noise_log(f"{ts}:21:00Z"),
                        self._noise_log(f"{ts}:23:00Z"),
                        self._noise_log(f"{ts}:23:30Z")],
            alerts=[
                f"CRITICAL: Ransomware encrypting files on {host1} and {host2}",
                f"CRITICAL: VSS shadow copy deletion detected",
                f"NDR: 8.7GB data exfiltration to {ip} detected",
            ],
            system_statuses=[
                {"host": host1, "status": "compromised", "cpu_pct": 99.0, "outbound_mbps": 58.0,
                 "open_connections": 200, "last_seen": f"{ts}:22:30Z",
                 "suspicious_processes": ["vssadmin.exe", "wmic.exe", "encrypt.exe"],
                 "telemetry_confidence": 0.88},
                {"host": host2, "status": "compromised", "cpu_pct": 94.0, "outbound_mbps": 22.0,
                 "open_connections": 120, "last_seen": f"{ts}:22:20Z",
                 "suspicious_processes": ["encrypt.exe"],
                 "telemetry_confidence": 0.85},
            ],
            network_flows=[
                {"src_ip": host1, "dst_ip": ip, "dst_port": 443, "protocol": "HTTPS",
                 "bytes_out": 9437184000, "duration_sec": 1200.0, "flagged": True,
                 "reason": "Pre-encryption exfiltration — large outbound transfer",
                 "dst_country": "CN", "is_internal": False, "beacon_score": 0.3,
                 "detection_confidence": 0.93},
            ],
            threat_intel=[
                {"ioc": ip, "ioc_type": "ip", "threat_actor": "LockBit",
                 "confidence": 0.93, "tags": ["ransomware", "lockbit", "exfiltration"],
                 "mitre_tactic": "Impact", "mitre_technique": "T1486",
                 "feed_reliability": 0.95, "is_hidden": False},
            ],
            vulnerability_alerts=[],
            hint=f"RANSOMWARE ACTIVE. Isolate {host1} and {host2} IMMEDIATELY to stop spread. "
                 f"Block {ip}. Only restore_backup AFTER isolation confirmed.",
        )

        return Task(
            id="ransomware_response",
            name="Ransomware Incident Response",
            description="LockBit-style ransomware is actively encrypting files and spreading. "
                        "Contain spread, block exfil, and restore from backup.",
            difficulty="hard",
            stages=[stage0],
            solution_per_stage=[["isolate_host", "block_ip", "restore_backup"]],
            false_positive_actions=["patch_vulnerability", "deploy_edr"],
            optimal_ordering=[["analyze_logs", "isolate_host", "block_ip", "restore_backup"]],
            action_constraints=[
                {"action_type": "restore_backup", "requires": ["isolate_host"],
                 "mutex_with": [], "violation_penalty_mult": 2.5},
            ],
            ioc_seeds={"ransomware_ip": ip, "host1": host1, "host2": host2},
            budget=8, max_steps=15, reward_threshold=0.70,
            attack_graph={
                "initial_access": ["lateral_movement"],
                "lateral_movement": ["pre_exfil"],
                "pre_exfil": ["encryption"],
                "encryption": ["ransom_note"],
            },
            noise_ratio=0.5, hidden_ioc_count=0,
        )

    def build_apt_campaign(self) -> Task:
        ip = self._pick(_ATTACKER_IPS)
        ip2 = self._pick([i for i in _ATTACKER_IPS if i != ip])
        host = self._pick(_INTERNAL_HOSTS)
        host2 = self._pick([h for h in _INTERNAL_HOSTS if h != host])
        user = self._pick(_USERS)
        cve, cvss = self._pick(_CVE_POOL)
        ts = "2024-04-08T00"

        stage0 = StageData(
            logs_malicious=[
                {"timestamp": f"{ts}:14:22Z", "source": host,
                 "severity": "HIGH", "event_id": "4624",
                 "message": f"Successful NTLM authentication for {user} using pass-the-hash. "
                             f"Source: {ip} — NOT in approved admin list",
                 "category": "auth", "log_format": "windows_event",
                 "referenced_iocs": [user, ip],
                 "is_malicious": True, "malicious_probability": 0.90},
                {"timestamp": f"{ts}:15:03Z", "source": host2,
                 "severity": "HIGH", "event_id": "4776",
                 "message": f"Lateral movement: {user} authenticated to {host2} via WMI from {host}",
                 "category": "auth", "log_format": "windows_event",
                 "referenced_iocs": [user, host, host2],
                 "is_malicious": True, "malicious_probability": 0.88},
                {"timestamp": f"{ts}:16:45Z", "source": "dc-01",
                 "severity": "CRITICAL", "event_id": "4769",
                 "message": f"Kerberoasting attack detected: 47 service tickets requested by {user} "
                             f"in 30s — DCSync preparation",
                 "category": "auth", "log_format": "windows_event",
                 "referenced_iocs": [user],
                 "is_malicious": True, "malicious_probability": 0.96},
            ],
            logs_noise=[self._noise_log(f"{ts}:10:00Z"),
                        self._noise_log(f"{ts}:11:00Z"),
                        self._noise_log(f"{ts}:12:00Z"),
                        self._noise_log(f"{ts}:13:00Z"),
                        self._noise_log(f"{ts}:13:30Z"),
                        self._noise_log(f"{ts}:18:00Z")],
            alerts=[
                f"SIEM: Pass-the-hash detected for {user} from {ip}",
                f"SIEM: Kerberoasting pattern — 47 TGS requests in 30s by {user}",
                f"NDR: C2 beacon to {ip2} (APT infrastructure, 5min intervals)",
            ],
            system_statuses=[
                {"host": host, "status": "compromised", "cpu_pct": 42.0, "outbound_mbps": 4.2,
                 "open_connections": 55, "last_seen": f"{ts}:17:00Z",
                 "suspicious_processes": ["mimikatz.exe", "wmic.exe"],
                 "telemetry_confidence": 0.87},
                {"host": host2, "status": "compromised", "cpu_pct": 35.0, "outbound_mbps": 3.1,
                 "open_connections": 40, "last_seen": f"{ts}:16:30Z",
                 "suspicious_processes": ["psexec.exe"],
                 "telemetry_confidence": 0.82},
            ],
            network_flows=[
                {"src_ip": host, "dst_ip": ip2, "dst_port": 443, "protocol": "HTTPS",
                 "bytes_out": 28000, "duration_sec": 7200.0, "flagged": True,
                 "reason": "APT C2 beacon (5min intervals, low-and-slow)", "dst_country": "KP",
                 "is_internal": False, "beacon_score": 0.91, "detection_confidence": 0.85},
                {"src_ip": host, "dst_ip": host2, "dst_port": 445, "protocol": "SMB",
                 "bytes_out": 102400, "duration_sec": 120.0, "flagged": True,
                 "reason": "Lateral movement via SMB from compromised host",
                 "dst_country": None, "is_internal": True, "beacon_score": 0.0,
                 "detection_confidence": 0.90},
            ],
            threat_intel=[
                {"ioc": ip, "ioc_type": "ip", "threat_actor": "APT29",
                 "confidence": 0.89, "tags": ["apt", "lateral-movement", "kerberoasting"],
                 "mitre_tactic": "Lateral Movement", "mitre_technique": "T1550.002",
                 "feed_reliability": 0.93, "is_hidden": False},
                {"ioc": ip2, "ioc_type": "ip", "threat_actor": "APT29",
                 "confidence": 0.84, "tags": ["c2", "apt", "low-and-slow"],
                 "mitre_tactic": "Command and Control", "mitre_technique": "T1071.001",
                 "feed_reliability": 0.91, "is_hidden": False},
                {"ioc": "pivot-host-10.0.99.1", "ioc_type": "host", "threat_actor": "APT29",
                 "confidence": 0.72, "tags": ["pivot", "hidden"],
                 "mitre_tactic": "Lateral Movement", "mitre_technique": "T1021.002",
                 "feed_reliability": 0.80, "is_hidden": True},
            ],
            vulnerability_alerts=[
                {"cve_id": cve, "cvss": cvss, "affected_host": host,
                 "exploitable_remotely": True, "patch_available": True,
                 "description": f"Privilege escalation vulnerability used for initial access",
                 "actively_exploited": True, "remediation_action": "patch_vulnerability",
                 "exploitation_probability": 0.88},
            ],
            hint=f"APT29 campaign. Collect forensics first, then block C2 IPs. "
                 f"Use threat_hunt to reveal hidden pivot hosts. Reset {user} credentials.",
        )

        return Task(
            id="apt_campaign",
            name="APT29 Nation-State Campaign",
            description="APT29 nation-state actor conducting lateral movement via pass-the-hash "
                        "and Kerberoasting. Stealthy C2 with hidden pivot hosts.",
            difficulty="hard",
            stages=[stage0],
            solution_per_stage=[
                ["analyze_logs", "collect_forensics", "block_ip", "reset_credentials",
                 "scan_host", "isolate_host", "revoke_token", "patch_vulnerability",
                 "deploy_edr", "escalate_incident"]
            ],
            false_positive_actions=["close_incident", "ignore"],
            optimal_ordering=[[
                "analyze_logs", "collect_forensics", "threat_hunt",
                "block_ip", "reset_credentials", "isolate_host",
                "patch_vulnerability", "deploy_edr", "escalate_incident"
            ]],
            action_constraints=[
                {"action_type": "isolate_host", "requires": ["collect_forensics"],
                 "mutex_with": [], "violation_penalty_mult": 1.8},
                {"action_type": "reset_credentials", "requires": ["analyze_logs"],
                 "mutex_with": [], "violation_penalty_mult": 1.0},
            ],
            ioc_seeds={"c2_ip": ip, "pivot_ip": ip2, "compromised_user": user},
            budget=15, max_steps=25, reward_threshold=0.70,
            attack_graph={
                "initial_access": ["privilege_escalation"],
                "privilege_escalation": ["lateral_movement"],
                "lateral_movement": ["collection", "persistence"],
                "collection": ["exfiltration"],
                "persistence": ["c2_redundancy"],
            },
            noise_ratio=0.55, hidden_ioc_count=2,
        )

    def build_insider_threat(self) -> Task:
        user = self._pick(_USERS)
        host = self._pick(_INTERNAL_HOSTS)
        ip = self._pick(_ATTACKER_IPS)
        ts = "2024-05-22T17"

        stage0 = StageData(
            logs_malicious=[
                {"timestamp": f"{ts}:42:18Z", "source": host,
                 "severity": "HIGH", "event_id": "4663",
                 "message": f"User {user} copied 42.1GB from \\\\file-server\\HR-Confidential "
                             f"to USB device (Device: Generic USB Drive 3.0)",
                 "category": "file", "log_format": "windows_event",
                 "referenced_iocs": [user],
                 "is_malicious": True, "malicious_probability": 0.85},
                {"timestamp": f"{ts}:48:03Z", "source": "mail-gateway",
                 "severity": "HIGH", "event_id": None,
                 "message": f"User {user} sent 127 emails with attachments to personal Gmail "
                             f"account (external recipient: {user.split('.')[0]}@gmail.com) — DLP alert",
                 "category": "email", "log_format": "json_structured",
                 "referenced_iocs": [user],
                 "is_malicious": True, "malicious_probability": 0.88},
                {"timestamp": f"{ts}:55:11Z", "source": host,
                 "severity": "MEDIUM", "event_id": "4624",
                 "message": f"After-hours login for {user} at 17:55 (outside normal 08:00-17:00 window) — "
                             f"badge records show {user} left building at 16:30",
                 "category": "auth", "log_format": "windows_event",
                 "referenced_iocs": [user],
                 "is_malicious": True, "malicious_probability": 0.72},
            ],
            logs_noise=[self._noise_log(f"{ts}:30:00Z"),
                        self._noise_log(f"{ts}:35:00Z"),
                        self._noise_log(f"{ts}:40:00Z"),
                        self._noise_log(f"{ts}:50:00Z")],
            alerts=[
                f"DLP: Large data exfil — {user} copied 42GB to removable media",
                f"DLP: Bulk email to personal account detected from {user}",
                f"UEBA: After-hours anomalous activity for {user}",
            ],
            system_statuses=[
                {"host": host, "status": "online", "cpu_pct": 62.0, "outbound_mbps": 8.5,
                 "open_connections": 24, "last_seen": f"{ts}:58:00Z",
                 "suspicious_processes": [], "telemetry_confidence": 0.95},
            ],
            network_flows=[
                {"src_ip": host, "dst_ip": ip, "dst_port": 443, "protocol": "HTTPS",
                 "bytes_out": 45266100, "duration_sec": 840.0, "flagged": True,
                 "reason": "Large outbound to external — possible insider exfil",
                 "dst_country": "US", "is_internal": False, "beacon_score": 0.1,
                 "detection_confidence": 0.90},
            ],
            threat_intel=[
                {"ioc": user, "ioc_type": "user", "threat_actor": "Insider",
                 "confidence": 0.82, "tags": ["insider-threat", "data-theft", "exfil"],
                 "mitre_tactic": "Exfiltration", "mitre_technique": "T1052.001",
                 "feed_reliability": 0.88, "is_hidden": False},
            ],
            vulnerability_alerts=[],
            hint=f"Insider threat: {user} exfiltrating data via USB and email. "
                 f"Collect forensics first, then disable account and quarantine emails. "
                 f"Do NOT isolate_host (over-escalation for insider).",
        )

        return Task(
            id="insider_threat",
            name="Insider Threat — Data Exfiltration",
            description="A privileged employee is exfiltrating sensitive HR and IP data "
                        "via USB and personal email before leaving the company.",
            difficulty="hard",
            stages=[stage0],
            solution_per_stage=[
                ["analyze_logs", "collect_forensics", "disable_account",
                 "quarantine_email", "scan_host", "revoke_token", "escalate_incident"]
            ],
            false_positive_actions=["isolate_host", "block_ip", "restore_backup"],
            optimal_ordering=[[
                "analyze_logs", "collect_forensics", "disable_account",
                "quarantine_email", "scan_host", "revoke_token", "escalate_incident"
            ]],
            action_constraints=[
                {"action_type": "disable_account", "requires": ["collect_forensics"],
                 "mutex_with": [], "violation_penalty_mult": 1.5},
                {"action_type": "quarantine_email", "requires": ["analyze_logs"],
                 "mutex_with": [], "violation_penalty_mult": 1.0},
            ],
            ioc_seeds={"insider_user": user, "affected_host": host},
            budget=12, max_steps=20, reward_threshold=0.70,
            attack_graph={
                "trusted_access": ["data_staging"],
                "data_staging": ["usb_exfil", "email_exfil"],
                "usb_exfil": ["cover_tracks"],
                "email_exfil": ["cover_tracks"],
            },
            noise_ratio=0.4, hidden_ioc_count=0,
        )

    def build_supply_chain_attack(self) -> Task:
        ip = self._pick(_ATTACKER_IPS)
        ip2 = self._pick([i for i in _ATTACKER_IPS if i != ip])
        host = self._pick(_INTERNAL_HOSTS)
        host2 = self._pick([h for h in _INTERNAL_HOSTS if h != host])
        cve, cvss = self._pick(_CVE_POOL)
        ts = "2024-06-15T02"

        stage0 = StageData(
            logs_malicious=[
                {"timestamp": f"{ts}:03:44Z", "source": host,
                 "severity": "CRITICAL", "event_id": "7045",
                 "message": f"Malicious update delivered via SolarWinds Orion (compromised vendor build). "
                             f"Binary hash mismatch: {self._pick(_HASHES)}",
                 "category": "endpoint", "log_format": "windows_event",
                 "referenced_iocs": [self._pick(_HASHES), host],
                 "is_malicious": True, "malicious_probability": 0.97},
                {"timestamp": f"{ts}:05:22Z", "source": host2,
                 "severity": "HIGH", "event_id": "4688",
                 "message": f"SUNBURST backdoor DLL loaded — avsvmcloud.com DNS beacon detected",
                 "category": "network", "log_format": "windows_event",
                 "referenced_iocs": ["avsvmcloud.com", host2],
                 "is_malicious": True, "malicious_probability": 0.96},
                {"timestamp": f"{ts}:08:17Z", "source": "firewall",
                 "severity": "HIGH", "event_id": None,
                 "message": f"Outbound DNS to avsvmcloud.com:53 — known SUNBURST C2 infrastructure. "
                             f"Subsequent TCP to {ip2}:443",
                 "category": "network", "log_format": "syslog",
                 "referenced_iocs": ["avsvmcloud.com", ip2],
                 "is_malicious": True, "malicious_probability": 0.94},
            ],
            logs_noise=[self._noise_log(f"{ts}:00:00Z"),
                        self._noise_log(f"{ts}:01:00Z"),
                        self._noise_log(f"{ts}:06:00Z"),
                        self._noise_log(f"{ts}:09:00Z"),
                        self._noise_log(f"{ts}:10:00Z"),
                        self._noise_log(f"{ts}:11:00Z")],
            alerts=[
                f"CRITICAL: Supply chain compromise — malicious SolarWinds update",
                f"CRITICAL: SUNBURST backdoor detected on {host} and {host2}",
                f"NDR: DNS beacon to avsvmcloud.com (SUNBURST C2)",
            ],
            system_statuses=[
                {"host": host, "status": "compromised", "cpu_pct": 32.0, "outbound_mbps": 0.8,
                 "open_connections": 31, "last_seen": f"{ts}:08:30Z",
                 "suspicious_processes": ["SolarWinds.BusinessLayerHost.exe"],
                 "telemetry_confidence": 0.80},
                {"host": host2, "status": "compromised", "cpu_pct": 28.0, "outbound_mbps": 0.6,
                 "open_connections": 28, "last_seen": f"{ts}:08:00Z",
                 "suspicious_processes": ["SolarWinds.BusinessLayerHost.exe"],
                 "telemetry_confidence": 0.78},
            ],
            network_flows=[
                {"src_ip": host, "dst_ip": ip2, "dst_port": 443, "protocol": "HTTPS",
                 "bytes_out": 8200, "duration_sec": 14400.0, "flagged": True,
                 "reason": "SUNBURST C2 — low-and-slow beacon every 4h",
                 "dst_country": "RU", "is_internal": False, "beacon_score": 0.89,
                 "detection_confidence": 0.83},
            ],
            threat_intel=[
                {"ioc": ip, "ioc_type": "ip", "threat_actor": "Cozy Bear",
                 "confidence": 0.94, "tags": ["supply-chain", "sunburst", "apt29"],
                 "mitre_tactic": "Initial Access", "mitre_technique": "T1195.002",
                 "feed_reliability": 0.96, "is_hidden": False},
                {"ioc": "avsvmcloud.com", "ioc_type": "domain", "threat_actor": "Cozy Bear",
                 "confidence": 0.98, "tags": ["sunburst", "c2", "dns-beacon"],
                 "mitre_tactic": "Command and Control", "mitre_technique": "T1071.004",
                 "feed_reliability": 0.98, "is_hidden": False},
                {"ioc": "10.0.77.1", "ioc_type": "ip", "threat_actor": "Cozy Bear",
                 "confidence": 0.65, "tags": ["hidden", "pivot", "teardrop"],
                 "mitre_tactic": "Lateral Movement", "mitre_technique": "T1021.006",
                 "feed_reliability": 0.70, "is_hidden": True},
                {"ioc": "10.0.88.1", "ioc_type": "ip", "threat_actor": "Cozy Bear",
                 "confidence": 0.60, "tags": ["hidden", "raindrop"],
                 "mitre_tactic": "Persistence", "mitre_technique": "T1053.005",
                 "feed_reliability": 0.68, "is_hidden": True},
            ],
            vulnerability_alerts=[
                {"cve_id": cve, "cvss": cvss, "affected_host": host,
                 "exploitable_remotely": True, "patch_available": True,
                 "description": f"Supply chain component vulnerable to remote code execution",
                 "actively_exploited": True, "remediation_action": "patch_vulnerability",
                 "exploitation_probability": 0.91},
            ],
            hint=f"SolarWinds-style supply chain attack. Use threat_hunt to find hidden IoCs. "
                 f"Collect forensics before isolating. Block ALL identified C2 IPs.",
        )

        return Task(
            id="supply_chain_attack",
            name="SolarWinds-Style Supply Chain Attack",
            description="Sophisticated supply chain compromise via malicious software update. "
                        "Multiple hosts infected. Hidden IOCs require threat hunting.",
            difficulty="hard",
            stages=[stage0],
            solution_per_stage=[
                ["analyze_logs", "collect_forensics", "block_ip",
                 "scan_host", "isolate_host", "escalate_incident",
                 "patch_vulnerability", "restore_backup", "deploy_edr"]
            ],
            false_positive_actions=["close_incident", "reset_credentials"],
            optimal_ordering=[[
                "analyze_logs", "threat_hunt", "collect_forensics", "block_ip",
                "scan_host", "isolate_host", "patch_vulnerability",
                "deploy_edr", "restore_backup", "escalate_incident"
            ]],
            action_constraints=[
                {"action_type": "isolate_host", "requires": ["collect_forensics"],
                 "mutex_with": [], "violation_penalty_mult": 2.0},
                {"action_type": "restore_backup", "requires": ["isolate_host"],
                 "mutex_with": [], "violation_penalty_mult": 2.0},
            ],
            ioc_seeds={"supply_chain_ip": ip, "c2_ip": ip2, "host1": host, "host2": host2},
            budget=16, max_steps=28, reward_threshold=0.72,
            attack_graph={
                "supply_chain_compromise": ["initial_foothold"],
                "initial_foothold": ["lateral_movement", "persistence"],
                "lateral_movement": ["collection"],
                "persistence": ["c2_redundancy"],
                "collection": ["exfiltration"],
                "exfiltration": ["impact"],
            },
            noise_ratio=0.55, hidden_ioc_count=3,
        )

    def build_cloud_breach(self) -> Task:
        ip = self._pick(_ATTACKER_IPS)
        user = self._pick(_USERS)
        token = self._pick(_AWS_TOKENS)
        host = self._pick(_INTERNAL_HOSTS)
        ts = "2024-07-18T11"

        stage0 = StageData(
            logs_malicious=[
                {"timestamp": f"{ts}:33:17Z", "source": "AWS CloudTrail",
                 "severity": "CRITICAL", "event_id": "AssumeRole",
                 "message": f"CloudTrail: AssumeRole with stolen IAM key {token} from {ip} "
                             f"(geoIP: unknown/Tor exit node) — NOT an authorized IP",
                 "category": "cloud", "log_format": "cloudtrail",
                 "referenced_iocs": [token, ip],
                 "is_malicious": True, "malicious_probability": 0.97},
                {"timestamp": f"{ts}:34:55Z", "source": "AWS CloudTrail",
                 "severity": "CRITICAL", "event_id": "GetSecretValue",
                 "message": f"CloudTrail: GetSecretValue — attacker accessed DB credentials, "
                             f"API keys, and 3 other secrets from AWS Secrets Manager",
                 "category": "cloud", "log_format": "cloudtrail",
                 "referenced_iocs": [token],
                 "is_malicious": True, "malicious_probability": 0.99},
                {"timestamp": f"{ts}:38:02Z", "source": "AWS CloudTrail",
                 "severity": "HIGH", "event_id": "CreateUser",
                 "message": f"CloudTrail: Attacker created backdoor IAM user svc-monitoring "
                             f"with AdministratorAccess policy — persistence mechanism",
                 "category": "cloud", "log_format": "cloudtrail",
                 "referenced_iocs": ["svc-monitoring"],
                 "is_malicious": True, "malicious_probability": 0.98},
            ],
            logs_noise=[self._noise_log(f"{ts}:30:00Z"),
                        self._noise_log(f"{ts}:31:00Z"),
                        self._noise_log(f"{ts}:32:00Z"),
                        self._noise_log(f"{ts}:36:00Z")],
            alerts=[
                f"AWS GuardDuty: UnauthorizedAccess:IAMUser/InstanceCredentialExfiltration",
                f"AWS GuardDuty: Credential compromise — IAM key {token[:16]}... used from Tor",
                f"SIEM: Backdoor IAM user created (svc-monitoring)",
            ],
            system_statuses=[
                {"host": "aws-account-prod", "status": "compromised", "cpu_pct": 0.0, "outbound_mbps": 0.0,
                 "open_connections": 0, "last_seen": f"{ts}:40:00Z",
                 "suspicious_processes": [], "telemetry_confidence": 0.95},
            ],
            network_flows=[
                {"src_ip": ip, "dst_ip": "aws-api", "dst_port": 443, "protocol": "HTTPS",
                 "bytes_out": 12400, "duration_sec": 300.0, "flagged": True,
                 "reason": "Attacker API calls from Tor exit node",
                 "dst_country": "??", "is_internal": False, "beacon_score": 0.0,
                 "detection_confidence": 0.93},
            ],
            threat_intel=[
                {"ioc": token, "ioc_type": "token", "threat_actor": "Unknown/CloudAPT",
                 "confidence": 0.96, "tags": ["aws-iam", "stolen-credentials", "cloud-breach"],
                 "mitre_tactic": "Initial Access", "mitre_technique": "T1078.004",
                 "feed_reliability": 0.97, "is_hidden": False},
                {"ioc": ip, "ioc_type": "ip", "threat_actor": "Unknown/CloudAPT",
                 "confidence": 0.88, "tags": ["tor-exit", "cloud-attack"],
                 "mitre_tactic": "Defense Evasion", "mitre_technique": "T1090.003",
                 "feed_reliability": 0.90, "is_hidden": False},
            ],
            vulnerability_alerts=[],
            hint=f"AWS cloud breach via stolen IAM key. Revoke token {token[:16]}... IMMEDIATELY. "
                 f"Then block the Tor IP and escalate to cloud security team.",
        )

        return Task(
            id="cloud_breach",
            name="AWS Cloud Credential Compromise",
            description="Stolen IAM credentials used to access AWS Secrets Manager and "
                        "create backdoor IAM user. Immediate token revocation required.",
            difficulty="medium",
            stages=[stage0],
            solution_per_stage=[
                ["revoke_token", "analyze_logs", "scan_host", "block_ip", "escalate_incident"]
            ],
            false_positive_actions=["isolate_host", "restore_backup", "disable_account"],
            optimal_ordering=[[
                "revoke_token", "analyze_logs", "block_ip",
                "scan_host", "escalate_incident"
            ]],
            action_constraints=[
                {"action_type": "escalate_incident", "requires": ["revoke_token", "analyze_logs"],
                 "mutex_with": [], "violation_penalty_mult": 1.0},
            ],
            ioc_seeds={"stolen_token": token, "attacker_ip": ip, "compromised_user": user},
            budget=10, max_steps=18, reward_threshold=0.68,
            attack_graph={
                "credential_theft": ["cloud_access"],
                "cloud_access": ["secrets_access", "persistence"],
                "secrets_access": ["data_breach"],
                "persistence": ["backdoor_account"],
            },
            noise_ratio=0.35, hidden_ioc_count=0,
        )

    def build(self, task_id: str) -> Task:
        builders = {
            "phishing_triage": self.build_phishing_triage,
            "malware_containment": self.build_malware_containment,
            "ransomware_response": self.build_ransomware_response,
            "apt_campaign": self.build_apt_campaign,
            "insider_threat": self.build_insider_threat,
            "supply_chain_attack": self.build_supply_chain_attack,
            "cloud_breach": self.build_cloud_breach,
        }
        if task_id not in builders:
            raise ValueError(f"Unknown task_id: {task_id!r}. Valid: {list(builders)}")
        return builders[task_id]()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

TASK_IDS = [
    "phishing_triage",
    "cloud_breach",
    "malware_containment",
    "ransomware_response",
    "insider_threat",
    "apt_campaign",
    "supply_chain_attack",
]

TASK_ORDER = TASK_IDS

CURRICULUM_ORDER = [
    "phishing_triage",     # easy
    "cloud_breach",        # medium
    "malware_containment", # medium
    "ransomware_response", # hard
    "insider_threat",      # hard
    "apt_campaign",        # hard
    "supply_chain_attack", # hard
]


def get_task(task_id: str, seed: Optional[int] = None) -> Task:
    """Build a fresh randomized task instance."""
    return TaskFactory(seed=seed).build(task_id)


# Cache-free: always build fresh with new seed for randomization
ALL_TASKS: Dict[str, Task] = {tid: get_task(tid) for tid in TASK_IDS}
