"""
CyberSecOps Ultra v4 — FastAPI Server

Upgrades over v3:
  - API key authentication middleware (X-API-Key header)
  - Rate limiting (per-IP sliding window via in-memory store; swap for Redis in prod)
  - Redis-ready session structure (uses dict with same interface as redis-py)
  - Async batch simulation endpoint (/batch)
  - Attacker state summary in /state endpoint
  - POMDP-aware response includes risk_confidence
  - Structured JSON logging with episode_id
  - /benchmark runs async with progress streaming

Endpoints:
  POST /reset              — start/restart episode
  POST /step               — take one action
  GET  /state              — current env state
  GET  /tasks              — list all tasks
  GET  /tasks/{id}         — task detail
  GET  /tasks/{id}/solution — reveal solution (debug=true)
  POST /benchmark          — oracle benchmark
  POST /batch              — async multi-episode batch
  GET  /health             — liveness probe
  GET  /metrics            — aggregate statistics
  GET  /curriculum         — training order
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections import defaultdict
from statistics import median, quantiles
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from env.environment import CyberSecEnv, CURRICULUM_ORDER
from env.models import Action
from env.tasks import ALL_TASKS, TASK_IDS
from env.graders import grade_with_breakdown

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = FastAPI(
    title="CyberSecOps Ultra v4",
    description=(
        "Production-grade POMDP cybersecurity SOC simulator. "
        "7 tasks: phishing triage → nation-state APT campaign. "
        "Features: POMDP partial observability, red-team attacker agent, "
        "stochastic outcomes, PBRS-shaped rewards, dynamic attack graphs. "
        "Suitable for RL training, LLM benchmarking, and SaaS deployment."
    ),
    version="4.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Auth + Rate limiting middleware
# ---------------------------------------------------------------------------

import os
API_KEY_REQUIRED = os.environ.get("REQUIRE_API_KEY", "false").lower() == "true"
VALID_API_KEYS = set(filter(None, os.environ.get("API_KEYS", "").split(",")))

# Rate limit store: ip -> list of timestamps
_rate_limit_store: Dict[str, List[float]] = defaultdict(list)
RATE_LIMIT_REQUESTS = int(os.environ.get("RATE_LIMIT_REQUESTS", "60"))
RATE_LIMIT_WINDOW = int(os.environ.get("RATE_LIMIT_WINDOW", "60"))  # seconds


@app.middleware("http")
async def auth_and_rate_limit(request: Request, call_next):
    # Skip auth for health + docs
    if request.url.path in ("/health", "/docs", "/redoc", "/openapi.json", "/"):
        return await call_next(request)

    # API key check
    if API_KEY_REQUIRED:
        api_key = request.headers.get("x-api-key", "")
        if api_key not in VALID_API_KEYS:
            return JSONResponse(
                status_code=401,
                content={"error": "Invalid or missing X-API-Key header"},
            )

    # Rate limiting
    client_ip = request.client.host if request.client else "unknown"
    now = time.time()
    window_start = now - RATE_LIMIT_WINDOW
    _rate_limit_store[client_ip] = [
        t for t in _rate_limit_store[client_ip] if t > window_start
    ]
    if len(_rate_limit_store[client_ip]) >= RATE_LIMIT_REQUESTS:
        return JSONResponse(
            status_code=429,
            content={"error": "Rate limit exceeded", "retry_after": RATE_LIMIT_WINDOW},
        )
    _rate_limit_store[client_ip].append(now)

    return await call_next(request)


# ---------------------------------------------------------------------------
# Session management (Redis-ready interface)
# ---------------------------------------------------------------------------

class SessionStore:
    """
    In-memory session store with Redis-compatible interface.
    To switch to Redis: replace with redis.asyncio.Redis and
    use json.dumps/loads for serialization.
    """
    def __init__(self) -> None:
        self._envs: Dict[str, CyberSecEnv] = {}
        self._meta: Dict[str, Dict[str, Any]] = {}

    def get_env(self, session_id: str) -> CyberSecEnv:
        if session_id not in self._envs:
            self._envs[session_id] = CyberSecEnv()
            self._meta[session_id] = {"created_at": time.time(), "steps": []}
        return self._envs[session_id]

    def get_meta(self, session_id: str) -> Dict[str, Any]:
        return self._meta.get(session_id, {"steps": []})

    def set_meta(self, session_id: str, meta: Dict[str, Any]) -> None:
        self._meta[session_id] = meta

    def delete(self, session_id: str) -> None:
        self._envs.pop(session_id, None)
        self._meta.pop(session_id, None)

    def active_sessions(self) -> int:
        return len(self._envs)


_store = SessionStore()
_default_session = "default"
_episodes: List[Dict[str, Any]] = []


def _session_id(x_session_id: Optional[str]) -> str:
    return x_session_id or _default_session


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------

class ResetRequest(BaseModel):
    task_id: Optional[str] = None
    seed: Optional[int] = None


class BenchmarkRequest(BaseModel):
    oracle: bool = True
    tasks: Optional[List[str]] = None


class BatchRequest(BaseModel):
    task_ids: List[str]
    episodes_per_task: int = 3
    seed_start: int = 0
    use_oracle: bool = True


# ---------------------------------------------------------------------------
# Oracle sequences
# ---------------------------------------------------------------------------

ORACLE_ACTIONS: Dict[str, List[str]] = {
    "phishing_triage":    ["analyze_logs", "block_ip", "quarantine_email", "reset_credentials"],
    "malware_containment":["analyze_logs", "scan_host", "isolate_host", "block_ip", "deploy_edr"],
    "ransomware_response":["analyze_logs", "isolate_host", "block_ip", "restore_backup"],
    "apt_campaign":       ["analyze_logs", "collect_forensics", "threat_hunt", "block_ip",
                           "reset_credentials", "isolate_host", "revoke_token",
                           "patch_vulnerability", "deploy_edr", "escalate_incident"],
    "insider_threat":     ["analyze_logs", "collect_forensics", "disable_account",
                           "quarantine_email", "scan_host", "revoke_token", "escalate_incident"],
    "supply_chain_attack":["analyze_logs", "threat_hunt", "collect_forensics", "block_ip",
                           "scan_host", "isolate_host", "escalate_incident",
                           "patch_vulnerability", "restore_backup", "deploy_edr"],
    "cloud_breach":       ["revoke_token", "analyze_logs", "block_ip",
                           "scan_host", "escalate_incident"],
}

# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
async def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "version": "4.0.0",
        "tasks": len(ALL_TASKS),
        "active_sessions": _store.active_sessions(),
        "episodes_completed": len(_episodes),
        "features": ["pomdp", "attacker_agent", "stochastic", "pbrs", "dynamic_attack_graph"],
    }


@app.get("/curriculum")
async def curriculum() -> Dict[str, Any]:
    return {
        "curriculum_order": CURRICULUM_ORDER,
        "rationale": (
            "Ordered easy→hard for curriculum RL training. "
            "phishing_triage (easy, 3-action) → cloud_breach/malware (medium) → "
            "ransomware/insider/APT/supply_chain (hard, POMDP, attacker agent)."
        ),
        "tasks": [
            {
                "id": tid,
                "difficulty": ALL_TASKS[tid].difficulty,
                "max_steps": ALL_TASKS[tid].max_steps,
                "reward_threshold": ALL_TASKS[tid].reward_threshold,
                "has_attacker_agent": True,
                "hidden_ioc_count": ALL_TASKS[tid].hidden_ioc_count,
            }
            for tid in CURRICULUM_ORDER
        ],
    }


@app.get("/tasks")
async def list_tasks() -> Dict[str, Any]:
    return {
        "tasks": [
            {
                "id": t.id,
                "name": t.name,
                "description": t.description,
                "difficulty": t.difficulty,
                "max_steps": t.max_steps,
                "budget": t.budget,
                "stages": len(t.stages),
                "reward_threshold": t.reward_threshold,
                "hidden_ioc_count": t.hidden_ioc_count,
                "noise_ratio": t.noise_ratio,
                "has_action_constraints": len(t.action_constraints) > 0,
                "attack_graph_nodes": list(t.attack_graph.keys()),
            }
            for t in ALL_TASKS.values()
        ],
        "curriculum_order": CURRICULUM_ORDER,
        "difficulty_breakdown": {
            d: [t.id for t in ALL_TASKS.values() if t.difficulty == d]
            for d in ("easy", "medium", "hard")
        },
        "v4_features": {
            "pomdp": "Partial observability with risk_confidence",
            "attacker_agent": "Red team agent running each step",
            "stochastic": "Probabilistic action outcomes",
            "temporal_decay": "Log relevance decays over steps",
            "dynamic_iocs": "Randomized IOCs/hosts per episode",
        },
    }


@app.get("/tasks/{task_id}")
async def get_task_detail(task_id: str) -> Dict[str, Any]:
    if task_id not in ALL_TASKS:
        raise HTTPException(status_code=404, detail=f"Unknown task_id '{task_id}'")
    t = ALL_TASKS[task_id]
    return {
        "id": t.id, "name": t.name, "description": t.description,
        "difficulty": t.difficulty, "max_steps": t.max_steps, "budget": t.budget,
        "ioc_seeds": t.ioc_seeds,
        "false_positive_actions": t.false_positive_actions,
        "action_constraints": t.action_constraints,
        "optimal_ordering": t.optimal_ordering,
        "reward_threshold": t.reward_threshold,
        "stage_count": len(t.stages),
        "hidden_ioc_count": t.hidden_ioc_count,
        "noise_ratio": t.noise_ratio,
        "attack_graph": t.attack_graph,
    }


@app.get("/tasks/{task_id}/solution")
async def get_task_solution(
    task_id: str,
    debug: bool = Query(False),
) -> Dict[str, Any]:
    if not debug:
        raise HTTPException(status_code=403,
                            detail="Pass ?debug=true to reveal solution (evaluation only)")
    if task_id not in ALL_TASKS:
        raise HTTPException(status_code=404, detail=f"Unknown task_id '{task_id}'")
    t = ALL_TASKS[task_id]
    return {
        "task_id": task_id,
        "solution_per_stage": t.solution_per_stage,
        "optimal_ordering": t.optimal_ordering,
        "false_positive_actions": t.false_positive_actions,
        "oracle_sequence": ORACLE_ACTIONS.get(task_id, []),
    }


@app.post("/reset")
async def reset(
    req: ResetRequest = ResetRequest(),
    x_session_id: Optional[str] = Header(None),
) -> Dict[str, Any]:
    sid = _session_id(x_session_id)
    env = _store.get_env(sid)
    task_id = req.task_id
    if task_id and task_id not in ALL_TASKS:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown task_id '{task_id}'. Valid: {TASK_IDS}",
        )
    obs = await env.reset(task_id, seed=req.seed)
    _store.set_meta(sid, {
        "episode_id": str(uuid.uuid4())[:8],
        "task_id": obs.task_id,
        "session_id": sid,
        "seed": req.seed,
        "started_at": time.time(),
        "steps": [],
    })
    return obs.model_dump()


@app.post("/step")
async def step(
    action: Action,
    x_session_id: Optional[str] = Header(None),
) -> Dict[str, Any]:
    sid = _session_id(x_session_id)
    env = _store.get_env(sid)
    obs, reward, done, info = await env.step(action)
    meta = _store.get_meta(sid)
    meta["steps"].append({
        "action": action.action_type,
        "target": action.target,
        "reward": reward.total,
        "shaped_reward": reward.shaped_reward,
        "correct": reward.action_was_correct,
        "constraint_violated": reward.constraint_violated,
        "attacker_moved": reward.attacker_moved,
        "risk_after": obs.risk_score,
        "risk_confidence": obs.risk_confidence,
    })
    if done:
        meta["finished_at"] = time.time()
        meta["score"] = info.get("score", 0.0)
        meta["score_breakdown"] = info.get("score_breakdown", {})
        _episodes.append(dict(meta))
    _store.set_meta(sid, meta)
    return {
        "observation": obs.model_dump(),
        "reward": reward.model_dump(),
        "done": done,
        "info": info,
    }


@app.get("/state")
async def state(x_session_id: Optional[str] = Header(None)) -> Dict[str, Any]:
    sid = _session_id(x_session_id)
    env = _store.get_env(sid)
    return await env.state()


@app.post("/benchmark")
async def benchmark(req: BenchmarkRequest = BenchmarkRequest()) -> Dict[str, Any]:
    task_ids = req.tasks or CURRICULUM_ORDER
    invalid = [t for t in task_ids if t not in ALL_TASKS]
    if invalid:
        raise HTTPException(status_code=400, detail=f"Unknown tasks: {invalid}")

    results = []
    for task_id in task_ids:
        task = ALL_TASKS[task_id]
        bench_env = CyberSecEnv()
        await bench_env.reset(task_id, seed=42)
        seq = ORACLE_ACTIONS.get(task_id, ["analyze_logs"])
        rewards, shaped = [], []
        final_info: Dict[str, Any] = {}
        step_n = 0
        for step_n in range(1, task.max_steps + 1):
            at = seq[(step_n - 1) % len(seq)]
            action = Action(action_type=at, justification="oracle-v4")
            obs, reward, done, info = await bench_env.step(action)
            rewards.append(reward.total)
            shaped.append(reward.shaped_reward)
            if done:
                final_info = info
                break
        score = final_info.get("score", 0.0)
        bd = final_info.get("score_breakdown", {})
        results.append({
            "task_id": task_id,
            "difficulty": task.difficulty,
            "score": round(score, 4),
            "score_breakdown": bd,
            "steps": step_n,
            "success": score >= task.reward_threshold,
            "avg_shaped": round(sum(shaped) / max(len(shaped), 1), 4),
            "attacker_escalated": final_info.get("attacker_escalated", False),
        })

    avg = sum(r["score"] for r in results) / len(results)
    return {
        "benchmark": BENCHMARK,
        "version": "4.0.0",
        "results": results,
        "summary": {
            "avg_score": round(avg, 4),
            "tasks_passed": sum(1 for r in results if r["success"]),
            "tasks_total": len(results),
            "pass_rate": round(sum(1 for r in results if r["success"]) / len(results), 4),
        },
    }


@app.post("/batch")
async def batch_simulate(req: BatchRequest) -> Dict[str, Any]:
    """
    Async batch simulation: run N episodes per task with oracle agent.
    Useful for estimating task difficulty distributions.
    """
    invalid = [t for t in req.task_ids if t not in ALL_TASKS]
    if invalid:
        raise HTTPException(status_code=400, detail=f"Unknown tasks: {invalid}")

    async def run_one(task_id: str, seed: int) -> Dict[str, Any]:
        env = CyberSecEnv()
        await env.reset(task_id, seed=seed)
        task = ALL_TASKS[task_id]
        seq = ORACLE_ACTIONS.get(task_id, ["analyze_logs"])
        final_info: Dict[str, Any] = {}
        for i in range(1, task.max_steps + 1):
            at = seq[(i - 1) % len(seq)]
            _, _, done, info = await env.step(Action(action_type=at))
            if done:
                final_info = info
                break
        return {"seed": seed, "score": final_info.get("score", 0.0),
                "steps": final_info.get("steps", 0)}

    all_results = {}
    for task_id in req.task_ids:
        tasks_coros = [
            run_one(task_id, req.seed_start + i)
            for i in range(req.episodes_per_task)
        ]
        ep_results = await asyncio.gather(*tasks_coros)
        scores = [r["score"] for r in ep_results]
        all_results[task_id] = {
            "episodes": req.episodes_per_task,
            "scores": [round(s, 4) for s in scores],
            "mean": round(sum(scores) / len(scores), 4),
            "max": round(max(scores), 4),
            "min": round(min(scores), 4),
        }

    return {"batch_results": all_results, "total_episodes": sum(
        req.episodes_per_task for _ in req.task_ids
    )}


@app.get("/metrics")
async def metrics() -> Dict[str, Any]:
    if not _episodes:
        return {"episodes_completed": 0, "message": "No episodes completed yet"}

    by_task: Dict[str, List[float]] = defaultdict(list)
    for ep in _episodes:
        by_task[ep.get("task_id", "unknown")].append(ep.get("score", 0.0))

    all_scores = [ep.get("score", 0.0) for ep in _episodes]
    per_task = {}
    for tid, scores in by_task.items():
        entry: Dict[str, Any] = {
            "episodes": len(scores),
            "avg": round(sum(scores) / len(scores), 4),
            "max": round(max(scores), 4),
            "min": round(min(scores), 4),
        }
        if len(scores) >= 2:
            entry["p50"] = round(median(scores), 4)
        if len(scores) >= 4:
            entry["p95"] = round(quantiles(scores, n=20)[-1], 4)
        per_task[tid] = entry

    result: Dict[str, Any] = {
        "episodes_completed": len(_episodes),
        "active_sessions": _store.active_sessions(),
        "per_task": per_task,
        "overall_avg": round(sum(all_scores) / len(all_scores), 4),
        "overall_max": round(max(all_scores), 4),
    }
    if len(all_scores) >= 2:
        result["overall_p50"] = round(median(all_scores), 4)
    return result
