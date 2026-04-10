---
title: CyberSecOps Ultra V4
emoji: 🛡️
colorFrom: red
colorTo: blue
sdk: docker
pinned: false
---

# CyberSecOps Ultra v4

**Production-grade POMDP cybersecurity SOC simulator for LLM benchmarking and RL training.**

[![OpenEnv](https://img.shields.io/badge/OpenEnv-v4.0.0-blue)](openenv.yaml)
[![Python](https://img.shields.io/badge/Python-3.11+-green)](requirements.txt)
[![Docker](https://img.shields.io/badge/Docker-ready-blue)](Dockerfile)
[![HF Spaces](https://img.shields.io/badge/HuggingFace-Spaces-yellow)](https://huggingface.co/spaces)

---

## Architecture

```
cybersecops_ultra_v4/
├── env/
│   ├── environment.py    # POMDP environment (CyberSecEnv)
│   ├── attacker.py       # Red-team AttackerAgent
│   ├── models.py         # Typed models (POMDP-aware)
│   ├── tasks.py          # TaskFactory (randomized IOCs/hosts)
│   ├── graders.py        # Adaptive deterministic graders
│   └── __init__.py
├── training/
│   └── train_ppo.py      # PPO training script (SB3)
├── tests/
│   └── validate.py       # 10-test validation suite
├── server.py             # FastAPI server (auth + rate limiting)
├── inference.py          # LLM inference agent (async, memory, reflection)
├── Dockerfile            # Production Docker image
├── requirements.txt
└── openenv.yaml          # OpenEnv specification
```

### Key v4 Innovations

| Feature | v3 | v4 |
|---|---|---|
| Observability | Full (MDP) | Partial (POMDP) |
| Attacker | None | AttackerAgent (adaptive red team) |
| Log labels | Binary bool | Probabilistic float (malicious_probability) |
| Risk score | Deterministic | + risk_confidence uncertainty |
| Action outcomes | Deterministic | Stochastic (difficulty-scaled) |
| IOCs per episode | Fixed | Randomized (TaskFactory) |
| Log relevance | Static | Time-decay per step |
| PBRS potential | Φ(s) = -risk | Φ(s) = -(risk × confidence) |
| Actions | 16 | 18 (+deploy_honeypot, +network_segment) |
| Hesitation penalty | None | Proportional to risk when ignoring |

---

## Quick Start

### Run locally

```bash
# Install dependencies
pip install -r requirements.txt

# Run validation
python tests/validate.py

# Start API server
uvicorn server:app --host 0.0.0.0 --port 7860 --reload

# Run LLM benchmark (requires HF_TOKEN)
HF_TOKEN=hf_xxx python inference.py

# Run single task
TASK_ID=phishing_triage HF_TOKEN=hf_xxx python inference.py
```

### API Usage

```bash
# Reset environment
curl -X POST http://localhost:7860/reset \
  -H "Content-Type: application/json" \
  -d '{"task_id": "apt_campaign", "seed": 42}'

# Take an action
curl -X POST http://localhost:7860/step \
  -H "Content-Type: application/json" \
  -d '{"action_type": "collect_forensics"}'

# Get state
curl http://localhost:7860/state

# Run oracle benchmark
curl -X POST http://localhost:7860/benchmark

# List all tasks
curl http://localhost:7860/tasks
```

### Multi-session (for parallel agents)

```bash
curl -X POST http://localhost:7860/reset \
  -H "X-Session-ID: agent-1" \
  -d '{"task_id": "phishing_triage"}'

curl -X POST http://localhost:7860/step \
  -H "X-Session-ID: agent-1" \
  -d '{"action_type": "block_ip", "target": "185.23.44.1"}'
```

---

## RL Training

### Install training dependencies

```bash
pip install stable-baselines3 gymnasium torch
```

### Train PPO on a single task

```bash
python training/train_ppo.py \
  --task phishing_triage \
  --timesteps 200000 \
  --n-envs 4 \
  --save-path ./outputs/phishing_ppo
```

### Curriculum training (all tasks)

```bash
python training/train_ppo.py \
  --curriculum \
  --timesteps 2000000 \
  --n-envs 8 \
  --save-path ./outputs/curriculum_ppo
```

### Training outputs

```
outputs/curriculum_ppo/
├── best/           # Best model by eval reward
├── checkpoints/    # Periodic checkpoints
├── eval/           # Eval logs
└── tensorboard/    # TensorBoard logs
```

Monitor training:
```bash
tensorboard --logdir ./outputs/curriculum_ppo/tensorboard
```

---

## Tasks

| Task | Difficulty | Max Steps | Threshold | Hidden IOCs |
|------|------------|-----------|-----------|-------------|
| phishing_triage | Easy | 15 | 0.65 | 0 |
| cloud_breach | Medium | 18 | 0.68 | 0 |
| malware_containment | Medium | 18 | 0.65 | 0 |
| ransomware_response | Hard | 15 | 0.70 | 0 |
| insider_threat | Hard | 20 | 0.70 | 0 |
| apt_campaign | Hard | 25 | 0.70 | 2 |
| supply_chain_attack | Hard | 28 | 0.72 | 3 |

### POMDP Details

Each episode, the **AttackerAgent** operates concurrently:
- Chooses from 6 strategies: reconnaissance, lateral_movement, exfiltration, persistence, privilege_escalation, defense_evasion
- Transitions strategy probabilistically each step
- Lies low (2-3 steps) when detected by defender actions
- Observable only via: `attacker_activity_score`, `visible_attack_nodes`, `hidden_nodes_count`

Agent must infer attacker position from indirect signals — this is the POMDP challenge.

---

## Reward Structure

```
shaped_reward = r(s,a,s') + 0.99 × Φ(s') − Φ(s)
Φ(s) = −(risk_score × risk_confidence)
```

| Component | Value |
|-----------|-------|
| Correct action | +0.30 |
| Wrong action | -0.20 |
| False positive | -0.25 |
| Stage completion | +0.50 (stage 0) / +0.25 |
| Early containment | +0.10 |
| Ordering bonus | +0.05 |
| Forensics before destructive | +0.08 |
| threat_hunt reveals IOCs | +0.06 |
| Constraint violation | -0.10 to -0.30 |
| Hesitation (ignore when risk>0.7) | proportional |
| Attacker escalation | -0.08 |
| Timeout | -0.30 |

---

## Docker Deployment

```bash
# Build
docker build -t cybersecops-ultra:v4 .

# Run
docker run -p 7860:7860 cybersecops-ultra:v4

# With auth + rate limiting
docker run -p 7860:7860 \
  -e REQUIRE_API_KEY=true \
  -e API_KEYS=key1,key2,key3 \
  -e RATE_LIMIT_REQUESTS=100 \
  cybersecops-ultra:v4
```

---

## Hugging Face Spaces Deployment

1. Create a new Space on Hugging Face (Docker SDK)
2. Push this repository to the Space
3. The Dockerfile is pre-configured for port 7860

```bash
git remote add hf https://huggingface.co/spaces/YOUR_ORG/cybersecops-ultra
git push hf main
```

The Space will auto-build and expose the FastAPI server at your Space URL.

---

## Research Citation

If you use CyberSecOps Ultra v4 in research, please cite:

```bibtex
@software{cybersecops_ultra_v4,
  title  = {CyberSecOps Ultra v4: A POMDP Cybersecurity SOC Simulator
             with Adversarial Red Team Agent},
  year   = {2024},
  note   = {OpenEnv specification, PBRS reward shaping,
             dynamic attack graphs, stochastic outcomes},
  url    = {https://github.com/your-org/cybersecops-ultra}
}
```

---

## License

MIT License — see LICENSE file.
=======
---
title: Cybeopss
emoji: 📉
colorFrom: yellow
colorTo: indigo
sdk: docker
pinned: false
license: mit
---

Check out the configuration reference at https://huggingface.co/docs/hub/spaces-config-reference
>>>>>>> 699fa8ee9ecfbfab202433e6b15c9dddab5b2656
