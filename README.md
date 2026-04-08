---
title: Email Triage Environment
emoji: 📧
colorFrom: blue
colorTo: indigo
sdk: docker
pinned: false
tags:
  - openenv
---

# 📧 Email Triage Environment

An [OpenEnv](https://github.com/meta-pytorch/OpenEnv)-compatible environment
where an AI agent learns to triage incoming customer support emails.

The agent reads a realistic support email and must:

1. **Classify priority** — `high`, `medium`, or `low`
2. **Classify category** — `billing`, `technical_support`, `sales_inquiry`, `complaint`, `general_inquiry`, or `spam`
3. **Decide escalation** — should a human supervisor handle this?
4. **Draft a response** — a short professional reply (1–4 sentences)

Rewards are given at **every step** (dense reward), not just at the end. This gives the agent a rich training signal throughout the episode.

---

## Motivation

Email triage is one of the most common tasks in customer support operations. Companies handle thousands of support emails daily; misclassifying a production outage as a low-priority inquiry, or missing a chargeback threat, has real business consequences. An AI agent that can reliably triage support emails would have immediate commercial value in products like Zendesk, Intercom, and Freshdesk.

This environment provides a controlled, reproducible setting to train and evaluate such agents with programmatic grading.

---

## Project Structure

```
email-triage-env/
├── models.py              ← Pydantic: EmailAction, EmailObservation, EmailState
├── client.py              ← EmailTriageEnv HTTP/WebSocket client
├── inference.py           ← Baseline LLM agent (OpenAI-compatible)
├── openenv.yaml           ← OpenEnv manifest
├── requirements.txt
├── pyproject.toml
├── Dockerfile
├── README.md
└── server/
    ├── __init__.py
    ├── environment.py     ← Task logic, graders, reward function
    └── app.py             ← FastAPI server
```

---

## Tasks

| ID | Difficulty | Email Type | Key Challenge |
|---|---|---|---|
| `easy` | Easy | Obvious spam/promotional email | Recognise spam, set low priority |
| `medium` | Medium | Billing complaint with chargeback threat | Identify urgency, decide escalation |
| `hard` | Hard | Multi-issue: production API outage + billing | Identify dominant issue; address both in response |

---

## Action Space

| Field | Type | Values |
|---|---|---|
| `priority` | string | `"high"`, `"medium"`, `"low"` |
| `category` | string | `"billing"`, `"technical_support"`, `"sales_inquiry"`, `"complaint"`, `"general_inquiry"`, `"spam"` |
| `requires_escalation` | bool | `true` / `false` |
| `response_draft` | string | Free text, 1–4 professional sentences |

---

## Observation Space

| Field | Type | Description |
|---|---|---|
| `email_id` | string | Unique email identifier |
| `sender` | string | Sender's email address |
| `subject` | string | Email subject line |
| `body` | string | Full email body |
| `received_at` | string | ISO 8601 timestamp |
| `task_id` | string | `"easy"`, `"medium"`, `"hard"` |
| `task_description` | string | What the agent should accomplish |
| `attempt_number` | int | Current attempt (0 = just reset) |
| `max_attempts` | int | Maximum attempts (3) |
| `feedback` | string | Grader feedback from last submission |
| `last_reward` | float | Reward from last step |
| `hint` | string | Hint shown after ≥1 failed attempt |
| `is_correct` | bool | True if overall score ≥ 0.80 |
| `done` | bool | True when episode is over |
| `score_so_far` | float | Running average score this episode |

---

## Reward Function

Reward is **dense** — given at every step, not just the final one.

| Condition | Reward |
|---|---|
| Correct on first attempt | `1.0 + speed_bonus` (up to 1.2) |
| Correct on later attempt | `overall_score + speed_bonus` |
| Partially correct | `overall_score × 0.8` |
| Clearly wrong (score < 0.30) | `overall_score × 0.8 − 0.05` |

**Grading weights:**

| Dimension | Weight |
|---|---|
| Priority (exact match) | 25% |
| Category (exact match) | 35% |
| Escalation (exact match) | 20% |
| Response quality (keyword + length) | 20% |

Episode is **correct** when overall score ≥ 0.80.

---

## Setup & Usage

### Local (without Docker)

```bash
# 1. Clone & install
git clone https://huggingface.co/spaces/YOUR_USERNAME/email-triage-env
cd email-triage-env
pip install -r requirements.txt

# 2. Start the server
uvicorn server.app:app --host 0.0.0.0 --port 7860 --reload

# 3. Test the health endpoint
curl http://localhost:7860/health
# {"status": "healthy"}

# 4. Test reset
curl -X POST http://localhost:7860/reset \
  -H "Content-Type: application/json" -d '{"task_id": "easy"}'
```

### With Docker

```bash
docker build -t email-triage-env .
docker run -p 7860:7860 email-triage-env
```

### Run the baseline agent

```bash
export API_BASE_URL="https://api.openai.com/v1"
export MODEL_NAME="gpt-4o-mini"
export HF_TOKEN="your-openai-api-key"
export HF_SPACE_URL="https://YOUR_USERNAME-email-triage-env.hf.space"

python inference.py
```

---

## Baseline Scores (gpt-4o-mini)

| Task | Expected Score |
|---|---|
| easy   | ~0.90 |
| medium | ~0.70 |
| hard   | ~0.55 |

---

## Using the Client in Training Code

```python
from client import EmailTriageEnv
from models import EmailAction

# Sync usage (for notebooks / simple scripts)
with EmailTriageEnv(base_url="https://YOUR_USERNAME-email-triage-env.hf.space").sync() as env:
    result = env.reset(task_id="medium")
    obs = result.observation
    print(f"Subject: {obs.subject}")

    result = env.step(EmailAction(
        priority="high",
        category="billing",
        response_draft="We sincerely apologise for the double charge. Our billing team will process a refund within 24 hours.",
        requires_escalation=True,
    ))
    print(f"Reward: {result.reward}")
    print(f"Feedback: {result.observation.feedback}")
```

---

## OpenEnv Validation

```bash
pip install openenv-core
openenv validate
```

Expected output: `✅ openenv validate passed`

---

## License

MIT