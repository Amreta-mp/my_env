"""
inference.py — Baseline inference script for the Email Triage environment.

MANDATORY FORMAT:
  - Reads credentials from environment variables: API_BASE_URL, MODEL_NAME, HF_TOKEN
  - Uses OpenAI client for all LLM calls
  - Emits structured stdout logs: [START], [STEP], [END]
  - Must be placed in the ROOT directory of the project
  - Runtime must complete in < 20 minutes

Usage:
    export API_BASE_URL="https://api.openai.com/v1"
    export MODEL_NAME="gpt-4o-mini"
    export HF_TOKEN="sk-..."
    export HF_SPACE_URL="https://YOUR_USERNAME-email-triage-env.hf.space"
    python inference.py
"""

import asyncio
import json
import os
import sys
from typing import List, Optional

from openai import OpenAI

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION  — all from environment variables (mandatory per spec)
# ─────────────────────────────────────────────────────────────────────────────
API_BASE_URL = os.environ.get("API_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME   = os.environ.get("MODEL_NAME", "gpt-4o-mini")
API_KEY      = os.environ.get("HF_TOKEN", "your-api-key-here")
HF_SPACE_URL = os.environ.get(
    "HF_SPACE_URL", "https://YOUR_USERNAME-email-triage-env.hf.space"
)

BENCHMARK       = "email-triage-env"
MAX_STEPS       = 3        # max attempts per episode
MAX_TOTAL_REWARD = 1.0     # maximum possible reward per episode
SUCCESS_SCORE_THRESHOLD = 0.5

TASK_IDS = ["easy", "medium", "hard"]


# ─────────────────────────────────────────────────────────────────────────────
# MANDATORY LOG FUNCTIONS  — exact format required by the judge's evaluator
# ─────────────────────────────────────────────────────────────────────────────

def log_start(task: str, env: str, model: str) -> None:
    """Emit [START] log. Field names and order are mandatory."""
    print(
        json.dumps({"type": "START", "task": task, "env": env, "model": model}),
        flush=True,
    )


def log_step(
    step: int,
    action: str,
    reward: float,
    done: bool,
    error: Optional[str] = None,
) -> None:
    """Emit [STEP] log. Field names and order are mandatory."""
    print(
        json.dumps(
            {
                "type": "STEP",
                "step": step,
                "action": action,
                "reward": reward,
                "done": done,
                "error": error,
            }
        ),
        flush=True,
    )


def log_end(
    success: bool, steps: int, score: float, rewards: List[float]
) -> None:
    """Emit [END] log. Field names and order are mandatory."""
    print(
        json.dumps(
            {
                "type": "END",
                "success": success,
                "steps": steps,
                "score": score,
                "rewards": rewards,
            }
        ),
        flush=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# LLM AGENT LOGIC
# ─────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert email triage specialist. Your job is to:
1. Assign a PRIORITY to each email: exactly one of "high", "medium", "low"
2. Assign a CATEGORY: exactly one of "billing", "technical_support", "sales_inquiry", "complaint", "general_inquiry", "spam"
3. Decide REQUIRES_ESCALATION: true or false
4. Write a short RESPONSE_DRAFT (1–4 professional sentences)

You MUST reply with valid JSON only. No markdown, no explanation outside the JSON.
JSON format:
{
  "priority": "<high|medium|low>",
  "category": "<category>",
  "requires_escalation": <true|false>,
  "response_draft": "<your draft response>"
}"""


def get_model_action(
    client: OpenAI,
    observation_text: str,
    history: List[str],
    hint: str = "",
) -> dict:
    """
    Ask the LLM to triage the email. Returns a dict with the action fields.
    Falls back to a safe default if the model fails or returns invalid JSON.
    """
    history_context = "\n".join(history[-2:]) if history else "No previous attempts."

    hint_section = f"\nHINT: {hint}" if hint else ""

    user_message = f"""Triage the following email.

{observation_text}

Previous attempts this episode:
{history_context}
{hint_section}

Reply with ONLY valid JSON. No markdown fences."""

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            max_tokens=400,
            temperature=0.1,
        )
        raw = response.choices[0].message.content.strip()

        # Strip markdown fences if the model added them anyway
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]

        return json.loads(raw)

    except json.JSONDecodeError as e:
        print(f"[DEBUG] JSON parse error: {e} | raw: {raw[:200]}", flush=True)
    except Exception as e:
        print(f"[DEBUG] Model request failed: {e}", flush=True)

    # Safe fallback — avoids crashing the episode
    return {
        "priority": "medium",
        "category": "general_inquiry",
        "requires_escalation": False,
        "response_draft": "Thank you for reaching out. We have received your email and will respond shortly.",
    }


def build_observation_text(obs) -> str:
    """Format the observation into a readable string for the LLM prompt."""
    return (
        f"TASK: {obs.task_description}\n\n"
        f"EMAIL:\n"
        f"  From:    {obs.sender}\n"
        f"  Subject: {obs.subject}\n"
        f"  Date:    {obs.received_at}\n\n"
        f"  Body:\n{obs.body}\n\n"
        f"FEEDBACK FROM LAST ATTEMPT: {obs.feedback}\n"
        f"ATTEMPTS LEFT: {obs.max_attempts - obs.attempt_number}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# EPISODE RUNNER
# ─────────────────────────────────────────────────────────────────────────────

async def run_episode(task_id: str) -> float:
    """
    Run one complete episode for a given task difficulty.
    Returns the final normalised score (0.0–1.0).
    """
    from client import EmailTriageEnv
    from models import EmailAction

    task_name = f"email-triage-{task_id}"
    client_llm = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)

    history: List[str] = []
    rewards: List[float] = []
    steps_taken = 0
    score = 0.0
    success = False

    log_start(task=task_name, env=BENCHMARK, model=MODEL_NAME)

    try:
        async with EmailTriageEnv(base_url=HF_SPACE_URL) as env:

            # ── reset ─────────────────────────────────────────────────────────
            result = await env.reset(task_id=task_id)
            obs = result.observation

            for step in range(1, MAX_STEPS + 1):
                if result.done:
                    break

                # Build prompt text from current observation
                obs_text = build_observation_text(obs)

                # Ask the model what to do
                action_dict = get_model_action(
                    client_llm, obs_text, history, hint=obs.hint
                )

                # Validate / coerce action fields
                priority   = str(action_dict.get("priority", "medium")).lower()
                category   = str(action_dict.get("category", "general_inquiry")).lower()
                escalation = bool(action_dict.get("requires_escalation", False))
                draft      = str(action_dict.get("response_draft", "Thank you for contacting us."))

                # Clamp to valid values
                if priority not in ("high", "medium", "low"):
                    priority = "medium"
                valid_cats = {
                    "billing", "technical_support", "sales_inquiry",
                    "complaint", "general_inquiry", "spam"
                }
                if category not in valid_cats:
                    category = "general_inquiry"

                action = EmailAction(
                    priority=priority,
                    category=category,
                    response_draft=draft,
                    requires_escalation=escalation,
                )

                # Summarised action string for logging (keep short)
                action_summary = (
                    f"priority={priority} category={category} "
                    f"escalate={escalation} response='{draft[:60]}...'"
                )

                # ── step ──────────────────────────────────────────────────────
                result = await env.step(action)
                obs = result.observation

                reward = float(result.reward or obs.last_reward or 0.0)
                done   = bool(result.done or obs.done)
                error  = None

                rewards.append(reward)
                steps_taken = step

                history.append(
                    f"Step {step}: {action_summary} → reward {reward:+.2f} | "
                    f"feedback: {obs.feedback[:80]}"
                )

                log_step(
                    step=step,
                    action=action_summary,
                    reward=reward,
                    done=done,
                    error=error,
                )

                if done:
                    break

        # Normalise score to [0, 1]
        score = sum(rewards) / MAX_TOTAL_REWARD if MAX_TOTAL_REWARD > 0 else 0.0
        score = min(max(score, 0.0), 1.0)
        success = score >= SUCCESS_SCORE_THRESHOLD

    except Exception as exc:
        print(f"[DEBUG] Episode error for task '{task_id}': {exc}", flush=True)
        score = 0.0
        success = False

    finally:
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)

    return score


# ─────────────────────────────────────────────────────────────────────────────
# MAIN — runs all 3 tasks
# ─────────────────────────────────────────────────────────────────────────────

async def main() -> None:
    """Run the baseline agent against all three task difficulties."""
    all_scores = {}

    for task_id in TASK_IDS:
        print(f"\n{'='*60}", flush=True)
        print(f"  Running task: {task_id.upper()}", flush=True)
        print(f"{'='*60}", flush=True)
        score = await run_episode(task_id)
        all_scores[task_id] = score
        print(f"\n  ✓ Task '{task_id}' completed. Score: {score:.4f}", flush=True)

    # Final summary
    print("\n" + "="*60, flush=True)
    print("  BASELINE RESULTS SUMMARY", flush=True)
    print("="*60, flush=True)
    for tid, s in all_scores.items():
        bar = "█" * int(s * 20)
        print(f"  {tid:8s}: [{bar:<20}] {s:.4f}", flush=True)
    avg = sum(all_scores.values()) / len(all_scores)
    print(f"\n  Average score: {avg:.4f}", flush=True)
    print("="*60, flush=True)


if __name__ == "__main__":
    asyncio.run(main())