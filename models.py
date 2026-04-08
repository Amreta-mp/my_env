"""
models.py — Typed contracts for the Email Triage environment.

Action  : what the agent sends (classification + response draft)
Observation : what the agent receives (email + feedback)
State   : episode metadata
"""

from typing import Optional, List
from pydantic import BaseModel, Field


# ── OpenEnv base classes (dual-import for in-repo and Docker) ──────────────
try:
    from openenv.core.env_server import Action, Observation, State
except ImportError:
    # Fallback: simple base classes when openenv-core is not installed
    class Action(BaseModel):
        pass

    class Observation(BaseModel):
        pass

    class State(BaseModel):
        pass


# ─────────────────────────────────────────────────────────────────────────────
# ACTION  — what the AI agent sends each step
# ─────────────────────────────────────────────────────────────────────────────
class EmailAction(Action):
    """The agent's triage decision for the current email."""

    priority: str = Field(
        ...,
        description="Urgency level: 'high', 'medium', or 'low'",
    )
    category: str = Field(
        ...,
        description=(
            "Email category: 'billing', 'technical_support', 'sales_inquiry', "
            "'complaint', 'general_inquiry', or 'spam'"
        ),
    )
    response_draft: str = Field(
        ...,
        description="A short professional reply to the email (1–4 sentences).",
    )
    requires_escalation: bool = Field(
        default=False,
        description="True if this email needs a human supervisor.",
    )


# ─────────────────────────────────────────────────────────────────────────────
# OBSERVATION  — what the environment sends back
# ─────────────────────────────────────────────────────────────────────────────
class EmailObservation(Observation):
    """What the agent sees at each step."""

    # The email to triage
    email_id: str = Field(..., description="Unique identifier for this email")
    sender: str = Field(..., description="Sender's email address")
    subject: str = Field(..., description="Email subject line")
    body: str = Field(..., description="Full email body text")
    received_at: str = Field(..., description="ISO timestamp the email arrived")

    # Context
    task_id: str = Field(..., description="Task difficulty: 'easy', 'medium', or 'hard'")
    task_description: str = Field(..., description="Human-readable task objective")
    attempt_number: int = Field(default=0, description="Current attempt (0 = just reset)")
    max_attempts: int = Field(default=3, description="Maximum attempts allowed per email")

    # Feedback from last step (empty on first observation)
    feedback: str = Field(default="", description="Grader feedback from last submission")
    last_reward: float = Field(default=0.0, description="Reward earned on the last step")
    hint: str = Field(
        default="",
        description="Hint shown after 1 failed attempt to help the agent improve",
    )

    # Episode status
    is_correct: bool = Field(default=False, description="True if triage was fully correct")
    done: bool = Field(default=False, description="True if episode is finished")
    score_so_far: float = Field(default=0.0, description="Cumulative score this episode (0–1)")


# ─────────────────────────────────────────────────────────────────────────────
# STATE  — episode metadata
# ─────────────────────────────────────────────────────────────────────────────
class EmailState(State):
    """Metadata about the running episode."""

    episode_id: str = Field(default="", description="UUID of this episode")
    step_count: int = Field(default=0, description="Steps taken so far")
    task_id: str = Field(default="easy", description="Current task difficulty")
    emails_triaged: int = Field(default=0, description="How many emails handled this episode")
    total_reward: float = Field(default=0.0, description="Cumulative reward this episode")
    max_steps: int = Field(default=3, description="Max steps per episode")