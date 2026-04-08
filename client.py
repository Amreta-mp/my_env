"""
client.py — HTTP/WebSocket client for the Email Triage environment.

Import this in your training loop or inference script:

    from client import EmailTriageEnv, EmailAction

    with EmailTriageEnv(base_url="https://YOUR_SPACE.hf.space").sync() as env:
        result = env.reset(task_id="easy")
        print(result.observation.subject)

        result = env.step(EmailAction(
            priority="low",
            category="spam",
            response_draft="This appears to be spam. No action required.",
            requires_escalation=False,
        ))
        print(result.reward)
"""

# Dual-import pattern
try:
    from .models import EmailAction, EmailObservation, EmailState
except ImportError:
    from models import EmailAction, EmailObservation, EmailState

try:
    from openenv.core import EnvClient, StepResult
except ImportError:
    # Minimal stub so the file is importable without openenv-core
    class StepResult:  # type: ignore[no-redef]
        def __init__(self, observation, reward, done):
            self.observation = observation
            self.reward = reward
            self.done = done

    class EnvClient:  # type: ignore[no-redef]
        def __init__(self, base_url: str):
            self.base_url = base_url

        def _step_payload(self, action):
            raise NotImplementedError

        def _parse_result(self, payload):
            raise NotImplementedError

        def _parse_state(self, payload):
            raise NotImplementedError

else:
    class EmailTriageEnv(EnvClient[EmailAction, EmailObservation, EmailState]):
        """
        Typed HTTP client for the Email Triage environment.

        Connects to the FastAPI server (local or HuggingFace Space) via
        WebSocket (default) or HTTP, depending on the openenv-core version.
        """

        def _step_payload(self, action: EmailAction) -> dict:
            """Serialize the agent's EmailAction into a JSON-serializable dict."""
            return {
                "priority": action.priority,
                "category": action.category,
                "response_draft": action.response_draft,
                "requires_escalation": action.requires_escalation,
            }

        def _parse_result(self, payload: dict) -> StepResult:
            """Deserialize the server's JSON response into typed Python objects."""
            raw_obs = payload.get("observation", payload)
            obs = EmailObservation(**raw_obs)
            return StepResult(
                observation=obs,
                reward=payload.get("reward", obs.last_reward),
                done=payload.get("done", obs.done),
            )

        def _parse_state(self, payload: dict) -> EmailState:
            return EmailState(**payload)