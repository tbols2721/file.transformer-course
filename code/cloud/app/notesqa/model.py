"""model.py -- one Amazon Bedrock Converse call with a timeout, retries and a fallback.

The order of defence, from cheapest to most drastic:

1. short socket waits, which do not impose a total deadline on a call;
2. a few retries with exponential backoff and jitter, only for errors that a
   retry can fix (throttling, timeouts, service errors), and an attempt starts
   only if its estimated duration still fits in the 25-second budget and in
   the function's remaining time;
3. a second model (the fallback), tried once;
4. a degraded answer made from the retrieved notes alone, marked as degraded.

The Bedrock client is passed in, so tests answer it with botocore's Stubber.
Importing this module has no side effects.
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field

RETRYABLE = frozenset({"ThrottlingException", "ModelTimeoutException", "ServiceUnavailableException",
                       "InternalServerException", "ModelNotReadyException"})
SYSTEM_PROMPT = ("Answer the question using only the notes provided. Name the note you used. "
                 "If the notes do not contain the answer, say that they do not.")


@dataclass
class ModelConfig:
    model_id: str
    fallback_model_id: str | None = None
    max_tokens: int = 300
    temperature: float = 0.0
    max_attempts: int = 3            # attempts on the primary model, the first one included
    base_delay_s: float = 0.2        # first backoff; doubles each retry
    max_delay_s: float = 2.0
    budget_s: float = 25.0           # scheduling target, not an enforced deadline
    attempt_limit_s: float = 22.0    # scheduling estimate: connect 2 + read 20; a call can exceed this
    min_time_left_ms: int = 3000     # desired reserve for logging and returning a response


@dataclass
class ModelResult:
    text: str
    model_id: str | None
    input_tokens: int = 0
    output_tokens: int = 0
    stop_reason: str = ""
    latency_ms: int = 0
    attempts: int = 0
    degraded: bool = False
    errors: list[str] = field(default_factory=list)   # error codes met on the way, in order

    def usage(self) -> dict:
        return {"input_tokens": self.input_tokens, "output_tokens": self.output_tokens}


def make_client(region: str = "us-east-1", connect_timeout: float = 2.0, read_timeout: float = 20.0):
    """A bedrock-runtime client whose own retries are OFF: this module does the retrying.

    Two retry layers multiply: 3 SDK attempts x 3 of ours = 9 calls. One layer is enough.
    """
    import boto3
    from botocore.config import Config
    return boto3.client("bedrock-runtime", region_name=region, config=Config(
        connect_timeout=connect_timeout, read_timeout=read_timeout,
        retries={"total_max_attempts": 1, "mode": "standard"}))


def build_request(model_id: str, question: str, passages: list[dict], cfg: ModelConfig) -> dict:
    """The keyword arguments for bedrock-runtime Converse."""
    notes = "\n\n".join(f"[note {i}: {p['title']}]\n{p['text']}" for i, p in enumerate(passages, start=1))
    user_text = f"Notes:\n{notes or '(no notes matched)'}\n\nQuestion: {question}"
    return {"modelId": model_id,
            "system": [{"text": SYSTEM_PROMPT}],
            "messages": [{"role": "user", "content": [{"text": user_text}]}],
            "inferenceConfig": {"maxTokens": cfg.max_tokens, "temperature": cfg.temperature}}


def backoff_delay(retry_number: int, cfg: ModelConfig, rng: random.Random) -> float:
    """Full jitter: a random time between 0 and min(max_delay, base * 2**(retry_number - 1))."""
    ceiling = min(cfg.max_delay_s, cfg.base_delay_s * 2 ** (retry_number - 1))
    return rng.uniform(0.0, ceiling)


def degraded_answer(passages: list[dict]) -> str:
    """What the service says when no model answered: the best matching note, quoted."""
    if not passages:
        return "The model is unavailable and no note matched your question. Try again later."
    best = passages[0]
    return f"The model is unavailable. The closest note is \"{best['title']}\": {best['text']}"


def fits(cfg: ModelConfig, spent_s: float, delay_s: float, time_left_ms: float) -> bool:
    """May an attempt start under the estimated budget and desired function reserve?

    This admission check cannot interrupt an SDK call that exceeds the estimate.
    """
    inside_budget = spent_s + delay_s + cfg.attempt_limit_s <= cfg.budget_s
    inside_function = time_left_ms - delay_s * 1000 >= cfg.attempt_limit_s * 1000 + cfg.min_time_left_ms
    return inside_budget and inside_function


def answer(client, question: str, passages: list[dict], cfg: ModelConfig, *, time_left_ms=lambda: 60_000,
           sleep=time.sleep, rng: random.Random | None = None, clock=time.monotonic) -> ModelResult:
    """Ask the primary model, then the fallback, then give a degraded answer. Never raises
    for a retryable model error; raises for errors a retry cannot fix (bad request, access denied)."""
    from botocore.exceptions import ClientError, ConnectTimeoutError, ReadTimeoutError
    rng = rng if rng is not None else random.Random()
    start = clock()
    errors: list[str] = []
    attempts = 0
    plan = [(cfg.model_id, cfg.max_attempts)]
    if cfg.fallback_model_id:
        plan.append((cfg.fallback_model_id, 1))
    for model_id, tries in plan:
        for attempt in range(1, tries + 1):
            delay = backoff_delay(attempt - 1, cfg, rng) if attempt > 1 else 0.0
            if not fits(cfg, clock() - start, delay, time_left_ms()):
                errors.append("OutOfTime")
                break
            if delay:
                sleep(delay)
            attempts += 1
            try:
                out = client.converse(**build_request(model_id, question, passages, cfg))
            except ClientError as err:
                code = err.response["Error"]["Code"]
                if code not in RETRYABLE:
                    raise
                errors.append(code)
                continue
            except (ReadTimeoutError, ConnectTimeoutError) as err:
                errors.append(type(err).__name__)
                continue
            text = "".join(block.get("text", "") for block in out["output"]["message"]["content"])
            usage = out.get("usage", {})
            return ModelResult(text=text, model_id=model_id, input_tokens=usage.get("inputTokens", 0),
                               output_tokens=usage.get("outputTokens", 0), stop_reason=out.get("stopReason", ""),
                               latency_ms=int((clock() - start) * 1000), attempts=attempts, errors=errors)
        if errors and errors[-1] == "OutOfTime":
            break
    return ModelResult(text=degraded_answer(passages), model_id=None, stop_reason="degraded",
                       latency_ms=int((clock() - start) * 1000), attempts=attempts, degraded=True, errors=errors)
