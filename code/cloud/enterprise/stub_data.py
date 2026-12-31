"""stub_data.py -- Converse responses shaped exactly as the API reference documents.

``botocore.stub.Stubber`` checks every stubbed response against the
bedrock-runtime service model shipped with botocore, so a misspelled field or
a wrong type fails loudly. The token counts and texts are invented for the
lesson; they are not output from a real model.

Importing this module has no side effects.
"""
from __future__ import annotations

# The model ID string used with the stubs. A stub accepts any string, so this
# proves nothing about availability; list real IDs with ListInferenceProfiles.
STUB_MODEL_ID = "us.anthropic.claude-haiku-4-5-20251001-v1:0"


def text_response(text: str, input_tokens: int, output_tokens: int,
                  stop_reason: str = "end_turn", latency_ms: int = 412) -> dict:
    return {
        "output": {"message": {"role": "assistant", "content": [{"text": text}]}},
        "stopReason": stop_reason,
        "usage": {"inputTokens": input_tokens, "outputTokens": output_tokens,
                  "totalTokens": input_tokens + output_tokens},
        "metrics": {"latencyMs": latency_ms},
    }


def tool_use_response(tool_use_id: str, name: str, tool_input: dict,
                      input_tokens: int, output_tokens: int, preface: str = "") -> dict:
    content = []
    if preface:
        content.append({"text": preface})
    content.append({"toolUse": {"toolUseId": tool_use_id, "name": name, "input": tool_input}})
    return {
        "output": {"message": {"role": "assistant", "content": content}},
        "stopReason": "tool_use",
        "usage": {"inputTokens": input_tokens, "outputTokens": output_tokens,
                  "totalTokens": input_tokens + output_tokens},
        "metrics": {"latencyMs": 388},
    }


def stream_events(text_parts: list[str], input_tokens: int, output_tokens: int) -> list[dict]:
    """ConverseStream events in documented order, as plain dicts."""
    events = [{"messageStart": {"role": "assistant"}},
              {"contentBlockStart": {"start": {}, "contentBlockIndex": 0}}]  # text blocks may omit start
    events += [{"contentBlockDelta": {"delta": {"text": p}, "contentBlockIndex": 0}} for p in text_parts]
    events += [{"contentBlockStop": {"contentBlockIndex": 0}},
               {"messageStop": {"stopReason": "end_turn"}},
               {"metadata": {"usage": {"inputTokens": input_tokens, "outputTokens": output_tokens,
                                       "totalTokens": input_tokens + output_tokens},
                             "metrics": {"latencyMs": 530}}}]
    return events
