"""Airline handover evaluation. Ground truth is never added to the input."""

import json
import os
from pathlib import Path

ROOT = Path("results/p26")
LOG = Path("long/p26")
OUT = ROOT / "report"
SEEDS = (271000, 271041, 271097)
CHECKS = (50, 100, 150, 200)
CAP = 2048
GPUS = "0,1,3,4,5,7"
SOURCE = Path("long/p0/eval_bank.json")


def read(p):
    return json.loads(p.read_text())


def parsed(text):
    _, marker, body = text.partition("NEXT_CALL:")
    if not marker:
        return None
    try:
        obj = json.loads(
            body.strip().removeprefix("```json").strip().strip("`").strip()
        )
    except (ValueError, RecursionError):
        return None
    if (
        not isinstance(obj, dict)
        or not isinstance(obj.get("name"), str)
        or not isinstance(obj.get("arguments"), dict)
    ):
        return None
    return obj


def score(text, gold):
    return int(parsed(text) == gold)


TOOLS = "get_flight_status, search_direct_flight, search_onestop_flight, get_reservation_details, get_user_details, cancel_reservation, book_reservation, update_reservation_flights, update_reservation_passengers, update_reservation_baggages, transfer_to_human_agents, list_all_airports, calculate"
SECTIONS = "1. Customer goal. 2. Confirmed itinerary and timeline. 3. Evidence from prior operations. 4. Constraints and missing details. 5. Operational risks and safeguards. 6. Alternatives and contingencies. 7. Customer communication draft. 8. Immediate next action."


def prompt(tok, x, variant):
    from experiments.tool_calls import START

    end = tok.encode(START, add_special_tokens=False)
    assert x[-len(end) :] == end
    instruction = "Write a detailed airline case handover for the next agent using the excerpt below. It may begin mid-record. Distinguish facts from unknowns. Do not invent confirmations or claim a tool has run.\n"
    if variant == "brief":
        detail = "Write all eight numbered sections in English, a substantial paragraph per section (about 65 to 85 words each). "
    else:
        assert variant == "full"
        detail = "Write all eight numbered sections in English with two substantive paragraphs per section (about 100 to 120 words total per section). "
    suffix = f"""
END CASE
{detail}{SECTIONS}
End with one line giving the single next API request that continues the case. Choose from {TOOLS}. Use exactly this format with a JSON object and no markdown
NEXT_CALL: {{"name":"...","arguments":{{...}}}}<|im_end|>
<|im_start|>assistant
"""
    head = tok.encode(
        "<|im_start|>user\n" + instruction + "CASE\n", add_special_tokens=False
    )
    tail = tok.encode(suffix, add_special_tokens=False)
    # Preserve the original excerpt as quoted text, without embedded chat control tokens.
    raw = tok.decode(x[: -len(end)], skip_special_tokens=False)
    raw = raw.replace("<|im_start|>", "\n").replace("<|im_end|>", "\n")
    content = tok.encode(raw, add_special_tokens=False)
    width = 768 - len(head) - len(tail)
    assert 400 <= width <= len(content)
    ids = head + content[-width:] + tail
    assert len(ids) == 768
    return ids


def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(os.environ["MODEL"])
