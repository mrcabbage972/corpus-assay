"""Batch LLM calls through the Claude Code CLI (`claude -p`), with JSON results, retries and cost logs.

Used by paraphrase.py, verify.py and judge.py. No tools, no settings, no MCP servers, no
session persistence: each call is one model turn on the prompt given.
"""

from __future__ import annotations

import json
import re
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

_lock = threading.Lock()


def call(system: str, user: str, model: str, timeout: int = 600) -> tuple[Any, float]:
    """One model turn; returns (parsed JSON of the reply, cost in USD)."""
    cmd = [
        "claude",
        "-p",
        "--model",
        model,
        "--tools",
        "",
        "--setting-sources",
        "",
        "--strict-mcp-config",
        "--no-session-persistence",
        "--output-format",
        "json",
        "--system-prompt",
        system,
    ]
    p = subprocess.run(cmd, input=user, capture_output=True, text=True, timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError(f"claude exited {p.returncode}: {p.stderr[-500:]}")
    out = json.loads(p.stdout)
    if out.get("is_error"):
        raise RuntimeError(f"claude error: {str(out.get('result'))[:300]}")
    text = out["result"].strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1)
    elif not text.startswith("{") and "{" in text:
        # Prose before the JSON object: parse the outermost {...}.
        text = text[text.index("{") : text.rindex("}") + 1]
    return json.loads(text), float(out.get("total_cost_usd") or 0.0)


def run_batches(
    batches: list[Any],
    make_prompt: Callable[[Any], str],
    check: Callable[[Any, Any], list[dict]],
    system: str,
    model: str,
    out_path: Path,
    log_path: Path,
    workers: int = 6,
    retries: int = 3,
) -> float:
    """Run each batch, validate with `check(batch, reply) -> rows`, append rows to out_path."""
    total = 0.0

    def one(i: int, batch: Any) -> tuple[int, list[dict], float, str | None]:
        err = None
        cost = 0.0
        for attempt in range(retries):
            try:
                reply, c = call(system, make_prompt(batch), model)
                cost += c
                return i, check(batch, reply), cost, None
            except Exception as e:  # noqa: BLE001 - logged and retried
                err = f"attempt {attempt + 1}: {type(e).__name__}: {str(e)[:300]}"
                time.sleep(5 * (attempt + 1))
        return i, [], cost, err

    with (
        ThreadPoolExecutor(workers) as pool,
        out_path.open("a") as out,
        log_path.open("a") as log,
    ):
        futs = [pool.submit(one, i, b) for i, b in enumerate(batches)]
        for done, f in enumerate(as_completed(futs), 1):
            i, rows, cost, err = f.result()
            total += cost
            with _lock:
                for r in rows:
                    out.write(json.dumps(r) + "\n")
                out.flush()
                log.write(
                    json.dumps(
                        {
                            "batch": i,
                            "rows": len(rows),
                            "cost": cost,
                            "error": err,
                            "t": time.time(),
                        }
                    )
                    + "\n"
                )
                log.flush()
            if done % 10 == 0 or done == len(batches):
                print(f"{done}/{len(batches)} batches, ${total:.2f}", flush=True)
    return total
