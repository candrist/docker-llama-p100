#!/usr/bin/env python3
"""Concurrent streaming benchmark; standard library only."""

import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import threading
import time
import urllib.request


def run_request(base_url, model, prompt, output_tokens, timeout, barrier, api_key):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": output_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers=headers,
    )
    barrier.wait()
    started = time.perf_counter()
    first = None
    usage = None
    finish_reason = None
    timings = None
    text = []
    done = False
    with urllib.request.urlopen(request, timeout=timeout) as response:
        for raw in response:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                done = True
                break
            event = json.loads(data)
            if event.get("error"):
                raise RuntimeError(f"Server error: {event['error']}")
            if event.get("usage"):
                usage = event["usage"]
            if event.get("timings"):
                timings = event["timings"]
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                content = delta.get("content") or ""
                reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if content or reasoning:
                    if first is None:
                        first = time.perf_counter()
                    text.append(content)
                if choice.get("finish_reason") is not None:
                    finish_reason = choice["finish_reason"]
    ended = time.perf_counter()
    if not done or first is None or usage is None or finish_reason is None:
        raise RuntimeError("Incomplete stream, missing tokens, finish reason or token usage")
    tokens = usage["completion_tokens"]
    if tokens <= 0:
        raise RuntimeError("Server reported zero completion tokens")
    return {
        "ttft_seconds": first - started,
        "latency_seconds": ended - started,
        "completion_tokens": tokens,
        "prompt_tokens": usage["prompt_tokens"],
        "decode_tokens_per_second": max(tokens - 1, 0) / max(ended - first, 1e-9),
        "finish_reason": finish_reason,
        "response_text": "".join(text),
        "server_timings": timings,
    }


def run_round(args, prompts):
    barrier = threading.Barrier(len(prompts))
    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(prompts)) as pool:
        futures = [
            pool.submit(run_request, args.base_url, args.model, prompt,
                        args.output_tokens, args.timeout, barrier, args.api_key)
            for prompt in prompts
        ]
        results = [future.result() for future in futures]
    wall = time.perf_counter() - started
    return {
        "concurrency": len(prompts),
        "wall_seconds": wall,
        "aggregate_completion_tokens_per_second": sum(
            result["completion_tokens"] for result in results
        ) / wall,
        "requests": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", default="qwen4")
    parser.add_argument("--concurrency", type=int, choices=[1, 4, 6], default=4)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--output-tokens", type=int, default=256)
    parser.add_argument("--timeout", type=float, default=3600)
    parser.add_argument("--prompt-file", action="append", type=Path,
                        help="One file reused by all requests, or one file per request")
    parser.add_argument("--label", required=True, help="Quant, flags, source and cold/warm conditions")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expect-text", help="Fail if any answer lacks this exact text")
    args = parser.parse_args()
    args.api_key = os.environ.get("OPENAI_API_KEY", "")
    if args.rounds <= 0 or args.output_tokens <= 0 or args.timeout <= 0:
        parser.error("rounds, output-tokens and timeout must be positive")
    files = args.prompt_file or []
    if len(files) not in (0, 1, args.concurrency):
        parser.error("provide one prompt file or one per concurrent request")
    prompts = [path.read_text() for path in files] or [
        "Write a detailed explanation of a reliable Python task queue, with examples."
    ]
    if any(not prompt.strip() for prompt in prompts):
        parser.error("prompt files must not be empty")
    if len(prompts) == 1:
        prompts *= args.concurrency
    report = {
        "label": args.label,
        "base_url": args.base_url,
        "requested_output_tokens": args.output_tokens,
        "rounds": [run_round(args, prompts) for _ in range(args.rounds)],
    }
    if args.expect_text and any(
        args.expect_text not in result["response_text"]
        for round_result in report["rounds"] for result in round_result["requests"]
    ):
        raise RuntimeError("An answer did not contain --expect-text")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
