#!/usr/bin/env python3
"""Task 90 comparison. Run under a GPU1 lease; retain raw timings, tokens and replies."""

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace


@contextmanager
def monitor(out, runner):
    with out.open("w") as log, subprocess.Popen(
        ["nvidia-smi", "-i", "1", "-lms", "500", "--format=csv,nounits",
         "--query-gpu=timestamp,memory.used,temperature.gpu,clocks.sm,utilization.gpu"],
        stdout=subprocess.PIPE, text=True,
    ) as sampler:
        overheat = []

        def sample():
            for line in sampler.stdout:
                log.write(line)
                log.flush()
                fields = line.split(",")
                if len(fields) < 3:
                    continue
                temp = fields[2].strip()
                if temp.isdecimal() and int(temp) >= 85:
                    overheat.append(temp)
                    runner.terminate()
                    return

        thread = threading.Thread(target=sample)
        thread.start()
        try:
            yield
        finally:
            sampler.terminate()
            thread.join()
            if overheat:
                raise RuntimeError(f"GPU1 hit {overheat[0]} C")


def measure(root: Path, out: Path, phase: str, port: int) -> None:
    sys.path.insert(0, str(root / "LLM"))
    import llmbench as lb
    import qualcheck as qc

    out.mkdir(parents=True, exist_ok=False)
    base = f"http://127.0.0.1:{port}"
    bin_dir = (root / "LLM/bins/p100k").resolve()
    model = root / "llama-cpp/models/inkling-2-mini/Inkling-2-Mini-Q2_K.gguf"
    timeout = 10200
    settings = {"reasoning_effort": "none"}
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
           "GGML_CUDA_P60_MOE_GEMM": "1", "LD_LIBRARY_PATH": str(bin_dir)}
    command = [str(bin_dir / "llama-server"), "--host", "127.0.0.1", "--port", str(port),
               "-m", str(model), "--alias", "inkling2mini", "-ngl", "999", "--device", "CUDA0",
               "-fa", "on", "-c", "262144", "-ctk", "q4_0", "-ctv", "q4_0", "-ub", "32",
               "--parallel", "1", "--jinja"]

    def record(label, result):
        (out / f"{label}.json").write_text(json.dumps(result, indent=1) + "\n")
        print(label, result.get("timings", {k: v for k, v in result.items() if k != "items"}), flush=True)

    def post(endpoint, request):
        return lb.http_json(f"{base}/{endpoint}", request, timeout)

    def complete(label, prompt, n, *, cached=False, forced=False):
        result = post("completion", {"prompt": prompt, "n_predict": n, "temperature": 0,
                                    "top_k": 1, "seed": 42, "cache_prompt": cached,
                                    "ignore_eos": forced, "return_tokens": True, "n_probs": 5})
        record(label, result)
        return result

    def render(prompt):
        text = post("apply-template", {"messages": [{"role": "user", "content": prompt}],
                                      "chat_template_kwargs": settings})["prompt"]
        return post("tokenize", {"content": text, "add_special": True, "parse_special": True})["tokens"]

    lb.check_idle([1], False)
    if lb.cool([1], 60) >= 600 and lb.gpu_temps([1])[1] > 60:
        raise RuntimeError("GPU1 did not cool to 60 C")
    print(command, flush=True)
    with (out / "server.log").open("w") as log:
        server = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            with monitor(out / "gpu.csv", server):
                if not lb.wait_ready(port, server, 180):
                    raise RuntimeError(f"server did not become ready; see {log.name}")
                corpus = (root / "LLM/corpus/code-context.txt").read_text(errors="replace")
                if phase == "fresh":
                    complete("warmup", render("Count up from one."), 8, forced=True)
                    fixture = {name: render(lb.PROMPTS[name]) for name in ("code", "prose")}
                    fixture["pp512"] = post("tokenize", {"content": corpus[:8192]})["tokens"][:512]
                    record("fixture", {"prompt_tokens": {n: len(ids) for n, ids in fixture.items()}})
                    (out / "tokens.json").write_text(json.dumps(fixture) + "\n")
                    for rep in range(3):
                        for name in ("code", "prose", "pp512"):
                            complete(f"{name}-{rep}", fixture[name], 1 if name == "pp512" else 128, forced=True)
                else:
                    depth = 200000
                    ctx = qc.needle_context(base, corpus, depth, timeout)
                    text = post("apply-template", {
                        "messages": [{"role": "user", "content": ctx + "\n\n" + qc.NEEDLE_QUESTION}],
                    })["prompt"]
                    ids = post("tokenize", {"content": text, "add_special": True, "parse_special": True})["tokens"]
                    if not depth <= len(ids) <= depth + 1024:
                        raise RuntimeError(f"expected approximately {depth} prompt tokens, got {len(ids)}")
                    prefix, suffix = ids[:-512], ids[-512:]
                    (out / "tokens.json").write_text(json.dumps({"prefix": prefix, "suffix": suffix}) + "\n")
                    complete("initial-200k", prefix, 1, cached=True, forced=True)
                    result = complete("pp512-and-needle", ids, 2048, cached=True)
                    answer = final_text(result["tokens"], post)
                    record("needle-score", {
                        "passed": [bool(re.search(p, answer, re.IGNORECASE)) for _, _, p in qc.NEEDLES],
                        "reply": answer,
                    })
                if phase == "fresh":
                    common = {"template_kwargs": json.dumps(settings), "timeout": timeout,
                              "needle_file": str(root / "LLM/corpus/code-context.txt"), "needle_tokens": 4096}
                    # Inkling's template is effort-controlled rather than a hard thinking switch. Leave room
                    # for reasoning even at its default effort; preserve qualcheck's scorers unchanged.
                    args = SimpleNamespace(**common, think=True)
                    record("quality", qc.run_suites(base, "inkling2mini", ["facts", "math", "code", "coherence",
                                                                          "needle"], args, "llama.cpp"))
        finally:
            lb.stop_server(server)


def final_text(ids, post):
    if 200004 in ids:
        ids = ids[ids.index(200004) + 1:]
    elif 200008 in ids:
        return ""
    end = min((ids.index(t) for t in (200006, 200010) if t in ids), default=len(ids))
    return post("detokenize", {"tokens": ids[:end]})["content"]


def measure_strata(args):
    root, out = args.root.resolve(), args.out
    sys.path.insert(0, str(root / "LLM"))
    import llmbench as lb
    import qualcheck as qc

    out.mkdir(parents=True, exist_ok=False)
    timeout = 10200
    base = f"http://127.0.0.1:{args.port}"
    target = Path(__file__).resolve().parent.parent / "build-sm60" / "strata-inkling"
    command = [str(target), str(args.pack), "--context", str(args.context), "--chunk", str(args.chunk)]
    if args.host_embedding:
        command.append("--host-embedding")
    if args.compact_dense:
        command.append("--compact-dense")
    bin_dir = (root / "LLM/bins/p100k").resolve()
    model = root / "llama-cpp/models/inkling-2-mini/Inkling-2-Mini-Q2_K.gguf"
    # This process only renders or tokenizes. No generation is sent to it, and no GPU is visible.
    tokenizer_cmd = [str(bin_dir / "llama-server"), "--host", "127.0.0.1", "--port", str(args.port),
                     "-m", str(model), "--device", "none", "-ngl", "0", "--no-warmup",
                     "-c", "512", "-fa", "off", "--parallel", "1", "--jinja"]

    def record(label, result):
        (out / f"{label}.json").write_text(json.dumps(result, indent=1) + "\n")
        print(label, result.get("timings", {k: v for k, v in result.items() if k not in ("items", "top", "tokens")}),
              flush=True)

    def post(endpoint, request):
        return lb.http_json(f"{base}/{endpoint}", request, timeout)

    def render(prompt, kwargs):
        text = post("apply-template", {"messages": [{"role": "user", "content": prompt}],
                                      "chat_template_kwargs": kwargs or {}})["prompt"]
        return post("tokenize", {"content": text, "add_special": True, "parse_special": True})["tokens"]

    def request(line):
        engine.stdin.write(line + "\n")
        engine.stdin.flush()
        response = engine.stdout.readline()
        if not response:
            raise RuntimeError(f"Inkling stopped; see {engine_log.name}")
        return json.loads(response)

    def reset():
        if request("reset") != {"reset": True}:
            raise RuntimeError("state did not reset")

    def generate(ids, n, forced=False):
        r = request(f"generate {n} {int(forced)} " + " ".join(map(str, ids)))
        r["tokens"] = [row[0][0] for row in r["top"]]
        r["timings"] = {
            "prompt_n": r["prompt_n"], "prompt_ms": r["prompt_ms"],
            "prompt_per_second": 1000 * r["prompt_n"] / r["prompt_ms"],
            "predicted_n": r["predicted_n"], "predicted_ms": r["predicted_ms"],
            "predicted_per_second": (
                1000 * (r["predicted_n"] - 1) / r["predicted_ms"] if r["predicted_n"] > 1 else 0
            ),
        }
        return r

    def strata_chat(base_url, model_id, prompt, n, kwargs, request_timeout):
        reset()
        result = generate(render(prompt, kwargs), n)
        return final_text(result["tokens"], post), result["timings"]

    def fresh(fixture):
        generate(render("Count up from one.", {"reasoning_effort": "none"}), 8, True)
        for rep in range(3):
            for name in ("code", "prose", "pp512"):
                reset()
                record(f"{name}-{rep}", generate(fixture[name], 1 if name == "pp512" else 128, True))
        if args.phase == "speed":
            return
        for name in ("code", "prose"):
            reset()
            reference = json.loads((args.baseline / f"{name}-0.json").read_text())["tokens"]
            peer = json.loads((out / f"{name}-0.json").read_text())["tokens"]
            prefix = next((i for i, (a, b) in enumerate(zip(reference, peer)) if a != b), len(reference))
            first = generate(fixture[name], 1)["tokens"][0]
            predicted = [first] + [generate([tid], 1)["tokens"][0] for tid in reference[:-1]]
            record(f"{name}-agreement", {"greedy_prefix": prefix, "paired_tokens": len(reference),
                   "teacher_forced_top1": sum(a == b for a, b in zip(reference, predicted)),
                   "baseline_tokens": reference, "strata_teacher_forced_tokens": predicted})
        qc.chat = strata_chat
        config = SimpleNamespace(think=True, timeout=timeout, needle_tokens=4096,
                                 needle_file=str(root / "LLM/corpus/code-context.txt"))
        record("quality", qc.run_suites(base, None, ["facts", "math", "code", "coherence", "needle"],
                                        config, "Strata"))

    def depth(fixture):
        if fixture is None:
            corpus = (root / "LLM/corpus/code-context.txt").read_text(errors="replace")
            body = qc.needle_context(base, corpus, args.depth_tokens, timeout)
            ids = render(body + "\n\n" + qc.NEEDLE_QUESTION, None)
            if not args.depth_tokens <= len(ids) <= args.depth_tokens + 1024:
                raise RuntimeError(f"expected ~{args.depth_tokens}, got {len(ids)} tokens")
            fixture = {"prefix": ids[:-512], "suffix": ids[-512:]}
        (out / "tokens.json").write_text(json.dumps(fixture) + "\n")
        prefix = fixture["prefix"]
        start, stop = 0, len(prefix) if args.prefix_stop is None else args.prefix_stop
        if args.resume_from:
            receipt = json.loads((args.resume_from / "checkpoint.json").read_text())
            start = request("restore " + json.dumps(receipt["path"], ensure_ascii=False))["position"]
            if start != receipt["position"]:
                raise RuntimeError("checkpoint position does not match its receipt")
        if not start < stop <= len(prefix) or (stop != len(prefix) and stop % args.chunk):
            raise ValueError("prefix stop must advance to a chunk boundary or the end of the prefix")
        record("initial-depth", generate(prefix[start:stop], 1))
        if args.checkpoint:
            dst = args.checkpoint.resolve()
            if dst.exists():
                raise FileExistsError(dst)
            partial = dst.with_name(dst.name + ".part")
            with partial.open("xb"):
                pass
            try:
                receipt = request("save " + json.dumps(str(partial), ensure_ascii=False))
                if receipt != {"position": stop}:
                    raise RuntimeError("unexpected checkpoint position")
                partial.replace(dst)
                record("checkpoint", {**receipt, "path": str(dst)})
            finally:
                partial.unlink(missing_ok=True)
        if stop < len(prefix):
            return
        r = generate(fixture["suffix"], 2048)
        record("pp512-and-needle", r)
        answer = final_text(r["tokens"], post)
        record("needle-score", {
            "passed": [bool(re.search(p, answer, re.IGNORECASE)) for _, _, p in qc.NEEDLES],
            "reply": answer,
        })

    fixtures = args.resume_from or args.baseline
    fixture = json.loads((fixtures / "tokens.json").read_text()) if fixtures else None
    lb.check_idle([1], False)
    lb.cool([1], 60)
    if lb.gpu_temps([1])[1] > 60:
        raise RuntimeError("GPU1 did not cool to 60 C")
    print(command, flush=True)
    with ((out / "engine.log").open("w") as engine_log, (out / "tokenizer.log").open("w") as tokenizer_log):
        tokenizer = subprocess.Popen(tokenizer_cmd, stdout=tokenizer_log, stderr=subprocess.STDOUT,
                                     env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "LD_LIBRARY_PATH": str(bin_dir)})
        try:
            if not lb.wait_ready(args.port, tokenizer, 180):
                raise RuntimeError(f"tokenizer did not become ready; see {tokenizer_log.name}")
            engine = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=engine_log,
                                      text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": "1",
                                                      "CUDA_DEVICE_ORDER": "PCI_BUS_ID"})
            try:
                with monitor(out / "gpu.csv", engine):
                    response = engine.stdout.readline()
                    if not response:
                        raise RuntimeError(f"Inkling failed to load; see {engine_log.name}")
                    record("load", json.loads(response))
                    if args.phase in ("speed", "fresh"):
                        fresh(fixture)
                    elif args.phase == "depth":
                        depth(fixture)
            finally:
                lb.stop_server(engine)
        finally:
            lb.stop_server(tokenizer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase", choices=("speed", "fresh", "depth", "capacity"), required=True)
    parser.add_argument("--port", type=int, default=18190)
    parser.add_argument("--pack", type=Path, help="measure Strata instead of llama.cpp")
    parser.add_argument("--baseline", type=Path, help="baseline token fixtures for the matched arm")
    parser.add_argument("--context", type=int, default=262144, help="Strata context allocation")
    parser.add_argument("--chunk", type=int, default=32, help="Strata prompt microbatch")
    parser.add_argument("--host-embedding", action="store_true", help="keep Q8_0 embeddings in host memory")
    parser.add_argument("--compact-dense", action="store_true", help="keep dense Q8_0 weights packed on the GPU")
    parser.add_argument("--depth-tokens", type=int, help="set a new depth when there is no baseline")
    parser.add_argument("--prefix-stop", type=int, help="stop a depth arm here and persist its cache")
    parser.add_argument("--checkpoint", type=Path, help="save the prefix cache at this unused path")
    parser.add_argument("--resume-from", type=Path, help="resume a depth arm from this earlier output directory")
    args = parser.parse_args()
    start = time.monotonic()
    if (args.prefix_stop is not None or args.checkpoint or args.resume_from) and (
        not args.pack or args.phase != "depth" or (args.prefix_stop is not None and not args.checkpoint)
    ):
        parser.error("checkpoint options require a Strata depth arm; --prefix-stop requires --checkpoint")
    if args.pack:
        if args.phase in ("speed", "fresh") and not args.baseline:
            parser.error("fresh and speed Strata arms require --baseline")
        if args.phase == "depth" and not (args.baseline or args.depth_tokens or args.resume_from):
            parser.error("depth Strata arm requires --baseline, --depth-tokens or --resume-from")
        measure_strata(args)
    elif args.phase in ("speed", "capacity"):
        parser.error(f"{args.phase} requires --pack")
    else:
        measure(args.root.resolve(), args.out, args.phase, args.port)
    print(f"wall {time.monotonic() - start:.1f} s", flush=True)
