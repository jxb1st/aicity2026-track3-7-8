#!/usr/bin/env python3
"""Fast vLLM inference with n-sampling for self-consistency / best-of-N (video VLMs).

Reads an infer manifest (ms-swift format rows {messages:[system,user "<video>\\n{q}"], videos:[path],
item_index, task_type} OR plain {item_index,task_type,video,question}). For each item generates N
samples in ONE batched vLLM pass via llm.chat with video_url. Writes jsonl:
  {item_index, task_type, video, responses: [text_1, ..., text_N]}

Run in cosmos_vllm env. REQUIRED env (see problem.md): PATH+=cosmos_vllm/bin,
VLLM_USE_FLASHINFER_SAMPLER=0, VLLM_USE_DEEP_GEMM=0, PYTHONPATH+=pylibs_vllm, FORCE_QWENVL_VIDEO_READER=decord.
Video budget (fps, max_pixels) matches training (~7.4k video tokens).
"""
import argparse
import json
import os

SYSTEM_DEFAULT = "You are an expert traffic-video analyst. Answer the question about the video precisely."
FPS = float(os.environ.get("FPS", 2))
MAX_PIXELS = int(os.environ.get("VIDEO_MAX_PIXELS_INFER", 282240))  # ~360 tokens/frame (matches train budget)
MEDIA_ROOT = os.environ.get("ALLOWED_MEDIA_ROOT",
                            os.path.abspath(os.environ.get("AICITY_DATA_ROOT", "./data")))


def load_rows(manifest):
    rows = []
    for l in open(manifest):
        if not l.strip():
            continue
        r = json.loads(l)
        if "messages" in r:
            sysm = next((m["content"] for m in r["messages"] if m["role"] == "system"), SYSTEM_DEFAULT)
            usr = next(m["content"] for m in r["messages"] if m["role"] == "user")
            q = usr.split("<video>\n", 1)[-1] if "<video>" in usr else usr
            rows.append({"item_index": r["item_index"], "task_type": r.get("task_type", ""),
                         "video": r["videos"][0], "question": q, "system": sysm})
        else:
            rows.append({"item_index": r["item_index"], "task_type": r.get("task_type", ""),
                         "video": r["video"], "question": r["question"], "system": r.get("system", SYSTEM_DEFAULT)})
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top_p", type=float, default=0.9)
    p.add_argument("--max_new_tokens", type=int, default=1024)
    p.add_argument("--max_model_len", type=int, default=16384)
    p.add_argument("--gpu_mem", type=float, default=0.9)
    args = p.parse_args()

    from vllm import LLM, SamplingParams
    llm = LLM(model=args.model, limit_mm_per_prompt={"video": 1}, max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_mem, tensor_parallel_size=1, trust_remote_code=True,
              allowed_local_media_path=MEDIA_ROOT,
              mm_processor_kwargs={"fps": FPS, "max_pixels": MAX_PIXELS})
    sp = SamplingParams(n=args.n, temperature=args.temperature, top_p=args.top_p,
                        max_tokens=args.max_new_tokens)

    rows = load_rows(args.manifest)
    convs = []
    for r in rows:
        convs.append([{"role": "system", "content": r["system"]},
                      {"role": "user", "content": [
                          {"type": "video_url", "video_url": {"url": "file://" + r["video"]}},
                          {"type": "text", "text": r["question"]}]}])
    print(f"vLLM generating: {len(rows)} items x n={args.n} (temp={args.temperature})", flush=True)
    outs = llm.chat(convs, sp)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        for r, o in zip(rows, outs):
            f.write(json.dumps({"item_index": r["item_index"], "task_type": r["task_type"],
                                "video": r["video"], "responses": [c.text for c in o.outputs]}) + "\n")
    print(f"wrote {args.out}: {len(rows)} items", flush=True)


if __name__ == "__main__":
    main()
