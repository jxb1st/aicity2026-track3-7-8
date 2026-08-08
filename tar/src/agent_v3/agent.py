"""V3 main entry: ReAct agent loop + final synthesis for one item.

Public:
    result = run_one_v3(item, video_path, ctx)

where `result` is a dict matching the per-item output schema documented in
docs/superpowers/specs/2026-06-02-v3-react-design.md (superset of V2).
"""
from __future__ import annotations
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from google import genai
from google.genai import types

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from aicity_io import parse_output  # noqa: E402
from agent.config import require_gemini_key  # noqa: E402

from agent_v3.chat import AgentChat
from agent_v3.config import V3CFG
from agent_v3.cost_meter import CostMeter
from agent_v3.synthesizer import synthesize
from agent_v3.tools import ALL_DECLARATIONS, TOOL_REGISTRY
from agent_v3.tools.base import CollectedFrame, ToolContext


_AGENT_SYSTEM_PROMPT = (
    "You are a video reasoning agent investigating a question about a "
    "traffic / dashcam / CCTV video. You have access to tools that let "
    "you look at frames, sub-clips, OCR a single frame, and detect objects. "
    "Your job: gather just enough evidence to answer the question with high "
    "confidence, then call final_handoff with your hypothesis + evidence "
    "summary + uncertainty notes. A separate synthesizer will produce the "
    "final answer; you do NOT need to produce the final answer yourself.\n\n"
    "Workflow:\n"
    "  1. The initial message attaches 16 uniformly-sampled frames spanning "
    "the whole video — read these first to build a coarse mental model.\n"
    "  2. Decide what specific evidence you still need. Call ONE tool per "
    "turn (the framework forces this). Examples:\n"
    "     - read_frames(t-2, t+2, 8)  to zoom in around a suspected event\n"
    "     - read_clip(t-3, t+3)      when motion (collision dynamics) matters\n"
    "     - detect_objects(t, ['car','person'])  to verify counts\n"
    "     - ocr(t, 'full')          for license plates, signs, overlay timestamps\n"
    "  3. After each observation, briefly reason about what you learned in "
    "your thought, then call the next tool or call final_handoff.\n"
    "  4. Be efficient. Don't read frames you don't need. The hard limit is "
    "6 tool calls per item; a strong answer usually needs 2-4.\n"
    "  5. ALWAYS end with final_handoff — never stop without it.\n\n"
    "Costs to keep in mind:\n"
    "  - read_frames: free (local ffmpeg), but every frame you load eats "
    "input tokens on subsequent turns.\n"
    "  - read_clip: slow (~5-15s upload) and eats more tokens than frames; "
    "use only when motion truly matters.\n"
    "  - ocr / detect_objects: free local compute, returns text only.\n"
)


_AGENT_CLIENT: genai.Client | None = None


def _get_agent_client() -> genai.Client:
    global _AGENT_CLIENT
    if _AGENT_CLIENT is None:
        _AGENT_CLIENT = genai.Client(api_key=require_gemini_key())
    return _AGENT_CLIENT


def _initial_glance(
    video_path: Path, tmpdir: Path, n: int
) -> list[CollectedFrame]:
    """Extract n frames uniformly across the full video duration."""
    # Probe duration via ffprobe
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(video_path)],
            check=True, capture_output=True, timeout=10.0,
        )
        duration = float(out.stdout.decode().strip())
    except Exception:
        duration = 10.0  # fallback; ffmpeg below will clamp

    out_dir = tmpdir / "glance"
    out_dir.mkdir(parents=True, exist_ok=True)
    fps = n / duration if duration > 0 else 1.0
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(video_path),
        "-vf", f"fps={fps:.6f}",
        "-vsync", "vfr",
        str(out_dir / "%04d.jpg"),
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=V3CFG.ffmpeg_timeout_s)
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
        return []
    files = sorted(out_dir.glob("*.jpg"))[:n]
    out: list[CollectedFrame] = []
    for i, fp in enumerate(files):
        ts = (i + 0.5) * duration / max(1, len(files))
        out.append(CollectedFrame(timestamp_s=ts, jpeg_bytes=fp.read_bytes()))
    return out


def _build_initial_parts(
    item: dict, glance: list[CollectedFrame], duration_hint: float | None,
) -> list[types.Part]:
    parts: list[types.Part] = []
    question = item["question"]
    task_type = item["task_type"]
    header = (
        f"Question (task_type={task_type}): {question}\n\n"
        f"Initial glance: {len(glance)} frames evenly sampled across the "
        "full video are attached below. Inspect them, decide what to look "
        "at next, and call a tool."
    )
    parts.append(types.Part.from_text(text=header))
    for f in glance:
        parts.append(types.Part.from_bytes(
            data=f.jpeg_bytes, mime_type="image/jpeg",
        ))
    return parts


def _summarize_observation(obs: dict) -> str:
    """One-line summary for the trace log."""
    if obs.get("error"):
        return f"ERROR: {obs['error'][:200]}"
    resp = obs.get("response", {})
    if isinstance(resp, dict) and "output" in resp:
        return str(resp["output"])[:200]
    return "(no-summary)"


def run_one_v3(
    item: dict,
    video_path: Path,
    cost_meter: CostMeter,
) -> dict:
    """Run the full V3 pipeline on one item. Returns the per-item result dict."""
    t_start = time.time()
    trace: list[dict] = []
    item_spent = 0.0
    handoff: dict | None = None
    stop_reason: str = "unknown"

    with tempfile.TemporaryDirectory(prefix="v3_") as td_str:
        tmpdir = Path(td_str)
        ctx = ToolContext(video_path=video_path, tmpdir=tmpdir)

        # Initial glance
        glance = _initial_glance(video_path, tmpdir, V3CFG.initial_glance_frames)
        ctx.collected_frames.extend(glance)

        # Agent chat session
        client = _get_agent_client()
        chat = AgentChat(
            client=client,
            model=V3CFG.flash_model,
            system_instruction=_AGENT_SYSTEM_PROMPT,
            tool_declarations=ALL_DECLARATIONS,
            max_output_tokens=V3CFG.flash_max_output_tokens_per_step,
            temperature=0.0,
        )

        initial_parts = _build_initial_parts(item, glance, None)

        next_parts: list[types.Part] = initial_parts
        for step in range(1, V3CFG.max_steps + 1):
            # Pre-spend budget check (rough estimate: 2k tokens in, 200 out)
            est_cost = 0.002
            ok, reason = cost_meter.can_spend(item_spent, est_cost)
            if not ok:
                stop_reason = f"cost_cap:{reason}"
                # Force a synthetic handoff with what we've gathered
                handoff = {
                    "hypothesis": "(cost cap reached before final_handoff)",
                    "evidence_summary": f"Agent collected {len(ctx.collected_frames)} frames over {step-1} steps before cap.",
                    "uncertainty": "high; budget cut investigation short",
                }
                break

            turn = chat.send(next_parts)
            cost_meter.record(turn.cost_usd)
            item_spent += turn.cost_usd

            if not turn.function_calls:
                # Model failed to emit a tool call — synthesize a forced handoff
                trace.append({
                    "step": step,
                    "thought": turn.text,
                    "tool": None,
                    "args": {},
                    "observation_summary": "(no function call; finish_reason=" + str(turn.finish_reason) + ")",
                    "tokens_in": turn.tokens_in,
                    "tokens_out": turn.tokens_out,
                    "cost_usd": turn.cost_usd,
                    "latency_s": turn.latency_s,
                })
                stop_reason = f"no_function_call:{turn.finish_reason}"
                handoff = {
                    "hypothesis": turn.text[:400] if turn.text else "(empty)",
                    "evidence_summary": f"Agent stopped after {step} steps without final_handoff.",
                    "uncertainty": "high; agent did not complete loop",
                }
                break

            # Process the (first) function call
            fc = turn.function_calls[0]
            tool = TOOL_REGISTRY.get(fc.name)
            if tool is None:
                obs_dict = {"error": f"unknown tool: {fc.name}"}
            else:
                try:
                    args = dict(fc.args) if fc.args else {}
                    obs_dict = tool.run(ctx, **args)
                except Exception as e:
                    obs_dict = {"error": f"{type(e).__name__}: {e!s:.200}"}

            trace.append({
                "step": step,
                "thought": turn.text,
                "tool": fc.name,
                "args": dict(fc.args) if fc.args else {},
                "observation_summary": _summarize_observation(obs_dict),
                "tokens_in": turn.tokens_in,
                "tokens_out": turn.tokens_out,
                "cost_usd": turn.cost_usd,
                "latency_s": turn.latency_s,
            })

            if obs_dict.get("terminate"):
                handoff = obs_dict.get("handoff", {})
                stop_reason = "final_handoff"
                break

            # Build the function_response + extra parts for the next turn
            response_dict = obs_dict.get(
                "response",
                {"error": obs_dict["error"]} if obs_dict.get("error") else {"output": "(no-output)"},
            )
            response_parts: list[types.Part] = [
                types.Part.from_function_response(
                    name=fc.name, response=response_dict,
                )
            ]
            response_parts.extend(obs_dict.get("parts", []))
            next_parts = response_parts
        else:
            # for-else: loop exhausted max_steps without break
            stop_reason = "max_steps"
            if handoff is None:
                handoff = {
                    "hypothesis": "(max_steps reached without final_handoff)",
                    "evidence_summary": f"Agent collected {len(ctx.collected_frames)} frames over {V3CFG.max_steps} steps.",
                    "uncertainty": "high; loop hit max_steps",
                }

        # === Synthesizer (one Pro call) ===
        agent_loop_cost = sum(t["cost_usd"] for t in trace)
        try:
            synth = synthesize(
                item=item,
                video_path=video_path,
                handoff=handoff or {},
                collected_frames=ctx.collected_frames,
            )
            cost_meter.record(synth["cost_usd"])
            synth_cost = synth["cost_usd"]
            raw_output = synth["text"]
            synth_meta = {
                "tokens_in": synth["tokens_in"],
                "tokens_out": synth["tokens_out"],
                "cost_usd": synth["cost_usd"],
                "latency_s": synth["latency_s"],
                "finish_reason": synth["finish_reason"],
            }
        except Exception as e:
            raw_output = ""
            synth_cost = 0.0
            synth_meta = {"error": f"{type(e).__name__}: {e!s:.200}"}
            stop_reason = f"error:synthesizer:{type(e).__name__}"

    reasoning, answer = parse_output(raw_output) if raw_output else ("", "")
    video_id = item.get("video_id", "")
    video_path_rel = (
        f"videos/{video_id}" if "/" in video_id
        else f"videos/{video_path.name}"
    )

    return {
        **item,
        "video_path_relative": video_path_rel,
        "raw_output": raw_output,
        "predicted_reasoning": reasoning,
        "predicted_answer": answer,
        "elapsed_s": round(time.time() - t_start, 2),
        "pipeline": "v3",
        "trace": trace,
        "synthesizer": synth_meta,
        "cost_breakdown": {
            "agent_loop_usd": round(agent_loop_cost, 6),
            "synthesizer_usd": round(synth_cost, 6),
            "total_usd": round(agent_loop_cost + synth_cost, 6),
        },
        "stop_reason": stop_reason,
        "n_tool_calls": sum(1 for t in trace if t.get("tool")),
        "n_frames_collected": len(ctx.collected_frames),
    }
