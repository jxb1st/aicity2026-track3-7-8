"""OpenAI-compatible HTTP client to a vLLM-served Qwen3-VL-8B-Instruct.

The vLLM server is launched by `submit_jobs/vllm_qwen3vl_8b_server.slurm` and
writes its URL to `outputs/agentic_v1/vllm_server.txt`. We pass local video
files via the `file://` URI scheme (requires `--allowed-local-media-path` on
the server).

Public API:
    client = LocalQwenClient()                 # auto-discovers URL
    text = client.chat(messages, max_tokens=1024)

Self-test:
    python src/agent/clients/local_qwen.py [optional path/to/video.mp4]
"""
from __future__ import annotations
import sys
import urllib.parse
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from agent.config import CFG, read_vllm_url  # noqa: E402


class LocalQwenError(RuntimeError):
    pass


class LocalQwenClient:
    """Thin wrapper around vLLM's OpenAI-compatible /v1/chat/completions."""

    def __init__(
        self,
        url: str | None = None,
        model: str | None = None,
        timeout_s: float = 600.0,
    ):
        self.url = (url or read_vllm_url()).rstrip("/")
        self.model = model or CFG.vllm_model
        self._client = httpx.Client(timeout=timeout_s)

    def close(self):
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def chat(
        self,
        messages: list[dict],
        max_tokens: int = 1024,
        temperature: float = 0.0,
        n: int = 1,
        top_p: float = 1.0,
    ) -> str | list[str]:
        """Send chat-completions request; return the assistant text(s).

        `messages` follows OpenAI multimodal format. For video, use:
            {"type": "video_url", "video_url": {"url": "file:///abs/path.mp4"}}
        For images:
            {"type": "image_url", "image_url": {"url": "file:///abs/path.jpg"}}

        When n > 1, returns a list of n completions sampled from the model
        (vLLM shares the prompt prefill, so n samples cost ~1× prompt
        + n× decode, much cheaper than n separate requests).
        """
        body = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "n": n,
            "top_p": top_p,
        }
        try:
            r = self._client.post(f"{self.url}/chat/completions", json=body)
        except httpx.RequestError as e:
            raise LocalQwenError(
                f"failed to reach vLLM server at {self.url}: {e}. "
                f"Is the server SLURM job still running? "
                f"Check {CFG.vllm_url} or outputs/agentic_v1/vllm_server.txt"
            ) from e
        if r.status_code != 200:
            raise LocalQwenError(
                f"vLLM HTTP {r.status_code}: {r.text[:500]}"
            )
        data = r.json()
        choices = data.get("choices") or []
        if not choices:
            raise LocalQwenError(f"vLLM returned no choices: {data}")
        if n == 1:
            return choices[0]["message"]["content"]
        return [c["message"]["content"] for c in choices]


def build_video_message(
    system_prompt: str, video_path: str | Path, user_text: str
) -> list[dict]:
    """Compose a 2-turn chat where the user provides a video + text question."""
    vp = Path(video_path).resolve()
    # URL-encode the path so `#`, `?`, ` `, etc. survive HTTP parsing on the
    # vLLM side. We saw 12 val_100 items fail because vLLM treated `#1_label_A`
    # in a video filename as a URL fragment and stripped everything after.
    encoded = urllib.parse.quote(str(vp), safe="/:")
    return [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": [
                {"type": "video_url", "video_url": {"url": f"file://{encoded}"}},
                {"type": "text", "text": user_text},
            ],
        },
    ]


def _smoke_test(video_path: str | None) -> None:
    """End-to-end check: send one bcq-style query to the live server.

    Run after the vLLM SLURM job is up and outputs/agentic_v1/vllm_server.txt
    is populated.
    """
    import json

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from aicity_prompts import SYSTEM_PROMPT
    from aicity_io import resolve_video

    if video_path is None:
        # Default: pick the first video from the official test set
        questions_path = Path(__file__).resolve().parents[3] / "data/aicity_track3_test/test.json"
        doc = json.load(open(questions_path))
        items = doc["items"] if isinstance(doc, dict) and "items" in doc else doc
        video_dir = Path("./data/aicity_track3/videos")
        vp = resolve_video(video_dir, items[0]["video_id"])
    else:
        vp = Path(video_path)
        if not vp.is_file():
            raise SystemExit(f"video not found: {vp}")

    print(f"[smoke] using video: {vp}")

    messages = build_video_message(
        SYSTEM_PROMPT,
        vp,
        "Does any abnormal event occur in this video? "
        "Answer with Yes or No, with brief reasoning.",
    )

    with LocalQwenClient() as client:
        print(f"[smoke] hitting {client.url} (model={client.model})")
        out = client.chat(messages, max_tokens=256)
    print("=" * 60)
    print(out)
    print("=" * 60)

    # Parse to verify format
    from agent.parser import parse_output

    reasoning, answer = parse_output(out)
    print(f"[parse] reasoning={reasoning[:80]!r}...")
    print(f"[parse] answer={answer!r}")
    assert answer, "no parseable answer block"
    print("[smoke] PASS")


if __name__ == "__main__":
    _smoke_test(sys.argv[1] if len(sys.argv) > 1 else None)
