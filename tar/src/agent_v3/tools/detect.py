"""detect_objects tool — YOLOv8 detection on a single frame.

Lazy-loads YOLOv8m on first call (~50MB download on cold start). Calls
serialized under a global lock because the ultralytics model isn't
thread-safe.
"""
from __future__ import annotations
import os
import subprocess
import threading
from pathlib import Path

from google.genai import types

from agent_v3.config import V3CFG
from agent_v3.tools.base import Tool, ToolContext


_YOLO_MODEL = None
_YOLO_LOCK = threading.Lock()


def _get_model():
    """Lazy singleton. Caller MUST hold _YOLO_LOCK around _model(frame) too."""
    global _YOLO_MODEL
    if _YOLO_MODEL is None:
        os.environ.setdefault("YOLO_CONFIG_DIR", V3CFG.yolo_cache_dir)
        # Point ultralytics at our cache dir so the weights download lands
        # in a scratch filesystem, not the home directory.
        from ultralytics import YOLO
        model_path = Path(V3CFG.yolo_cache_dir) / V3CFG.yolo_model
        # ultralytics will auto-download if the file isn't present.
        _YOLO_MODEL = YOLO(str(model_path) if model_path.exists() else V3CFG.yolo_model)
    return _YOLO_MODEL


def _extract_single_frame(video_path: Path, time_s: float, out: Path) -> bool:
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-ss", f"{time_s:.3f}",
        "-i", str(video_path),
        "-frames:v", "1",
        str(out),
    ]
    try:
        subprocess.run(
            cmd, check=True, capture_output=True,
            timeout=V3CFG.ffmpeg_timeout_s,
        )
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
        return False
    return out.is_file()


class DetectObjectsTool(Tool):
    name = "detect_objects"

    @property
    def function_declaration(self) -> types.FunctionDeclaration:
        return types.FunctionDeclaration(
            name=self.name,
            description=(
                "Detect and count objects in a single frame using YOLOv8m. "
                "Use to verify entity counts ('how many cars'), confirm "
                "presence/absence ('is there a pedestrian'), or get rough "
                "bounding-box positions. Queries are matched against COCO "
                "classes (person, bicycle, car, motorcycle, airplane, bus, "
                "train, truck, boat, traffic light, fire hydrant, stop sign, "
                "parking meter, bench, etc.). Returns counts + top-3 box "
                "positions per requested class."
            ),
            parameters=types.Schema(
                type="OBJECT",
                properties={
                    "time_seconds": types.Schema(
                        type="NUMBER",
                        description="Timestamp in seconds.",
                    ),
                    "queries": types.Schema(
                        type="ARRAY",
                        items=types.Schema(type="STRING"),
                        description="COCO class names to count, e.g. ['person', 'car', 'truck'].",
                    ),
                },
                required=["time_seconds", "queries"],
            ),
        )

    def run(self, ctx: ToolContext, **kwargs) -> dict:
        try:
            time_s = float(kwargs["time_seconds"])
            queries = list(kwargs["queries"])
        except (KeyError, ValueError, TypeError) as e:
            return {"error": f"bad args for detect_objects: {e}"}
        if not queries:
            return {"error": "queries list cannot be empty"}
        time_s = max(0.0, time_s)
        queries_norm = [str(q).lower().strip() for q in queries]

        cache = ctx.cache.setdefault("detect", {})
        key = (round(time_s, 2), tuple(sorted(queries_norm)))
        if key in cache:
            return {"response": {"output": cache[key]}}

        frame_path = ctx.tmpdir / f"det_{round(time_s*100)}.jpg"
        if not _extract_single_frame(ctx.video_path, time_s, frame_path):
            return {"error": f"ffmpeg failed to extract frame at {time_s:.2f}s"}

        with _YOLO_LOCK:
            try:
                model = _get_model()
                # YOLO returns a list of Results (one per image)
                results = model(str(frame_path), verbose=False)
            except Exception as e:
                return {"error": f"yolo inference failed: {type(e).__name__}: {e!s:.100}"}

        if not results:
            return {"error": "yolo returned no results"}
        r = results[0]
        names = r.names  # dict {id: class_name}

        # Build per-class counts + top boxes
        lines = [f"Detect @ {time_s:.2f}s:"]
        if r.boxes is None or len(r.boxes) == 0:
            lines.append("  (no detections in frame)")
        else:
            cls_ids = r.boxes.cls.cpu().numpy().astype(int).tolist()
            confs = r.boxes.conf.cpu().numpy().tolist()
            xyxys = r.boxes.xyxy.cpu().numpy().tolist()
            by_class: dict[str, list] = {}
            for cls_id, conf, xyxy in zip(cls_ids, confs, xyxys):
                cn = names[cls_id].lower()
                by_class.setdefault(cn, []).append((conf, xyxy))
            for q in queries_norm:
                hits = by_class.get(q, [])
                hits.sort(key=lambda x: x[0], reverse=True)
                if not hits:
                    lines.append(f"  {q}: 0")
                else:
                    top = hits[:3]
                    box_str = "; ".join(
                        f"conf={c:.2f} box=[{int(b[0])},{int(b[1])},{int(b[2])},{int(b[3])}]"
                        for c, b in top
                    )
                    lines.append(f"  {q}: {len(hits)}  top {len(top)}: {box_str}")

        text = "\n".join(lines)
        cache[key] = text
        return {"response": {"output": text}}
