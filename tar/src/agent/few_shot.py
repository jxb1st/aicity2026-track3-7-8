"""Per-task few-shot examples drawn from training data (NOT val).

Each entry is one hand-picked (question, gt_answer, gt_reasoning) from a
train video. These are wrapped into the user prompt to teach the model the
expected output verbosity + structure. Especially needed for generative tasks
where the off-the-shelf Gemini Flash/Pro gives semantically-correct but much
shorter answers than the GT (observed in val_100 LLM-judge eval).

Picked 2026-05-26 from `data/aicity_track3/questions_full.json` filtered to
splits_v2.train_video_ids.
"""
from __future__ import annotations

# We keep answers under ~400 chars and reasoning under ~600 chars so prompt
# tokens stay bounded (Pro at ~$1.25/M input, +1k tokens ≈ +$0.001/call).
EXAMPLES = {
    "video_summarization": {
        "question": "Summarize the key traffic events and anomalies observed in this video compilation.",
        "gt_answer": (
            "This video is a compilation of nine different traffic scenes featuring "
            "multiple anomalies. In the first scene, a motorcycle and bicycle collide "
            "in the middle of a crosswalk. In the second, a white SUV and a white van "
            "collide in a T-bone accident at an intersection. The third scene shows a "
            "pedestrian struck by a car making a turn. The remaining scenes feature "
            "varied weather, lighting, and traffic patterns, with each clip illustrating "
            "different types of vehicular conflicts or unsafe maneuvers."
        ),
        "gt_reasoning": (
            "The video consists of a series of disjointed clips, each showing a specific "
            "accident. The sequence begins with an intersection collision between a "
            "bicycle and motorcycle, followed by a T-bone crash between a white van and "
            "SUV caused by a failure to yield. A pedestrian impact occurs when a person "
            "jaywalks. Subsequent scenes vary by time-of-day and roadway type, each "
            "establishing a normal baseline before depicting the specific anomaly."
        ),
    },
    "causal_linkage": {
        "question": "Explain the relationship between the event at 00:54.20 and the situation at 00:56.73.",
        "gt_answer": (
            "At 00:54.20, a black and blue truck loses control and collides with the "
            "road boundary on the left side of the frame, while at 00:56.73, a pedestrian "
            "is struck by the same truck. The relationship is a direct causal sequence: "
            "the initial loss of vehicle control and impact with the road boundary "
            "redirected the truck's trajectory into the pedestrian's path, causing the "
            "subsequent pedestrian impact."
        ),
        "gt_reasoning": (
            "The video segment depicts a street scene with multiple pedestrians and "
            "vehicles. At 00:54.20 the black and blue truck deviates from its lane and "
            "strikes the road boundary, breaking the established traffic baseline. The "
            "vehicle's altered trajectory after this initial impact then places it in "
            "the path of a pedestrian crossing the road, leading to the secondary "
            "collision at 00:56.73. The relationship is causal — the first event directly "
            "produces the conditions for the second."
        ),
    },
    "scene_description": {
        "question": "Describe the overall physical setting and road layout depicted in the various segments of this traffic video.",
        "gt_answer": (
            "This video is a compilation of nine traffic scenes captured from an overhead "
            "perspective. The scenes vary between daytime and nighttime settings. Daytime "
            "environments include city intersections with buildings, trees along the "
            "roadsides, and marked crosswalks. Nighttime scenes show illuminated "
            "intersections with streetlights and signal-controlled crossings. Road "
            "layouts include T-junctions, four-way intersections, multi-lane highways, "
            "and pedestrian-heavy crosswalks. The footage is captured by fixed surveillance "
            "or aerial cameras."
        ),
        "gt_reasoning": (
            "The video is composed of nine separate frames from an overhead camera view. "
            "Frame timing distinguishes between day and night captures. Specific details "
            "include building colors, presence of marked crosswalks, and the configuration "
            "of road junctions, all enumerated to convey the physical environment."
        ),
    },
    "temporal_description": {
        "question": "What happened in the video between 00:00:09 and 00:00:14?",
        "gt_answer": (
            "A white car travels straight along the multi-lane road, moving away from the "
            "camera in a steady, free-flowing motion. The vehicle maintains its lane and "
            "speed, adhering to the flow of sparse nighttime traffic on the dry pavement, "
            "and continues its path forward without any interruptions or interactions "
            "with other road users."
        ),
        "gt_reasoning": (
            "Prior to 00:00:09 the road carried light, orderly traffic moving away from "
            "the camera. Between 00:00:09 and 00:00:14 the white car enters and proceeds "
            "straight in its lane, maintaining consistent speed. No other vehicles "
            "interact with it; lane-discipline and pace are preserved throughout the "
            "window."
        ),
    },
    "temporal_localization": {
        "question": "When does the black and blue truck lose control, collide with the road boundary, and subsequently hit a pedestrian? Answer with the start and end timestamps in the format {\"start\": \"MM:SS\", \"end\": \"MM:SS\"}.",
        "gt_answer": '{"start": "00:54", "end": "00:57"}',
        "gt_reasoning": (
            "Prior to 00:54.20, traffic flows normally with pedestrians and vehicles. "
            "The anomaly is triggered when the black and blue truck deviates from its "
            "lane and impacts the road boundary at 00:54.20. The chain continues with "
            "the truck striking a pedestrian at 00:56.73 and concludes by 00:57. The "
            "event window therefore spans 00:54 to 00:57."
        ),
    },
    "open_qa": {
        "question": "Describe the behavior of the black car that appears in the video between 00:05.00 and 00:10.00.",
        "gt_answer": (
            "The black car travels straight in its lane, moving away from the camera at "
            "a steady pace. It maintains a consistent directional flow without performing "
            "any maneuvers such as lane changes, braking, or turning, contributing to the "
            "overall orderly and calm traffic scenario."
        ),
        "gt_reasoning": (
            "The video captures a black car entering the frame at 00:05.00 and continuing "
            "its path until 00:10.00. During this window the vehicle is driving straight "
            "in its lane, moving in the direction away from the camera's perspective, "
            "with consistent speed and no apparent maneuvers."
        ),
    },
}


def format_few_shot_block(task_type: str) -> str:
    """Return a single-example block to prepend to the user prompt (or '' if
    the task has no curated example).
    """
    ex = EXAMPLES.get(task_type)
    if not ex:
        return ""
    return (
        "EXAMPLE of the expected output style for this task type "
        "(use this verbosity and structure):\n\n"
        f"Question: {ex['question']}\n"
        f"<reasoning>{ex['gt_reasoning']}</reasoning>\n"
        f"<answer>{ex['gt_answer']}</answer>\n\n"
        "---\n\n"
        "Now answer the following question for the actual video shown:\n"
    )
