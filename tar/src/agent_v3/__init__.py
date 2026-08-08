"""V3 ReAct agent pipeline for AI City Track 3.

Replaces V2's static cascade (router → perception → reasoner → verifier) with a
ReAct loop where Gemini Flash drives tool calls until it has enough evidence,
then Gemini Pro synthesizes the final answer.

Entry point:
    from agent_v3.agent import run_one_v3
    result = run_one_v3(item, video_path, ctx)
"""
