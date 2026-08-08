"""Agentic inference pipeline for AI City Track 3.

V1: 3-stage (perception → reasoner → optional verifier) routed per-task across
local Qwen3-VL-8B (via vLLM) and Gemini 2.5 Flash / Pro.

Entry point: src/run_agentic_inference.py
"""
