"""Tests for call me maybe (not submitted).

Run all of them from the project root:
    uv run python -m unittest discover -s tests -t . -v

Run one file:
    uv run python -m unittest tests.test_prompt_builder -v

The model tests (test_encoder) load Qwen3-0.6B. They use the CPU by
default; set CMM_DEVICE=cuda to use a GPU (needs the accelerate package).
"""
