Runs from 2026-12-02 16:07-16:43 that are NOT what their names say:
- the 1.5b json-grammar run lost the board (WiFi) after 5 commands;
- every 'qwen2.5-0.5b' run here was really the 1.5B model: the switch to 0.5B failed while the board was unreachable (3.07 tokens/s = the 1.5B's speed).
Kept for honesty; bench.py now checks the served model (/props) and retries on WiFi blips.
