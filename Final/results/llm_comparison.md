# Command LLM comparison (written by a script from results/llm_bench_*.json)

Board: UNO Q (4x Cortex-A53 class, 2.0 GHz, no dot-product instructions), llama.cpp ee46715, Q4_K_M, temperature 0, 4 threads.
Main set = 60 commands (Final/llm/command_set.py); hold-out = 20 commands written before any Stage 3 run and never used for tuning.

| model | set | prompt / format / grammar / retry | correct | valid plan | right skills | OOD refused | false refusals | median s | max s | tokens/s |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen2.5-0.5b | holdout | compact-grammar-p2 | **7/20** | 20 | 7 | 3/5 | 0 | 2.7 | 3.97 | 9.3 |
| qwen2.5-0.5b | holdout | json-grammar-p2 | **6/20** | 18 | 8 | 3/5 | 0 | 4.72 | 16.19 | 9.11 |
| qwen2.5-0.5b | main | json-free-p1 (Stage 2) | **23/60** | 46 | 32 | 8/14 | 1 | 4.39 | 23.3 | 9.3 |
| qwen2.5-0.5b | main | compact-grammar-p2 | **13/60** | 52 | 13 | 6/14 | 5 | 2.77 | 4.75 | 9.28 |
| qwen2.5-0.5b | main | json-free-p2 | **24/60** | 47 | 29 | 3/14 | 1 | 4.51 | 23.7 | 9.23 |
| qwen2.5-0.5b | main | json-grammar-p2 | **28/60** | 55 | 32 | 4/14 | 1 | 4.57 | 78.16 | 9.14 |
| qwen2.5-1.5b | holdout | compact-grammar-p2 | **15/20** | 19 | 16 | 5/5 | 0 | 6.39 | 23.64 | 3.1 |
| qwen2.5-1.5b | holdout | compact-grammar-retry-p2 | **15/20** | 19 | 16 | 5/5 | 0 | 6.43 | 18.18 | 3.06 |
| qwen2.5-1.5b | holdout | json-grammar-p2 | **18/20** | 19 | 19 | 5/5 | 0 | 11.86 | 16.43 | 3.06 |
| qwen2.5-1.5b | holdout | json-grammar-retry-p2 | **18/20** | 19 | 18 | 5/5 | 0 | 11.98 | 29.96 | 3.02 |
| qwen2.5-1.5b | main | json-free-p1 (Stage 2) | **43/60** | 58 | 49 | 13/14 | 0 | 12.15 | 30.35 | 3.08 |
| qwen2.5-1.5b | main | compact-grammar-p2 | **45/60** | 53 | 50 | 13/14 | 1 | 6.13 | 18.86 | 3.11 |
| qwen2.5-1.5b | main | compact-grammar-retry-p2 | **45/60** | 54 | 47 | 13/14 | 2 | 6.78 | 19.05 | 3.07 |
| qwen2.5-1.5b | main | json-free-p2 | **46/60** | 57 | 50 | 13/14 | 2 | 11.07 | 24.54 | 3.07 |
| qwen2.5-1.5b | main | json-grammar-p2 | **46/60** | 58 | 50 | 13/14 | 2 | 11.26 | 24.48 | 3.06 |
