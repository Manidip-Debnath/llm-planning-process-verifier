# Best-of-N versus self-consistency, all 300 problems (5-fold cross-validation by problem)

Planner samples: `results/runs/Qwen2.5-7B-Instruct_state.jsonl` (Qwen2.5-7B-Instruct, fp16, 16 samples + greedy per problem).
Tokens are the generated tokens of the N sampled plans (identical for every method). "W/L" counts problems where the
LoRA verifier's pick is valid and self-consistency's is not, and the reverse. CI: paired bootstrap over problems, 2,000 resamples.
Produced by `verifier/crossval.py`.

## LoRA verifier (Qwen2.5-0.5B-Instruct, `--scorer neural`)

```
300 held-out problems  (scorer=neural, 5-fold CV)
  N  tokens  random     SC  legal_sum  legal_min legal+prog  oracle   legal_sum - SC [95% CI]  W/L
  1     232    7.3%   7.3%       7.3%       7.3%       7.3%    7.3%   +0.0% [+0.0%, +0.0%]  0/0
  2     462    7.2%   7.3%      11.0%      11.0%      11.0%   11.3%   +3.7% [+1.7%, +6.0%]  11/0
  4     923    6.8%   8.3%      16.0%      16.3%      16.0%   16.7%   +7.7% [+4.7%, +11.0%]  24/1
  8    1870    6.7%  11.0%      22.3%      23.0%      22.7%   24.3%   +11.3% [+7.7%, +15.3%]  36/2
 16    3754    6.6%  13.7%      27.0%      28.0%      26.7%   30.0%   +13.3% [+9.3%, +18.0%]  44/4
```

## No-state baseline (gradient boosting on action-sequence features, `--scorer feature`)

```
300 held-out problems  (scorer=feature, 5-fold CV)
  N  tokens  random     SC  legal_sum  legal_min legal+prog  oracle   legal_sum - SC [95% CI]  W/L
  1     232    7.3%   7.3%       7.3%       7.3%       7.3%    7.3%   +0.0% [+0.0%, +0.0%]  0/0
  2     462    7.2%   7.3%      10.7%      10.7%      10.7%   11.3%   +3.3% [+1.7%, +5.7%]  10/0
  4     923    6.8%   8.3%      14.3%      14.0%      14.3%   16.7%   +6.0% [+3.0%, +9.3%]  21/3
  8    1870    6.7%  11.0%      17.3%      16.3%      17.3%   24.3%   +6.3% [+3.0%, +9.7%]  24/5
 16    3754    6.6%  13.7%      16.3%      18.0%      17.0%   30.0%   +2.7% [-1.3%, +6.7%]  22/14
```
