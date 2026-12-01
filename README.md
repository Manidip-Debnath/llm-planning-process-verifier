<p align="center"><img src="assets/banner.svg" alt="Manidip Debnath, Oakland University: Free Process Supervision for LLM Planning" width="100%"></p>

# Free Process Supervision for LLM Planning

<p align="left">
  <img alt="python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-887149?logo=python&logoColor=white">
  <img alt="framework PyTorch" src="https://img.shields.io/badge/framework-PyTorch-111111?logo=pytorch&logoColor=white">
  <img alt="library Transformers + PEFT" src="https://img.shields.io/badge/library-Transformers%20%2B%20PEFT-C9A24D?logo=huggingface&logoColor=white">
  <img alt="task LLM planning" src="https://img.shields.io/badge/task-LLM%20planning-887149">
  <img alt="CSI 4130/5130 Oakland University" src="https://img.shields.io/badge/CSI%204130%2F5130-Oakland%20University-111111">
</p>

**Training a small step-level verifier from exact solver labels, and using it to pick better plans from an LLM planner**

CSI-4130/5130 Artificial Intelligence, Course Project (solo)
Author: Manidip Debnath (manidipdeb@oakland.edu)

Final report: [`report/report.pdf`](report/report.pdf) · Presentation video (6.5 min): [watch on Google Drive](https://drive.google.com/file/d/1FKjUiUaUmWLJVYLZ9ne71IscEXr77rHe/view?usp=sharing)

## Problem

Language models often write plans that look right but break a rule at some step, such as picking up a block that has another block on top of it. Process reward models score each step, but they normally need expensive human step labels. A planning domain is a formal specification, so a simulator and an optimal solver can label every step **exactly and for free**.

> **Question.** Can a small verifier trained on exact, solver-derived step labels pick better plans than self-consistency, at the same number of sampled plans (the same generated tokens)?

## Pipeline

<p align="center"><img src="assets/pipeline.svg" alt="Animated pipeline: problems, LLM planner, exact labels, step verifier, best-of-N" width="100%"></p>

## Headline result

300 Blocksworld problems (3, 4 and 5 blocks), planner Qwen2.5-7B-Instruct (16 samples per problem), verifier Qwen2.5-0.5B-Instruct with LoRA. 5-fold cross-validation **by problem**, so each problem is scored by a verifier that never trained on it.

| N samples | Tokens / problem | Self-consistency | No-state verifier | **LoRA verifier** | LoRA − SC (95% CI) | Oracle |
|---|---|---|---|---|---|---|
| 4 | 923 | 8.3% | 14.3% | 16.0% | +7.7 [+4.7, +11.0] | 16.7% |
| 8 | 1,870 | 11.0% | 17.3% | 22.3% | +11.3 [+7.7, +15.3] | 24.3% |
| 16 | 3,754 | 13.7% | 16.3% | **27.0%** | **+13.3 [+9.3, +18.0]** | 30.0% |

(Valid plans, % of 300 problems. Oracle = any valid plan among the N samples. Greedy decoding: 8.3%.)

<p align="center"><img src="assets/results.svg" alt="Animated chart: valid plans at equal sampling cost" width="100%"></p>

Static version of the figure: [`report/fig_headline.png`](report/fig_headline.png).

- The LoRA verifier closes 87–91% of the gap between a random sample and the oracle and beats self-consistency at every N ≥ 2.
- It needs the world state: a verifier that only sees action-sequence features helps less, and its gain at N=16 (+2.7, CI [−1.3, +6.7]) is not significant.
- Unseen size: trained on 3- and 4-block problems only, tested on 100 held-out 5-block problems, the verifier gets 7.0% vs 4.0% for self-consistency at N=16 (+3.0, CI [0.0, +7.0]; 3 wins, 0 losses). Few 5-block problems are solvable at all, so this is weak evidence.
- Robustness: 21 of the 300 problems repeat another problem's start and goal. With folds grouped by problem identity the result is unchanged (27.3% vs 13.7% for self-consistency at N=16, +13.7, CI [+9.3, +17.7]).
- Step labels matter: the same verifier trained only on final plan validity (one label per plan) reaches 19.7% at N=16, versus 27.0% with step labels (self-consistency 13.7%).
- Verifier quality (validation AUROC): LoRA verifier 1.000 for *legal*, 0.980 for *progress*; no-state baseline 0.84 / 0.86.
- 90% of the planner's plans contain an illegal step and 37% fail at the very first action; the most common error is acting on a block that is not clear (44%). See the report, Section 5.6.
- The simulator agrees with the VAL validator on 1800/1800 test plans.

<p align="center"><img src="assets/insights.svg" alt="Animated charts: ablation, failure analysis, error compounding" width="100%"></p>

Full tables: [`results/crossval_tables.md`](results/crossval_tables.md), [`results/baselines_Qwen2.5-7B-Instruct_state.md`](results/baselines_Qwen2.5-7B-Instruct_state.md).

## Method in one paragraph

Problems are generated in PDDL and solved optimally with Fast Downward. The LLM writes plans (it is prompted to track the towers after each action). A Python STRIPS simulator walks each plan and labels every step **legal** (preconditions hold) and **progress** (legal and the exact optimal cost-to-go strictly decreases, computed by BFS over all reachable states). A plan is cut at its first illegal step. The verifier reads *problem + steps so far + the step to judge* and predicts both labels. A plan's score is the sum of log P(legal) over its steps; best-of-N returns the highest-scoring plan among the first N samples. Splits are by problem, never by sample.

## What was *not* done

Step-level beam search with the verifier, RL fine-tuning with process rewards (GRPO), and other planning domains were part of the original proposal and are **not implemented**. The report lists them as future work. The verifier only reranks finished plans.

## Repository structure

```
data/        problem generator (gen_blocksworld.py), optimal solver wrapper, PDDL domain
planners/    STRIPS simulator, prompts, LLM backend, sampling script (run_baselines.py)
verifier/    exact h* (exact_h.py), step labels (make_labels.py), no-state baseline,
             LoRA verifier (train_verifier.py), best-of-N eval (rerank_eval.py), cross-validation (crossval.py)
eval/        baseline summary table, simulator-vs-VAL check
notebooks/   03_full_pipeline_lab_gpu.ipynb runs everything end to end (older 01/02 are the first Colab versions)
results/     result tables and the planner samples used in the report (runs/)
report/      final report (PDF + LaTeX source), headline figure
docs/        working notes
```

## How to run

Needs Python 3.11+, a CUDA GPU (about 20 GB for the 7B planner in fp16; the 0.5B verifier needs far less), and for the exact-solver step a C++ compiler and CMake. On an RTX 50-series / Blackwell card install PyTorch built for CUDA 12.8.

```bash
git clone https://github.com/Manidip-Debnath/llm-planning-process-verifier
cd llm-planning-process-verifier
python3 -m venv venv && source venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128   # pick the build for your GPU
pip install transformers accelerate peft scikit-learn
```

**Everything from scratch (about 1 hour on one large GPU):** open `notebooks/03_full_pipeline_lab_gpu.ipynb` and run the cells top to bottom. It generates the problems, builds Fast Downward and VAL, samples the planner (three parallel jobs), labels the steps, trains both verifiers, and runs the evaluation.

**Without a planner GPU:** the planner samples used in the report are in `results/runs/`. Start from the labeling step:

```bash
RUN=results/runs/Qwen2.5-7B-Instruct_state.jsonl
python data/gen_blocksworld.py --sizes 3 4 5 --count 100 --seed 0 --out data/blocksworld/problems
python verifier/make_labels.py --runs $RUN --problems data/blocksworld/problems --out data/labeled
python verifier/baseline_features.py --labeled data/labeled --out data/verifier_baseline
python verifier/train_verifier.py --labeled data/labeled --problems data/blocksworld/problems \
    --model Qwen/Qwen2.5-0.5B-Instruct --out checkpoints/verifier --epochs 2 --batch 32
python verifier/rerank_eval.py --runs $RUN --scorer neural --model checkpoints/verifier --split test
python verifier/crossval.py --runs $RUN --scorer neural --out results/cv_neural.json     # 5-fold cross-validation
python verifier/crossval.py --runs $RUN --scorer feature --out results/cv_feature.json
```

Sampling the planner yourself: `python planners/run_baselines.py --backend hf --model Qwen/Qwen2.5-7B-Instruct --style state --max-new-tokens 450 --problems data/blocksworld/problems --n-samples 16 --out data/runs/part.jsonl`.

## Citations and acknowledgements

Tools and models:
- Helmert, M. (2006). The Fast Downward Planning System. *JAIR*.
- Howey, R., Long, D., and Fox, M. (2004). VAL: Automatic plan validation, continuous effects and mixed initiative planning using PDDL. *ICTAI*.
- Hu, E. et al. (2022). LoRA: Low-Rank Adaptation of Large Language Models. *ICLR*.
- Qwen team (2024). Qwen2.5 Technical Report. Models: Qwen2.5-7B-Instruct (planner) and Qwen2.5-0.5B-Instruct (verifier base).
- Hugging Face Transformers, PEFT, PyTorch, scikit-learn, matplotlib.

Papers that motivate the work (full list in the report):
- Lightman et al. (2023). Let's Verify Step by Step. · Uesato et al. (2022). Solving math word problems with process- and outcome-based feedback. · Wang, P. et al. (2024). Math-Shepherd.
- Wang, X. et al. (2023). Self-Consistency Improves Chain of Thought Reasoning in Language Models.
- Snell et al. (2024). Scaling LLM Test-Time Compute Optimally.
- Valmeekam et al. (2023). PlanBench; and On the Planning Abilities of Large Language Models. · Kambhampati et al. (2024). LLMs Can't Plan, But Can Help Planning in LLM-Modulo Frameworks.

The simulator, labeling pipeline, verifier training and evaluation code are my own. Early development ran on a free Google Colab T4; all reported results come from a complete rerun on a lab workstation (NVIDIA RTX PRO 6000). AI assistants were used for code and writing help; I checked the results and claims myself.
