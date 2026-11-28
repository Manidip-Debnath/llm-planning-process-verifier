# Progress Tracker

Update this every few days. It also helps you write the report and keeps the commit history meaningful.

## Milestones

| # | Milestone | Target date | Done |
|---|---|---|---|
| 1 | Public repo created, README pushed | Oct 20 | [x] |
| 2 | Repo link submitted on Moodle | Oct 24 (deadline Oct 27) | [x] |
| 3 | Fast Downward + VAL working | Oct 24 | [x] |
| 4 | Blocksworld generator + optimal solutions | Oct 26 | [x] |
| 5 | Greedy + self-consistency baselines (validity 20-50%) | Nov 1 | [x] |
| 6 | STRIPS simulator cross-checked with VAL | Nov 5 | [x] |
| 7 | Labeled prefix dataset + data card | Nov 8 | [x] (14,292 labeled steps; see report) |
| 8 | Verifier trained, beats self-consistency | Nov 13 | [x] (Nov 28, lab GPU) |
| 9 | **Go/no-go on RL** | Nov 13 | [x] no-go: not enough time; future work |
| 10 | Best-of-N + beam search + headline plot | Nov 18 | [~] best-of-N and plot done; beam search not done |
| 11 | Generalization test (size and/or domain) | Nov 22 | [ ] |
| 12 | RL runs (if go) | Nov 23 | [ ] |
| 13 | Ablations + error analysis | Nov 24 | [ ] |
| 14 | **Experiments frozen** | Nov 24 | [ ] |
| 15 | Report draft complete | Nov 27 | [x] (Nov 28) |
| 16 | Demo + video recorded and linked | Nov 28 | [ ] |
| 17 | Final README, report PDF, repo submitted | Nov 30, 11 PM | [ ] |

## Key numbers (fill in as you get them)

| Quantity | Value |
|---|---|
| Problem sizes used (blocks) | 3, 4 and 5 (100 problems each) |
| # train / val / test problems | 214 / 44 / 42 (single split); 5-fold CV over all 300 |
| Greedy validity | 8.3% overall (3 blocks 9%, 4 blocks 12%, 5 blocks 4%) |
| Self-consistency validity (N=4 / 8 / 16) | 8.3% / 11.0% / 13.7%; oracle best-of-16 30.0% |
| Untrained-judge best-of-N validity | |
| Verifier best-of-N validity (N=16, 5-fold CV) | LoRA 27.0% (legal_min 28.0%); no-state baseline 16.3% |
| Verifier beam-search validity | |
| Verifier AUROC (validation) | legal 1.000, progress 0.980 (no-state baseline 0.84 / 0.86) |
| OOD validity (larger / new domain) | |
| Tokens per method at best setting | greedy 235; N=16: 3,754 for every method |

## Weekly log

### Week of Oct 18
- Done:
- Problems:
- Next:

### Week of Oct 25
- Done:
- Problems:
- Next:

### Week of Nov 1
- Done:
- Problems:
- Next:

### Week of Nov 8
- Done:
- Problems:
- Next:

### Week of Nov 15
- Done:
- Problems:
- Next:

### Week of Nov 22
- Done:
- Problems:
- Next:

## Decisions and findings (short notes for the report)

- Reran all phases from scratch on a lab GPU on Nov 28 (planner in fp16); report uses only those numbers.
- Beam search and RL were not implemented (time). Listed as future work.
- A single 42-problem test split overstated the no-state baseline; 5-fold CV over all 300 problems is the reference.

## Open questions

- 
