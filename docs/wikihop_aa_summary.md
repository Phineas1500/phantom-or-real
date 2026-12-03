# Offline analysis AA — aim signals from different sources share one wrong answer: AGREEMENT-DOES-NOT-AIM / SHARED-ERRORS (2026-12-03)

Pre-specified in docs/causal_handle_directions.md (analysis AA, commit
e5da5b7) before any cross-aimer statistic was computed. No model runs:
the WE blind strata of the WF real-text frame (59 hint-repairable rows,
100 unrepairable doc-dependent rows, 60 correct-majority rows), where
Gemma has a 2× frozen-write branch at every candidate. Script
`scripts/wikihop_aim_agreement.py` → `docs/wikihop_aim_agreement.json`.
Not counted as a registered prediction.

Question: every label-free aim we tried comes from the failing forward
pass. Do aim signals with other sources (a second model, a reasoning
pass, the contrast with the no-document prior) make different errors,
and does acting only where two agree give a net gain?

## How often each aimer names the gold candidate
| aimer | repairable (59) | unrepairable (100) | correct (60) |
|---|---|---|---|
| LOOP (output-first over Gemma's branches) | 0.27 | 0.02 | 0.88 |
| GAUGE (branch gauge argmax) | 0.29 | 0.10 | 0.17 |
| QWEN (Qwen3.5-27B's modal answer) | 0.29 | 0.17 | 0.90 |
| COT (Gemma's modal chain-of-thought answer) | 0.19 | 0.02 | 0.92 |
| CAD (119 rows) | 0.12 | — | 0.82 |
| PTRUE (119 rows) | 0.17 | — | 0.83 |
| any of LOOP / GAUGE / QWEN / COT (post hoc) | 0.59 | 0.24 | 0.98 |

## The primary rule: write where LOOP and QWEN agree, else keep the baseline
| stratum | acted | agreed candidate is gold | Δ vs baseline |
|---|---|---|---|
| repairable | 41% | 0.25 | +0.085 [+0.017, +0.153] |
| unrepairable | 57% | 0.04 | +0.005 [0.000, +0.015] |
| correct | 88% | 0.94 | −0.048 [−0.110, 0.000] |

Blind yield +0.022 [+0.007, +0.040]; **frame net −0.015 [−0.044,
+0.008] → AGREEMENT-DOES-NOT-AIM.** WE's benchmarks: always-answer loop
−0.023, loop with abstention −0.003, oracle failure detector +0.029.

## Why: the errors are the same error
On the 110 doc-dependent failures where LOOP and QWEN are both wrong,
they name the **same wrong candidate on 66%** (chance 8%; excess CI
[+0.49, +0.67]) → **SHARED-ERRORS**. Agreement therefore selects the
popular wrong answer: when the two agree on a failure, the candidate is
gold 10% of the time, below either aimer alone (11% and 22%).

| pair (failures where both name a candidate) | φ of correctness | agree | gold when they agree | same wrong candidate when both wrong (chance) |
|---|---|---|---|---|
| LOOP + QWEN | +0.21 | 0.53 | 0.10 | 0.66 (0.08) |
| LOOP + COT | +0.27 | 0.61 | 0.05 | 0.69 (0.09) |
| QWEN + COT | +0.30 | 0.62 | 0.09 | 0.76 (0.08) |
| GAUGE + QWEN | +0.18 | 0.20 | 0.33 | 0.19 (0.07) |
| LOOP + CAD (59 rows) | +0.13 | 0.49 | 0.10 | 0.67 (0.09) |
| QWEN + CAD (57 rows) | +0.34 | 0.56 | 0.16 | 0.71 (0.09) |

Every pair's same-wrong share is above chance with CI > 0. The gauge is
the least correlated with the others and agrees with them least.

## Frame net of the other pre-named rules (none has CI > 0)
| rule | yield on failures | collateral | frame net |
|---|---|---|---|
| LOOP alone (WE, reproduced) | +0.064 | −0.098 | −0.023 [−0.061, +0.010] |
| LOOP and QWEN (primary) | +0.022 | −0.048 | −0.015 [−0.044, +0.008] |
| LOOP and COT | +0.020 | −0.017 | −0.001 [−0.020, +0.012] |
| QWEN and COT | +0.030 | −0.033 | −0.005 [−0.030, +0.013] |
| GAUGE and QWEN | +0.017 | −0.015 | −0.001 [−0.017, +0.010] |
| QWEN as the only aimer | +0.047 | −0.065 | −0.014 [−0.046, +0.012] |
| COT as the only aimer | +0.074 | −0.040 | +0.007 [−0.021, +0.031] |

## Reading
A second model and a reasoning pass do not make independent errors on
these questions. Two-thirds of the time they fail on the candidate the
loop also prefers, so the wrong answer is a property of the question and
its documents (the close cousin), not of one forward pass. Agreement is
then evidence for the popular answer, right or wrong, and it lowers
precision on failures while still overriding correct rows.
There is independent information: Qwen names gold on 19% of the
failures where the loop is wrong, and at least one of four aimers names
gold on 32% of the doc-dependent pool (weighted), against 20% for the
best single aimer. Agreement cannot reach it, because where one aimer
is right and another wrong they disagree. Using it needs a signal for
which aimer to trust on a given row, which is the failure-detector
problem the blind readings already ran into.
Limits: one frame and one target model; 219 rows; QWEN and COT answers
are scored through Gemma's branches, so the rule is "steer Gemma at the
agreed candidate", and switching the answer to Qwen outright is a
different intervention (Qwen is right on 29% / 17% of Gemma's repairable
/ unrepairable failures and on 90% of the rows Gemma gets right).
