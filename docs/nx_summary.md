# Item NX (+ riders NX-h, NX-r; Qwen port NXQ) — is the WikiHop lever a few legible neurons? (2026-10-15; NX-r 2026-12-02; NXQ 2026-12-03)

Prompted by Cammarata, "Neural Networks Are Already Clean" (Goodfire,
2026-10-15): most MLP neurons have one job, so a mechanism should be
statable in a few legible neurons. Our lever is a residual direction:
the frozen hint-delta u at L30 × 2× repairs WikiHop failures at the gold
candidate's mentions (WX +0.360; WV: flipped/random vectors inert; WT:
it routes L31–33 attention onto the span). Registered:
docs/causal_handle_directions.md item NX (predictions 43–45) and rider
NX-h (46th, registered after the stage-1 data that motivated it).
Gemma-3-27B; the 59 WX rows, cross-fit; 8 H100 jobs, ≈ $3.2.

## Verdict
| | prediction | result |
|---|---|---|
| 43rd | the top 64 MLP neurons' write repairs ≥ +0.18 and beats 64 random | **NOT** — +0.013 [0.000, +0.038] (DISTRIBUTED-SOURCE) |
| 44th | clamping the top 64 downstream neurons removes the repair | not read — gate **QK-DIRECT**: freezing every span MLP in L31–36 keeps 104% |
| 45th | the source neurons are legible (win ≥ 0.75, > random) | **NOT, reversed** — 3/32 vs random 20/32 |
| 46th (rider) | the top 8 heads' write repairs ≥ +0.18 and beats 8 random heads | **CONFIRMED** — +0.479 [+0.360, +0.597]; random +0.03 |
| 47th (rider NX-r) | with the candidate's keys held at no-write values, less than half of the repair remains | **CONFIRMED** — +0.006 vs U +0.347 (KEYS-NEEDED) |
| 48th (rider NX-r) | with the candidate's values held, at least half remains | **NOT, reversed** — +0.036 (VALUES-NEEDED); joint verdict CONJUNCTIVE |
| 49th (NXQ, Qwen) | the top 8 heads' write repairs ≥ +0.18 and beats 8 random heads | **CONFIRMED** — +0.500 [+0.368, +0.632]; random +0.04 / +0.08 |
| 50th (NXQ, Qwen) | with the candidate's keys held, less than half of the repair remains | **CONFIRMED** — +0.073 vs U +0.368 |
| 51st (NXQ, Qwen) | with the candidate's values held, less than half remains | **CONFIRMED** — +0.104; joint verdict CONJUNCTIVE |

## Where u comes from (stage 1, exact decomposition; reconstruction 0.985 / 1.010)
The hinted run's change at the gold mentions, projected on u, is written
by attention heads (+1.6 × the net) against the MLPs (−0.6 ×). Eight
heads in L23–L29 carry 100% of the net, and the SAME eight in both
independent donor shards (L27 h3 ≈ 0.27, L25 h22 0.19, L29 h18 0.14,
L23 h4, L27 h24, L29 h0, L27 h29, L29 h30). MLP mass is broad: the top
64 positive neurons are 5% of the positive MLP mass, the top 16,384 are
67%. u puts 41–48% of its norm² in Gemma's massive dims 104 / 2733;
zeroing them costs −0.055 [−0.114, −0.008] of the repair (+0.301 left).

## Sufficiency (59 rows, baseline 0.017, k = 4, gold address)
| write | delivered at | cos with u | gold rate | dP [95% CI] |
|---|---|---|---|---|
| u (WX, in-job) | L30 | 1 | 0.373 | +0.356 [+0.237, +0.475] |
| **top 8 heads** | L23–L29 | 0.77 | **0.496** | **+0.479 [+0.360, +0.597]** |
| 8 random heads ×2 | their layers | −0.4–0.5 | 0.04 | +0.03 / +0.02 |
| top 16 / 64 / 256 / 1024 neurons | their layers | 0.65–0.71 | 0.02–0.05 | +0.000 / +0.013 / +0.008 / +0.034 |
| top 64 neurons, summed | L30 | 0.66–0.71 | 0.021 | +0.004 [0.000, +0.013] |
| 64 random neurons ×2 | their layers | ≈ 0 | 0.000 | −0.017 |

HEAD_8 − U +0.123 [+0.021, +0.233] (descriptive). A neuron vector with
cosine 0.7 and the same projection on u is inert; the heads' vector at
cosine 0.77 repairs more than u. What repairs is the heads' write
itself, not "something near u".

## What reads it (stage 3)
With the U write on, clamping each MLP's output at the written positions
in L31–L36 to its no-write value leaves the repair intact (+0.369 vs
+0.356) — the written residual is read by later attention directly (as
WT's routing showed), with no span-MLP step. Clamping the top / random
64 span neurons: +0.373 / +0.360.

## Keys or values (rider NX-r, 2026-12-02; Scholar 2 × A40, k = 8)
Every other position reads the written positions only through their keys
(how much they are attended) and their values (what is copied). Each was
held at its no-write value in L31–L61, with the U write in place.
Registered after arXiv 2604.08524 found refusal steering OV-carried.

| arm | gold rate | dP vs baseline 0.017 | share of U retained |
|---|---|---|---|
| U (the write) | 0.364 | **+0.347 [+0.227, +0.475]** | — |
| KEYS_FROZEN | 0.023 | **+0.006 [0.000, +0.019]** | 1.8% |
| VALUES_FROZEN | 0.053 | **+0.036 [−0.025, +0.102]** | 10.4% |
| BOTH_FROZEN (the no-write model; prefill TV 0.000 on 59 / 59 rows) | 0.021 | +0.004 [0.000, +0.013] | — |

47th CONFIRMED (KEYS-NEEDED: −0.167 [−0.229, −0.108] against half of U);
48th NOT, reversed (VALUES-NEEDED: −0.138 [−0.210, −0.071]). Verdict
CONJUNCTIVE. With the keys held the model answers as if nothing had been
written (96% of samples repeat a baseline answer, as under BOTH_FROZEN);
with the values held, attention moves and 11% of answers change, mostly
not to gold. A head's output is Σ a·v: changed content at unchanged
attention does nothing, more attention on unchanged content does a
tenth, and the repair is the product.

## The same tests on Qwen3.5-27B (item NXQ, 2026-12-03; 36 WY rows, write L31 × 2×, k = 8)
Qwen3.5 is a hybrid: every fourth layer is full attention (24 heads), the
other three are gated delta-rule linear attention (48 value heads), and
sublayer outputs are added raw. A "head" is a unit of either kind. In a
linear layer the keys side is the q and k channels of in_proj_qkv plus
the decay and write-strength gates; the values side is the v channels.

| arm | Qwen3.5-27B dP (baseline 0.024) | Gemma-3-27B dP (baseline 0.017) |
|---|---|---|
| U (the write) | **+0.368 [+0.253, +0.486]** | +0.356 (NX) / +0.347 (NX-r) |
| HEAD_8 | **+0.500 [+0.368, +0.632]** | +0.479 [+0.360, +0.597] |
| RANDOM_HEAD_8 (2 draws) | +0.038 / +0.076 | +0.034 / +0.017 |
| HEAD_32 | +0.444 [+0.330, +0.556] | — |
| NEURON_64 | **+0.507 [+0.389, +0.628]** (no control yet) | +0.013 [0.000, +0.038] |
| KEYS_FROZEN | **+0.073 [+0.021, +0.135]** (19.8% retained) | +0.006 (1.8%) |
| VALUES_FROZEN | **+0.104 [+0.035, +0.184]** (28.3% retained) | +0.036 (10.4%) |
| BOTH_FROZEN (prefill TV 0.000 on every row) | −0.003 | +0.004 |

Source decomposition (reconstruction 1.0001 / 1.0000): heads +0.73 /
+0.70 of the projection, all from the full-attention layers (linear
heads +0.01 / −0.03); MLPs +0.27 / +0.30, the opposite sign from Gemma
(−0.65 / −0.57). Top heads L31 h1, L27 h14, L31 h20, L27 h12, L27 h22,
L23 h1, L19 h22 in both shards (7 of 8 shared); the top 8 carry 57% of
the projection, the top 32 carry 97%. The head-level findings and the
two-route reading replicate. The neuron result does not: Qwen's 64 most
aligned neurons repair as well as its heads. That arm had no
random-neuron control and no non-gold addresses, so it is provisional.

## Legibility (stage 4, the essay's test)
Top-20 contexts over 2,800 texts (WF documents + 2,000 fineweb docs);
gpt-5.4-mini explains, a separate call writes 10 positives / 10 near
misses / 10 distant texts from the explanation alone; win = positives
fire more often than near misses (fire = 20% of the neuron's mean top-20).
| neurons | win / tie / lose | win rate | fire rate pos / near / distant | fire scale (median) |
|---|---|---|---|---|
| lever source, top 32 | 3 / 23 / 6 | **0.09** | 0.21 / 0.21 / 0.18 | 1.4 |
| downstream, top 32 | 8 / 22 / 2 | 0.25 | 0.19 / 0.15 / 0.09 | 5.0 |
| random 32 | 20 / 9 / 3 | **0.63** | 0.49 / 0.27 / 0.00 | 6.2 |

18 of the source neurons' 23 ties are 0 / 0: the explanation's positives
never fire them. Random neurons behave as the essay says (specific,
silent on distant text); the neurons aligned with our lever are weak and
diffuse, and their explanations (mostly "proper names") do not predict
their firing.

## Reading
On this mechanism the clean unit is the attention head, not the neuron:
eight heads write the direction, attention reads it through the
candidate's keys and values together (NX-r), and the MLPs push against
it on net. Both head-level findings replicate on Qwen3.5-27B (NXQ),
where the MLPs write along the direction and the aligned neurons'
write repairs too, pending a control. The essay's legibility claim reproduces on random
neurons (0.63 here vs its ≈ 0.90, with a stricter protocol: separate
explainer and tester calls), but the neurons that align with the lever
are the illegible ones — a selection effect worth stating against
neuron-first auditing of a known mechanism. Caveats: one model, one
task, 59 rows; the heads were selected on donors and tested on held-out
rows (cross-fit), but the rider was registered after stage-1 data showed
the concentration; stage 4 uses an LLM judge with 10 texts per kind.
