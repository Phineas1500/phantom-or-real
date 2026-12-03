# Item NX (+ riders NX-h, NX-r; Qwen port NXQ, riders NXQ-n, NXQ-l) — is the WikiHop lever a few legible neurons? (2026-10-15; NX-r 2026-12-02; NXQ, NXQ-n, NXQ-l 2026-12-03)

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
| 52nd (NXQ-n, Qwen) | the top 64 neurons' write beats 64 norm-matched random neurons and is address-specific | **CONFIRMED** — +0.587; vs random +0.580 [+0.467, +0.689]; specificity +0.573 [+0.463, +0.682] |
| 53rd (NXQ-l, Qwen) | the top 64 lever neurons are less legible than 64 random neurons (win-rate difference CI < 0) | **CONFIRMED** — 6/64 vs 35/64; −0.453 [−0.594, −0.313]; vs neurons matched for layer and pole −0.250 [−0.391, −0.109] |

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
| NEURON_64 | **+0.507 [+0.389, +0.628]** (controlled below) | +0.013 [0.000, +0.038] |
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
random-neuron control and no non-gold addresses; rider NXQ-n ran them.

## Is Qwen's neuron write specific? (rider NXQ-n, 2026-12-03; same 36 rows, k = 8)
Each neuron's donor-mean contribution is written at its own layer, with
one scale so the summed projection on u equals the U write's. The random
arm is 64 neurons drawn uniformly from layers 0–31, scaled to the same
summed norm (1.8 × the U write).

| arm | cos with u | gold rate | dP vs baseline 0.014 |
|---|---|---|---|
| U (the write) | 1 | 0.382 | +0.368 [+0.257, +0.486] |
| **NEURON_64, gold address** | 0.54 | **0.601** | **+0.587 [+0.472, +0.698]** |
| NEURON_64, 3 non-gold addresses | 0.54 | 0.028 | — |
| RANDOM_64 (2 draws) | ≈ 0 | 0.000 / 0.042 | −0.014 / +0.028 |
| NEURON_16 / 256 / 1024 | 0.46 / 0.63 / 0.66 | 0.50 / 0.52 / 0.55 | +0.486 / +0.503 / +0.531 |
| NEURON_64 summed, at L31 | 0.54 | 0.424 | +0.410 [+0.302, +0.521] |
| NEURON_64, part along u | 1 | 0.410 | +0.396 [+0.281, +0.507] |
| NEURON_64, remainder (projection on u = 0) | 0 | 0.257 | **+0.243 [+0.142, +0.347]** |

52nd CONFIRMED: NEURON_64 − RANDOM_64 +0.580 [+0.467, +0.689];
specificity +0.573 [+0.463, +0.682]. Descriptive: the ladder is flat
from 16 neurons up; NEURON_64 − U +0.219 [+0.080, +0.358]; the part
along u repairs as U does (+0.028 [−0.052, +0.111]); the remainder,
orthogonal to u and 1.5 × its size, repairs +0.236 [+0.139, +0.340]
more than the larger random write. The neurons carry more than the one
direction. u is defined at L31 and 40–44 of the 64 neurons write below
it, so the remainder may hold the same signal in those layers' own
coordinates. The selection is stable: 15 of the top 16 and 52 of the
top 64 are shared between the two donor shards (L25 n7341, L28 n13881
first in both). Their legibility: rider NXQ-l, below.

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

## Legibility on Qwen (rider NXQ-l, 2026-12-03)
The same protocol on Qwen3.5-27B: the same 2,800 texts, explainer and
tester calls and 20% bar. Three sets of 64: the lever's source neurons
(the set NXQ-n wrote with; 34 at the negative pole), 64 random neurons
over layers 0–31, and 64 neurons matched to the source set for layer
and pole. Registered before any mining data. Two Scholar A40 jobs (a
first mining job failed at model load, before any text was read) and
576 gpt-5.4-mini calls.
| neurons | win / tie / lose | win rate | fire rate pos / near / distant | fire scale (median) |
|---|---|---|---|---|
| lever source, top 64 | 6 / 58 / 0 | **0.09** | 0.03 / 0.01 / 0.01 | 3.7 |
| matched for layer and pole, 64 | 22 / 29 / 13 | 0.34 | 0.25 / 0.15 / 0.02 | 2.3 |
| random 64 | 35 / 19 / 10 | **0.55** | 0.41 / 0.29 / 0.04 | 1.5 |

53rd CONFIRMED: source − random −0.453 [−0.594, −0.313]. The pre-named
control, source − matched, is −0.250 [−0.391, −0.109]: layer and pole
account for part of the gap (matched 0.34 vs random 0.55), not all of
it. Descriptive: top 16 neurons 0/16, top 32 2/32; negative pole 2/34,
positive 4/30 (matched 8/34 and 14/30); 52 of the 64 explanations fall
in the entity / copy bin (matched 21, random 22).

Written after the read (`stage4_post_hoc` in the gates file): the gap
does not depend on the 20% bar. The source set is lowest at every bar
from 5% to 50% of the fire scale (source / matched / random: 0.36 /
0.58 / 0.55 at 5%, 0.03 / 0.30 / 0.45 at 50%). On 56 of the 64 source
neurons no positive and no near miss reaches the bar (matched 19,
random 9), and the best positive reaches a median 6% of the neuron's
fire scale (matched 27%, random 51%). With no bar at all, positives
still rank above near misses on 64% of the source neurons (mean AUROC
0.54; matched 0.58, random 0.62; source − random −0.081 [−0.129,
−0.034], source − matched −0.044 [−0.098, +0.009]). The explanations
point weakly the right way, about as for layer-mates, and miss what
drives the large activations. 45% of the source neurons' top contexts
come from the task's documents, which are 800 of the 2,800 texts
(matched 25%, random 27%).

## Reading
On this mechanism the clean unit is the attention head, not the neuron:
eight heads write the direction, attention reads it through the
candidate's keys and values together (NX-r), and the MLPs push against
it on net. Both head-level findings replicate on Qwen3.5-27B (NXQ),
where the MLPs write along the direction and the aligned neurons'
write repairs too, specifically (NXQ-n): the head-level account is
cross-model, the neuron-level account is not. The essay's legibility claim reproduces on random
neurons (0.63 on Gemma and 0.55 on Qwen vs its ≈ 0.90, with a stricter
protocol: separate explainer and tester calls), but the neurons that
align with the lever are the illegible ones on both models (0.09 and
0.09; NXQ-l), on Qwen even though their write repairs specifically (NXQ-n).
A neuron set can be causally sufficient for the repair and still not
statable in one sentence each — a selection effect worth stating
against neuron-first auditing of a known mechanism. Caveats: one task, 59 rows
on Gemma and 36 on Qwen; the heads were selected on donors and tested on held-out
rows (cross-fit), but the rider was registered after stage-1 data showed
the concentration; stage 4 uses an LLM judge with 10 texts per kind,
each one to three sentences long, so a neuron that fires only on
structure a short text cannot hold (a candidate mention deep in a long
multi-document context) reads as illegible; the test does not separate
that from a neuron with no simple description.
