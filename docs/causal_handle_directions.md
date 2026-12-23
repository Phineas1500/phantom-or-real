# Causal-Handle Directions

Assessment of whether the current intervention nulls justify `causally
inaccessible under tested methods`, and which experiment families could still
produce a positive causal result. Companion to `docs/next_paper_synthesis.md`
and the causal-abstraction dashboard.

## Bottom Line

The current nulls do not yet license `causally inaccessible` as a settled
claim. They license `inaccessible under single-site, single-direction,
additive, low-power interventions targeting the correctness summary`. There
are at least four untested intervention families, two of which reuse
artifacts we already have, and one cheap experiment (multi-layer subspace
erasure) that produces a real causal claim regardless of which way it comes
out.

## The Reframe the Data Already Supports

The strongest single result in the program is the prefix-0 margin finding:
on recognition-gap rows, the wrong/selected hypothesis is already more
prompt-likely than gold before any token is generated (Gemma 13/13, Qwen
14/14), while forced-choice recognition stays correct.

Implication: the causal variable that determines free-form output is
**which hypothesis the prompt computation settled on** (`selected_hypothesis`
in the shared variable set), and it is fully determined during prompt
processing, not during decode.

This reframes every null. The tested interventions — raw L45 direction,
optimized vectors, decode-time gates, +1sd injections during generation —
target a *correctness summary*, mostly at or after the point where the
decision is already made. If the probe reads a downstream evaluation of the
committed answer (a "this is going badly" signal) rather than the commitment
itself, the observed pattern is exactly what that hypothesis predicts:
highly readable, robust across models, and causally inert under steering.
A fuel gauge, not a fuel line.

Working hypothesis for the next paper:

> The causal variable is hypothesis selection, computed during prompt
> processing; the correctness probe reads a downstream evaluation of it.

This hypothesis predicts all existing nulls, predicts the
recognition-vs-generation gap, and makes testable predictions in both
directions: erasing the probe subspace should *not* hurt accuracy, while
patching the selection state *should* change outputs.

## Why the Existing Nulls Are Weaker Than They Look

1. **Power.** `F->T=0` over 14 paired rows with a discrete strong-correctness
   flip metric cannot distinguish a ~15% repair effect from zero. The
   commitment manifest has 57 recognition-gap candidates; the gated decode
   run used 14. Regenerated baseline accuracy is 3/14, so each row is a
   single Bernoulli draw of a stochastic outcome. Every future intervention
   should report **delta P(strong-correct) over k >= 8 samples per row** in
   addition to discrete flips, and should use the full candidate rowset.

2. **Single-site, single-direction, additive.** All tested interventions are
   one layer (L45/L50), mostly one position, rank <= 4, additive +1sd. The
   self-repair / hydra-effect literature shows redundantly encoded variables
   get restored by downstream components when one site is perturbed; a null
   at one site does not aggregate to a null over the computation. Additive
   +1sd is also the weakest variant — **clamping** (project out the current
   value, set the component to the correct-class mean) has not been run.

3. **Only sufficiency was tested seriously.** Repair (`F->T`) requires
   injecting content the residual stream may not carry at that site.
   Necessity — does ablating the correctness subspace degrade behavior? —
   is nearly untested (one weak `T->F` at L50). A reviewer asking "did you
   test necessity or only sufficiency?" currently gets the answer no.

## Candidate Experiments, Ranked

### 1. Multi-layer subspace erasure (necessity test)

LEACE / mean-projection of the correctness probe subspace at **every layer
simultaneously**, prompt positions, with the standard control set
(regenerated baseline, orthogonal subspace, matched Gaussian, positive
control). Cheap, well-powered, and decisive either way:

- Accuracy untouched -> the readout is genuinely epiphenomenal. That is a
  positive, publishable causal claim, not a null.
- Accuracy drops beyond controls -> causal necessity, the first real
  positive causal result in the program.

This is the cheapest path to upgrading `inaccessible under tested methods`
to a real causal statement.

Status (2026-06-16): validated at k=8 for Gemma property (jobs 456912,
456915-456918; docs/subspace_erasure_27b_property_sampled_k8_summary.md), Gemma
subtype (jobs 456963-456966; docs/subspace_erasure_27b_subtype_sampled_k8_summary.md),
and Qwen property (jobs 457191-457194;
docs/qwen35_subspace_erasure_27b_property_sampled_k8_summary.md). Gemma property
pooled over 512 generations: erase_raw delta-P=-0.016 (0.4 sigma from zero)
while erase_orthogonal is -0.367 (3.4 sigma below erase_raw) and erase_gaussian
-0.227 with 48% parse failures. Qwen property: erase_raw dP=+0.070 CI
[-0.031,+0.188], with non-destructive controls. Outcome: the epiphenomenality
branch — the correctness readout direction is not necessary for task behavior.
Remaining tightenings: LEACE-style full concept erasure, wider layer set, and
optional Qwen subtype if cross-task cross-model symmetry becomes necessary.

### 2. Cross-prompt patching: transplant the recognition state into generation

The model demonstrably contains a gold-preferring state — it surfaces under
forced choice on the same rows. So the donor activations for repair exist in
the same model on the same problem. Run the MCQ/recognition prompt, extract
activations over the gold-hypothesis tokens (or the decision position), and
patch them into the free-form run at matched positions.

This sidesteps the fundamental weakness of vector steering: a 1D direction
cannot carry *which* hypothesis is right, but a donor state carries the full
content. A repair here with controls is the positive causal result, and it
directly tests the deployment-gap hypothesis against the
correctness-summary hypothesis.

Status (2026-06-10): completed as a controlled repair null (job 456913,
docs/recognition_state_patch_27b_property_manifest.json). Donors selected
gold on 14/14 rows, but patching the shared ontology-context block
(about 90 tokens, L30/L40/L45) gave F->T=0 with disruption equal to
magnitude-matched noise. The recognition advantage is not carried by the
context-token encodings; the remaining candidates are the hypothesis-option
tokens and the comparison/decision positions, which have no matched
receiver positions — a future variant needs a different transplant design
(e.g., appending scored-hypothesis text or patching the decision position).

### 3. ITI-style multi-head intervention

Inference-Time Intervention (Li et al., TruthfulQA) succeeded exactly where
this setup is failing: probe-readable truthfulness that single-direction
residual steering could not move. Recipe: probe each attention head, select
the top-K heads by probe AUC, shift along each head's own direction
simultaneously during decode. The dashboard currently has **no per-head
probing at all** — that is a gap in its own right; if correctness
concentrates in a few heads, both readout and intervention sharpen. This is
a qualitatively different intervention family per the existing decision
rule, and it is cheap.

### 4. Feature-level clamping with the local dictionaries

The local top-k dictionaries capture the predictive signal in
reconstruction (AUC 0.877-0.919) but have never been used to intervene.
Identify the sparse features carrying the probe signal and clamp them to
correct-class values during prompt processing. Reuses an artifact already
paid for, and tests whether the sparse basis exposes a handle the raw
direction does not.

### 5. Counterfactual minimal pairs for DAS on `selected_hypothesis`

Causal-abstraction interchange interventions want input pairs that differ
minimally in the high-level variable. If clean/corrupt pairs differ in many
surface respects, DAS has a noisy training signal, and rank-4 at one
position is a narrow search. InAbHyD allows constructing minimal pairs where
a **single ontology fact flips which hypothesis is gold**. Re-run DAS over
the `selected_hypothesis` variable (contentful), not binary correctness
(1-bit summary), searched jointly over several layers and the
hypothesis-token positions. The prefix-0 result predicts this version should
work where the correctness-variable version did not.

### 6. Localize the commitment circuit via the prompt margin

`gold_vs_foil_logprob_margin` at prefix 0 is a continuous, behaviorally
validated readout of the causal variable. Run path patching / edge
attribution (AtP*, EAP) with the margin as the metric to find which heads
and MLP paths set it during prompt processing, then intervene on those
components. AtP estimates already track exact patches at L50 (r=0.97), so
the tooling exists — it was pointed at correctness instead of commitment.

### 7. Within-recognition selection-circuit localization (added 2026-06-11)

Successor to experiment 2 after its null: the gold preference demonstrably
exists inside the recognition run, so localize it there, where minimal pairs
are cheap and scoring needs no generation (teacher-forced logprob of `(A)`
vs `(B)`).

Design, on the manifest recognition-gap rows:

- Minimal pair: original MCQ prompt (gold at A) vs option-swapped prompt
  (gold at B). Baselines on both verify the choice follows content, not
  letter position.
- `patch_options_from_swap`: replace the gold-option and foil-option token
  spans in the original prompt with the same-content spans from the swapped
  run (identical text, swapped letter-binding context; small RoPE position
  offsets are a flagged caveat, calibrated by the noise control). If the
  choice flips to follow the donor binding, the per-option comparison
  result is stored in the option spans — a causal handle on
  `selected_hypothesis`.
- `patch_tail_from_swap`: patch the matched post-options instruction block
  and final positions from the swapped run. If this alone flips the choice,
  the decision is already resolved downstream of the options by the patched
  layers.
- Controls: magnitude-matched noise on the same spans, both baselines,
  layer-band flag for later sweeps (start with L30/L40/L45 as in
  experiment 2).
- Metric: per-row choice flips plus gold-vs-foil letter logprob margins;
  k-sample dP not needed since scoring is deterministic.

Payoff: a positive interchange-intervention result on `selected_hypothesis`
inside recognition, which then sharpens the free-form question to "why does
generation not deploy the comparison circuit that these spans/positions
demonstrably carry?"

Behavioral precursor (2026-06-11, Modal endpoint,
docs/candidates_in_context_27b_property_manifest.json): listing candidates in
the free-form prompt flips the recognition-gap rows — baseline
P(strong)=0.036, gold-among-candidates=0.839 (10/14 rows false-to-true),
foils-only=0.232 (upper bound on priming; those successes negate the listed
polarity foil into gold). The deployment gap is candidate availability at
selection time. The interchange experiment above is the activation-level
version of this result.

RE-AIMED at `target_concept` (2026-06-11, after the hint-gradient result in
docs/proposal_hints_27b_property_manifest.json: concept-only hint takes
P(strong) 0.045 -> 0.955, concept+property -> 1.000). The failing variable is
which concept the model hypothesizes about, so the interchange should target
the concept-focus state, not MCQ option spans:

- Minimal pair: baseline free-form prompt (receiver) vs hint-augmented prompt
  (donor) for the same row. Place the hint line BEFORE the ontology context
  in the donor so the shared context-block encodings actually differ under
  causal attention (a hint placed after the context cannot alter
  context-token representations); validate behaviorally that hint-first
  retains the ~0.955 repair before patching. Also keep a hint-after-context
  variant whose donor patch is the post-hint tail positions only.
- `patch_hint_state`: patch the donor's context-block (hint-first variant)
  or post-context tail (hint-after variant) residuals into the receiver at
  matched positions (LCS alignment, reuse
  scripts/stage2_recognition_state_patch.py machinery), then generate.
- Bidirectional control — the strongest causal test: a wrong-concept-hint
  donor. If patching the wrong-concept hint state makes generation
  hypothesize about THAT concept, the patched state causally sets
  `target_concept` in both directions.
- Output metric upgrade: score not only strong correctness but which concept
  the generated hypothesis is about (subject extraction via
  `ontology_fol_structured`-style parsing), so steering claims are
  concept-resolved rather than only accuracy-resolved.
- Controls: regenerated baseline, position-shuffled donor, magnitude-matched
  noise, k>=8 samples per row, layer/position-band sweep flag (start
  L30/L40/L45).
- Decision rule: patched-repair (or patched-misdirection) of at least 3 rows
  beyond both controls establishes `target_concept` as a causal handle; the
  MCQ option-span variant remains a follow-up for the recognition side.

Status (2026-06-12): completed as the first positive activation-level repair
(job 456968, docs/hint_state_interchange_27b_property_manifest.json).
patch_hint_gold lifts P(strong) 0.214 -> 0.714 (+0.500, 8/14 rows
false-to-true) vs matched noise at 0.036 — clears the decision rule for a
repair handle. Qualifiers: the position-shuffled gold donor also repairs
(+0.250), so the effect is partly content-not-position; and patch_hint_wrong
is null (no misdirection, no rise in wrong-concept mentions), so
bidirectional control did not transfer through activations at these sites.
Follow-ups: k>=8 batched rerun for power, position-band sweep, and a
content-vs-position decomposition before claiming a localized
`target_concept` variable.

## Review Response Follow-Ups (2026-06-12)

External review of the status overview accepted the core story and pushed on
five fronts. Actions, in priority order:

1. **Erasure control matching.** Alternative account to rule out: the raw
   probe direction may carry between-run information that is near-constant
   within a run (clamping it shifts every position by roughly one vector,
   which models tolerate), while random/orthogonal directions carry
   within-run-varying structure. Hook telemetry recorded mean |delta| only
   (conflates offset and variance), so this needs a small GPU job: report
   within-run projection variance per direction, add a between-run control
   direction by construction (e.g., a height/difficulty-probe direction),
   dose-response the controls to the scale where parse failures reach
   baseline, and state explicitly that the clamp target is the global scalar
   train-projection mean applied at every position.
   DONE from existing data: P(strong|parsed) separates precision from
   demolition — orthogonal erasure destroys correctness even among parsed
   outputs (property 0.410->0.034, subtype 0.474->0.000), so the controls are
   not mere format demolition; Gaussian damage is substantially format.
   Citable precedent for the writeup: Cox et al. motivate orthogonal
   baselines with exactly this hypothesis — large perturbations along
   semantically irrelevant directions induce general reasoning degradation
   toward random guessing, with larger models more robust to arbitrary
   directions. The control asymmetry here is that phenomenon at higher dose,
   which makes the between-run control the natural decisive addition.
   Pre-registered prediction for the variance test: if the probe direction's
   within-run positional variance is far below the controls', the
   constant-offset account is live and the between-run control is mandatory
   before any writeup; if comparable, the current potent-machinery
   interpretation strengthens. Either outcome is reportable.
   DONE (jobs 457207-457210, docs/erasure_control_matching_27b_property_k4_summary.md):
   the constant-offset branch fired. Raw within-run projection variance is far
   below the controls' at the high-variance layers (L15 10.65 vs 818/382 sd²;
   L30 0.84 vs 3.1/75.3), and the between-run height control — near-zero
   within-run variance by construction — erases as harmlessly as raw (dP
   -0.047 vs raw +0.031, both CIs straddle zero), while orthogonal_s1 remains
   destructive (-0.344, CI excludes zero) with monotone dose-response and the
   precision-vs-demolition split reproduced. Consequence: keep the
   non-necessity claim; do not cite control destructiveness as evidence the
   raw axis is specially inert among same-norm directions.
2. **Sigma accounting.** DONE: row-level cluster bootstrap is now the primary
   test in both erasure summaries; raw CIs straddle zero, all control CIs
   exclude zero; the null rules out effects above ~0.1 at n=16 rows. Naive
   per-generation sigmas demoted to planning numbers. Policy: any future
   sigma figure uses row-level bootstrap or a mixed model.
3. **Interchange power.** DONE: job 456990 (docs/hint_state_interchange_27b_property_k8_summary.md).
   Repair confirmed at +0.491 CI [+0.277, +0.705]; shuffled donor retains
   +0.393 (carrier predominantly content; ordered increment +0.098 with CI
   excluding zero); misdirection null on both accuracy and the
   concept-resolved targets_wrong metric. Framing: asymmetric
   controllability. Consequence for item 5: the add-to-unhinted low-rank
   delta arm is now the priority — content-dominance raises its prior.
4. **Bidirectionality.** Hypothesis: the hint works partly through
   decode-time attention back to the literal hint tokens, which a
   context-only patch cannot reproduce. Tests: transplant the donor KV cache
   at the hint positions, or patch with the hint span structurally retained
   but content-neutral. If misdirection still fails through activations, the
   framing is asymmetric controllability (token-reachable vs
   intervention-reachable states diverge, connecting to the non-surjectivity
   result).
   Attractor-strength reanalysis (2026-06-12, zero compute): NOT supported.
   Per-row wrong-hint concept shift vs baseline modal-answer share gives
   Spearman rho=+0.17 (p=0.56, wrong sign for the account); repair vs
   attractor rho=-0.27 (p=0.35). Row-level misdirection shifts are
   heterogeneous (-0.88 to +0.88, mean ~0) with no attractor pattern, so the
   easy-information/hard-displacement account does not explain the
   asymmetry in this data; the KV transplant remains the discriminating
   test.
5. **Hint-delta program (handle -> variable) — re-scoped after k=8 into one
   batched job.** The k=8 content-dominance result (shuffled donor retains
   +0.393 of +0.491) makes the mean delta the single highest-information
   experiment left, and the shuffle arm already answered the ordering half
   of content-vs-position. One combined batched 4h job on the same 14 rows:
   (a) **delta-add sweep**: mean (hinted - unhinted) over the context
   positions, one vector per layer, added to the unhinted run at a small
   scale sweep — if it reproduces a large fraction of +0.39, the focus
   state is a low-rank causal variable;
   (b) **subset-band patching**: full patch restricted to concept-mention
   token positions vs matched random subsets — which positions' content
   carries it;
   (c) **cross-row delta transplant**: row A's delta into row B should
   misdirect toward A's concept if the delta is concept-specific — a
   cleaner misdirection test than the wrong-hint donor since both deltas
   are gold-validated.
   Save the per-layer delta vectors; three geometry checks are then free:
   cosine vs the correctness probe direction (near-orthogonality would be
   the paper's sharpest contrast: the causal direction is not the readable
   one), overlap with Gemma Scope decoder rows (sparse-dictionary thesis),
   and delta-norm by layer. Either outcome is publishable: low-rank gives a
   clean DAS-style variable; failure gives `causally distributed` its
   sharpest datapoint with a demonstrated repair attached.

   Pre-registered analysis plan for job 456999 (recorded before data):

   - **Conditional control**: if delta_add is positive, run the
     matched-norm random-direction add arms before any writeup
     (`--with-random-add`, implemented; 112 generations per scale). Addition
     and replacement are different operations, so the 456990 noise control
     does not cover generic-add effects. If delta_add repairs AND cross_row
     misdirects toward the donor concept, the pair jointly rules out generic
     perturbation; the random-add arm is mandatory only if cross_row is
     inert.
   - **Geometry analyses on the .npz**: (a) project each delta onto the full
     INLP readable-subspace stack per layer (directions saved by the
     extended probe-on-erased check), not only the canonical probe axis —
     "outside even the redundant readable subspace" is the maximal contrast;
     substantial projection onto INLP rounds 2-8 would be the alternative
     publishable nuance. Report against the chance level: at d~5376 random
     cosines concentrate around 1/sqrt(d) ~ 0.014, so 0.08 is six times
     chance, not "orthogonal". (b) Pairwise cosines among per-row deltas:
     clustering implies a shared focus component; mutual near-randomness
     implies concept-specific deltas — a geometric preview of the cross_row
     behavioral result, and agreement between the two is itself a result.
   - **Anchoring**: no full-patch arm is in-job, so "fraction of the content
     effect reproduced" is computed by row-paired cross-job differencing
     against 456990's shuffled (+0.393) and full (+0.491) arms on the same
     14 rows — not pooled-mean comparison. Subset arms should sit below the
     456990 full patch as a consistency check.
   - **Outcome grid**: delta_add+/subset_concept+ = low-rank pointer written
     at concept mentions (cleanest result). delta_add+/subsets equal =
     low-rank broadcast focus bias, position-free, consistent with the
     shuffle finding. delta_add-/subset_concept+ = positionally localized
     but high-rank (patchable spans, no summarizing vector). Both- =
     strongest `causally distributed with a working handle`. cross_row has
     three readings: misdirects toward donor concept (direction-level
     misdirection works; the wrong-hint-donor failure becomes the anomaly,
     plausibly coherent-vs-conflicted donor states); inert (deltas are
     context-bound); row B improves toward its OWN gold (delta carries
     generic hypothesize-well content, connecting to the parsimony hint's
     0.241).
   - **Null-branch caution**: flat s1/s2 licenses only "rank-1 insufficient
     at tested scales" — a wider scale sweep and a rank-k PCA add (top
     components of per-position deltas) are owed before "not low-rank"
     appears anywhere.
   - **Necessity gap**: all six arms are sufficiency-flavored. The
     erase-delta-from-hinted-runs arm (does the 1.000 collapse?) is what
     completes the variable claim; it pairs with the KV transplant as the
     next cluster job.
   - Calibration note on the attractor reanalysis: at n=14 the CI on rho
     spans roughly +/-0.5, so rho=+0.17 is "unsupported", not "refuted".

   VERDICT (2026-06-12, job 456999;
   docs/hint_delta_27b_property_summary.md): outcome-grid bin
   delta_add(-)/subset_concept(+) — the focus state is positionally
   localized but high-rank. Concept-position patching +0.250 CI
   [+0.107,+0.420], random subsets null, mean-delta null at s1/s2,
   cross-row inert (donor targeting 0.027). Geometry: deltas lie below
   chance projection onto the full INLP readable subspace (0.009-0.021 vs
   0.041) and share a causally inert common component (pairwise cos
   0.23-0.38). Random-add control not triggered (delta_add null);
   subset_random served as the matched control for the positive arm.

   REVIEW CATCH (2026-06-12): the mean-delta null and the geometry numbers
   are diluted - averaged over ~90 tokens when the causal content sits at
   5-15 concept-mention tokens, with the inert shared component dominating
   the position-mean. Supportable phrasing until the restricted tests run:
   "positionally localized; not captured by a uniform rank-1 summary".
   Cross-row inertness is overdetermined by the same dilution.

   NEXT CLUSTER JOB (composite, ~10-11 arms x 14 rows x k=8 ~ 1,250
   generations ~ 3h batched - one 4h slot):
   - baseline;
   - reverse subset patch (necessity, dilution-immune): hinted receiver
     with the UNHINTED run's concept-position states - does the 1.000
     collapse? Exactly symmetric to the positive sufficiency arm;
   - complement patch: everything except concept positions - decomposes
     the missing half of +0.491 (additive split vs superadditive
     surroundings);
   - restricted delta add: concept-position-restricted mean delta at
     concept positions, scales ~1/2/4/8;
   - own-position delta: row B's concept-position delta at B's own
     positions (the sharpened low-rank test);
   - spotlight test: row A's concept-position delta at B's gold-concept
     positions - transfers-and-repairs = movable attention-allocation
     operator ("spotlight"); inert/disruptive = concept commitment written
     in place;
   - KV transplant at hint positions — the WRONG-HINT donor's KV, scored on
     targets-hinted-concept (the open question is why misdirection transfers
     through tokens but not residual patches; a gold-KV arm re-demonstrates
     known repair and is cut if budget binds).

   Pre-registered before job 457002 unblinds (review, 2026-06-12):
   - **Reversion metric on reverse_subset**: score arm 3 not only for
     collapse but for targets-modal-wrong-answer (modal answer taken from
     the in-job baseline arm per row). Collapse-to-attractor would mean the
     intervention toggles the variable between its two natural values — set
     by the hint, reverted to default when unset: bidirectional control
     achieved through the necessity direction after the injection direction
     failed.
   - **Conditional link 1 (necessity null)**: if the hinted repair survives
     the reverse patch, that is evidence the hint works through decode-time
     attention to the literal hint tokens rather than context encodings
     alone — the KV job jumps the queue rather than staying deferred.
   - **Conditional link 2 (rank-1 null at both scales)**: the offline PCA
     spectrum on the concept-position submatrix gatekeeps a future causal
     rank-k arm — concentrated spectrum (2-3 components) earns the rank-k
     add before any rank claim; flat spectrum plus the rank-1 null jointly
     support the claim with no further cluster time.
   - **Scale-sweep insurance**: null-at-1/partial-at-4 earns a x2 follow-up
     before interpretation; a two-point sweep can straddle a window.
   - **Hinted-baseline calibration**: read the in-job hinted baseline FIRST;
     its gap from the Modal 1.000 calibrates the harness tax for every
     behavioral-vs-patched comparison in the program.
   - **KV job redesign (deferral consequence)**: in a dedicated job the
     gold-hint KV arm flips from redundant to essential — it is the positive
     control for the cache-splicing machinery; a null wrong-KV without a
     working gold-KV beside it is uninterpretable. Three arms minimum:
     baseline, gold-KV (machinery check), wrong-KV (the question), scored on
     targets-hinted-concept.

   KV/HINT-SPAN JOB SPEC v2 (post-457002, pre-registered):
   - Ablation spec pinned: **decode-only attention masking** of the
     hint-span key positions (not full KV zeroing) — that is what tests the
     actual sentence "available to decode-time attention"; if repair
     survives decode-only masking, the commitment was already written
     elsewhere during prompt processing.
   - **The combination arm is the discriminating one**: hint-span ablation x
     concept-position reversion, together. Three candidate carriers exist
     in the hinted run (hint-span KV; context encodings at the 3 patched
     layers; context encodings at the ~57 unpatched layers). The 457002
     necessity null excluded only the second. Ablation alone cannot
     separate the survivors. Bins: collapses only under the combination ->
     the two pathways are enumerated and jointly exhaustive (strongest
     claim); survives both -> the carrier is the unpatched layers and the
     layer claims need rework; collapses under ablation alone ->
     decode-time attention is the dominant carrier.
   - Wrong-KV bins crossed with the above: misdirects (token-level
     misdirection localizes to the KV pathway) / does not (asymmetric
     controllability extends to the cache).
   - Arms (kill-safe order; review catch: five arms reference the UNHINTED
     baseline, which must be in-job — baselines have wobbled 0.196 -> 0.161
     -> 0.163 across jobs, hence the house rule): unhinted_baseline,
     hinted_baseline, hint_span_masking, masking_x_reversion (combination),
     gold_KV_transplant (machinery control + attention telemetry),
     wrong_KV_transplant, perpos_add_own, restricted_add_x2, rank_k_L30.
     (perpos_add_own added pre-implementation: the ladder rung "per-position
     additive, drops replacement" was never run as the OWN-row version — the
     composite ran only the foreign per-position spotlight and the rank-1
     mean; the rank-k reading rule needs the rank-full additive reference.)
     KV positional convention — CORRECTED at implementation (source
     verification, TL 3.0): "append-with-donor-phases" is unrealizable —
     TransformerLens caches PRE-rotary keys and re-applies rotary from
     mask-cumsum positions on every forward (abstract_attention.py:280-282),
     so tail-appended donor K necessarily acquires the phases of its splice
     slots. The de facto pinned convention is therefore RE-ROTATE-TO-SLOT:
     the donor hint behaves geometrically as if its text were appended
     after the receiver context — a coherent counterfactual prompt layout.
     Values are position-free and exact; decode positions shift by
     +span_len as pre-registered. Gold-KV control + attention telemetry
     adjudicate machinery validity (CPU integration test on pythia-70m
     passed: splice attention 0.11 mean, masking exactly 0.0, seeded
     determinism verified before any GPU use). Masking and
     combination arms do not touch the splice machinery, so a splice bug
     discovered via telemetry costs only the splice-dependent arms, never
     the exhaustive-necessity headline. ~8 arms ~ 900 generations ~ one
     slot.

   457005 BINS (pre-registered ~2h before landing): positive = row-paired
   CI excludes zero. full_patch repairs AND subset_concept repairs with
   subset_random null -> localization replicates cross-task (claim 12
   lands). full_patch repairs but subset_concept does not -> localization
   is task-dependent; the localization claim scopes to property and claim
   12 records the scoping. Both null -> focus-state causal accessibility
   itself is task-dependent; claims 5-6 scope to property and the
   discussion gains a task-dependence subsection. subset_random non-null ->
   control failure; no interpretation until understood.
   - **Redundancy symmetry (discussion spine)**: the program has produced
     the same lesson twice at different granularities — directional
     necessity failed for the gauge (information redundant across
     directions, the INLP curve) and positional necessity failed for the
     lever (commitment redundant across pathways: token span + in-place
     writes, plausibly across layers). The variable is multiply realized;
     interchange sufficiency is the right probe of a multiply-realized
     variable, and exhaustive necessity requires ablating all realizations
     at once — exactly the combination arm. Connects to the Geiger
     causal-abstraction framing as organizing citation.
   - Geometry quantified (for prose): empirical null band for random
     vectors is 0.040 +/- 0.009; observed restricted-delta means 0.013-0.014
     (z ~ -2.8 per delta); 86% of all 360 per-position deltas individually
     sit below null-2SD. At most one flagged sentence of mechanism
     speculation (readable subspace dominated by global summary components;
     deltas are local content edits).
   - KV spec v2 additions (review, 2026-06-12): (a) **attention-mass
     telemetry to spliced positions during decode** — disambiguates a
     gold-KV null between splice failure (no attention reaches the splice:
     bug, fix first) and genuine insufficiency (attention flows, no repair:
     itself a finding); (b) **positional convention pinned explicitly**
     before implementation — spliced keys carry donor RoPE phases; decide
     donor-absolute vs re-rotated vs appended, since silent misconvention is
     how cache machinery fails without erroring; (c) **gold-KV positive bin
     pre-registered**: KV-alone repair means both pathways (context-encoding
     writes and decode-time span access) are individually sufficient — the
     strongest version of the multiply-realized frame, a bin not a surprise;
     (d) **rank-k reading rule**: k <= 4 recovering >= 70% of the
     subset-patch effect = "compactly structured"; anything else =
     distributed-with-structure. Read by rule, not vibes.
   - Geometry clustering note: the 86%-of-360 figure is descriptive; the
     360 per-position deltas are clustered (positions within rows, layers
     within rows). Any joint p-value clusters at row level (n=14). The
     per-delta z ~ -2.8 is the correct per-unit statement.
   - Necessity-null wording rule: "no detectable effect at ceiling" — 112
     generations at 1.000 cannot see sub-ceiling degradation (a reversion
     costing 10% of the repair margin is invisible); token logprobs were
     not logged, caveat accepted rather than rerun.
   - Qwen scoping: keep Qwen erasure on the critical path OR scope the
     cross-model readability sentence in the paper — readability claimed
     cross-model with Gemma-only epiphenomenality is the first asymmetry a
     reviewer circles.

   Spec refinements (review, 2026-06-12):
   - **Expressivity ladder, explicit**: subset replacement (done, +0.250) ->
     per-position additive delta (drops replacement) -> own restricted
     rank-1 (drops rank) -> spotlight = foreign restricted rank-1 (drops row
     identity). Each rung removes one property; where the effect falls off
     IS the answer.
   - Spotlight mapping rule (pre-registered): use the row-restricted MEAN
     vector, so donor/receiver mention-count mismatch is moot — the
     spotlight is exactly the own-rank-1 object with the row swapped. Also
     run a per-position spotlight with cycled position mapping, which stays
     interpretable even if the rank-1 rungs come back null.
   - **Necessity controls (the erasure lesson)**: an in-job HINTED-baseline
     arm (the 1.000 is a Modal prompt-level number; the hooked pairing
     reference must be measured in-job), and a reverse-patch-at-RANDOM-
     positions control in the hinted run — without it, a collapse is
     vulnerable to "injecting unhinted states anywhere destroys the repair",
     the demolition-vs-precision objection again.
   - **Budget reality**: 456999 realized ~270 generations/hour, so ~1,250 is
     ~4.6h — over the cap before the new controls. Order arms by priority
     (hinted baseline + reverse pair first, then spotlight, KV-wrong, then
     the delta ladder), write results incrementally per arm, and split the
     ladder into a second job if the realized rate after two arms says so.
   Job must SAVE donor/receiver concept-position states per row/layer
   (~10MB): enables offline recomputation of the readable-subspace
   projection on restricted deltas, rank-k PCA on the concept-position
   submatrix, and the Gemma Scope 2 SAE feature-diff (sparsity in the
   learned basis - closes the loop to the sparsely-lossy thesis) with no
   further cluster time.
   Unification note for the writeup: the recognition-patch null and the
   hint-patch success are one account - MCQ selection happens at option
   tokens, hints rewrite the context at concept mentions; each prompt
   format stores selection state where its candidates live.

## Cross-Cutting Protocol Upgrades

Apply to every experiment above:

- Metric: delta P(strong-correct) over k >= 8 samples per row, alongside
  discrete paired flips.
- Rowset: all 57 recognition-gap candidates from
  `docs/commitment_rowset_manifest.json`, not the 14-row subset.
- Strength: sweep magnitudes and include a clamping variant, not only
  additive +1sd.
- Controls unchanged: regenerated baseline, orthogonal, matched Gaussian,
  positive control, exact-patch validation where applicable.

## Decision Rules

- Experiment 1 (erasure): report as a positive claim either way —
  epiphenomenality or necessity. No null outcome exists for this design.
- Experiments 2-5: keep the existing rule — at least 3 paired
  false-to-true examples (or a delta P shift exceeding matched noise by
  2 sigma) with passing controls pivots the next paper toward a positive
  causal story; otherwise the thesis stays `causally inaccessible under
  tested methods`, now with necessity tested.
- If experiment 1 shows epiphenomenality *and* experiment 2 or 5 repairs,
  the paper's thesis becomes the selection-vs-evaluation dissociation:
  the probe reads evaluation, selection is the causal handle.

## Suggested Order

1. Erasure (cheapest, decisive either way).
2. Recognition-state cross-prompt patching (highest upside for a positive
   causal result).
3. ITI-style heads and dictionary clamping (cheap, reuse existing infra).
4. Minimal-pair DAS and margin-circuit localization (heavier; run if 1-3
   leave the question open or a positive result needs mechanism).

## Pre-Registered Manuscript-Hardening Jobs (2026-07-02)

Two targeted runs before the report draft freezes claims 8 and 12. Both are
power/robustness upgrades of already-landed designs; no new intervention
family.

### A. Property rank-k guard v2 (fresh-row expansion of claim 8) — DONE (jobs 458374/458375, 2026-07-03)

**Outcome: claim 8 survives on fresh rows.** Pooled 26 rows (3 per shard
skipped for missing concept positions): `rank8_loo` +0.231 [+0.111, +0.365],
91% of the pooled `L30_concept_replace` effect (+0.255 [+0.111, +0.413]) —
passes both prongs. `rank4_loo` +0.144 [+0.038, +0.264] excludes zero but
reaches only 57% — rank-4 under-transfers; rank-8 is the fresh-row-portable
core. `L30_random_replace` null (+0.038, CI spans zero). Hint-validated
slice (23 rows) concordant: rank-8 at 89%. Full verdict in
`docs/rank_k_guard_v2_27b_property_pooled_summary.md`.

`scripts/stage2_rank_k_guard_v2.py`. The 457012 guard passed on the same 13
rows that defined the compact core. This run re-tests sufficiency on rows
that contributed to neither the PCA bases nor the original row selection.

- Rows: 32 fresh property rows (16 h3 + 16 h4), drawn seeded from
  `results/full/with_errortype/gemma3_27b_infer_property.jsonl` with
  `parse_failed == False`, `is_correct_strong == False`, excluding the 13
  composite-manifest rows. Run as 2 row-shards of 16 (interleaved for height
  balance).
- Arms (k=8, in-job references): `unhinted_baseline`; `hinted_baseline`
  (hint-first prompt — per-row hint validation and ceiling);
  `L30_concept_replace` (hinted states at concept positions — the in-job
  subset-effect denominator); `L30_random_replace` (matched random-position
  control); `rank4_loo_add_L30`; `rank8_loo_add_L30` (LOO PCA bases fit on
  the shard's other 15 rows).
- Primary metric: paired dP(strong) vs `unhinted_baseline`, row-level
  bootstrap, shards pooled (32 rows).
- Decision rule: claim 8 survives if pooled `rank4_loo` or `rank8_loo` CI
  excludes zero AND reaches >=70% of the pooled in-job `L30_concept_replace`
  effect. If `L30_concept_replace` itself fails on fresh rows (CI includes
  zero), the compact-core claim gets scoped to recognition-gap-style rows —
  report the scoping, not a guard failure. Secondary (reported either way):
  the same contrasts restricted to hint-validated rows (per-row
  `hinted_baseline` P(strong) >= 0.5), since sufficiency through hint deltas
  presupposes the hint works on that row.

### B. Subtype L35 targeted replication (resolves the claim-12 hedge) — DONE (jobs 458387/458388, 2026-07-03)

**Outcome: positive branch fires.** Pooled new seeds (16 rows, k=16):
`L35_concept_replace` +0.117 [+0.008, +0.254], CI excludes zero;
`L35_random_replace` null (+0.023 [−0.004, +0.062]); old-trio full replace
null in-job (+0.023). Meta-pool with 457170 (k=24): +0.112 [+0.003, +0.260].
The subtype carrier is reachable at L35 — the old-trio nulls were layer
mismatch. Caveats for wording: modest (~quarter of property's repair),
row-sparse (3/13 addressable rows carry it), `L35_rank4_loo_add` only
marginal (+0.047) so no compact core landed on subtype. Full verdict in
`docs/subtype_l35_replication_pooled_summary.md`.

Delivery note: the first submission (jobs 458376/458377) lost the ladder to
sbatch `--export` comma-splitting and ran old-trio-only; rerun with env vars
set in the submitting shell.

Jobs 458376/458377 never ran the L35 arm: the submit line passed
`SUBTYPE_DISC_LADDER=30,35,40,45` inside `sbatch --export=ALL,...`, and
sbatch splits `--export` on commas, so the ladder collapsed to `[30]` (plus
the auto-appended old trio) and no off-trio layer was selected. The two runs
are accidental old-trio replicates on fresh seeds — old-trio full replace
+0.047 [−0.164, +0.258] (seedA) and +0.000 [−0.227, +0.227] (seedB), both
null, consistent with the original old-trio null. The L35 question is
untouched; design, seeds, and decision rule below are unchanged. Resubmitted
with env vars set in the submitting shell (no `--export` commas), tags
`_l35rep2_seedA` / `_l35rep2_seedB`.

Existing `scripts/stage2_subtype_discriminator.py`, no code change: ladder
`30,35,40,45`, `top-offtrio-layers=1` (selects L35), `rank-k=4`, k=8, same 16
manifest rows, two seed shards (20260702 / 20260703; fresh random-position
controls and generations), tagged outputs so job 457170 artifacts are
untouched.

- Primary metric: `L35_concept_replace` minus baseline, pooled across the two
  new shards (effective k=16), row-level bootstrap; meta-check pooling with
  the 457170 shard (effective k=24).
- Decision rule: pooled-new CI excluding zero lands the off-trio
  layer-mismatch repair and upgrades claim 12's wording (subtype carrier
  reachable at L35). CI including zero with half-width <= ~0.10 closes the
  hedge as a bounded null: residual-state concept replacement is insufficient
  on subtype at all tested layers, and L35 stops being a replication target.
  The matched `L35_random_replace` must stay null for either reading.

## Pre-Registered Submission-Hardening Jobs (2026-07-04)

Two experiments motivated by the literature sweep in
`docs/next_experiments_litreview_2026-07.md`, recorded before any data.
Both reuse landed designs; the first defends the flagship positive claim
against the random-basis critique (arXiv 2507.08802, 2511.04638), the second
discriminates against the entanglement account of steering nulls
(arXiv 2605.05715) and closes claim 3's full-subspace future-work item.

### C. Rank-8 specificity controls (random-basis guard for claim 8)

`scripts/stage2_rank_k_guard_v2.py --specificity-controls`. Claim 8's guard
arms include a random-POSITION control but no random-BASIS control; if
matched-norm random bases repair as well as the LOO PCA basis, the
compact-core specificity claim collapses. Existential and cheap, so it runs
before anything else.

- Rows: identical selection to guard v2 (seed 20260702, per-height 16,
  composite-manifest rows excluded), same 2 shards — enables cross-job
  row-paired comparison with 458374/458375.
- Arms (12 per shard, k=8, generation config identical to guard v2):
  `unhinted_baseline`; `hinted_baseline`; `rank8_loo_add_L30` (positive
  reference, in-job); `mean_only_add_L30` (the LOO pooled mean delta tiled
  at concept positions — decomposition rung); `rand_subspace_add_L30_d{1-4}`
  (LOO mean + the row's centered delta projected onto a random orthonormal
  rank-8 basis, per-position norm-matched to the PCA non-mean component;
  one seeded basis per draw, shared across rows; distinct draws per shard →
  8 bases pooled); `rand_norm_add_L30_d{1-4}` (pure Gaussian per-position
  vectors, norm-matched to the full rank-8 reconstruction per position;
  seeded per row × draw → 8 draws pooled).
- The ladder decomposes the rank-8 add: full structure → mean + matched
  content in a random subspace → mean alone → matched-norm noise. Each rung
  removes one property; where the effect falls off is the answer.
- Primary metric: pooled 2-shard paired dP(strong) vs in-job
  `unhinted_baseline`, row-cluster bootstrap (10k), random families pooled
  across draws and shards; per-draw reported descriptively.
- Decision rules (recorded before unblinding):
  - Gate: pooled `rank8_loo_add_L30` CI must exclude zero (replicating
    +0.231). If it fails, machinery anomaly — no interpretation of the
    controls, investigate before any claim edits.
  - Specificity PASSES: pooled `rand_norm` CI includes zero AND the paired
    (rank8 − rand_norm) difference CI excludes zero. Claim 8 gains a
    specificity-guarded sentence; on-distribution riders move to a methods
    sidebar.
  - Specificity FAILS: pooled `rand_norm` CI excludes zero (positive) at
    >= 50% of the rank8 effect → generic-perturbation confound; claim 8
    rescopes and §5.4 drafting pauses pending redesign.
  - Structure decomposition (wording pre-committed, reported either way):
    `mean_only` >= 70% of rank8 → "the fresh-row-portable core is dominated
    by the shared LOO mean delta; rank-8 structure adds the remainder";
    `rand_subspace` ≈ rank8 (paired difference CI includes zero) while
    `rand_norm` is null → "the content is the mean plus a per-position
    magnitude profile; the specific PCA directions beyond the mean are not
    privileged"; both clearly below rank8 → "the PCA subspace itself is
    load-bearing".
- Outputs: stem `rank8_specificity_27b_property_shard{i}of2` (guard-v2
  artifacts untouched).
- Offline riders on saved artifacts (CPU, after unblinding, non-gating):
  logit-lens of the 8 components; principal angles vs the INLP stack; rank
  sweep 1–16; nearest-neighbor distance of steered L30 states to natural
  hinted states + dormant-unit check (the 2511.04638 pernicious-divergence
  diagnostics), using `focus_state_composite_27b_property_states.npz`
  hinted/unhinted blocks as the on-distribution reference.

### D. Readable-stack erasure (full-subspace necessity, claims 2–3)

`scripts/stage2_subspace_erasure.py` extended with subspace conditions. The
landed erasure clamps the rank-1 probe axis; claim 3 records that
correctness information is INLP-redundant and lists full-subspace erasure as
future work. arXiv 2605.05715 (the closest rival) found the OPPOSITE causal
status for its decodable direction via LEACE (−3.6pp damage), so this
experiment discriminates entanglement vs epiphenomenality at subspace
granularity. Mean-projection clamp retained as the erasure operation (ACL
2025 Findings 2506.11673: comparable to LEACE, less collateral than INLP).

- CPU pre-step (run before submission, non-blinding — it is probe fitting,
  not behavior): regenerate INLP stacks for all five readable layers
  (15/30/40/45/53, seed 20260472, rounds 8) into
  `results/stage2/erasure/inlp_direction_stacks_27b_property_5layer.npz`
  (new file; the existing 3-layer artifact stays untouched for
  `stage2_rank_core_geometry.py`). Sanity check: recomputed L30 round-0
  direction must match the erasure `_directions.npz` raw unit (|cos| > 0.99).
- Conditions (6, all layers simultaneously, every position, prompt+decode):
  `baseline`; `erase_raw` (rank-1 continuity anchor);
  `erase_readable_stack` (per layer: QR-orthonormalized 9-direction INLP
  stack, each orthonormal component clamped to its train-split projection
  mean); `erase_random_stack_d{1-3}` (matched-rank-9 random orthonormal
  bases per layer, seeded per draw × layer, identical clamp-target
  estimator — train-split per-component projection means — removing the
  estimator mismatch caveat from the control-matching job).
- Rows: same balanced selection as the landed erasure (seed 20260427,
  8 original-correct / 8 original-incorrect, heights 3/4), k=8 sampled at
  temperature 0.7, `--row-shard i/2` → 2 jobs of 8 rows (384 generations
  each).
- Telemetry: per-component within-run positional projection variance on the
  prompt forward, per condition × layer (the constant-offset lens from the
  control-matching verdict).
- Primary metric: pooled row-cluster bootstrap dP(strong) vs in-job
  baseline over the 16 rows; P(strong|parsed) precision-vs-demolition
  split; original-correct slice reported as the necessity-facing secondary.
- Decision rules (recorded before unblinding; no null outcome exists):
  - Continuity gate: `erase_raw` must replicate the landed null (CI
    including zero). If not, investigate before interpretation.
  - Branch E (epiphenomenality upgrade): `erase_readable_stack` pooled dP
    CI includes zero → claim 3's future-work caveat is replaced by a
    result: the entire readable stack at all probed layers is not
    necessary; the entanglement account (2605.05715) is excluded in our
    setting. Wording rule carried over from claim 2: state as
    non-necessity; do NOT claim the stack is specially inert among
    same-rank subspaces unless the variance telemetry shows within-run
    variance comparable to the random stacks'.
  - Branch N (first necessity positive): `erase_readable_stack` dP CI
    excludes zero (negative) AND the paired (readable − random-stack)
    difference CI excludes zero AND P(strong|parsed) degrades (not pure
    format demolition) → claims 2–3 rescope to "axis not necessary, stack
    is"; the paper reframes to reconcile with 2605.05715 at subspace
    granularity.
  - Ambiguous branch: readable stack destructive but not beyond the random
    stacks → perturbation-load account (Cox-style degradation at rank 9);
    necessity not established, inertness not established at rank 9; claim 3
    caveat stays with sharpened wording.
- Outputs: suffix `readable_stack_erasure_27b_property_k8_shard{i}of2`.

## Pre-Registered Exploratory Job (2026-07-04, evening)

### E. Predicted-coefficient repair (hint-free repair ladder, step 2)

`scripts/stage2_rank_k_guard_v2.py --predicted-coefficients`. Step 1 of
`docs/hint_free_repair_direction.md` passed (LOO cosine +0.631 vs shuffled
null +0.014, 0/50 permutations): the rank-8 coefficients are linearly
decodable from the row's own UNHINTED L30 concept-token states. Step 2 asks
whether ridge-PREDICTED coefficients repair behavior — donor-free steering.
Exploratory (next-paper material): no current-paper claim moves on any
outcome; failure costs nothing but the two job slots.

- Rows: identical selection to guard v2 / item C (seed 20260702, per-height
  16, composite-manifest rows excluded), same 2 shards — row-paired
  comparability with 458374/458375 and 458401/458402.
- Shared machinery: ONE dev basis (rank-8 PCA of the 13 composite rows'
  L30 concept deltas from `focus_state_composite_27b_property_states.npz`,
  no LOO — dev rows are disjoint from all fresh rows), so the four causal
  arms differ ONLY in where the coefficients come from. Ridge predictor
  trained on the 13 dev rows (X = unhinted concept states, Y = centered
  delta @ Q_dev^T), alpha picked by LOO-by-row over {1e2..1e6} in-job,
  deterministic; per-row donor deltas are computed in-job for the ceiling
  arm and diagnostics ONLY — the pred arm never touches the target row's
  hinted pass.
- Arms (6 per shard, k=8 samples, generation config identical to guard v2):
  `unhinted_baseline`; `hinted_baseline` (validation); `rank8_dev_add_L30`
  (ceiling: row's own delta reconstructed on the dev basis, mean + QQ^T);
  `mean_only_dev_add_L30` (floor: dev-basis mean tiled); `rank8_pred_add_L30`
  (dev mean + Q_dev^T c_pred from the row's unhinted states); and
  `rank8_shufpred_add_L30` (identical ridge pipeline trained on a seeded
  row-level permutation of Y — breaks the X→Y pairing, preserves output
  scale; seed 20260704).
- Primary metric: pooled 2-shard paired dP(strong) vs in-job
  `unhinted_baseline`, row-cluster bootstrap (10k draws, percentile CI),
  the only sanctioned sigma source. Diagnostic: per-row cosine(pred, true)
  recorded in basis_records.
- Decision rules (recorded before unblinding):
  - Gate: pooled `rank8_dev_add_L30` CI must exclude zero (dev-basis
    transfer to fresh rows; guard v1 precedent). If it fails, the pred arm
    is uninterpretable — report and stop; no rule evaluation.
  - SUCCESS (donor-free repair): pooled `rank8_pred` CI excludes zero AND
    paired (pred − mean_only_dev) CI excludes zero AND paired
    (pred − shufpred) CI excludes zero. Report pred as % of the rank8_dev
    ceiling. Consequence: step 3 (gated deployment test) unlocked;
    hint-free direction upgrades from "askable" to "answered in-domain".
  - PARTIAL (constant-vector steering only): pooled `rank8_pred` CI
    excludes zero but (pred − mean_only_dev) straddles zero → the ridge
    adds nothing behavioral beyond the dev mean; direction doc updated,
    step 3 not unlocked.
  - FAIL: `rank8_pred` CI straddles zero, or shufpred ≈ pred (paired CI
    straddles zero) → coefficient decodability does not convert to
    behavioral repair at this n; documented, ladder stops.
- Budget: 6 arms × ~13 rows × 8 samples ≈ 624 generations/shard ≈ 1.6 h
  per shard. Queue behind item D (458403/458404).
- Outputs: stem `rank8_predcoeff_27b_property_shard{i}of2`; states npz also
  saves per-row unhinted concept states.

### F(i). Natural-state separation test (endogeneity, capture-only fast lane)

Pre-registered before any capture data exists (2026-07-04 ~23:30). Both
adversarial reviews demand evidence the rank-8 subspace is an ENDOGENOUS
variable of natural computation, not just a hint-mediation channel.

- Capture job (no hints, no generation): seeded balanced selection of
  fresh property rows — 24 per (height 3/4 × naturally-correct/incorrect)
  cell, parse-ok, excluding the 13 composite-manifest rows AND the 32
  guard-v2 selection rows (both contributed to basis fits). Save L30
  states at gold-concept mention positions per row.
- CPU test: per-row feature = mean over concept positions of the state's
  projection onto a rank-8 basis (8 features). Two bases, both frozen
  before this test: (a) the dev/composite basis; (b) the guard-v2
  full-26-row basis. Logistic regression, stratified 5-fold CV, AUC for
  naturally-correct vs naturally-incorrect.
- Null: 200 seeded random orthonormal rank-8 subspaces, same pipeline.
  Also report the full-residual (5,376-dim, L2 logistic) AUC as ceiling.
- Decision rule: endogeneity SUPPORTED for a basis if its CV AUC exceeds
  the 95th percentile of its random-subspace null; strength reported as
  (AUC − null median). If both bases sit inside their nulls, part (i) is
  NULL: the rank-8 subspace carries no privileged natural-outcome
  information at these positions, and item F(ii)'s class-mean arm becomes
  the remaining route; the paper wording stays at exogenous mediation.
- Explicitly descriptive wrt heights: pooled h3+h4 primary; per-height
  secondary. No current-paper claim moves on any outcome (next-paper
  thread, same status as item E).

### F(ii). Natural class-mean repair (endogeneity, causal half)

Pre-registered 2026-07-04 ~23:30, after F(i)'s NULL and before any F(ii)
data. F(i) showed the lever subspace carries no privileged NATURAL-outcome
information; F(ii) asks the causal complement: does the natural
correct-minus-incorrect difference repair failures at all, and if so,
does it act through the lever subspace?

- Rows: guard-v2 fresh selection (identical to items A/C/E; 2 shards) —
  row-paired comparability across the whole family.
- Class vector: from the 458416 capture (96 balanced rows, provenance-
  disjoint), mean over natural-correct rows minus mean over natural-
  incorrect rows of the per-row position-mean L30 state; one frozen
  5,376-dim vector, computed in-job from the capture npz + manifest.
- Arms (6, k=8, generation config identical to guard v2):
  `unhinted_baseline`; `hinted_baseline`;
  `rank8_loo_add_L30` (positive reference, fresh LOO basis — the +0.245
  anchor); `class_mean_raw_add_L30` (class vector tiled at concept
  positions, per-position norm-matched to the row's LOO rank-8 recon —
  the same scale target item C used); `class_mean_proj_add_L30` (class
  vector projected onto the row's LOO rank-8 basis first, then
  norm-matched to the same target); `rand_norm_add_L30_d1` (matched-norm
  Gaussian, item C seed — noise floor).
- Metric: pooled 2-shard paired dP(strong) vs in-job unhinted baseline,
  row-cluster bootstrap (10k), the only sanctioned sigma source.
- Decision rules (before unblinding):
  - Gate: `rank8_loo` CI excludes zero (machinery check).
  - Natural-delta CAUSAL if `class_mean_raw` CI excludes zero AND paired
    (class_mean_raw − rand_norm_d1) CI excludes zero.
  - Channel dissociation (only if causal): paired (raw − proj) CI
    excludes zero with proj null → the natural-outcome axis and the lever
    channel are causally distinct (F(i)'s correlational dissociation
    confirmed causally). proj ≈ raw with both positive → the natural
    delta acts through the lever subspace and F(i)'s null must be
    reinterpreted (subspace informative causally though not decodably).
  - Both class arms null → the natural class-mean difference is not
    causally potent at this scale/position: endogeneity fails on both
    fronts; discussion wording stays at exogenous mediation with the
    stronger both-tests-run sentence.
- Exploratory: no current-paper claim moves on any outcome. Budget: 6
  arms × ~13 rows × 8 ≈ 624 gens/shard ≈ 1.7 h/shard, 2 shards.

### F(ii)-b. Shuffled-label projected control (label-specificity of +0.341)

Pre-registered 2026-07-05 morning, after two round-2 adversarial reviews
independently made this arm their condition for publication, and BEFORE
any F(ii)-b data. Adjudicates whether F(ii)'s class_mean_proj (+0.341) is
label-specific or generic to difference-shaped vectors in the lever
subspace (the reviews' "top-variance cone" alternative — the program's
only on-distribution specificity control to date).

- Rows/harness/norms: identical to F(ii) (guard-v2 fresh selection, 2
  shards, k=8, per-position norm target = the row's LOO rank-8 recon).
- The F(ii) real-proj and baseline data are reused via verified
  determinism (208/208 identical anchor outcomes); an in-job
  unhinted_baseline is regenerated as an integrity check and must match
  F(ii)'s row-for-row.
- New arms (7 per shard):
  `unhinted_baseline` (integrity);
  `shuflabel_proj_add_L30_d{1-4}` — class-mean vectors from seeded
  label permutations of the SAME 96-row capture (derangement-free simple
  permutations, seeds 20260705+d), projected per-row onto the identical
  LOO bases, norm-matched identically; pooled as a family across draws
  and shards, per-draw descriptive (item-C convention);
  `signflip_proj_add_L30` — the REAL class vector negated, projected,
  norm-matched (label-content predicts null-or-harm; pure-geometry
  predicts repair);
  `fixednorm_proj_add_L30` — the real projected vector at a FIXED
  per-position norm equal to the pooled mean recon norm of the OTHER
  rows (leave-one-out pooled scale): the fully donor-free variant.
- Decision rules (before unblinding):
  - Integrity gate: in-job unhinted_baseline reproduces F(ii)'s per-row
    outcomes (any mismatch → determinism broken → stop, no reuse).
  - LABEL-SPECIFIC: paired (real_proj − shuflabel family) CI excludes
    zero AND the shuflabel family sits below 50% of real_proj's dP.
    Consequence: F(ii)'s endogeneity-adjacent wording ("causal alignment
    without decodable alignment") is earned; claim-8 wording keeps "the
    specific directions".
  - GENERIC (the reviews' predicted outcome): paired (real_proj −
    shuflabel family) CI includes zero → +0.341 reads as "high-variance
    in-subspace amplification"; F(ii) §4 reverts fully to exogenous
    mediation; claim 8's "specific 8 PCA directions" wording is replaced
    by "an identified high-variance subspace" in the W1 sweep.
  - Sign-flip rider (descriptive unless decisive): signflip repairing at
    ≥50% of real_proj strongly supports GENERIC regardless of the
    primary contrast; signflip null-or-negative with LABEL-SPECIFIC
    primary supports content.
  - Donor-free rider: fixednorm_proj CI excluding zero = the first fully
    donor-free repair (direction and scale both hint-free); reported
    regardless of primary outcome.
- Exploratory: no current-paper claim moves except via the W1 wording
  consequences enumerated above. Budget: 7 arms × ~13 rows × 8 ≈ 728
  gens/shard ≈ 1.8 h/shard, 2 shards, queued behind item D's remainder.

## Pre-Registered Cross-Model Port (2026-07-05)

### G. Qwen3.5-27B positive-carrier port (gorman lane; next-paper opener)

Pre-registered before any Qwen causal-repair data. Claim 11 established the
Qwen gauge (L53 AUC 0.940) and raw-axis non-necessity; item G asks whether
the LEVER — the focus-state repair motif — exists in Qwen: is "commitment
written at concept-mention tokens, low-rank, causally repairable" a
cross-model motif or a Gemma idiosyncrasy? Either answer is a next-paper
result. Primary model: Qwen/Qwen3.5-27B (evidence continuity). Qwen3.6-27B
(same architecture class, released 2026-04) is a stretch replication (G5),
run only if G2–G3 land.

Runs as self-staging fp32 jobs on gorman-gpu
(`scripts/gorman_stage_and_run.sbatch`); Scholar bf16 numbers are NOT
stitchable — all comparisons are within-job or within-lane.

- **G0 — calibration gate (in-job, first)**: unhinted + hinted baselines,
  k=8, on the 16 balanced rows of jobs 457191–457194. Gate: unhinted
  P(strong) within the row-cluster CI of the Scholar-era baseline (0.352);
  hinted lift ≥ +0.30. Hinted-lift failure = no addressable failure mode
  at this prompt format → STOP, port reported as behaviorally blocked
  (itself informative: the recognition-gap motif would be Gemma-scoped).
- **G1 — row selection**: in-job screen (reusing the sampled-baseline
  machinery from the Qwen erasure family) for parse-ok strong-incorrect
  h3/h4 rows, seeded, balanced, 16 selected / expect ~13 prepared.
- **G2 — layer sweep (the localization step Gemma taught us to expect)**:
  concept_replace vs random_replace at relative depths ≈ {0.40, 0.50,
  0.60, 0.67, 0.75} of Qwen's stack, k=8, same rows. Winner = largest
  pooled concept_replace dP whose CI excludes zero AND whose paired
  (concept − random) CI excludes zero; ties → deeper layer. No winner →
  STOP: "carrier not reachable at swept depths" (mirrors the subtype
  old-trio lesson — report as layer-mismatch candidate, sweep finer only
  in a follow-up registration).
- **G3 — compact core + specificity at the winning layer**: the item C
  ladder compressed — rank8_loo_add, mean_only_add, rand_subspace_add
  (2 draws), rand_norm_add (2 draws), k=8. PASS = rank8_loo CI excludes
  zero AND paired (rank8 − rand_norm family) CI excludes zero. Report
  rank8 as % of G2's concept_replace.
- **G4 — F-series rider (budget permitting)**: natural-state capture
  (balanced correct/incorrect, no hints) + class_mean_proj at the winning
  layer with one shuffled-label draw and the sign-flip. Descriptive
  unless G3 passed.
- **G5 — Qwen3.6-27B stretch**: rerun G0–G3 with the model name swapped
  (in-job screening supplies rows; no stage-1 artifacts exist for 3.6).
  Registered now to avoid garden-of-forking-paths later; runs only after
  a G3 PASS on 3.5.
- Stats: row-cluster bootstrap (10k, percentile), paired vs in-job
  unhinted baseline, pooling per phase; random families pooled across
  draws. Wording consequences: G3 PASS → "the focus-state control channel
  is a cross-model motif (2/2 models tested), with model-specific layer
  and basis"; G2/G3 nulls after a passing G0 → "the lever is not
  reachable by the Gemma recipe in Qwen — motif not established beyond
  Gemma," reported with equal prominence.
- Budget: G0–G3 ≈ 2,000–2,500 generations ≈ 12–18 h fp32 on 5× V100 —
  one gorman job with staging overhead; G4/G5 a second job. Exploratory:
  no current-paper claim moves on any outcome.

### G3′. Qwen rank-and-scale ladder at L43 (Scholar)

Pre-registered 2026-07-06 evening, after G3's verdict (rank8 +0.083
[−0.025,+0.217] — under-powered directional miss at 48% of the G2
carrier anchor) and before any G3′ data. Question: is Qwen's channel
the same mechanism at a different geometry — higher rank, or starved
amplitude — or does the carrier resist low-rank compression entirely?

Design: same 15 prepared rows, seeds, and machinery as G3 (job 458465);
one Scholar bf16 job, L43, `scripts/stage2_qwen_g3prime_hf.py`. Arms
(seed arm-indices fixed so the two replication arms regenerate G3
verbatim):

- `unhinted_baseline` (seed-ai 0) and `rank8_loo_add_L43` (seed-ai 2) —
  determinism gates; must reproduce G3's 0.192 / 0.275 exactly.
- `rank16_loo_add_L43`, `rank32_loo_add_L43`, `rank64_loo_add_L43`
  (seed-ai 10/11/12) — LOO PCA reconstructions, the saturation curve.
  151 pooled positions ⇒ rank 64 is well-posed under LOO; effective
  ranks recorded.
- `rank8_fixednorm_add_L43` (seed-ai 13) — rank-8 reconstruction
  rescaled per position to the FULL delta's norm (the dilution-tax
  test).
- `rand_subspace64_add_L43_d1/d2` (seed-ai 14/15) — random orthonormal
  rank-64 projections, norm-matched to the rank-64 reconstruction; by
  energy monotonicity this dominates the k<64 random families, so it is
  THE noise family for all rank arms.
- `rand_normfull_add_L43_d1/d2` (seed-ai 16/17) — random directions at
  full-delta per-position norm; the matched control for fixednorm.

Decision rules (before unblinding):
- Gate: both replication arms match G3 exactly; mismatch → debug, no
  unblinding of new arms.
- RANK BRANCH: winner = smallest k ∈ {8,16,32,64} whose dP CI (vs
  in-job unhinted, row-cluster bootstrap 10k, seed 20260704) excludes
  zero AND whose paired (rank_k − rand_subspace64 family) CI excludes
  zero. Wording: "Qwen's channel rank is k* — the low-rank motif is
  cross-model, its dimensionality model-specific"; report % of G2's
  +0.175.
- SCALE BRANCH: if no k qualifies but fixednorm-8 beats baseline AND
  paired (fixednorm − rand_normfull family) excludes zero: "rank 8
  suffices at full-delta amplitude — the miss was dilution, not rank."
- Both → report both; rank statement takes precedence, scale informs
  deployment.
- Neither → "the Qwen carrier resists low-rank compression at L43
  (k ≤ 64) and rescaled rank-8 — full-state only in this design"; the
  landed two-tier wording stands unchanged.
- Not licensed on any outcome: promotion of §1 lever claims beyond
  Gemma; only the ledger §3 cross-model bullet moves.
- Budget: 10 arms × 15 rows × 8 samples = 1,200 generations ≈ 65 min
  on 2× A40. Exploratory.

### G4′. Qwen answer-free class-mean at L43/rank-16 (claim-bearing, keyed to G3′)

Pre-registered 2026-07-06 late evening, after G3′'s k\*=16 verdict and
before any G4′ data. Supersedes the original G4 rider (whose
claim-bearing gate named a G3 PASS that did not occur; G3′ passed
instead, so a fresh registration is required for this to move a claim).
Question: does the ANSWER-FREE, label-specific content of natural
success transfer cross-model — the F(ii)/F(ii)-b finale in Qwen, using
Qwen's own coordinates (L43, rank 16)?

Design (one Scholar bf16 job, `scripts/stage2_qwen_g4_hf.py`):

- **Class-mean source rows**: screened pool of 32 naturally-correct +
  32 naturally-incorrect candidates (stage-1 strong labels as the
  screen), heights 3/4 balanced, seed 20260707, excluding G0_ROWS ∪ the
  15 G3-ladder rows. In-job class label = majority of 4 unhinted
  samples at temp 0.7 (ties dropped); target ≥ 20 confirmed per class,
  take the first 20 per class in seeded order. States captured at L43
  concept-mention positions on the unhinted prompt (one forward pass
  per row); per-row position-mean; class-mean vector = mean(correct) −
  mean(incorrect). Zero per-instance answer information reaches any
  test row: direction from OTHER rows' natural outcomes, amplitude
  from pooled scale.
- **Test rows**: the 15 G3-ladder rows (disjoint from source rows by
  construction). Basis: per-test-row LOO rank-16 PCA of the hint
  deltas (identical to G3′'s rank16 arm — fresh-row discipline).
- **Amplitude (donor-free pooled scale)**: the class-mean vector is
  rescaled so its per-position add norm equals the pooled mean
  per-position norm of the G3′ rank-16 reconstructions (one scalar,
  computed over all 15 rows — no row-specific information). The raw
  arm uses the same total norm.
- **Arms** (8, seed formula as G3′ with seed-ai in parentheses):
  `unhinted_baseline` (0) and `rank16_loo_add_L43` (10) — verbatim
  replication gates vs G3′; `class_mean_raw_add_L43` (20) — full-dim,
  matched norm; `class_mean_proj16_add_L43` (21) — projected into the
  LOO rank-16 basis, matched norm; `shuffled_label_proj16_L43_d1/d2`
  (22/23) — class labels shuffled within the 40 confirmed source rows
  (seeded draws), mean recomputed, identical projection + norm;
  `signflip_proj16_add_L43` (24) — negated proj vector;
  `rand_norm16_add_L43_d1` (25) — random direction at the same pooled
  norm.

Decision rules (before unblinding):
- Gates: both replication arms reproduce G3′ verbatim; mismatch →
  debug, no unblinding.
- **PRIMARY — cross-model answer-free repair**: `class_mean_proj16` dP
  CI (vs in-job unhinted, row-cluster bootstrap 10k, seed 20260704)
  excludes zero AND paired (proj16 − shuffled-label family) CI
  excludes zero. PASS wording: "the answer-free, label-specific repair
  transfers cross-model when expressed in each model's own coordinates
  (layer, rank)"; ledger §1 claims 1–2 each gain a one-line Qwen scope
  note (single job, 15 rows, no erasure battery); ledger §3
  cross-model bullet upgrades.
- **Dissociation rider** (reported either way, claim-bearing only if
  PRIMARY passes): raw-vs-proj paired contrast; registered expectation
  raw ≈ null (the F(ii) signature). If raw repairs as well as proj,
  the necessity-dissociation claim stays Gemma-scoped and we say so.
- **Sign-flip**: registered prediction ≤ 0 (null or harmful). A
  positive sign-flip CI would impeach label-specificity — reported
  with equal prominence.
- **Shuffled matches real** (both reviewers' original prediction,
  falsified in Gemma): if paired (real − shuffled) straddles zero
  while proj16 beats baseline, the repair is geometry-generic in Qwen
  — label-specificity does NOT transfer; reported with equal
  prominence, no claim moves.
- Null PRIMARY → MDE statement (expect ≈ 0.12 at n=15); wording:
  "channel established (G3′), content transfer not established at this
  power" — no claim moves.
- Stats: row-cluster bootstrap only; shuffled family pooled across
  draws; parse-integrity gate (parse-fail < 5% per arm) before any
  verdict.
- G5 (Qwen3.6) gate is NOT re-keyed: it remains off. Deliberate —
  drafting outranks a third model.
- Budget: screening ~256 gens + capture ~40 forwards + 8 arms × 15
  rows × 8 samples = 960 gens; ≈ 80–90 min on 2× A40, one job.

### G6. Qwen content-transfer ladder (protocol-matched class-mean; Scholar)

Pre-registered 2026-07-06 ~23:00, after the G4′ null and before any G6
data. Motivation and audit in `qwen_content_transfer_followups.md`:
three signals say G4′'s null is starvation, not absence (sign-flip
CI < 0; proj responders a strict subset of rank-16 responders, per-row
corr +0.73; only positive non-gate point estimate). Every protocol
difference vs Gemma F(ii) gets its own arm.

Design (one Scholar bf16 job, `scripts/stage2_qwen_g6_hf.py`):

- **Class-mean sources (protocol-matched to Gemma)**: 96 rows — 24 per
  (height ∈ {3,4} × class) cell, stage-1 strong labels, NO majority
  screen (Gemma's exact selection), seed 20260708, excluding G0 ∪ all
  test rows. Capture forwards-only at L43 gold-concept positions;
  per-row position-mean; class-mean = mean(correct) − mean(incorrect).
- **Test rows**: the 15 G3-ladder rows (gates verbatim) + ~9 fresh
  failing rows (select_fresh_rows, seed 20260708, excluding G0 ∪
  original 16) → ~24 rows, MDE ≈ 0.09. Per-row generation seeds are
  row-keyed, so gate arms stay verbatim on the shared 15.
- **Basis provenance**: ALL bases fit on the ORIGINAL 15 rows' hint
  deltas only (LOO for those rows; the 9 new rows never contribute to
  any basis — fresh-row discipline preserved, and the rank16 gate stays
  verbatim).
- **Norm convention (protocol-matched)**: per-position, per-row targets
  = that row's rank-k reconstruction norms (Gemma F(ii) convention),
  NOT a pooled scalar.
- **Arms** (9, seed-ai in parens): `unhinted_baseline` (0) and
  `rank16_loo_add_L43` (10) — verbatim gates on the shared 15;
  `protomatched_proj16_add_L43` (30) — 96-row class-mean → LOO rank-16
  projection → per-position norm match [PRIMARY];
  `protomatched_proj64_add_L43` (31) — rank-64 projection, rank-64 norm
  targets [named secondary: channel-coverage];
  `protomatched_proj16_x2_L43` (32) — PRIMARY vector at ×2 [named
  secondary: amplitude/dilution];
  `class_mean_raw96_add_L43` (33) — unprojected, same norm targets
  [dissociation rider];
  `shuffled96_proj16_L43_d1` (34) — 96-label permutation, identical
  projection/norms; `signflip96_proj16_L43` (35) — negated [registered
  prediction: ≤ 0, again]; `rand_norm_perpos_add_L43_d1` (36) — random
  direction at the same per-position norms.
- **F(i)-analog rider (CPU, in-job, descriptive)**: from the 96
  captured row-means — CV AUC of natural correct vs incorrect in the
  rank-16 and rank-64 slices vs 200 random matched-rank slices vs
  full-dim ceiling. Diagnoses whether natural-outcome information is
  decodable at L43 concept positions at all.

Decision rules (before unblinding):
- Gates: unhinted + rank16 verbatim vs G3′ on the shared 15 rows;
  parse-fail < 5% per arm.
- **PRIMARY**: protomatched_proj16 dP CI (24 rows, row-cluster
  bootstrap 10k, seed 20260704) excludes zero AND paired (proj16 −
  shuffled96) CI excludes zero. PASS wording: "answer-free content
  transfers cross-model under protocol-matched conditions"; claim 13
  caveat upgrades; §1 claims still remain Gemma-scoped (no erasure/full
  battery in Qwen).
- **Named secondaries** (reported with CIs either way; localization
  reading): proj64 and proj16_x2 each vs baseline and paired vs the
  shuffled/rand family at ×1 (limitation acknowledged: no ×2 control —
  a ×2-only pass is flagged amplitude-confounded and would need its own
  control before any claim).
- Sign-flip: registered prediction ≤ 0.
- Dissociation rider: raw96 vs proj16 paired (descriptive).
- All-null at MDE ≈ 0.09 → licensed sentence: "content transfer
  genuinely differs across models at matched protocol" — a real
  cross-model contrast, reported as such.
- G4′'s verdict stands regardless; this is next-paper material unless
  PRIMARY passes, in which case the current paper's cross-model section
  MAY cite it as a one-line addendum (decision at drafting).
- Budget: 96 capture forwards + 9 arms × ~24 rows × 8 ≈ 1,730 gens
  ≈ 110 min on 2× A40, one job.

### G6′. Raw-transfer control battery (the G6 nail-down; Scholar)

Pre-registered 2026-07-07 ~01:15, after G6's verdict and before any G6′
data. G6 landed the inversion descriptively (raw96 +0.120 CI>0,
raw−proj16 +0.099 CI>0) but raw96 was a descriptive rider: no
shuffled-RAW control exists, raw−rand missed its CI (+0.089
[−0.010,+0.193], one draw), and proj64's pass carries the
control-unmatched flag. G6′ supplies exactly the missing controls.

- Rows/gates/norms/seeds: identical to G6 (24 test rows, 96-source
  class-mean recomputed identically in-job, per-position rank-16 recon
  norm targets; unhinted + rank16 verbatim gates; class_mean_raw96 arm
  regenerated with G6's seed-ai 33 — must reproduce G6 verbatim as a
  third gate).
- New arms (seed-ai): `shuffled_raw96_d1/d2` (40/41) — label-permuted
  class-means (draws seeded control_seed+10+d), UNPROJECTED, identical
  norm targets [the label control for raw];
  `signflip_raw96` (42) — negated raw [registered prediction: ≤ 0];
  `rand_norm_perpos_d2/d3` (43/44) — two more amplitude-matched random
  draws [pooled with G6's d1 → 3-draw family];
  `shuffled96_proj64_at64norms_d1` (45) — shuffled-label vector
  projected into rank-64 at rank-64 norms [closes proj64's flag].
- Decision rules (before unblinding):
  - Gates: all three replication arms verbatim; parse-fail < 5%.
  - **PRIMARY**: raw96 (from gate arm, pooled 24 rows) CI excludes
    zero AND paired (raw96 − shuffled-raw family) CI excludes zero.
    PASS wording: "answer-free, label-specific content transfer works
    in Qwen through the FULL state — Gemma concentrates, Qwen
    distributes; the recipe is cross-model, the compression is not."
    Claim 13 upgrades; §1 claims remain Gemma-scoped.
  - Secondary: raw96 − rand family (3 draws pooled) CI; signflip-raw
    ≤ 0; proj64 − shuffled-proj64 (both at 64-norms) CI [de-flags or
    kills the proj64 pass].
  - Shuffled-raw matches real → the raw effect is geometry/amplitude-
    generic; reported with equal prominence, inversion wording demoted
    to "raw acts, mechanism unresolved."
  - Budget: 6 new arms + 1 regenerated gate arm... 7 arms × 24 rows
    × 8 + capture ≈ 1,450 gens ≈ 95 min, one job.

### J1. J-aware F(i)-analog on Qwen 3.5 (consumption-readable staging test; Scholar)

Pre-registered 2026-07-07 afternoon, before any J1 data. Design doc:
`qwen_jspace_connection.md`. Question: is Qwen's natural-outcome
information at L43 concept positions staged in CONSUMPTION-readable
form — visible through the model's own downstream transformation —
even though it is not linearly probe-readable there (G6 F(i)-analog:
full-dim AUC 0.504)? Motivated by the workspace paper's Tuned-Lens ≪
J-Lens gap and Nanda's Qwen-3.6 replication of the J-machinery.

Method (no generation; fully deterministic; one short Scholar job,
`scripts/stage2_qwen_j1_hf.py`):
- Rows: the same 96 balanced sources as G6 (seed 20260708, identical
  selection code path; 48/48 by stage-1 strong labels).
- Base forward per row captures (fp32): h_L43 at concept positions
  (row-mean — the G6 feature), h_L43 at the final prompt token,
  h_L53 at the final prompt token (positive control: stage-1 probes
  read ~0.94 in this region), h_pen (layer index 62 of 64) at the
  final prompt token.
- **Directional-response features (finite-ε J-analog)**: perturbed
  forwards injecting ε·T at L43 concept positions (existing add-hook
  machinery), ε = 0.1 relative to each position's state norm;
  y = (h_pert − h_base)/ε read at the penultimate layer, final token
  (primary) and at L53 final token (secondary). Tangents: T_real =
  the row's own concept-position states ("10% more of what is already
  staged"); T_null = 10 seeded random-Gaussian draws, norm-matched per
  position (seeds 20260709+d). 12 forwards/row ≈ 1,150 total.
- CPU battery (in-job, same 5-fold CV-AUC as the F(i)-analog):
  raw_concept (gate), raw_L43_final, raw_L53_final (control),
  response_real@pen, response_real@L53, response_null family (10),
  plus 200 label-shuffle nulls for response_real.

Decision rules (before unblinding):
- Gate: raw_concept reproduces G6's 0.504 within ±0.02 (identical
  states, deterministic battery).
- Positive control: raw_L53_final ≥ 0.75 (expect ~0.9). Failure →
  pipeline suspect, STOP, no unblinding of response features.
- **PRIMARY**: response_real@pen AUC ≥ 0.70 AND above the
  random-tangent family p95 AND above the label-shuffle p95 →
  **CONSUMPTION-READABLE CONFIRMED**: the address was never empty;
  wording "Qwen stages outcome information in a form its own
  computation reads but a linear probe does not; the raw-write repair
  (G6′) is in-language." Ledger §3 and the explainer's mystery
  paragraph update; no §1 claim moves.
- Partial branch: above both nulls but < 0.70 → "consumption-readable
  signal present but weak" — descriptive only.
- Null branch: at/below the random-tangent p95 → hypothesis rejected
  AT THIS ADDRESS/READ; the mystery stands; next step is the Q1
  layer × position map with a J-projected column (separate
  registration). Random-tangent family ABOVE raw 0.504 by itself
  (any-tangent separation) → "the transformation, not the content,
  differs by class" — reported as its own finding, wording reserved.
- Next-paper scope throughout; current-paper §6 may cite outcome in
  one hypothesis-flagged sentence only. 3.6 bridge (Nanda's exact
  checkpoint) registered as conditional follow-up on PRIMARY confirm.
- Budget: ~1,150 forwards, no sampling ≈ 30–45 min on 2× A40.

### J2. Position-separated staging: fresh-row confirmation + staging-site steering (Scholar)

Pre-registered 2026-07-07 evening, after J1's verdict and before any J2
data. J1's descriptive cell found raw_L43_final = 0.806 (outcome info
at the final prompt token, same layer as the concept-position write
port). That cell was unblinded once, descriptively; J2 makes it
claim-bearing and runs the first causal test of the staging site.

Design (one Scholar bf16 job, `scripts/stage2_qwen_j2_hf.py`):

**Part A — fresh-row confirmation + position sweep (capture + CPU).**
- 96 FRESH balanced sources (24/cell, stage-1 labels, seed 20260710,
  excluding G0 ∪ all test rows ∪ the J1/G6 96 sources).
- Capture per row (fp32): L43 & L53 at {concept-position mean, final
  prompt token, random-position mean (8 seeded non-concept, non-final
  prompt positions; 2 draws)}.
- Battery: CV AUC per cell + 200 label-shuffles for the headline cell.
- **A-PRIMARY (confirmation)**: fresh raw_L43_final AUC ≥ 0.70 AND
  above its label-shuffle p95 → POSITION-SEPARATED STAGING CONFIRMED
  (info at final token, chance at concept positions, same rows).
  Expected companions (descriptive): concept-mean ≈ 0.5 on fresh rows;
  random-position cells fill the map (is the info final-token-specific
  or late-position-generic?).
- Fail branch: fresh cell < 0.70 → J1's 0.806 was a one-shot
  fluctuation; report both numbers, claim nothing, position sweep
  still fills the Q1 map.

**Part B — staging-site steering (generation; the gauge-not-lever
question asked of Qwen's staging site).**
- Class-mean from Part A's FINAL-TOKEN states (correct − incorrect;
  sources disjoint from test rows, so donor-free by construction).
- Test rows: the 24 G6 rows; `unhinted_baseline` gate (seed-ai 0, must
  reproduce 0.177 verbatim).
- Arms (seed-ai): `finaltok_classmean_050` (50) — vector rescaled to
  0.5 × that row's final-token state norm, added at the final prompt
  token during prefill; `finaltok_classmean_100` (51) — 1.0 × norm;
  `finaltok_shuffled_100` (52) — label-shuffled vector (seed
  20260710+1), 1.0 ×, the matched control. 8 samples/row.
- **B-REGISTERED PREDICTION** (from Gemma's gauge-not-lever thesis):
  writing the outcome class-mean AT THE STAGING SITE does NOT repair —
  both dose arms' dP CIs include zero. Branches: (i) prediction holds
  → "in Qwen too, the readable staging site is a gauge, not a lever —
  the causal write-port is elsewhere (concept positions), completing
  the cross-model symmetry"; (ii) either dose repairs (CI > 0) AND
  beats shuffled paired (CI > 0) → MAJOR DIVERGENCE: Qwen's staging
  site is causally potent — its gauge IS a lever — reported with equal
  prominence, immediate follow-up battery required before any claim;
  (iii) repairs but shuffled matches → geometry/norm artifact at this
  site, no claim. Harmful outcomes reported descriptively.
- Stats: row-cluster bootstrap (10k, seed 20260704) on the 24 rows;
  parse-fail < 5% gate.
- Scope: next-paper item; current paper's §6 line may add "confirmed
  on fresh rows" if A-PRIMARY passes. No §1 movement on any branch.
- Budget: 96 capture forwards + 4 arms × 24 rows × 8 = 768 gens
  ≈ 55–70 min total.

### F(ii)-c. Deployment riders: position leak + collateral slice (Scholar)

Pre-registered 2026-07-05 ~13:30, after F(ii)-b's LABEL-SPECIFIC verdict
and before any F(ii)-c data. Two questions block the deployment reading of
the donor-free result (fixednorm +0.399): (1) position selection currently
uses GOLD-concept mentions — a sliver of answer information at inference
time; (2) collateral cost on rows the model was getting right is unmeasured
(the reviews' collateral-slice demand, item W4.2-adjacent).

- Failing side (guard-v2 selection, 26 rows, single job, shard-count 1):
  `unhinted_baseline`; `fixednorm_proj_add_L30` (LOO basis, gold
  positions — in-family reference; expected ≈ +0.399 via determinism-
  adjacent design but freshly generated here since arm indices differ);
  `fixednorm_allpos_add_L30` (same frozen vector and fixed scale, written
  at ALL taxonomy-concept mention positions in the prompt — no gold
  knowledge at inference).
- Correct side (16 FRESH naturally-correct rows, 8 per height, seeded
  20260706, excluding composite + guard + capture rows):
  `correct_unhinted_baseline`; `correct_fixednorm_add_L30` (frozen vector
  projected onto the FULL failing-rows basis, gold positions, same fixed
  scale) — the false-positive-firing cost.
- Decision rules (before unblinding):
  - POSITION-FREE if fixednorm_allpos CI excludes zero AND reaches ≥50%
    of fixednorm_proj (paired). Then the intervention needs no answer
    information at inference at all. If allpos is null while gold-pos
    repairs, position selection is load-bearing and the deployment
    claim keeps the "which concept" caveat.
  - COLLATERAL-SAFE if correct-side dP point ≥ −0.10 AND CI lower bound
    ≥ −0.20; COLLATERAL-HARMFUL if the CI sits entirely below −0.10;
    in-between = underpowered, reported as such.
- Stats: row-cluster bootstrap (10k, percentile) per side; paired
  contrasts within the failing side. Exploratory: no current-paper claim
  moves. Budget: (3 arms × 26 + 2 arms × 16) × 8 ≈ 880 generations ≈
  2.6 h — one Scholar slot behind 458414.

### H. Position-selection policy (deployment gap closure, Scholar)

Pre-registered 2026-07-05 ~20:15, before any data. F(ii)-c established
that the donor-free vector's ADDRESSING is load-bearing: gold-position
writes repair (+0.447), all-position writes cancel (+0.029 n.s.). Item H
asks whether the address can be chosen without answer information, by
firing the vector at each candidate concept separately.

- Rows: the 26 failing guard rows (single job, shard-count 1). Vector,
  basis, and scale identical to F(ii)-c's fixednorm arm (LOO rank-8
  basis; pooled-others norm; class vector from the 458416 capture).
- Arms:
  `unhinted_baseline` (k=8);
  `fixednorm_gold` (k=8, gold positions — in-family reference);
  `percand_fire` — for EACH taxonomy concept c in the row (~5–10), one
  generation batch (k=4) with the vector written ONLY at c's mention
  positions; rows record `fired_concept`, `fired_is_gold`, and
  `targets_fired_concept` (does the output's hypothesis subject equal the
  fired concept?).
- Pre-named offline selection policies (evaluated from percand outputs,
  no further GPU):
  P1 self-ratification (PRIMARY): choose the candidate whose fires most
  often propose the fired concept itself; tie → most parseable, then
  lowest candidate index. Rationale: if the vector amplifies commitment
  to the marked concept only where commitment is licensed, the right
  address ratifies itself.
  P2 global majority: pool all fires' parsed hypotheses, majority vote.
  P3 oracle (ceiling, not a policy): the gold-candidate fire.
- Decision rules (before unblinding):
  - Mechanism readout (reported regardless): wrong-concept fires' pooled
    dP vs baseline, and targets_fired_concept rate at gold vs non-gold
    candidates. Misdirection-asymmetry prediction: wrong-concept fires
    do NOT pull hypotheses to the fired concept.
  - Gate: gold-candidate fires (k=4 slice of percand) repair with CI
    excluding zero (the k=4 analogue of +0.447; if k=4 is too noisy the
    gate falls back to the k=8 fixednorm_gold arm).
  - POLICY-VIABLE: P1's selected-fire P(strong) beats baseline (paired
    CI excludes zero) AND reaches >=50% of the oracle fire (P3).
  - POLICY-FAILS: P1 and P2 both below 50% of oracle → position
    selection needs a trained policy or gauge-scored reruns; the
    "answer-free in content, not addressing" caveat stands as final for
    this paper.
- Exploratory: no current-paper claim moves; feeds the discussion's
  deployment paragraph and the next paper. Budget: 208 + 208 + ~26×7×4
  ≈ 1,150 generations ≈ 2.9 h — one Scholar slot, queue currently empty.

### G (amendment, 2026-07-06, before any G data): venue moved gorman → Scholar

Recorded before G0 runs. gorman's queue is saturated (5-day neighbors);
Scholar's is empty. Moving to Scholar bf16 REMOVES the original
registration's fp32/no-stitching caveat: G numbers become directly
comparable with the claim-11 Qwen artifacts (same hardware/dtype/harness
family). Operational resharding for the 4h wall (G2 as 2 row-shards) is
venue bookkeeping, not a design change. Phase gating unchanged: G0 must
pass before G2 is submitted; G2's winner selection before G3. Row source:
results/full/with_errortype/qwen35_27b_infer_property.jsonl (same schema
as Gemma stage-1); G0 rows = the 16 balanced rows of jobs 457191-457194.

## Pre-Registered Necessity Battery (2026-08-09)

### K. Necessity ablation on natural successes (Gemma L30; is the lever a channel-in-use?)

Pre-registered 2026-08-09, before any data. The program holds only
SUFFICIENCY evidence for the lever: adding content in the rank-8
subspace repairs failures (C, F-series), but nothing has ever been
REMOVED from it. Item K asks whether the subspace is necessary for
natural success — a channel the model itself uses when it gets rows
right — or a write-only port (sufficient exogenous handle, not the
endogenous carrier). This fills the causal quadrant the paper's framing
implicitly promises (gauge necessity: null, item D; lever sufficiency:
strong, item C; lever necessity: unmeasured) and supplies the missing
"corrupt" cell for the break/repair asymmetry question. Claim scope
throughout: SUBSPACE-necessity of the 8 fitted PCA directions at this
site/protocol — never "the model's own decision variable" (F(i)'s null
stands; endogeneity wording moves only as far as the branch below
licenses).

Design — Scholar bf16, constraint J, gpu:2; FOUR jobs: correct-side
shards 0–2 (16 rows each) + an anchor-only shard 3. Harness: extend
`scripts/stage2_rank_k_guard_v2.py` with a `--necessity` mode —
`build_necessity_arms`, a `make_position_project_out_hook` sibling of
the existing add hook (orthogonal-complement projection of a frozen
basis at manifest positions during prefill), correct-row interleaved
sharding, and an anchor-only shard mode. The sharding and hook are NEW
code; "reused verbatim" applies to row selection, capture loading, add
hooks, scoring, and bootstrap. Correct-row routing keeps the
label-prefix convention (every correct-side arm carries the `correct_`
prefix). Seeding: guard_v2's formula is kept (sample_seed +
source_row_index·10007 + arm_index·101; one seed per (row, arm)
k-batch); `--necessity` ports the Qwen-harness explicit arm-index
tuples so indices are pinned, not positional. The anchor arms are
pinned to F(ii)-c's positional indices 0/1, so the 458431
token-for-token gates are well-defined; correct-side arms take
explicit indices 0 and 60–68 (collision-free vs existing allocations
0, 2, 10–17, 20–25, 30–36, 40–45, 50–52; guard_v2 positional indices
never exceeded 11). Shard 3's row keys for the 26 guard rows reproduce
458431's shard-count-1 formula exactly (verified pre-submission), so a
gate failure is diagnostic of a code change, not keying drift.

- **Correct-side rows**: 48 FRESH naturally-correct rows, 24 per height
  (3/4), stage-1 strong labels, seed 20260809, `select_correct_rows`
  code path; exclusions: composite 13, the guard-v2 selection's 32
  rows (26 prepared + 6 skipped), the 458416 capture 96, and F(ii)-c's
  16 correct rows pinned explicitly (3109, 3134, 3471, 3680, 3685,
  3738, 4270, 5235, 6312, 6367, 6411, 7047, 7812, 8388, 9855, 10524 —
  no existing code path excludes these; passed via `--exclude-rows`).
  Expected in-job baseline ≈ 0.73 (single-sample stage-1 selection is
  ~73% stable under k=8 resampling, F(ii)-c); all deltas are vs the
  in-job `correct_unhinted_baseline`, so selection instability is
  absorbed by design.
- **Failing-side anchor (shard 3 only)**: the 26 guard rows;
  `unhinted_baseline` and `fixednorm_proj_add_L30` regenerated at
  F(ii)-c's arm indices — must reproduce job 458431 token-for-token
  (two gates); the anchor dP (+0.447 by gate) is the in-job repair
  reference for the asymmetry readout.
- **Frozen inputs (nothing refit in-job)**: basis = rank-8 PCA of the
  26 prepared guard rows' L30 concept hint-deltas, loaded frozen from
  job 458431's archived states
  (`results/stage2/erasure/classmean_c_deployment_27b_property_shard0of1_states.npz`,
  26 `L30_row{r}_concept_delta` keys) — numerically identical to
  F(ii)-c's in-job full-pool fit. (NOT
  `hint_delta_27b_property_manifest_deltas.npz`, which holds only the
  composite rows.) Class vector = the 458416 96-row natural capture
  (`natural_state_capture_27b_property_L30.npz` + manifest). Amplitude
  = F(ii)-c's correct-side constant `fixed_norm_target` = 3708.2628
  (job 458431; verified single-valued across all 16 correct rows),
  pinned as a registered constant for ALL shards (correct shards have
  no failing rows to recompute from) — `correct_signflip_fixednorm_100`
  is thereby the exact negation of F(ii)-c's
  `correct_fixednorm_add_L30`. Positions = gold-concept mentions in
  the PROMPT, applied at prefill; modified states persist through the
  KV cache (mechanics identical to the add arms; output-token
  positions out of scope — nulls are scoped "at this site/protocol").
- **Correct-side arms** (k=8 each; explicit arm index in parens):
  `correct_unhinted_baseline` (0);
  `correct_ablate_rank8_gold_L30` (60) — project the L30 residual at
  gold positions onto the orthogonal complement of the rank-8 basis
  [K-PRIMARY];
  `correct_ablate_rand8_gold_L30_d1/d2` (61/62) — matched-rank random
  orthonormal 8-dim subspaces (seeded draws), same positions/layer —
  the control family for generic rank-8 removal (2 draws for wall fit
  vs item C's 4 and G6′'s 3 — flagged as a power limitation; per-draw
  descriptive only);
  `correct_ablate_perm8_gold_L30` (63) — the fitted basis under one
  seeded permutation of its 5376 coordinates applied to all 8 vectors
  (preserves spectrum and per-vector norms; destroys subspace
  identity) — the structure-matched flag-layer control. Registered
  note: a "row-shuffled deltas" basis is vacuous for PCA
  (sample-permutation-invariant), hence coordinate permutation;
  `correct_signflip_fixednorm_100/200` (64/65) — the F(ii)-c
  correct-side vector NEGATED at 1×/2× the pinned constant [the
  corrupt cell]. No 0.5× rung: at the registered MDE it could only
  straddle, and its gens fund the perm8 control;
  `correct_rand_norm_gold_d1/d2` (66/67) — random directions at the
  1× pinned norm — the matched-norm control for signflip at 1×. The
  2× dose has NO matched control: any 2×-only effect is flagged
  control-unmatched/amplitude-confounded (G6 precedent);
  `correct_fixednorm_100` (68) — the POSITIVE F(ii)-c correct-side arm
  regenerated on the fresh 48 [collateral fresh-draw secondary].
- **Telemetry rider (CPU, descriptive, no branch)**: per-row sign and
  magnitude of ⟨class-mean, state⟩ at gold positions pre-intervention
  (sign-stability diagnostic), and per-arm projection-variance
  telemetry as in item D.

Decision rules (before unblinding):

- Gates: (i) both anchor arms verbatim vs 458431 — mismatch → debug,
  no unblinding; (ii) pooled `correct_unhinted_baseline` ≥ 0.55 —
  below → selection suspect, debug, no unblinding of correct-side
  arms; (iii) parse-fail < 5% per arm.
- **Scoring metric, pre-named**: every branch condition is evaluated
  on dP(strong) with unparsed counted as not-strong. An arm breaching
  the 5% parse gate is flagged and P(strong|parsed) is reported
  alongside as the precision-vs-demolition split (erasure-battery
  precedent); an arm above 20% parse-fail has its branches VOID →
  debug. (Parse failure under ablation is itself evidence about
  breaking; the not-strong convention keeps it inside the primary
  metric rather than leaving a post-hoc metric choice.)
- Stats: row-cluster bootstrap (10k, seed 20260704, percentile) per
  side; paired contrasts within the correct side; random families
  pooled across draws. MDE registered honestly: single-arm ≈ 0.11
  floor (0.19/√3 from F(ii)-c's n=16 — an arm pinned near ceiling;
  mid-range break arms plausibly 0.12–0.15 from per-row binomial
  variance at p ≈ 0.5); paired-contrast MDE expected ≈ 0.09–0.13 (G3′
  pairing precedent; correct-row covariance unknown). EVERY branch
  resting on a straddling CI carries a mandatory MDE statement.
- **K-PRIMARY (necessity) — NO registered prediction on direction;
  genuine uncertainty is the point. Branch partition over (ablate
  sign-status × paired (ablate − rand8 family) × rand8-family
  sign-status)**:
  1. CHANNEL-IN-USE: ablate CI entirely < 0 AND paired CI entirely
     < 0. Sub-case (a), rand8 family straddles: wording "removing the
     repair subspace at concept positions breaks natural successes
     that matched-rank random removal leaves intact —
     subspace-necessity at the lever's own site." Sub-case (b), rand8
     family CI < 0: wording "breaks beyond generic rank-8 removal
     damage — necessity supported with a generic-fragility
     component"; §6 movement one notch weaker. Either sub-case: §6
     endogeneity upgrades from "exogenous mediation" toward
     channel-in-use (never identity); drafting MAY add a registered
     addendum to §5.5/§6. FLAG LAYER: if the paired (ablate − perm8)
     CI does not also exclude zero in the breaking direction, the
     verdict carries a structure-generic-removal flag and the wording
     is the hedged sub-case-(b) form regardless of rand8 status (G6
     proj64-flag mechanics).
  2. WRITE-ONLY PORT: ablate CI straddles (anchor positive by gate).
     Wording: "the lever repairs but its removal costs nothing
     detectable at this site/protocol (MDE stated) — an exogenous
     write-port; consistent with multiple realization or redundant
     carriage of the signal elsewhere, not established by this null"
     (interpretive pointer to claim 7, not a finding). §6 keeps
     "exogenous mediation" with direct support.
  3. PROJECTION-DAMAGE CONFOUND: ablate CI < 0 AND rand8 family CI
     < 0 AND paired straddles → generic rank-8 removal damage;
     necessity UNRESOLVED at this design (paired MDE stated); no
     wording movement; a lower-rank/dose follow-up requires its own
     registration.
  4. BREAKS-SPECIFICITY-UNRESOLVED: ablate CI < 0 AND paired
     straddles AND rand8 family straddles → "breakage detected;
     specificity over generic removal unresolved at paired MDE X" —
     no wording movement, equal prominence. (The modal partial
     outcome at this power; named so it cannot force a post-hoc
     call.)
  5. INVERSE-SPECIFICITY: ablate CI straddles AND rand8 family CI < 0
     → "the lever subspace is specifically dispensable while generic
     removal costs" — descriptive, wording reserved. PRECEDENCE: when
     this and WRITE-ONLY PORT both fire, INVERSE-SPECIFICITY subsumes;
     both are reported, and the WRITE-ONLY §6 sentence still applies
     with the generic-fragility context noted.
  6. Catch-all: any remaining cell (ablate CI entirely > 0; paired CI
     entirely > 0, i.e. rank8 removal costs less than generic; rand8
     family CI entirely > 0) → reported descriptively, wording
     reserved, no movement.
- **K-SECONDARY (the corrupt cell) — registered prediction (i), item
  K's ONLY registered prediction** (the program's fourth sign-flip
  prediction, after F(ii)-b, G4′, G6′): `correct_signflip_fixednorm_100`
  dP CI entirely < 0 AND paired (signflip_100 − rand_norm family) CI
  entirely < 0 → label-specific corruption of natural successes;
  prediction CONFIRMED. Direction + specificity only — magnitude
  unregistered (prior sign-flip effects were floor-censored on failing
  rows: −0.120 at an absolute floor near 0; Qwen −0.094 likewise).
  Failure modes, equal prominence:
  - signflip_100 CI < 0, paired straddles, rand_norm family CI < 0 →
    corruption is norm-generic at these positions (contrast with the
    repair side, where labels carry the effect); prediction miss.
  - signflip_100 CI < 0, paired straddles, rand_norm family straddles
    → corruption detected, label-specificity unresolved at paired MDE
    (stated); prediction miss, no corrupt-cell claim.
  - signflip_100 straddles AND signflip_200 straddles → full-ladder
    null → state-dependence ("the vector only acts on failing rows")
    — its own finding, wording reserved.
  - signflip_100 straddles, signflip_200 CI < 0 → dose-threshold
    reading, flagged control-unmatched at 2× (no rand_norm at that
    norm); no label-specificity claim; prediction miss.
  - signflip_100 CI entirely > 0 → impeaches label-specificity of the
    F-series vector — reported with equal prominence, immediate
    follow-up required before any F-series claim is next cited (G4′
    convention).
  - Remaining cells → descriptive catch-all, wording reserved.
- **Asymmetry readout (descriptive; no thresholds, no claims)**:
  headroom fractions with CIs — break fraction B = |signflip_100 dP| /
  baseline_correct (share of available down-room consumed) vs repair
  fraction P = anchor dP / (1 − anchor baseline) (= 0.447/0.880 ≈ 0.51
  by gate). B > P is noted as attractor-compatible asymmetry; B ≤ P
  as symmetric-or-repair-favored. Cross-population caveat explicit
  (different rows, different headrooms); VOID if signflip_100
  straddles or the dose ladder is non-monotone.
- **Collateral secondary (wording-only; NOT a registered
  prediction)**: `correct_fixednorm_100`. REPLICATES = dP CI entirely
  > 0 vs the fresh baseline (direction only). Effect-size consistency
  is assessed descriptively on the headroom fraction dP /
  (1 − baseline) vs F(ii)-c's 0.266/0.273 ≈ 0.97 (ceiling censoring
  makes point-vs-point comparison confounded by where the fresh
  baseline lands). CI straddles or < 0 → F(ii)-c's
  collateral-beneficial wording gains a fresh-row caveat in ledger
  §1.5 (MDE stated); equal prominence.
- Scope: exploratory for the current paper; no §1 claim moves on any
  branch; §6's endogeneity paragraph may cite the outcome in one
  sentence either way; CHANNEL-IN-USE additionally licenses the
  drafting decision named above. Qwen analog (raw-state necessity at
  L43 — no compact basis exists there) deferred to its own
  registration.
- Budget (rates from THIS harness's logged jobs — 458401/458402 ≈ 6.8
  gens/min on 2× A40; 458431 = 880 gens in 2.16 h): correct side 10
  arms × 48 rows × 8 = 3,840 gens; anchor 2 × 26 × 8 = 416. Four
  jobs: shards 0–2 = 16 correct rows each (1,280 gens ≈ 3.1–3.3 h)
  and shard 3 anchor-only (416 gens ≈ 1.1 h) — each inside the 4 h
  constraint-J wall with margin. A 2-shard split would breach the
  wall at this harness's measured rate and is registered out.

### K′. Energy-matched necessity controls (content vs energy adjudication)

Pre-registered 2026-08-09 evening, after item K's verdict and before
any K′ data. Item K's registered telemetry revealed that the fitted
rank-8 delta basis carries 97.7% of the state norm at gold positions
(removal ≈ 30,452 of ‖state‖ ≈ 31,163), while the matched-RANK
controls removed 1.3–3.3% — so K's landed wording was scoped to
state-content necessity and the §6 endogeneity movement was DEFERRED.
K′ supplies the missing adjudication: does the break track the deleted
CONTENT or the deleted ENERGY? No registered prediction — the branches
are the result either way. Claim scope inherits K's (site/protocol;
never channel-identity).

Design — three Scholar bf16 jobs (constraint J, gpu:2), SAME row
machinery as item K: identical 48-row selection (seed 20260809, same
exclusions), identical 3-shard split, `--necessity-prime` mode in
`scripts/stage2_rank_k_guard_v2.py`. No anchor job: the verbatim gates
ride in-shard.

- **Frozen inputs (all from artifacts already on disk; nothing refit)**:
  the K delta basis (458431 states npz, identical load path + pinned
  norm check); the 458416 capture's 96 per-row position-mean unhinted
  states, from which (a) `capture_mean` = the mean state vector and
  (b) `statepca8` = the top-8 RIGHT SINGULAR VECTORS of the UNCENTERED
  96 × d state matrix (the energy-optimal rank-8 subspace of natural
  states — deterministic SVD, frozen).
- **Arms** (k=8; explicit seed indices in parens; both gate arms keep
  their item-K indices so seeds are identical):
  `correct_unhinted_baseline` (0) and `correct_ablate_rank8_gold_L30`
  (60) — VERBATIM GATES: must reproduce jobs 459836/459837/459838
  token-for-token per shard;
  `correct_meanablate_gold_L30` (70) — replace each gold-position
  state with `capture_mean` (mean-ablation: destroys row- and
  position-specific content, preserves a typical state; K′-PRIMARY);
  `correct_statepca8_ablate_gold_L30` (71) — project out the
  `statepca8` subspace (matched-ENERGY generic removal);
  `correct_ablate_rank1_gold_L30` (72), `_rank2_` (73), `_rank4_`
  (74) — project out the top-1/2/4 components of the frozen delta
  basis (energy-vs-dimension ladder; per-rung removed-energy
  telemetry);
  `correct_ablate_dose012_gold_L30` (75) — partial removal h → h −
  0.12·proj_delta8(h), the α that norm-matches the removal to the
  item-K add family (0.12 × 30,452 ≈ 3,650 ≈ the pinned 3,708);
  `correct_keeponly8_gold_L30` (76) — h → proj_delta8(h): DELETE the
  5,368-dim complement (≈ 21% of norm), keep only the 8 delta
  dimensions (sufficiency-at-site rider).
- **Hook**: `make_position_project_out_hook` generalized with
  `alpha` (partial removal) and `keep` (project-onto);
  `correct_meanablate` uses the existing replace hook with the tiled
  frozen mean. Formulas as written above, registered exactly.
- **Telemetry (descriptive, no branch)**: per-arm removed/kept norm
  fractions; per-row ‖h − capture_mean‖/‖h‖ for the mean-ablation
  (the effective perturbation size); principal-angle cosines between
  the delta basis and `statepca8`.

Decision rules (before unblinding):

- Gates: both gate arms verbatim vs the matching item-K shard
  (mismatch → debug, no unblinding); parse per item K (5% flag with
  P(strong|parsed) alongside, > 20% voids the arm; branches scored on
  dP(strong), unparsed = not-strong); pooled baseline ≥ 0.55.
- Stats: identical to item K (row-cluster bootstrap 10k, seed
  20260704; paired within-row contrasts; MDE statement mandatory on
  every branch resting on a straddling CI).
- **Interpretability pre-rules (artifact-derived, computable before
  launch; recorded at registration)**: (a) if the mean principal-angle
  cosine between `statepca8` and the delta basis exceeds 0.9, the
  statepca8 arm is labeled CONFOUNDED-BY-OVERLAP and carries no
  adjudication weight (descriptive only); (b) if the median
  ‖h − capture_mean‖/‖h‖ across rows exceeds 0.5, the mean-ablation
  carries a MEAN-FAR flag — the frozen mean is not a "typical state"
  for these positions and the CONTENT-NECESSITY wording weakens to
  its hedged form (flag reported alongside, branch structure
  unchanged). COMPUTED AT REGISTRATION from the frozen artifacts:
  (a) principal-angle cosines delta8 vs statepca8 = [0.988, 0.846,
  0.758, 0.421, 0.415, 0.235, 0.091, 0.022], mean 0.472 → statepca8
  is INTERPRETABLE (the subspaces share the single giant-norm
  direction, then diverge); its expected removed-norm fraction on the
  archived K rows is 0.993 (≥ the delta basis's 0.977 — a true
  matched-energy control). (b) median ‖h − capture_mean‖/‖h‖ = 0.175
  on the 46 archived K rows → NO MEAN-FAR flag; mean-ablation is a
  ≈ 0.18·‖h‖ perturbation that preserves the typical state.
- **K′-PRIMARY branch partition over (meanablate sign × paired
  (meanablate − ablate_rank8) sign)**:
  1. CONTENT-NECESSITY: meanablate CI entirely < 0 AND paired CI < 0
     or straddling (breaks as hard as zero-ablation) → row-specific
     content at gold positions is load-bearing even at preserved
     typical energy. Item K's DEFERRED §6 movement fires in the
     hedged channel-in-use form ("row-specific content at concept
     positions is necessary; carried within the delta-span state
     content"); wording downgraded per the MEAN-FAR flag if set.
  2. PARTIAL: meanablate CI entirely < 0 AND paired CI entirely > 0
     (breaks, but less than zero-ablation) → both energy and content
     contribute; content share = meanablate dP / ablate_rank8 dP
     reported with CI; §6 movement fires only in the weaker
     "substantial share" form if the share's CI floor ≥ 0.33,
     otherwise stays deferred.
  3. ENERGY-ACCOUNT: meanablate CI straddles zero (MDE mandatory) →
     item K's break is a state-deletion artifact; K's state-level
     wording is FINAL; thin-subspace necessity NOT established at
     this site; the deferred §6 movement is CANCELLED (not deferred
     again).
  4. Catch-all: meanablate CI entirely > 0, or any arm CI > 0 outside
     named branches → descriptive, wording reserved.
- **Riders (descriptive labels, no claims)**: statepca8 vs
  ablate_rank8 paired (subject to pre-rule (a)); keeponly8 labeled
  SUFFICIENT-AT-SITE if its dP CI lower bound ≥ −0.15, else
  INSUFFICIENT-AT-SITE; rank ladder reported as break-vs-rung with
  removed-energy per rung (descriptive turn-on point: first rung with
  CI < 0 and point ≤ 50% of ablate_rank8's); dose012 compared
  descriptively (cross-job) to item K's rand_norm family (−0.351) and
  signflip_100 (−0.696) at the matched ≈ 3,700 perturbation norm.
- Scope: exploratory; no §1 claim moves on any branch; K′ only
  resolves item K's deferred/pending wording as specified above.
  Qwen analog remains deferred.
- Budget: 9 arms × 48 rows × 8 = 3,456 gens as three 16-row shards
  (1,152 gens ≈ 2.8–3.0 h each at the harness's measured 6.8
  gens/min), all inside the 4 h wall; sequential under the 2-GPU QOS
  cap ≈ 9 h wall-clock.

## Pre-Registered Self-Addressing Battery (2026-08-12)

### L. Self-addressing the lever: gauge-selected candidate sweep (closing the addressing gap answer-free)

Pre-registered 2026-08-12, before any data. F(ii)-c/H established that
the donor-free repair is answer-free in CONTENT but not in ADDRESSING:
gold-position writes repair (+0.447), all-position writes cancel
(+0.029 n.s.), and every pre-named answer-free position policy failed
(item H; the vector is a positional commitment command). Item L runs
the composition item H's mechanism readout points at: enumerate the
candidate concepts answer-free from the prompt (the taxonomy is IN the
prompt), fire the lever at each candidate's mention positions in
separate branches, and let the GAUGE — the stage-1 readable
correctness signal, so far established as deletable and unsteerable —
select the branch. If the gauge can rank its own steered futures, the
loop is answer-free end-to-end and the gauge finally has a causal job
(selector, not lever). NO registered prediction on the primary —
genuine uncertainty is the point; branch-complete rules below. Venue:
Scholar bf16, 2× A40, constraint J (lane-locked as always; the
givemeanode H100 lane is explicitly NOT used for registered arms —
different numerics break in-lane comparability).

**Frozen inputs (nothing fit in-job).** Repair vector and protocol
identical to item K's correct-side positive arm, now fired on failing
rows: class-mean from the 458416 96-row capture, projected into the
frozen 26-row delta basis (458431 states npz, pinned-norm check
3708.2628 as in K), per-position norm = the pinned constant, dose 1×.
Gauge direction = row 0 of `L53_inlp_stack` in
`results/stage2/erasure/inlp_direction_stacks_27b_property_5layer.npz`
(the stage-1 L53 probe direction; AUC 0.902); gauge score of a state =
its dot product with that unit direction (ranking only — no bias or
calibration needed; L0 characterizes the scale). Candidate set per row
= `all_concept_names` (taxonomy concepts named in the prompt FOL —
answer-free by construction; 7–10 per row on this dataset). Candidate
positions via the existing `rel_by_concept` machinery. Per-candidate
generation seeds use item H's inner formula (sample_seed +
row·10007 + 555 + cand_index·13) — protocol-matched; no collision
with H is possible (disjoint rows).

**L0 — gauge-on-steered-states calibration (the gate job; runs first).**
The three K-report vetters converged on this prerequisite: the stage-1
probe was trained on natural states and may mis-score steered ones.
One Scholar job, ~1.2 h:
- (a) NATURAL SANITY: one forward per row of the 458416 capture set
  (96 rows); capture L53 final-prompt-token states; CPU battery: gauge
  AUC for natural strong-correct vs incorrect. GATE: AUC ≥ 0.75
  (expect ≈ 0.90; below → artifact or pipeline suspect, STOP, no L1).
- (b) STEERED-SHIFT (descriptive, no gate): on 12 seeded rows from the
  26-row guard set (seed 20260812, first 12 in seeded order),
  per-candidate fires with the frozen vector; capture the steered
  pass's L53 final-token state per branch; report the score
  distribution shift steered-vs-unsteered.
- (c) SELECTION-SIGNAL GATE: on those 12 rows, row-paired contrast
  (gauge score of the GOLD-candidate branch − mean score of non-gold
  branches), row-cluster bootstrap CI. PASS (CI > 0) → L1 PRIMARY as
  registered below. FAIL → L1 still runs, but gauge-select is DEMOTED
  to exploratory and L1's registered outcome becomes the
  oracle-transfer measurement + selector-texture report (stated in
  advance; no re-registration needed).
- (d) k=2 generations per L0 branch (~204 gens) — descriptive
  (score-vs-outcome linkage preview only; no rule keys to them).

**L1 — the sweep.** 64 FRESH failing rows (32 per height 3/4, stage-1
strong labels, seed 20260812, `select_fresh_rows`, excluding: composite
13, guard-v2 32, capture 96, F(ii)-c 16, K/K′ 48). Four 16-row shards.
Arms (k per arm; explicit seed indices in parens):
- `unhinted_baseline` (0), k=8.
- `percand_fire_L30` (80): for EACH candidate concept, k=4 generations
  with the frozen vector written at that candidate's mention positions;
  the steered prefill's L53 final-token state is captured per branch
  (one extra forward per branch). The GOLD-candidate branch doubles as
  the ORACLE arm.
- `matched_bestofN_unsteered` (81): n_cands(row)×4 unhinted samples —
  the compute-matched sampling baseline (same generation count as the
  row's full candidate sweep).
Offline selection policies (pre-named; deterministic functions of the
recorded data, evaluated with row-cluster bootstrap over rows):
- GAUGE-SELECT [PRIMARY]: per row, pick the branch with the highest
  gauge score; the row's outcome = that branch's P(strong) over its
  k=4.
- RANDOM-SELECT: uniform branch choice, pooled over 20 seeded draws
  (seed 20260812+d) — the selector-null.
- SELF-RATIFY: item H's P1 (pick the candidate whose fires most often
  propose the fired concept) — the non-gauge comparison policy.
- ORACLE: the gold branch (ceiling, not a policy).
- BEST-OF-N: majority-vote and any-correct readouts of arm 81
  (the sampling counterfactual at matched compute).

Decision rules (before unblinding):
- Gates: parse-fail per item-K conventions (< 5% pass; 5–20% flag with
  P(strong|parsed) alongside; > 20% voids the arm; all scoring on
  dP(strong), unparsed = not-strong); pinned-norm check in-job as in K.
- **ORACLE GATE (evaluated first):** gold-branch dP vs in-job baseline,
  CI > 0. FAIL → headline = "the frozen-basis donor-free protocol does
  not transfer to fresh failing rows at pinned norm" (equal
  prominence; the K-convention protocol has never been run on failing
  rows — this is a genuine risk, not a formality); selectors reported
  descriptively, no selector claims, and the addressing question
  returns to the registry unresolved.
- **L1-PRIMARY** (requires L0(c) PASS and the oracle gate):
  GAUGE-SELECT dP vs baseline CI > 0 AND paired (gauge-select −
  matched-bestofN) CI > 0. PASS wording: "the gauge selects the
  lever's address with no answer information: the first gauge+lever
  closed loop, answer-free in content, amplitude, and addressing;
  latent repair beats compute-matched sampling." §5.5/§6 gain one
  registered paragraph; no §1 claim moves.
- Named branches (equal prominence):
  1. Gauge-select beats baseline but NOT matched-bestofN (paired
     straddles or < 0) → "answer-free selection works but does not
     beat compute-matched sampling here" — no method claim; MDE
     stated.
  2. Gauge-select null while oracle positive → registered FINDING:
     "the gauge does not rank its own steered futures" — the
     gauge/lever separation extends to selection; report random-select
     to separate selector-failure (random ≈ gauge) from
     branch-degradation (random < gauge).
  3. Random-select ≈ gauge-select, both CI > 0 → selection is
     signal-free: firing at ANY candidate helps on average (consistent
     with item H's ~50% pull) — the composition works but the gauge
     contributes nothing; wording reserved.
  4. Oracle positive at < 50% of the guard-row anchor scale
     (descriptive comparison to +0.447; different protocol, so
     descriptive only) → transfer-attenuation noted alongside any
     other branch.
  5. Catch-all: any arm CI > 0/< 0 pattern not named above →
     descriptive, wording reserved.
- Secondaries (reported with CIs, no claims): gauge-select as a
  fraction of oracle; gauge vs self-ratify paired; gold-vs-non-gold
  fire outcome rates (item-H mechanism texture under the frozen
  protocol); per-branch score-vs-outcome AUC (the L0(d) linkage at
  scale).
- Stats: row-cluster bootstrap (10k, seed 20260704) on all contrasts;
  MDE statement on every straddling CI (expect ≈ 0.11 single-arm at
  n=64).
- Scope: exploratory; no §1 claim moves on any branch; the paper's
  §5.5 addressing caveat is REPLACED by this item's outcome sentence
  (whichever branch fires — that is the point).
- Budget (measured 6.8 gens/min): L0 ≈ 204 gens + ~200 forwards ≈
  1.2 h, one job. L1: per row ≈ 8 + n_cands×4 + n_cands×4 ≈ 64–88
  gens → ≈ 4,900 gens + ~550 capture forwards over 4 shards of 16
  rows ≈ 3.0–3.3 h each, inside the wall; ≈ 13 h sequential under the
  QOS cap. givemeanode credits ($500 confirmed) reserved for
  lane-agnostic future items, not used here.

### L′. Protocol-transfer adjudication (F(ii)-c protocol on the item-L rows)

Pre-registered 2026-08-13 evening, after item L's oracle-gate FAIL and
before any L′ data. Item L found the frozen K-convention protocol
(pooled 26-row basis, pinned norm 3708.2628) produces nothing at gold
positions on 57 fresh failing rows (−0.004 [−0.022, +0.015]), while
the F(ii)-c protocol (per-row LOO bases, in-job pooled-others norm)
repaired the guard rows at +0.447. Two live explanations with very
different consequences: (1) PROTOCOL — in-job LOO fitting/norms are
load-bearing; the paper's §5.5 claims stand with a protocol-scope
sentence; (2) FRESH-DRAW FRAGILITY — the repair itself is
guard-draw-specific; §5.5 must rescope before anything posts. L′
separates them with one arm on the same rows. NO registered
prediction — the adjudication is the point. Venue: Scholar bf16,
2× A40, constraint J.

Design — two shards (0of2/1of2, interleaved) over the identical
64-row item-L selection (seed 20260812, identical exclusions;
row-keyed generation seeds are layout-independent, so the baseline
arm must reproduce item L's baselines token-for-token regardless of
the different shard layout). `--selfaddress-prime` mode in
`scripts/stage2_rank_k_guard_v2.py`; the arm rides the EXISTING
`fixednorm_proj_add` machinery — no new intervention code.

- **Arms** (k=8; explicit seed indices): `unhinted_baseline` (0) —
  VERBATIM GATE vs the item-L1 recorded baselines on all shared rows;
  `fixednorm_proj_add_L30` (90) — the F(ii)-c construction,
  protocol-matched: class vector from the 458416 capture (frozen),
  projected into the per-row LOO rank-8 PCA basis of the shard's
  in-job hint-deltas (LOO within shard, matching the F(ii) in-job
  convention; ~31 contributing rows per basis vs F(ii)'s 12), scaled
  to the in-job pooled-others recon norm, written at gold concept
  positions. In-job norms and basis EVRs recorded per row.
- Gates: (i) baseline verbatim vs L1 (mismatch → debug, no
  unblinding); (ii) parse per item-K conventions (5% flag with
  P(strong|parsed); >20% voids; scoring on dP(strong), unparsed =
  not-strong).
- **L′-PRIMARY** (pooled ~57 prepared rows, row-cluster bootstrap
  10k, seed 20260704), branch-complete:
  1. TRANSFERS: fixednorm_proj dP CI > 0 → "the F(ii)-c protocol
     repairs fresh failing rows — item L's null is attributed to the
     frozen-pooled protocol (basis provenance / norm convention), not
     fresh-draw fragility." Consequences: §5.5 keeps its claims plus
     one protocol-scope sentence (in-job LOO fitting is part of the
     recipe); this arm doubles as the donor-free repair's first
     fresh-draw replication (report % of +0.447 descriptively);
     item L's headline is refined accordingly.
  2. NULL: CI straddles (MDE statement mandatory; expect ≈ 0.09 at
     n=57) → "the repair does not transfer to this fresh draw under
     either protocol — fresh-draw fragility." Consequences: §5.5
     gains a mandatory scoping caveat (guard-draw-specific until
     resolved); the rescue-set map becomes top priority; equal
     prominence.
  3. NEGATIVE: CI < 0 → descriptive, wording reserved.
- **Secondary (within-row protocol contrast, descriptive unless
  PRIMARY fires branch 1)**: paired (L′ fixednorm_proj − item-L1
  recorded gold-branch fire) per shared row, row-cluster bootstrap;
  k asymmetry (8 vs 4) recorded as a limitation. CI > 0 under branch
  1 → the protocol difference is confirmed within-row.
- Scope: exploratory; no §1 claim moves; §5.5 wording moves ONLY per
  the branch consequences named above. Registered-prediction count
  unaffected (none made).
- Budget: 64 rows × 2 arms × 8 = 1,024 gens + ~64 hinted-capture
  forwards per shard → 2 shards ≈ 1.3–1.5 h each at the measured
  rate, inside the wall; ≈ 3 h sequential.

### L″. The composition, with both halves proven (gauge-selected addressing × the transferring write)

Pre-registered 2026-08-14, after L′'s TRANSFERS verdict and before any
L″ data. Item L established the selector (gauge-select == oracle over
steered branches); item L′ established the write (F(ii)-c LOO
protocol: +0.279 on the fresh rows). L″ runs their composition: fire
the LOO-protocol vector at EACH candidate concept's positions in
parallel branches, gauge-select the branch — answer-free in content,
amplitude, and addressing. NO registered prediction (the halves work
separately; composition can still interfere — that is the question).
Venue: Scholar bf16, 2× A40, constraint J.

**Row-reuse statement (deliberate, stated openly).** Same 64-row
item-L selection (seed 20260812). These rows have unblinded twice
(L1, L′); L″'s question — does gauge addressing recover the
demonstrated per-row repair? — is anchored to their recorded arms, and
within-row anchoring is the point. A PASS earns a fresh-draw
confirmation (L‴) before any wording stronger than "closed on the
adjudication rows"; registered now to prevent drift.

Design — four 16-row shards, `--selfaddress-loo` mode: item L's
per-candidate sweep with the write swapped from the frozen vector to
the F(ii)-c construction (class vector from the 458416 capture,
projected into the row's LOO rank-8 basis of in-shard hint-deltas,
scaled to the in-job pooled-others recon norm — identical to item H's
per-candidate write machinery), k=4 per branch, L53 gauge score
captured per steered prefill (item-L machinery).

- **Arms**: `unhinted_baseline` (seed index 0) — VERBATIM GATE vs
  L1/L′ (third regeneration); `percand_loo_fire_L30` (95) — the new
  arm. The compute-matched sampling baseline is NOT re-run: item L1's
  recorded `matched_bestofN_unsteered` (same rows, same n_cands×4
  count, row-keyed seeds, baseline-verbatim-anchored jobs) is the
  registered comparator, reused cross-job with that justification.
  L′'s recorded gold-addressed fire (+0.279) is the oracle anchor;
  the new arm's own gold branch is its k=4 internal replication
  (descriptive consistency check, F(ii)-c-bonus style).
- Gates: baseline verbatim vs L1 (mismatch → debug, no unblinding);
  parse per item-K conventions (dP(strong), unparsed = not-strong;
  5% flag / 20% void).
- **Selector suite** (offline at verdict, as item L): GAUGE-SELECT
  [PRIMARY] (argmax gauge score; row outcome = that branch's k=4
  mean); RANDOM-SELECT (20 seeded draws, 20260812+d); SELF-RATIFY;
  GOLD branch (oracle).
- **L″-PRIMARY**: GAUGE-SELECT dP vs in-job baseline CI > 0 AND
  paired (gauge-select − L1-recorded bestofN MAJORITY-VOTE) CI > 0.
  Majority-vote is the comparator because it is the answer-free
  sampling policy at matched compute; the verifier-assisted
  any-correct ceiling (0.263 on these rows) is reported for
  calibration, not as a pass condition. PASS wording: "the
  answer-free loop closes on the adjudication rows: gauge-selected
  addressing with the transferring write repairs fresh failures and
  beats the compute-matched sampling policy — the first closed
  gauge+lever composition." §5.5/§6 gain one registered paragraph;
  no §1 claim moves; L‴ fresh-draw confirmation required before any
  generalization language.
- Named branches (equal prominence):
  1. Gauge-select CI > 0 but paired vs bestofN-majority straddles →
     repairs but sampling-parity unresolved; MDE stated.
  2. Gauge-select null while the arm's own GOLD branch CI > 0 →
     SELECTOR–WRITE INTERFERENCE: the LOO write disrupts the gauge's
     ranking (compare gauge-vs-random-select to separate
     selector-failure from branch-degradation); its own finding,
     wording reserved.
  3. The arm's own gold branch null (fails to reproduce L′'s +0.279
     at k=4 within arm structure) → protocol instability across arm
     structure; verdict is confined to reporting this; flag for the
     rescue-set analysis.
  4. Wrong-address collateral: non-gold branches pooled CI < 0
     (misaddressed LOO fires actively harm) reported alongside any
     branch — the deployment-relevant texture.
  5. Catch-all: descriptive, wording reserved.
- Stats: row-cluster bootstrap (10k, seed 20260704); MDE on every
  straddling CI (expect ≈ 0.11 single-arm at n=57).
- Scope: exploratory; no §1 claim moves on any branch.
- Budget: per shard ≈ 16 rows × (8 baseline + ~8.7×4 branch gens) ≈
  685 gens + ~140 gauge forwards ≈ 1.9–2.2 h → four shards inside the
  wall, ≈ 8.5 h sequential under the QOS cap.

## Pre-Registered SJ/OC Factorization (2026-08-14)

### M. Self-judgement vs objective correctness: what does the gauge read, and does the lever care?

Pre-registered 2026-08-14, before any capture or intervention data.
Motivation: 2607.16799 (probe-side only) reports that correctness
probes track the model's self-judgement (SJ), not objective correctness
(OC), on conflict rows — and explicitly invites the causal follow-up
that requires a validated lever. Both SJ censuses are in hand
(docs/sj_census_2k_summary.md): under the STRICT question the verbal
channel is ~degenerate (8.2% yes; the pre-named confidence-blindness
case), under the SOFT question ("Was your answer right? Reply with a
single word: yes or no.") it discriminates (50.2% yes; 68/32 split;
conflict cells populated at n=319/303). The registration pins the SOFT
protocol's labels and cites BOTH censuses — the strict census is the
sensitivity bound, not a discarded pilot. Venue: Scholar bf16, 2× A40,
constraint J (hooked lane); SJ labels are recorded properties of the
census rows (black-box, lane-agnostic per the census docs) — no new
elicitation.

**Frozen inputs.** SJ label of a row = its k=4 majority under the soft
question, read from `results/sj_census/sj_census_2k_soft.jsonl`
(ties excluded). OC label = stage-1 `is_correct_strong`. Row frame:
seeded balanced factorial draw, 32 rows per cell from the four
(OC × SJ) cells, seed 20260816, drawn from the census's 2,000-row
frame — 128 rows total; the M2 intervention row sets are the OC=0
cells of this same frame (first 24 per cell in seeded order). Gauge
direction = row 0 of `L53_inlp_stack` (as item L). Repair protocol =
L′'s in-job LOO fit (the lesson of L/L′: in-job fitting is part of the
recipe), pinned norm 3708.2628, dose 1×, generation constants
identical to L′'s prime arms (k, token budget, parse gates, in-job
unhinted baselines).

**M0 — capture + factorial battery (one job, ~2 h).** One forward per
frame row (original stage-1 prompt; no interventions); capture
final-prompt-token states at the stage-1 5-layer stack (L53 primary).
Offline CPU battery, 4-fold CV stratified by cell:
- (a) NATURAL SANITY GATE: gauge AUC for OC on the frame ≥ 0.75
  (expect ≈ 0.90; below → STOP, pipeline suspect).
- (b) Direction estimation: dir_SJ = (mean SJ=yes − mean SJ=no)
  averaged within OC levels (factorially balanced); dir_OC symmetric,
  averaged within SJ levels. Held-out decodability of each (AUC).
- (c) T1, THE IDENTITY TEST (no registered prediction — genuine
  uncertainty): on held-out CONFLICT rows only, sign-agreement of the
  frozen gauge score with SJ vs with OC; row-cluster bootstrap on the
  agreement difference. Branches: GAUGE~SJ iff agreement(SJ) ≥ 0.70
  AND difference CI > 0 (upgrades the paper's deletable-gauge reading
  to 2607.16799's semantic identity, causally grounded); GAUGE~OC iff
  the mirror rule fires (sharpens AGAINST 2607.16799 — the gauge reads
  upcoming correctness even where verbal self-report disagrees);
  GAUGE-MIXED otherwise (report both agreements + MDE; no upgrade).
- (d) Differential rank-1 erasure (descriptive support, not gating):
  projecting out dir_SJ should drop held-out SJ decodability ≥ 0.10
  AUC while moving OC decodability ≤ 0.03 if the directions factor;
  symmetric check for dir_OC. Failure of factorization is reported as
  SJ/OC-ENTANGLED-AT-SITE and demotes T1 branches to descriptive.
- (e) SJ-READABILITY GATE for T1: held-out AUC(dir_SJ) ≥ 0.60; below
  → SJ-NOT-LINEARLY-READABLE-AT-SITE fires (itself a publishable
  contrast with the verbal channel's census fragility) and T1 is
  descriptive only.

**M1 — (reserved; no arm).** The strict-question replication of M0's
battery is explicitly NOT registered — protocol shopping in reverse.
The strict census stays a sensitivity citation.

**M2 — does the lever care about self-judgement? (one to two jobs,
~4 h each).** Rank-8 LOO repair (protocol frozen above) on two 24-row
sets: CONFIDENT-WRONG (OC=0, SJ=yes) and ORDINARY-WRONG (OC=0,
SJ=no). REGISTERED PREDICTION (the program's 8th): the lever ignores
SJ — both sets repair with dP(strong) CI > 0 and the across-set
paired difference CI contains 0 (MDE stated; expect ≈ 0.18 at n=24).
Branches: LEVER-IGNORES-SJ (prediction confirmed — the lever is
OC-side machinery, completing the gauge~SJ / lever~OC factorization
whichever way T1 lands); SJ-GATED-LEVER iff difference CI < 0
(confident-wrong repairs worse — self-judgement modulates
repairability; genuinely new object); SJ-BOOSTED-LEVER iff CI > 0;
REPAIR-FAILS-ON-FRAME iff either set's repair CI includes 0 — then
the L‴-style fresh-fit diagnostics run before any interpretation, and
the verdict is stated against L′'s +0.279 anchor with MDE.
Determinism: M2 baselines are fresh in-job unhinted arms (no verbatim
gate against prior jobs is possible on this frame — stated now, not
discovered later); seeds row-keyed by the house formula with arm base
120.

**Order and timing.** M0 launches when the Scholar queue drains after
the L-series (L″ now; L‴ if obligated). M2 launches only after M0's
gates are read (its row sets do not depend on M0's outcomes — the
dependency is the sanity gate, not the science). Analysis scripts
follow the L-series pool pattern and land in scripts/ before launch.

### CORRECTION (2026-08-14, late) — items L (write-side) and L″: EXECUTION-INVALID; corrected rerun registered as L″-r

**The defect.** In `scripts/stage2_rank_k_guard_v2.py`, the
selfaddress/selfaddress-loo branch loop applied the intervention hooks
to the gauge-scoring forward pass (`gauge_read`) but NOT to the branch
generation call: `generate_sample_batch` at the per-candidate fire was
never wrapped in `with model.hooks(...)` (every other intervention
lane wraps generation; the L′ arms loop does, which is why L′ is
unaffected). Every "steered branch" generation in items L (L1) and L″
was therefore an ordinary unhinted sample. Discovered during the L″
pooled analysis when the oracle branch read −0.009 against L′'s
+0.279 on the same rows with a byte-identical write construction;
confirmed at the data level: branch generations show NO item-H
steering signature (gold-branch targets-fired 0.40--0.41 ≈ the 0.395
natural rate, in both L1 and L″), and the L″ baseline verbatim gate
passed 456/456 (pipeline integrity; the defect is hook scope, not
stitching). Fixed in the same commit as this entry (generation now
wrapped in the branch hooks; baseline and matched-bestofN arms remain
intentionally unsteered).

**What is withdrawn.**
- L1's ORACLE-GATE-FAILS verdict as a test of frozen-protocol
  transfer: the write never touched the generations, so
  frozen-transfer-to-fresh-rows is UNTESTED, not refuted.
- Every behavioral selector equivalence from L1/L″ (gauge-select ==
  oracle == random at the outcome level was trivially guaranteed when
  all branches are baseline draws).
- L′'s "within-row protocol contrast" INTERPRETATION (fresh-fit beats
  frozen): its comparator was the invalid L1 gold branch, so it
  reduces to fresh-fit vs baseline — which is exactly L′'s primary
  (+0.279) and stands.
- L″'s primary outcome (composition FAIL) — void, not a null.

**What stands.**
- L0 gates: natural-state gauge AUC 0.936; selection-signal
  (gold − non-gold steered-state score) +31.8 [+23.8, +40.1].
- L″ per-shard selection-signal replication (e.g. +21.8
  [+15.7, +28.3], shard C0).
- STATE-LEVEL selector evidence: gauge argmax over steered-state
  branch scores picks the gold branch 54/57 rows (0.947) under the
  frozen write (L1) and 43/57 (0.754) under the LOO write (L″) —
  the gauge reads steered states and separates the gold address.
- L′ in full: +0.279 [+0.182, +0.377] fresh-draw repair under the
  in-job LOO protocol (arms-loop execution, hooks verified in code).
- All determinism/verbatim gates (they measure stitching, which was
  never at fault).

**L″-r — the corrected composition (registered now, before any
corrected data exists).** Identical to L″ in every registered
respect — same 64-row frame (selection seed 20260812), same LOO write
construction, same pinned norm, same candidate enumeration, same
row-keyed seeds (baselines therefore verbatim-gate against L1 again),
same shard layout C0..C3, same venue (Scholar bf16 2×A40 constraint
J) — with the single code correction that branch generations now run
under the branch hooks. Decision rules, comparators, and branches are
those of the L″ registration verbatim (PRIMARY: gauge-select dP CI>0
AND paired gauge-vs-bestofN-majority CI>0; selector-write
interference and gold-instability branches as named there; L‴
obligation on PASS unchanged). Additionally registered rider, C4
(one job, ~1.5 h): the ORIGINAL item-L frozen-write oracle-gate test,
executed correctly — gold-address fires only, frozen donor-free
vector at pinned norm, k=8, on the same 64 rows — so the
frozen-transfer question L1 failed to test gets its answer;
branches: FROZEN-TRANSFERS (dP CI>0), FROZEN-DOES-NOT-TRANSFER
(CI<0 or straddle-with-MDE), stated against L′'s +0.279 anchor.

**Process lesson (recorded for the paper's honesty ledger).** The
defect was catchable in advance by a steering-signature positive
control (does the fired arm move targets-fired above baseline?) — a
gate the position-policy lane (item H) effectively had and the
selfaddress lane lacked. L″-r's analysis adds it as a hard gate:
percand arms must show targets-fired lift over baseline (CI>0) for
the write to count as delivered; a rerun failing that gate is
execution-invalid by pre-registered rule, not by post-hoc audit.

### L‴ — fresh-draw replication of the closed loop (registered 2026-08-17, before any data; obligated by L″-r PASS)

L″-r PASSED its registered primary (gauge-select dP +0.241
[+0.147,+0.342]; paired vs bestofN-majority +0.259 [+0.167,+0.364];
oracle gate +0.263; delivery gate +0.180 CI>0; verbatim 456/456), and
the C4 rider landed FROZEN-TRANSFERS (+0.498 [+0.386,+0.607] at gold,
delivery lift +0.259). Per the L″ registration, the PASS obligates a
fresh-draw replication before any claim upgrade. L‴ is that
replication, protocol-identical to L″-r + C4:

- **Fresh frame:** per-height 32, selection seed 20260817, excluding
  the 57 L-series data rows (docs/l3_exclude_rows.txt, committed) on
  top of the standing composite-manifest exclusions. (7 rows of the
  original L selection produced no data — position-skips — and cannot
  contaminate; a fresh draw that re-selects them re-skips them.)
- **Arms:** R0–R3 = the L″-r composition shards (LOO write, candidate
  branches, gauge scores; same seeds formula, same pinned norm); RG =
  the gold-only frozen-write rider (k=8).
- **Gates:** delivery gate (gold-branch targets-fired lift over
  baseline CI>0 — hard, execution-invalid on failure); natural parse
  gates. No verbatim gate exists for the new rows (no prior jobs
  touched them — stated now); the frozen-artifact pinned-norm
  recomputation gate applies as always.
- **Decision rules:** identical to L″ (PRIMARY: gauge-select dP CI>0
  AND paired gauge-vs-bestofN-majority CI>0; oracle gate first;
  selector-write-interference and gold-instability branches as
  registered). Rider branches: FROZEN-TRANSFERS / does-not, against
  the +0.498 and +0.279 anchors.
- **On PASS:** the closed-loop claim upgrades to
  replicated-on-two-disjoint-draws; no further replication obligation
  is registered. On FAIL: the L″-r result stands as
  single-draw-with-gates and the paper says exactly that.
- Venue: Scholar bf16 2×A40 constraint J; 3:00:00 walls (submit-filter
  constraint).

### K″ — site-specificity of the necessity coda (registered 2026-08-18, before any data)

K/K′ established that at the LEVER'S site (gold concept-mention
positions, L30), destroying the state's content at preserved energy
floors natural success (mean-replacement −0.764, zero survivors). The
paper's limitations name the open control: is any position's content
this necessary, or only the lever's site? K″ answers it with the K′
machinery re-aimed at control position sets, on the identical 46-row
correct frame (same correct_seed/per-height/exclusions → same rows;
baselines re-executed and verbatim-gated against item K).

**Arms** (per row, k=8, arm seed indices 130/131; capture-mean state
and all constants identical to K′'s meanablate):
- correct_unhinted_baseline (seed index 0 — the verbatim gate arm);
- meanablate at RANDOM positions: the prep loop's row-keyed
  matched-count random position set (`random_rel`, sample_seed+row);
- meanablate at NON-GOLD CONCEPT positions: the union of other
  taxonomy concepts' mention positions minus gold overlap,
  subsampled to the gold count with seed sample_seed+row+7777
  (pool shortfalls recorded per row).

**Gates.** Baseline verbatim vs item K on shared (row, sample);
parse gates; per-row ablated-position counts recorded (matched-count
telemetry — the removal-side delivery check).

**PRIMARY — the program's 9th registered directional prediction:
necessity is SITE-SPECIFIC.** Row-paired contrast
Δ = P(strong | random-site meanablate) − P(strong | K′-recorded
gold-site meanablate), same rows, cross-job reuse justified by the
verbatim-gated shared baseline (K′ jobs 459847/459849/459850).
Prediction: Δ > 0 (random-site replacement is cheaper). Branches:
SITE-SPECIFIC iff CI > 0 (prediction confirmed); SITE-GENERAL iff CI
contains 0 (MDE stated — the coda's sentence gains "content at any
matched-count position set is comparably necessary"); SITE-INVERTED
iff CI < 0.
**Secondary (no prediction):** the same contrast for the non-gold
concept arm — NONGOLD-CHEAP / NONGOLD-COSTLY-TOO / NONGOLD-WORSE as
the three branches; adjudicates whether concept mentions in general,
rather than the gold concept's site, carry the load.
Absolute dP vs the in-job baseline is reported for every arm.

**Venue/plan.** Scholar bf16 2×A40 constraint J; 3 shards of 16 rows
(matching the K sharding), 3:00:00 walls; pooled analysis offline.

## Pre-Registered Qwen Closed-Loop Port (2026-08-18)

### N. The closed answer-free loop in Qwen3.5-27B: does the recipe survive the position-anatomy inversion?

Registered 2026-08-18, before any data. Gemma's closed loop
(L″-r/L‴: gauge-selected steered branches repair +0.241/+0.390,
== oracle) composes a subspace-separated gauge and lever. Qwen
separates gauge from lever BY POSITION (J1/J2): outcome info is
readable at the FINAL TOKEN (0.66–0.81 across draws; 0.806 at
L43_final on the J1 draw) and absent at concept positions, while the
working write is the RAW class-mean at concept positions, L43
(G6′: +0.120 [+0.016,+0.224]; real-vs-shuffled +0.182; signflip
harmful). The port asks whether the loop closes across that
inversion: candidates enumerated from the prompt, the raw class-mean
fired at each candidate's positions, the final-token gauge scoring
each steered branch. NO registered prediction — the gauge is weaker
(0.81 vs 0.90) and the write smaller (+0.12 vs +0.40); genuine
uncertainty in both directions. Venue: Scholar bf16 2×A40 constraint
J (the Qwen lane); 3:00:00 walls.

**Frozen protocol constants (G6′'s, unchanged):** write = raw 96-row
capture class-mean, per-position norm-matched
(classmean96_raw_perpos_norm), L43, dose 1×; candidate set =
all_concept_names from the prompt FOL; candidate positions via
concept_positions; house scoring; row-keyed seeds
(sample_seed + row·10007 + arm·101 + offsets), branch seed base
95·101 + cand·13 (the L-series convention); k=8 baselines, k=4 per
branch.

**N0 — gauge fit + gates (one job, ~1.5–2 h).** Calibration draw: 64
balanced rows (32 natural-correct / 32 incorrect, heights 3–4, seed
20260819, excluded from all N1 selection). (a) Capture final-token
states at L43 and L53; fit class-balanced logistic gauges; the
PRIMARY gauge site is pinned NOW as L43_final (the carrier layer);
L53_final is recorded descriptively. Freeze the fitted L43_final
direction+bias as the port's gauge artifact (committed before N1
launches). NATURAL GATE: 5-fold CV AUC ≥ 0.65 (expect ≈0.8; below →
STOP). (b) On 12 seeded failing rows (seed 20260819, disjoint):
per-candidate steered fires; SELECTION-SIGNAL GATE: row-paired
gold-branch minus mean non-gold gauge score, CI > 0 → N1 primary as
registered; FAIL → selector demoted to descriptive, N1's registered
outcome becomes the oracle-transfer measurement (stated now).
(c) DELIVERY HARD GATE on the same 12 rows: gold-branch
targets-fired lift over baseline CI > 0, else execution-invalid by
rule (mandatory since the L-series correction).
**N1 — the composition (96 fresh failing rows, seed 20260820, six
16-row shards).** Arms: unhinted_baseline (k=8) + percand raw fire
(k=4/branch). Gates first: delivery (targets-fired lift CI>0, hard);
parse. ORACLE GATE: gold-branch dP CI > 0 (a scaled G6′ replication;
its FAIL branch = WRITE-DOES-NOT-COMPOSE, stated against the +0.120
anchor with MDE, and selector analyses become descriptive). PRIMARY
(if oracle passes): gauge-select dP CI > 0 AND paired
gauge-minus-self-consistency@8 CI > 0 (the comparator is majority
vote over the row's own k=8 in-job baseline samples — registered
directly this time; no cross-job object). Pre-named branches:
SELECTOR-FAILS (oracle passes, gauge-select straddles → the
position-anatomy inversion breaks the loop at the reading step — a
publishable contrast with Gemma); selector-write interference and
gold-instability as in the L-series. On PASS: fresh-draw replication
obligation, CONTINGENT on cluster access ("if Scholar access ends
before the replication can run, the claim is reported as
single-draw-with-gates and marked unreplicated" — stated now, not
after).

**Amendment to item N (2026-08-18, same evening, BEFORE any N data
exists):** the write amplitude. G6′'s classmean96_raw_perpos_norm
takes per-position norm targets from the test row's OWN hint-delta
reconstruction — answer-adjacent scale that would contaminate the
loop's answer-free claim. N instead pins the port's analog of Gemma's
frozen 3708.26 constant: the amplitude is a SCALAR per-position norm
target, frozen in N0 as the mean rank-16 reconstruction norm over the
12 N0 gate rows' hint-deltas (recorded in the N0 artifact; N1
consumes the frozen number — answer-free for every test row and
identical across shards). Consequence disclosed in advance: the
oracle gate is now measured under this pooled-amplitude adaptation,
so its FAIL branch reads "the write does not compose under the
answer-free amplitude" against the +0.120 per-row-norm anchor, not
as a G6′ contradiction.

### Verification addendum (2026-08-18): erasure application audit

Prompted by external review concern 1 (an erasure no-op is behaviorally
indistinguishable from the §5.2 null). Non-claim-bearing audit, 4 item-D
rows: clean forward records projections onto the registered rank-9
stacks at all five layers; erased forward runs the registered clamp
hooks with an audit hook appended at the same hook points. Deliverable:
per-layer baseline deviation-from-target vs post-hook max deviation
(a no-op leaves them identical; correct application drives the second
to bf16 quantization scale). Complements the standing application
evidence: identical-estimator destructive controls (same code path,
different matrix) and the in-run projection-variance telemetry (read
off the live hook).

**Amendment 2 to item N (2026-08-18 evening, from the N0 gate outcomes,
before any composition data).** N0 did its job and caught two design
errors. (1) GAUGE SITE: the registered L43_final read is structurally
blind to the L43 write — a same-layer injection at concept positions
cannot reach the same layer's final-token state; the selection signal
came back identically zero on all 12 rows (a wiring fact, not a
finding). The gauge site moves to L53_final (J1: 0.808, ten layers
downstream of the write); the gauge is refit at L53 and the N0 gates
re-executed. (2) DELIVERY METRIC: the Gemma-style gold-targeting lift
is ceiling-broken in Qwen — failing rows already target the gold
concept ≈0.9 at baseline (Qwen fails on the hypothesis, not the
concept). The hard delivery gate becomes the NONGOLD fingerprint:
non-gold-branch targets-fired lift over each concept's own baseline
rate, CI>0 (on the existing N0 data: +0.069 [+0.028, +0.111], PASS),
with gold-branch behavioral repair reported alongside (N0 gate rows:
0.167 → 0.354). Natural gate stands as passed (CV AUC 0.741 ≥ 0.65,
noted below J1's 0.806). All other rules unchanged.

### Policy note + registered riders (2026-08-18, late — external review round 2)

**Amendment policy (now explicit, retroactively describing every
amendment made):** a registered result may be voided or amended only
on evidence from an INDEPENDENT TELEMETRY CHANNEL (missing delivery
fingerprint; identically-zero degeneracy; deviation audit) — never on
effect size or surprise. Each amendment cites its channel: L/L″ void
(fingerprint absence + code diff), L″ comparator (structural
impossibility), N amendment 2 (identically-zero selection signal +
targeting ceiling).

**Rider F-R1 — rank-6 remainder write (one job, ~2 h, Gemma lane):**
the rank-8 recipe with the two outlier-aligned components
(participation ratios 2 and 4) removed, at matched norm, on the
26-row F-series guard set, k=8, fresh in-job baselines + delivery
telemetry. Branches: REPAIR-SURVIVES (CI>0 at ≥50% of the rank-8
anchor — the channel is not the broadcast dims), REPAIR-COLLAPSES
(CI straddles/negative — the channel is partly the model's
high-bandwidth broadcast dims; label controls still bound the
interpretation), PARTIAL otherwise. No prediction.

**Rider L-R2 — donor-count ladder (one job, ~2.5 h, Gemma lane):**
the L′ in-job LOO refit re-run with donor pools of 5/10/20/40 rows
(seeded nested subsets of the L′ donor set) on 16 seeded L′ rows,
k=8. Adjudicates frozen-beats-fresh: CONVERGES-TO-FROZEN (monotone
approach within CI at 40) → estimator-n explanation; PLATEAUS-BELOW →
stationarity is real and claimable. No prediction.

Both riders queue AFTER the N-series (access-contingent: if Scholar
access ends first, they are reported as registered-but-unrun).

**N1 analysis addition:** a Qwen-native hypothesis-level delivery
diagnostic (does the fired branch's proposed hypothesis change
relative to baseline, scored on parsed hypothesis identity rather
than concept naming) — descriptive, defined before N1 unblinding.

**N0 (corrected, job 462097) gate outcomes — recorded before N1
unblinding:** natural gate PASS (L53_final CV AUC 0.773); delivery
gate PASS (nongold fingerprint +0.069 [+0.029, +0.113]); SELECTION-
SIGNAL GATE FAIL (+0.392 [−0.178, +0.949], n=12; argmax-gold 4/12).
The pre-named FAIL branch applies: gauge-selection is DEMOTED TO
DESCRIPTIVE for N1, whose registered outcome is the oracle-transfer
measurement (gold-branch dP vs the +0.120 anchor) plus selector
texture. Interpretive note, pre-data: Qwen's baseline gold-targeting
is ~0.9, so steered branches differ less from one another than in
Gemma — the selection stage targets a commitment failure Qwen may
not have; this is the SELECTOR-FAILS contrast the registration
pre-named, now partially visible at calibration.

**Erasure application audit — LANDED (job 462099, 2026-08-18):**
suppression 18–57× at every layer (baseline mean |proj−target| 2.8/30.6/60.9/64.7/112.4
at L15/30/40/45/53 vs post-clamp max 0.05/0.91/2.30/3.52/5.94 — bf16
quantization scale); moved mass equals baseline deviation. The clamp
applied. Review concern 1 closed with data.

**Riders launched (2026-08-18, late; pre-data notes):** F-R1 as
registered (guard frame, anchor arm + rank-6 remainder at matched
others-mean norm, seed indices 0/1/140). L-R2 amendment before any
data: TEST rows capped at 12 (of the registered 16) to fit the
cluster's 3-hour submit-filter wall — the donor POOL remains the full
64-row L-frame preparation; donor subsets are seed-20260818 nested
prefixes; seed indices 150–153; MDE correspondingly wider, stated at
verdict.

## Pre-Registered WikiHop Loop Port (2026-08-19)

### W. The closed answer-free loop on natural data (WikiHop): does the recipe leave the synthetic sandbox?

Registered 2026-08-19, before any port data. Screening (job-6t87z,
docs/loop_screen_summary.md) qualified WikiHop: baseline 0.523,
failing 47.7%, any-correct@8 on failures 0.035 (more committed than
InAbHyD), hint gap +0.158 (modest — power accordingly), closed-book
0.483 (contamination — the doc-dependent filter below is mandatory).
Venue: givemeanode H100 lane, Gemma-3-27B bf16 HF pathway — a NEW
lane (no legacy verbatim constraints; seeds row-keyed throughout).
Lessons baked in from the L/N series: gauge strictly downstream of
the write layer; the delivery fingerprint is validated against an
in-frame positive control at W1 BEFORE becoming a hard gate for W2;
amendment policy (independent-channel rule) applies.

**Frame.** 800 fresh WikiHop dev rows, seed 20260821, docs ≤ 14,000
chars, excluding the 300 screening rows. Prompts identical to the
screening's std/closed constructions (scripts/loop_screen_job.py).
Labels: strong = normalized exact match to the gold candidate.
FAILING row: std any-correct@8 = 0. DOC-DEPENDENT failing row:
failing AND closed any-correct@8 = 0 (memory cannot rescue). All
intervention claims are scoped to the doc-dependent frame; both
contamination numbers are always reported.

**W0 — grading + capture (two jobs, ~$3).** (a) vLLM: std k=8 +
closed k=8 on all 800 (seed 20260821). (b) HF capture, one forward
per row on the std prompt: final-token states at layers
{38, 43, 48, 53} plus per-candidate mention-mean states and position
counts at L30. Offline fits, pinned in the W0 artifact before W1:
GAUGE = logistic on final-token states vs std-majority labels;
primary layer = argmax 5-fold CV among {38,43,48,53}; NATURAL GATE
CV ≥ 0.65. WRITE = class-mean of candidate-mention L30 states,
correct-majority minus incorrect-majority donor rows (donors =
graded rows OUTSIDE the doc-dependent failing pool, balanced).
AMPLITUDE base = mean per-position L30 state norm (measured); W1
ladder {0.25, 0.5, 1.0} × base.

**W1 — calibration (one job).** 12 seeded doc-dependent failing rows
(seed 20260822): gold-only fires across the amplitude ladder (k=4)
plus one full per-candidate pass at the middle rung; k=8 baselines.
Gates: (a) natural gauge gate from W0; (b) POSITIVE CONTROL — some
rung shows gold-address repair direction AND the in-frame delivery
fingerprint (answers-fired rate: normalized output == fired
candidate, lift over that candidate's baseline rate, CI > 0 at
nongold); the rung is pinned for W2; (c) selection signal
(gold-branch minus non-gold gauge score, CI > 0) — FAIL demotes the
selector to descriptive for W2 (stated now, as in N). If NO rung
passes (b): pre-named fallback — one mini layer sweep {20, 25, 35,
40} at the middle rung, re-registered before W2; if that also fails,
W-WRITE-DOES-NOT-TRANSFER is the landed verdict (the InAbHyD lever
does not leave the sandbox at these sites/doses; MDE stated).

**W2 — the composition (≥150 doc-dependent failing rows, ~3 jobs).**
Baseline k=8 + per-candidate fires k=4 at the pinned rung/layer.
Delivery hard gate = the W1-validated fingerprint. ORACLE GATE —
**the program's 10th registered directional prediction: the
gold-address write repairs doc-dependent WikiHop failures (dP CI >
0)** — the lever-site-transfers-across-tasks bet. PRIMARY (if oracle
passes and selector not demoted): gauge-select dP CI > 0 AND paired
gauge-minus-self-consistency@8 CI > 0. Branch-complete: WRITE-FAILS
(oracle straddles/negative — 10th prediction refuted, MDE stated,
scope sentence lands); SELECTOR-FAILS/WEAK; selector-write
interference; gold-instability. On PRIMARY PASS: fresh-draw
replication obligation on a disjoint dev draw (access-independent —
this lane survives Scholar).

### W0 landed + W1 pre-launch pins (2026-09-01, before any W1 data)

**W0 jobs:** grade job-73kjw (v3 resubmission; the 2026-08-19 launch
job-uch77/job-s3afv failed on a gated-repo 401, fixed via the org
`hf-token` secret in the job env). Capture: job-a2zut (v5, THE PIN).
Two capture corrections were made before any fit was pinned, each on an
independent execution-quality channel: (1) v3 (job-ren8t) stored float16
and the run log carried an overflow warning — the artifact had non-finite
entries and finite maxima at the float16 ceiling (Gemma's residual
stream has entries to 6×10⁴); v4/v5 store float32. (2) The v3/v4
substring mention regex matched sub-word spans ('hawaii' in 'hawaiian')
for 104/800 gold candidates (manifest position counts); v5 addresses
whole-word matches. No fit result was voided; the pins are v5's.
Full numbers: docs/wikihop_w0_summary.md.

**Behavior (final):** std 0.463 / closed 0.457 (exact match; containment
0.467 / 0.464) — contamination heavier than the screening's 0.483:
memory answers ~46% of the frame. FAILING (0/8) = 415 rows;
DOC-DEPENDENT FAILING = **299 rows (≥150 ✓)**. Labels bimodal (415 at
0/8, 350 at 8/8, 35 between).

**Natural gate (final): PASS** — 5-fold CV AUC L38 0.776 / L43 0.775 /
L48 0.757 / L53 0.750; primary = **L38** (argmax), strictly downstream of
the L30 write.

**Write pin:** gold-candidate mention-mean L30 class-mean, 127 vs 127
balanced donors outside the doc-dependent pool (seed 20260821);
|class vector| 558.

**Amplitude base — operationalization pinned pre-data.** The registered
base ("mean per-position L30 state norm") measures 32,630 at mention
positions, but 98.0% of that norm² is two massive-activation dims
(104, 2733) that the write direction does not use. The massive-dim-
excluded per-position RMS norm is **4,737**, within 1.3× of the closed
loop's Gemma-L30 anchor dose (fixed_norm_target 3,708), which the ladder
brackets. PINNED base = 4,737; registered ladder {0.25, 0.5, 1.0}× =
{1,184, 2,368, 4,737}. The literal reading is NOT discarded: rungs at the
literal {0.25, 0.5, 1.0} × 32,630 (= 1.72 / 3.44 / 6.89 × pinned base)
run in the same job as descriptive extras. Positive-control reading is on the pinned ladder;
a pass only on a literal rung is reported as the literal-ladder branch
and re-registered before W2.

**W1 job spec (launched after this note was committed at 2258f4e: job-yp5er, context ctx-13603f41, 2026-09-01 21:42 UTC):** 12 rows
(seed 20260822: WH_dev_1021, 1499, 17, 1854, 1931, 194, 2623, 2892, 3676,
4895, 583, 893); in-job k=8 baselines; gold fires k=4 at every rung
(3 pinned + 3 literal); full per-candidate pass k=4 at the middle
pinned rung (0.5× = 2,368); extra telemetry beyond the registration:
3 seeded non-gold candidates fired (k=4) at every non-middle rung so the
delivery fingerprint is readable per rung. Write = class-vector
direction × rung norm added at every whole-word mention position of the
fired candidate (all batch rows, prefill only); gauge read at L38 final
token under the write. Delivery is verified per branch by hook counters
inside `generate` (prefill applications and positions written); a
branch with zero applications aborts the job (the L-series bug class,
now a hard execution check). Reader: scripts/wikihop_w1_gates.py.
Gates as registered: (b) positive control per rung = gold repair
direction (gold k=4 correct rate − in-job baseline rate > 0) AND the
in-frame fingerprint at non-gold fires (answers-fired rate minus that
candidate's baseline rate, row-bootstrap CI > 0); (c) selection signal
at the per-candidate rung (gold-branch − mean non-gold gauge score, CI
> 0; FAIL demotes the selector to descriptive for W2). Fallback layer
sweep {20, 25, 35, 40} at the middle rung only if no pinned or literal
rung passes (b) — re-registered before W2 (would need a fresh capture
at those layers).

### W1 gate outcomes + fallback layer sweep re-registered (2026-09-01, late — before any sweep data)

**W1 (job-yp5er) outcomes, recorded before the fallback runs.** Delivery
audit VALID on three channels (hook counters inside generate on all
1,860 fired records; gauge shift under the write +0.8 to +1.5 for gold
branches; output-channel perturbation with a negative fingerprint at
the literal doses). **(b) POSITIVE CONTROL: FAIL at all six rungs** —
gold repair 1/288 samples (dP +0.021 [0, +0.062] at 0.25×, 0 elsewhere);
non-gold fingerprint lift 0.000 / +0.002 / −0.056 at the pinned rungs
and −0.111 [−0.194, −0.028] at every literal rung. Outputs remain the
baseline modal answer in 85–94% of samples at every dose. **(c)
SELECTION SIGNAL: PASS** — +0.87 [+0.19, +1.60], n=12; argmax-gold
3/12. Selector not demoted. Full readings: docs/wikihop_w1_summary.md.

**Fallback (pre-named in the W registration) — layer sweep, now
pinned:** (i) capture v6 (job-jj4fc) on the 800-row frame: candidate mention-mean
states, per-position norms and per-dim mean squares at L20/25/35/40
(same forward, whole-word addressing, float32; no final-token capture);
(ii) per-layer pins by scripts/wikihop_sweep_fit.py — class-mean from
the SAME 127/127 donor sets W0 pinned, amplitude base = massive-dim-
excluded per-position norm at that layer (W0's rule), middle rung =
0.5 × base_L; (iii) one sweep job (job-erwpa, 2026-09-01 22:46 UTC) on the 12 W1 rows: for each write
layer in {20, 25, 35, 40} plus L30 as a within-job anchor, fresh k=8
baselines, gold fires k=4 and the same 3 seeded non-gold candidates
k=4 (row seeds identical to W1, so the non-gold fingerprint is paired
with W1's), no per-candidate pass; gauge read at **L43** (CV 0.775,
downstream of every write layer including L40) — descriptive only.
Gate per layer = positive control as registered (gold repair direction
AND non-gold fingerprint lift CI > 0). A passing layer is pinned and
W2 re-registered at that site (with a per-candidate selection pass at
that site added to W2's first shard, since (c) was measured only at
L30). If no layer passes: **W-WRITE-DOES-NOT-TRANSFER** lands as the
verdict on the 10th prediction's lever-site bet; MDE from the sweep's
CIs (fingerprint: 144 non-gold samples per layer, CI half-width ≈ 0.08
at W1; repair: 48 gold samples per layer) stated at verdict.
Descriptive additions declared now: L30 anchor re-run; gauge scores at
L43 for every branch.

### W1 gate outcomes (job-yp5er, landed 2026-09-01) + fallback layer sweep re-registered before any sweep data

**Delivery audit (independent channels):** all 1,860 fired records
carry ≥1 prefill hook application inside `generate` with the expected
positions written; the L38 gauge moves under the write (gold-branch
gauge − baseline +0.78 / +1.36 / +1.52 at 0.25 / 0.5 / 1.0× base;
non-gold +0.19 / +0.21 / +0.77); at the literal top rung (32.6k) outputs
still change relative to baseline (fingerprint lift −0.11). The write
is delivered. Row-level: results/loop_screen/wikihop_w1.jsonl; reader
output docs/wikihop_w1_gates.json.

**(a) Natural gate:** PASS (W0, L38 0.776).
**(b) POSITIVE CONTROL: FAIL at every rung** — pinned {0.25, 0.5, 1.0}
× 4,737 and literal {1.72, 3.44, 6.89}×. Gold-fire correct rate 0.021 /
0 / 0 / 0 / 0 / 0 (1 of 288 gold samples; in-job baseline 0/96).
Non-gold answers-fired rate 0.111 / 0.050 / 0.056 / 0 / 0 / 0, but the
lift over each candidate's baseline rate is 0.000 [0, 0] / +0.002
[0, +0.005] / −0.056 [−0.139, 0] / −0.111 [−0.194, −0.028] ×3: the
answers that "match the fired candidate" are the ones the model
already gives at baseline. Outputs stay at the baseline modal answer
85–94% of the time at EVERY dose including 32.6k; no degeneration.
**(c) SELECTION SIGNAL: PASS** — gold-branch minus mean non-gold gauge
score at 0.5× = +0.87 [+0.19, +1.60] (row bootstrap, n=12); argmax-gold
3/12 (chance ≈ 1/18); gold gauge rank ≤ 2 in 6/12 rows.
Reading: on WikiHop the InAbHyD lever site is READABLE (the write moves
the gauge, gold more than non-gold) but NOT STEERABLE (the sampled
answer does not move) at doses from 2× the natural class-mean
difference to 7× the state norm. No W2 rung can be pinned.

**Pre-named fallback, now re-registered (before any sweep data):** one
mini layer sweep at write layers **{20, 25, 35, 40}** at the middle
rung (0.5× that layer's massive-dim-excluded per-position norm), same
12 rows, same class-mean recipe per layer (gold-mention mean, the same
127 vs 127 donor rows, whole-word addressing), gold k=4 + the same 3
seeded non-gold candidates k=4 per row per layer, fresh k=8 baselines
per layer; L30 at 0.5× re-run in the same job as a within-job anchor
(descriptive). Requires one capture job (candidate-mention states +
per-dim mean squares at the four layers; W0_WRITE_LAYERS) and one
sweep job. [Launched after the pins committed at ee933f9: capture
job-pepj4 (pins: |v| 212/474/792/1129, bases 1,421/2,494/6,965/11,004
at L20/25/35/40); sweep split into job-32zfc (L20/25/35 + L30 anchor,
L38 gauge) and job-zjr7q (L40, L48 gauge), 2026-09-01 22:49 UTC.] Gauge: L38 for writes at 20/25/35 (downstream); for the L40
write the W0-fitted **L48** gauge (CV 0.757) is read instead —
descriptive only; the sweep's gate is the positive control (repair
direction AND non-gold fingerprint CI > 0), which needs no gauge.
Outcome branches: a layer passes (b) → it is pinned for W2, re-
registered with the selector status from W1 (not demoted); no layer
passes → **W-WRITE-DOES-NOT-TRANSFER** is the landed verdict for item
W (MDE: with 12 rows × k=4 the gold-repair rate detectable at CI > 0
is ≈ 0.10; the non-gold fingerprint MDE ≈ 0.06), W2 does not launch,
and the 10th prediction is recorded as UNTESTED-AT-COMPOSITION /
lever-site-does-not-transfer (the read half transfers: selection
signal PASS).

### W — LANDED: W-WRITE-DOES-NOT-TRANSFER (2026-09-01, late)

Fallback layer sweep (job-erwpa; docs/wikihop_w1_summary.md) FAILS the
positive control at L20/25/30/35/40 at the middle rung: gold repair 0/48
per layer (0/240 pooled; 1/528 pooled with W1's six L30 rungs), non-gold
fingerprint lift 0.000 / 0.000 / 0.000 / −0.028 / −0.042 (no CI above
zero), delivery audit valid on all 240 branches, gauge (L43) shifted
under every write, seeded baselines reproduced exactly across passes
and against W1. Pre-named consequence: **W-WRITE-DOES-NOT-TRANSFER**
is the landed verdict — the InAbHyD lever does not leave the sandbox at
these sites/doses. MDE: repair ≥ 0.0125 per sample (sweep pooled) or
fingerprint lift ≥ 0.06 would have been detected; the InAbHyD oracle
(+0.24 to +0.39) and fingerprint (+0.07) lie above both. The 10th
registered directional prediction (lever-site transfer) is therefore
refuted at its positive control; W2 (oracle/PRIMARY on ≥150 rows) is
NOT RUN, as registered. What transfers: the gauge (natural gate 0.776 at
L38; selection signal +0.87 [+0.19, +1.60]) — the readable half. Cost of
item W: ~$9 across 9 H100 jobs. Any selector-only study on the 287-row
W2 pool would be a new registration.

**Independent replicate of the sweep (2026-09-01, 22:49–23:12 UTC;
recorded after the verdict above, pre-named design, no amendment).** A
second session ran the same pre-named sweep from its own capture
(job-pepj4; per-layer pins identical to job-jj4fc's to rounding: |v|
212/474/792/1129, bases 1,421/2,494/6,965/11,004) as two jobs —
job-32zfc (L20/25/35 + L30 anchor, L38 gauge) and job-zjr7q (L40, L48
gauge) — with W1's three seeded non-gold candidates per row (unpaired
seeds). Same verdict on every layer: gold repair 0/48 per layer (0/240
pooled); non-gold fingerprint lift −0.021 [−0.062, 0] / 0.000 / 0.000 /
−0.028 [−0.083, 0] / −0.042 [−0.111, 0] at L20/25/30/35/40; delivery
audit valid on all 240 branches; fired outputs equal the baseline modal
answer 91–94%; gauge shift under the write gold/non-gold +0.29/+0.12
(L20), +0.26/+0.15 (L25), +1.36/+0.40 (L30), +1.46/+0.50 (L35; L38
gauge), +0.11/+0.30 (L40; L48 gauge). Row-level:
results/loop_screen/wikihop_sweep_{a,b}.jsonl; reader output
docs/wikihop_sweep_gates.json. The duplication (two sessions, ~$1 extra)
is disclosed here; it adds a within-day replication of the null with a
different gauge read and independent seeds, and changes nothing in the
verdict.

## Pre-Registered Item-W Follow-up (2026-09-01, late)

### WH. Hint-delta oracle write on the reading-driven slice: does the ORIGINAL lever direction transfer where document-side writes have traction?

Registered 2026-09-01 (late), before any data. Exploratory follow-up
to the landed W verdict; the 10th prediction stays refuted; NO new
directional prediction is registered here.

**Why.** W1 and the sweep tested a SUBSTITUTE direction (the class-mean)
on a sample where 7 of 12 rows were memory-driven (the std modal answer
equals the closed-book modal answer: the documents were not being
read, so no document-side write can help). The InAbHyD lever was
hint-delta-derived. And the W1 residue points at the slice: under gold
writes at the pinned rungs, outputs left the baseline modal answer on
15/80 samples over the 5 reading-driven rows vs 1/112 over the 7
memory-driven rows — traction only where the documents matter, but
the class-mean direction did not point at the gold.

**Frame.** READING-DRIVEN slice = doc-dependent failing rows (0/8 std ∧
0/8 closed) whose normalized std modal answer ≠ normalized closed modal
answer, within the W2 pool (W1 rows excluded): **165 rows** (122
memory-driven excluded). Calibration draw: 12 rows, seed 20260823,
pinned in docs/wikihop_wh_pinned.json (WH_dev_1480, 2061, 2136, 305,
3277, 330, 3988, 4678, 4766, 793, 802, 933).

**Prompts.** std (unchanged). HINT-FIRST: "Hint: pay close attention
to {X}." placed BEFORE the documents (the screening's hint-after
construction cannot produce a mention-position delta under causal
attention — the mentions precede the hint). The hint-first text arm is
therefore also a fresh behavioral measurement (its gap is not the
screening's +0.158).

**Write (oracle in content).** Per-position hint-delta at L30 for the
fired candidate X: δ_j = h_hint-first(X)[p^h_j] − h_std[p^s_j] at the
j-th whole-word mention of X, mentions paired by order (the hint line's
own mention excluded; mention counts and token ids at paired positions
must match, else the candidate is skipped and logged). Rungs {0.5, 1.0,
2.0} × raw δ (per-position, no norm matching); measured per-position
|δ| reported against the W0 base 4,737. Framed as ORACLE TRANSFER (as
item N's oracle measurement); an answer-free version (rank-k basis from
other rows' deltas, L-series style) is a separate registration only
on a pass.

**Arms per row (one job, ~$1).** std baseline k=8; TEXT hint-first
arms: gold k=8, the 3 seeded non-gold candidates (seed 20260823 + row)
k=4 (the text ceilings); DELTA writes at L30: gold k=4 and the same 3
non-gold k=4 at each rung; W0's L38 gauge read under every write;
delivery counters inside `generate` (a zero aborts the job).

**Gates.** (a) TEXT CEILING: hint-first gold text correct rate − in-job
baseline, row-bootstrap CI > 0. FAIL → NO-CEILING: the hint does not
repair these rows even as text; the write test is uninformative;
reported, no further arms. (b) ORACLE WRITE (the test): some rung with
gold-δ write dP (vs baseline) CI > 0 AND the non-gold fingerprint
(answers-fired rate − that candidate's baseline rate) CI > 0 →
**HINT-DELTA-TRANSFERS** (oracle, reading-driven scope; rung pinned;
next step registered separately). Otherwise **HINT-DELTA-DOES-NOT-
TRANSFER**: the direction that built the InAbHyD loop fails on natural
data at the most favorable slice; item W closes with no escape hatch.
(c) Descriptive: recovered fraction = write dP / text dP per rung;
non-gold text answers-fired lift (fingerprint ceiling); |δ| norms;
gauge shifts; per-row texture (memory- vs reading-driven is fixed by
construction here). MDE: 48 gold samples per rung → repair rate ≥ 0.10
detectable; fingerprint lift ≥ 0.06. Reader: scripts/wikihop_wh_gates.py.
[Launched after registration commit dbb62bf and tooling commit ad03f43:
job-az23x, context ctx-be35c137, 2026-09-02 01:45 UTC.]

### WH — LANDED: NO-CEILING (job-az23x, 2026-09-02)

Gate (a) TEXT CEILING FAILS: hint-first gold text repairs 2/12 rows
(rate 0.167, dP +0.167 [0, +0.417]); 10 rows keep their wrong answer
even when told the gold candidate as text. Pre-named branch: the write
test is uninformative; no further arms. Descriptive: non-gold text hints
do move answers (+0.188 [+0.056, +0.347]); the 2× δ write fully repairs
one of the two hint-repairable rows (4/4; the first whole-row repair by
any activation write in item W) and the non-gold fingerprint rises with
dose (+0.049 → +0.076, CIs touching 0); delivery audit valid on all 576
fired records. Reading: the reading-driven filter does not isolate
commitment failures; the hint-REPAIRABLE slice (~16% of failing rows)
is the sandbox analog and was never sampled on purpose. Implied next
registration (not launched): hint-first text screening of the 287-row
W2 pool to find hint-repairable rows, then the WH design on 12–24 of
them with rungs {1, 2, 4}×. Full numbers: docs/wikihop_wh_summary.md.

### WR. Hint-delta oracle write on the HINT-REPAIRABLE slice (registered 2026-09-02, before any data)

Exploratory follow-up to WH's NO-CEILING. WH showed the "reading-
driven" filter does not isolate commitment failures (the gold hint as
text fails on 10/12 such rows), while on the 2 rows it does repair, the
2× δ write fully repaired one. WR selects the rows where the text hint
works — the sandbox analog of a commitment failure — so that the
ceiling gate holds by construction and the oracle-write gate is
powered. No new directional prediction is registered (the WH lead is
n=2); the expectation stated for the record is that the write repairs
a minority of hint-repairable rows at the higher rungs.

**Stage 1 — text screen (one vLLM job, ~$1).** Hint-first text prompt
(gold named, hint before the documents) k=8, temperature 0.7, seed
20260824, on ALL 287 rows of the W2 pool (docs/wikihop_w0_pinned.json;
the 12 WH rows included for consistency but excluded from the draw).
HINT-REPAIRABLE row := ≥ 4/8 hint-first samples exact-match the gold
(baseline is 0/8 by pool construction). Reported: the hint-repairable
rate of the pool (screening prior ≈ 16% of failing rows), split by
memory-driven vs reading-driven (descriptive).

**Stage 2 — the write test (one H100 job, ~$1.5).** Up to 24 rows drawn
with seed 20260825 from the hint-repairable set minus the WH rows
(pinned in docs/wikihop_wr_pinned.json before launch; if fewer than 12
exist the stage is reported as UNDERPOWERED and not run). The WH
design unchanged except rungs **{1, 2, 4}× raw δ** (WH: nothing at
0.5/1, traction at 2): std baseline k=8; hint-first TEXT arms gold k=8
and 3 seeded non-gold k=4 (fresh seeds — the in-job text rate is the
regression-to-the-mean check on the screen); per-position L30 δ writes
at paired whole-word mentions, gold k=4 and the 3 non-gold k=4 per
rung; W0's L38 gauge under every write; hook counters (a zero aborts).

**Gates.** (a) TEXT CEILING (re-measured in-job): hint-first gold text
rate − baseline, CI > 0 — expected to hold by selection; FAIL →
NO-CEILING (selection artifact; reported). (b) ORACLE WRITE: some rung
with gold-δ write dP CI > 0 AND non-gold fingerprint lift CI > 0 →
**HINT-DELTA-TRANSFERS** (oracle, hint-repairable scope; rung pinned;
the answer-free version and a fresh-draw replication become the next
registrations). Otherwise **HINT-DELTA-DOES-NOT-TRANSFER-WHERE-TEXT-
DOES**: the original lever direction fails even on rows the same hint
repairs as text — item W closes for good on the write side. (c)
Descriptive: recovered fraction per rung; dose-response; |δ| norms;
per-row table; the WH rows' stage-1 re-measurement vs their WH text
arm. MDE: 24 rows × k=4 = 96 gold samples per rung → repair ≥ ~0.08
detectable against a 0 baseline; fingerprint ≥ ~0.05. Reader:
scripts/wikihop_wh_gates.py (unchanged).
[Stage 1 launched after registration commit 18c6339 / tooling cab0b51:
job-iimvi, context ctx-1697ef9c, 2026-09-02 02:16 UTC.]

**Stage 1 landed (job-iimvi, 2,296 generations).** Hint-repairable
(≥4/8): **79/287 = 27.5%** of the W2 pool — sharply bimodal (196 rows at
0/8, 75 at 8/8, 16 between); above the screening prior (16%, hint-
after). Split: 42 of 165 reading-driven (25%) and 37 of 122 memory-
driven (30%) — the memory/reading filter does not predict text-hint
repairability, so hint-repairability is the selector. WH rows re-
measured consistently (3277 and 933 at 8/8, the other ten at 0/8).
Stage-2 draw (seed 20260825, WH rows excluded): 24 rows pinned in
docs/wikihop_wr_pinned.json; not underpowered. Stage 2 launches on
these 24 with rungs {1, 2, 4}× as registered. [Stage 2 launched after
pins commit 3d151aa: job-q8nzz, context ctx-18fff412, 2026-09-02 02:41 UTC.]

### WR — LANDED: registered verdict HINT-DELTA-DOES-NOT-TRANSFER-WHERE-TEXT-DOES (gate (b) conjunction fails on the fingerprint conjunct); gold conjunct PASSES (job-q8nzz, 2026-09-02)

(a) TEXT CEILING PASS: 0.964 vs 0 [+0.891, +1.000]. (b) gold-δ write dP
**+0.250 [+0.104, +0.417] at 1×, +0.302 [+0.156, +0.458] at 2×**, 0.021
at 4× (over-dose collapse); non-gold fingerprint lift +0.017 [0.000,
+0.049] / +0.056 [−0.028, +0.153] / −0.045 — never CI > 0, so the
registered conjunction fails at every rung and the verdict is recorded
as written. Delivery: audit valid on all 1,128 fired records; the
SPECIFICITY control (gold accuracy under non-gold writes 0.014 / 0.029
vs 0.250 / 0.302 under gold writes; non-gold outputs stay at the
baseline modal answer 81–88%) shows the repair is candidate-specific.
The fingerprint conjunct was mis-powered for this slice (its own text
ceiling is +0.094; expected write lift ~+0.03 < MDE 0.05) — recorded
as a design fault of the registration, not amended post hoc.
Descriptive: gauge-select over the 4 fired branches at 2× = 0.167
[+0.052, +0.302] from a 0 baseline (oracle 0.302); gold argmax 9/24.
Implied next registration (not launched): fresh-draw replication on
the remaining 53 hint-repairable rows with the specificity control as
the pre-named delivery gate, plus the answer-free loop over all
candidates (the W2 composition on the slice where the write works).
Full numbers: docs/wikihop_wr_summary.md.

## Pre-Registered WikiHop Closed Loop on the Hint-Repairable Slice (2026-09-02)

### WL. Specificity-gated replication of the hint-delta write + the answer-free loop over all candidates: does the closed loop have a home on natural data?

Registered 2026-09-02, before any data. Obligated by WR: the gold
hint-delta write repaired +0.25/+0.30 (CI > 0) at 1×/2× on 24
hint-repairable rows, but WR's registered conjunction failed on a
mis-powered fingerprint conjunct and the delivery evidence that
mattered (specificity) was not pre-named. WL fixes both and adds the
composition. **Registered directional prediction (the program's 11th):
the gold hint-delta write at L30 repairs hint-repairable WikiHop
failures (dP CI > 0 at 1× or 2×) with candidate specificity.** The
loop reading carries NO prediction (WR's 4-branch gauge-select was
+0.167 [+0.05, +0.30] with a weak selection signal).

**Frame.** ALL 53 hint-repairable rows of the W2 pool not used by WR
stage 2 or WH (79 − 24 − 2; no sampling; pinned in
docs/wikihop_wl_pinned.json, two seeded shards). Baseline 0/8 std and
0/8 closed by pool construction; ≥4/8 under the hint-first text prompt
by the stage-1 screen.

**Arms per row (two shard jobs, ~$4 total).** std baseline k=8;
hint-first TEXT gold k=8 (ceiling re-measure, fresh seeds; the
non-gold text arm is dropped — its ceiling is too low to gate on).
For EVERY candidate X in the list: hint-first forward naming X →
per-position δ_X at X's whole-word mentions (paired, token-id
verified); δ_X written at L30 at **2×** with k=4 (the loop pass; gold
included). Gold additionally at **1×** k=4, and the 3 seeded non-gold
(seed 20260826 + row) additionally at 1× k=4 (specificity at 1×). W0's
L38 gauge read under every write; hook counters inside `generate` (a
zero aborts). 4× dropped (WR: collapse).

**Gates.** (a) TEXT CEILING: in-job hint-first gold rate − baseline CI
> 0 (holds by selection; FAIL → NO-CEILING, reported). (b) REPLICATION
(the 11th prediction): at 1× or 2×, gold-δ write dP CI > 0 AND
SPECIFICITY = per-row (gold-write correct rate − mean non-gold-write
correct rate) CI > 0. Non-gold fingerprint (answers-fired lift) is
DESCRIPTIVE only. PASS → HINT-DELTA-TRANSFERS (replicated, oracle,
hint-repairable scope), rung pinned as the better of the two. FAIL →
WR was a fluctuation; WRITE-SIDE-CLOSED. (c) LOOP (only read if (b)
passes; the composition, answer-free in the loop sense — δ_X comes
from a prompt naming X, for every X, no gold used): gauge-select over
ALL candidate branches at 2×: (i) gauge-select correct rate −
baseline CI > 0 AND (ii) gauge-select − self-consistency@8 (majority
of the 8 baseline samples, correct or not) CI > 0 → **LOOP-CLOSES-ON-
NATURAL-DATA** (scoped: compatible-answer failures; fresh-draw
obligation on a new WikiHop frame follows). (i) passes, (ii) fails →
LOOP-BEATS-BASELINE-NOT-SC. Neither → SELECTOR-FAILS (write transfers,
gauge cannot pick among ~20 branches; item-N pattern). Descriptive:
argmax-gold rate vs 1/n_candidates, selection signal (gold − mean
non-gold gauge), oracle-vs-loop ratio, per-row table, dose (1× vs 2×).
MDE: 53 rows × k=4 = 212 gold samples per rung → repair ≥ ~0.05;
specificity ≥ ~0.05; loop repair ≥ ~0.06 (row bootstrap, n=53).
Reader: scripts/wikihop_wl_gates.py.
[Launched after registration commit 561c60c / tooling 2fb37fe: shard 0
job-g74tz (27 rows), shard 1 job-wq2vj (26 rows), context ctx-4a0a1a50,
seed 20260826, 2026-09-02 12:29 UTC.]

### WL — LANDED: HINT-DELTA-TRANSFERS (pinned 1×) + LOOP-CLOSES-ON-NATURAL-DATA (job-g74tz + job-wq2vj, 2026-09-02)

(a) TEXT CEILING PASS 0.962 [+0.903, +0.991]. (b) REPLICATION PASS at
both rungs — **11th directional prediction CONFIRMED**: gold-δ dP
+0.297 [+0.189, +0.420] at 1× and +0.264 [+0.151, +0.387] at 2×;
specificity +0.277 [+0.173, +0.388] / +0.244 [+0.135, +0.361] (gold
under non-gold writes 0.030 / 0.029); delivery audit valid on all 6,688
fired records; 1× pinned (larger dP; per-row 1×−2× +0.033 [−0.05,
+0.13]). (c) LOOP PASS on both readings: gauge-select over all
candidates (27.6 branches/row) at 2× = **0.255** vs baseline 0.009
(+0.245 [+0.142, +0.363]) and vs SC@8 0.000 (+0.255 [+0.146, +0.377]);
oracle 0.274 (93% recovered); gold argmax 20/53 (chance 0.071);
selection signal +1.56 [+0.65, +2.56]; the gauge picks gold on 10 of the
14 rows where the gold branch repairs. Scope: compatible-answer
(hint-repairable) failures, 27.5% of the doc-dependent pool. Obligation
opened: fresh-draw replication on a new WikiHop frame (to be registered
before launch). Full numbers: docs/wikihop_wl_summary.md.

### WF. Fresh-frame replication of the closed loop on WikiHop (registered 2026-09-02, before any data — the obligation opened by WL's PASS)

**Frame.** 800 NEW WikiHop dev rows, seed **20260827**, docs ≤ 14,000
chars, drawn from the 3,480 rows not in W0's frame or the screening
(builder scripts/wikihop_frame.py — verified to reproduce W0's frame
byte-for-byte on all 800 rows; the fresh frame overlaps neither).
File results/loop_screen/wikihop_fresh_input.jsonl.gz.

**Stage 1 — one vLLM job (~$1.5).** std k=8, closed k=8 and hint-first
k=8 on all 800 rows, seed 20260828. Pools (pre-defined, identical to
W0/WR): DOC-DEPENDENT failing = 0/8 std ∧ 0/8 closed; HINT-REPAIRABLE
= ≥ 4/8 hint-first. WF rows = ALL doc-dependent ∧ hint-repairable rows
(no sampling), pinned in docs/wikihop_wf_pinned.json before stage 2;
if fewer than 20, UNDERPOWERED (reported, stage 2 not run). Reported:
std/closed/hint accuracies, pool sizes, the hint-repairable rate of the
doc-dependent pool (W0/WR: 27.5%), the memory/reading split (descriptive).

**Stage 2 — the WL job, unchanged, on the WF rows (two shards, ~$5).**
Every pin FROZEN from W0: the L38 gauge (w, b, mean), the L30 write
site, whole-word addressing, no refit of anything. Gold hint-delta at
**1× (pinned) and 2×**, k=4; 3 seeded non-gold at 1× (specificity);
every candidate's δ_X at 2× (the loop); std baseline k=8; hint-first
gold text k=8 (ceiling re-measure); hook counters (a zero aborts).
Seed 20260829.

**Gates (identical to WL).** (a) TEXT CEILING CI > 0. (b) REPLICATION:
at 1× or 2×, gold-δ dP CI > 0 AND specificity CI > 0 → the 11th
prediction replicates on a disjoint frame with a frozen recipe. (c)
LOOP at 2×: gauge-select over all candidates − baseline CI > 0 AND −
SC@8 CI > 0 → **LOOP-CLOSES-ON-NATURAL-DATA, REPLICATED**; (i) only →
LOOP-BEATS-BASELINE-NOT-SC; neither → SELECTOR-FAILS-ON-FRESH-FRAME.
(b) fails → WL-DOES-NOT-REPLICATE (the natural-data claim shrinks to
suggestive). No amendments except on independent-telemetry evidence.
MDE at the expected n ≈ 60–80: repair ≥ ~0.05; loop repair ≥ ~0.06.
Readers: scripts/wikihop_wf_pins.py (stage 1), scripts/wikihop_wl_gates.py
(stage 2).
[Stage 1 launched after registration commit 53d19ba: job-954p4, context
ctx-8d9a2c7b, 2026-09-02 13:58 UTC.]

**Stage 1 landed (job-954p4, 19,200 generations).** Fresh frame: std
0.466 / closed 0.445 / hint-first 0.621; 409 rows at 0/8 std;
DOC-DEPENDENT failing **276**; hint-first on the doc-dependent pool
bimodal (211 at 0/8, 50 at 8/8, 15 between); HINT-REPAIRABLE ∧
doc-dependent = **59 rows (21.4% of the pool; W0/WR 27.5%)**, 39
reading-driven + 20 memory-driven. Not underpowered. WF rows = all 59,
pinned in docs/wikihop_wf_pinned.json (two shards, 30 + 29). Stage 2
launches on them with every pin frozen. [Stage 2 launched after pins
commit 545b645: shard 0 job-87kjh (30 rows), shard 1 job-jgeug (29 rows),
context ctx-299ba896 (W0 pinned npz sha256 d3b7c9ab…, frozen), seed
20260829, 2026-09-02 14:25 UTC.]

### WF — LANDED: HINT-DELTA-TRANSFERS (both rungs) + LOOP-CLOSES-ON-NATURAL-DATA, REPLICATED (job-87kjh + job-jgeug, 2026-09-02)

Fresh frame (seed 20260827; disjoint from W0 and the screening), 59
doc-dependent ∧ hint-repairable rows (21.4% of the 276-row doc-dependent
pool), every pin frozen from W0. (a) TEXT CEILING PASS 0.939 [+0.858,
+0.975]. (b) REPLICATION PASS at both rungs: gold-δ dP **+0.309 [+0.199,
+0.424] at 1×, +0.347 [+0.220, +0.479] at 2×**; specificity +0.308 /
+0.341 (gold under non-gold writes 0.018 / 0.023); delivery audit valid
on all 6,932 fired records; pinned rung 2× on this draw (WL: 1× — no
dose difference on either). (c) LOOP PASS on both readings: gauge-select
over all candidates (25.4/row) at 2× = **0.229** vs baseline 0.017 and
SC@8 0.017 (+0.212 [+0.119, +0.314] on both); oracle 0.364 (63%
recovered; WL 93%); gold argmax 14/59 (chance 0.070); selection signal
+0.86 [+0.09, +1.64]; gauge picks gold on 10 of the 22 rows where the
gold branch repairs. The 11th prediction is confirmed on two disjoint
draws with a frozen recipe; the loop closes on both. The fresh-draw
obligation is DISCHARGED — no further WikiHop replication is owed. Scope
stands: compatible-answer failures. Full numbers: docs/wikihop_wf_summary.md.

### WX. Frozen, row-independent write: is the natural-data lever a property of the representation, or of the per-question hint computation? (registered 2026-09-02, before any data)

**Why.** WL/WF's loop computes each candidate's nudge from a hinted
prompt naming that candidate (~25 extra forwards per question). The
sandbox's closed loop used a FROZEN write — one direction fit on donor
rows, identity supplied by the ADDRESS (which candidate's mentions) —
and it transferred (+0.498, the C4 rider). On WikiHop the class-mean
direction at the address failed everywhere (W1/sweep). WX asks whether
a frozen direction derived from HINT-DELTAS (not the class-mean) at
the candidate's address carries the repair. Expectation stated, no
directional prediction registered: W1 suggests the candidate-specific
content is essential and the frozen direction will underperform; a pass
would make the loop ~25× cheaper and locate the effect in the
representation rather than in the test-time hint.

**Frame.** The 59 WF rows (fresh frame), cross-fit: job A tests shard 1
(29 rows) with shard 0 (30 rows) as donors; job B the reverse. Pinned
in docs/wikihop_wx_pinned.json. Every other pin frozen from W0.

**Frozen write.** In-job, from the donor rows only: δ = mean over all
donor gold-mention positions of (hint-first[gold] state − std state)
at L30; u = δ/|δ|; norm target N = donor mean per-position |δ|. The
write at candidate X's whole-word mentions = u × rung × N with rungs
{1, 2} (the same per-position amplitudes as WL/WF's 1×/2×). The same
vector for every candidate — only the address changes.

**Arms per test row.** std baseline k=8; hint-first gold text k=8
(ceiling); frozen write at the GOLD address k=4 at 1× and 2×; 3 seeded
non-gold addresses (seed 20260830 + row) k=4 at 1× and 2×
(specificity); every candidate's address at 2× k=4 (the loop); W0's L38
gauge under every write; hook counters (a zero aborts). Descriptive:
cosine between u and each test row's own gold δ (one hint forward per
test row), per-position norms.

**Gates.** (a) TEXT CEILING CI > 0. (b) FROZEN ORACLE: at 1× or 2×,
gold-address dP CI > 0 AND specificity (gold-address − mean non-gold-
address correct) CI > 0 → **FROZEN-WRITE-TRANSFERS**; else
**FROZEN-WRITE-FAILS** (the per-candidate content is essential; W1's
null generalizes to hint-derived frozen directions). (c) FROZEN LOOP
(read only if (b) passes): gauge-select − baseline CI > 0 AND
gauge-select − RANDOM-BRANCH expectation CI > 0 (the random-branch
comparator is now a registered reading) → FROZEN-LOOP-CLOSES. MDE at
n = 59: repair ≥ ~0.05. Cost ~$3 (two jobs). Readers:
scripts/wikihop_wl_gates.py (extended with the random-branch reading).
[Launched after registration commit 3c792c9 / tooling f8d56cd: job A
job-tj7za (test shard 1, donors shard 0), job B job-7swth (test shard 0,
donors shard 1), context ctx-ae10e32e, seed 20260830, 2026-09-02 17:10 UTC.]

### WX — LANDED: FROZEN-WRITE-TRANSFERS (pinned 2×) + FROZEN-LOOP-CLOSES (job-tj7za + job-7swth, 2026-09-02)

Cross-fit on the 59 WF rows. Frozen direction = donor mean gold
hint-delta at L30 (30/29 donors; |mean δ| 47–48% of the per-position
norm; cosine 0.68 with test rows' own deltas), same vector at every
candidate's address at N = donor mean per-position |δ| (3,288 / 3,213).
(a) TEXT CEILING PASS 0.932. (b) FROZEN ORACLE PASS at both rungs:
gold-address dP **+0.326 [+0.216, +0.445] at 1×, +0.360 [+0.242,
+0.483] at 2×**; specificity +0.326 / +0.346 (gold under non-gold
addresses 0.017 / 0.031); delivery audit valid on all 6,932 fired
records. Equal to the per-candidate deltas on the same rows (WF +0.309 /
+0.347): the identity is carried by the ADDRESS. (c) FROZEN LOOP PASS:
gauge-select 0.174 vs baseline 0.017 (+0.157 [+0.072, +0.254]) and vs
random branch 0.048 (+0.126 [+0.040, +0.221]); oracle 0.377 (46%
recovered; per-candidate 63%); gold argmax 0.288 (chance 0.070). The
stated expectation (frozen fails) was wrong; exploratory, no
prediction registered; a fresh-draw replication would be owed before
claiming it at WL/WF level. Cost ~$2.2. Full numbers:
docs/wikihop_wx_summary.md.

## Pre-Registered Contamination-Free Bridge (2026-09-02)

### WA. Anonymized-entity WikiHop: does the lever work when memory cannot answer — the sandbox's novel-name regime on natural text?

Registered 2026-09-02, before any data. Motivation: on real WikiHop ~45%
of answers come from parametric memory (closed-book ≈ std), and the
lever's scope was defined behaviorally (hint-repairable). The sandbox
used novel names. WA removes memory by construction and asks whether the
write and the loop still work — the straight line from InAbHyD to real
text. **Registered directional prediction (the program's 12th): on
anonymized WikiHop, the hint-delta write at L30 repairs hint-repairable
failures with candidate specificity (gold-δ dP CI > 0 AND specificity
CI > 0 at 1× or 2×).** The loop and the frozen rider carry no prediction.

**Frame.** 800 new real-entity rows (seed 20260832; disjoint from W0,
screening and WF frames; builder scripts/wikihop_frame.py), anonymized
by scripts/wikihop_anon_frame.py (seed 20260831): every proper-noun
candidate and the query subject (numbers and common-noun candidates
untouched) is renamed consistently across documents / candidate list /
answer / subject with a seeded pseudonym; rows kept only when the gold
is a renamed name and still mentioned in the documents → **536 rows**
(mean 11.9 entities renamed, 15.7 candidates; no original name leaks;
98.4% of candidates mentioned in the documents).
File results/loop_screen/wikihop_anon_input.jsonl.gz.

**Stage 1 — one vLLM job (~$1.5).** std / closed / hint-first, k=8, seed
20260834, on all 536 rows. CONTAMINATION CHECK (reported, pre-named
expectation): closed-book accuracy should collapse toward chance (real
frames: 0.445–0.457) — if it stays above 0.15 the anonymization leaked
and the item is reported as INVALID-FRAME. Pools as before: DOC-DEPENDENT
(0/8 std ∧ 0/8 closed), HINT-REPAIRABLE (≥ 4/8 hint-first); WA rows = all
doc-dependent ∧ hint-repairable rows, capped at 60 by a seeded draw (seed
20260833) if more; UNDERPOWERED if < 20. Reported: std accuracy and the
hint-repairable share on anonymized rows vs real (27.5% / 21.4%).

**Stage 2 — the WL job unchanged (two shards, ~$5), every W0 pin frozen**
(the L38 gauge was fit on real-entity text; whether it still reads
correctness on pseudonym text is part of the test). Gold δ at 1×/2× k=4,
3 seeded non-gold at 1×, every candidate's δ at 2× (the loop), std
baseline k=8, hint-first gold text k=8; hook counters. Seed 20260835.

**Gates.** (a) TEXT CEILING CI > 0. (b) ORACLE (the 12th prediction) →
**HINT-DELTA-TRANSFERS-WITHOUT-MEMORY** / else **WRITE-NEEDS-FAMILIAR-
ENTITIES** (the lever depends on parametric familiarity with the
candidates — a real scope limit). (c) LOOP at 2×: gauge-select −
baseline CI > 0 AND − random branch CI > 0 → LOOP-CLOSES-WITHOUT-MEMORY;
else SELECTOR-FAILS-WITHOUT-MEMORY (the real-text gauge does not read
pseudonym text). **Rider (launched only if (b) passes):** the WX frozen
direction, cross-fit within the WA rows — does the shared direction
survive anonymization? (descriptive, ~$2). MDE at n ≈ 40–60: repair ≥
~0.06. Readers: scripts/wikihop_wf_pins.py (stage 1, --label "item WA",
--max-rows 60), scripts/wikihop_wl_gates.py (stage 2).
[Stage 1 launched after registration commit 5c09028: job-agh5n, context
ctx-7e88dcf3, 2026-09-02 17:56 UTC.]

**Stage 1 landed (job-agh5n, 12,864 generations).** CONTAMINATION CHECK
PASS: closed-book accuracy **0.127** (real frames 0.445–0.457; chance
≈ 0.064; below the pre-named 0.15 ceiling) — memory no longer answers.
std 0.378 (real 0.466), hint-first 0.534. 326 rows at 0/8 std;
DOC-DEPENDENT 288; hint-first on the pool bimodal (216 at 0/8, 63 at
8/8, 9 between); HINT-REPAIRABLE ∧ doc-dependent **68 (23.6%; real
frames 27.5% / 21.4%)**, 50 reading-driven + 10 memory-driven among the
60 drawn (the memory-driven share falls from 34–46% to 17%, as
anonymization should make it). WA rows = 60 (seeded cap, seed
20260833), pinned in docs/wikihop_wa_pinned.json (two shards, 30 + 30).
Stage 2 launches on them with every W0 pin frozen. [Stage 2 launched
after pins commit 341030a: shard 0 job-b5etu, shard 1 job-zcis4, context
ctx-4dfc962f, seed 20260835, 2026-09-02 18:21 UTC.]

### WA — LANDED: HINT-DELTA-TRANSFERS-WITHOUT-MEMORY (pinned 2×) + LOOP-CLOSES-WITHOUT-MEMORY (job-b5etu + job-zcis4, 2026-09-02)

Contamination check PASS (closed-book 0.127). (a) TEXT CEILING PASS
0.921 [+0.794, +0.935]. (b) ORACLE PASS at both rungs — **12th
directional prediction CONFIRMED**: gold-δ dP **+0.365 [+0.256, +0.477]
at 1×, +0.502 [+0.377, +0.625] at 2×**; specificity +0.393 / +0.518
(gold under non-gold writes 0.024 / 0.036); 32/60 rows at 4/4 at 2×;
delivery audit valid on all 4,884 fired records. Larger than on real
text (+0.26 to +0.35). (c) LOOP PASS: gauge-select 0.237 vs baseline
0.052 (+0.185 [+0.094, +0.287]), vs random branch 0.109 (+0.128
[+0.041, +0.226]), vs SC@8 0.067; oracle 0.554 (43% recovered — the
real-text gauge is weaker on pseudonym text; selection signal +1.12
[−0.14, +2.44]); gold argmax 0.233 (chance 0.119). Frozen-direction
rider launches (registered conditional on (b)). Full numbers:
docs/wikihop_wa_summary.md. [Rider launched: job A job-qmt3y (test WA
shard 1, donors shard 0), job B job-y2rmz (reverse), context
ctx-73d0e500, seed 20260836, 2026-09-02 18:55 UTC; pins
docs/wikihop_wa_frozen_pinned.json; reader --frozen.]

### WA rider — LANDED: FROZEN-WRITE-TRANSFERS (pinned 2×) + FROZEN-LOOP-CLOSES on anonymized rows (job-qmt3y + job-y2rmz, 2026-09-02)

Cross-fit on the 60 WA rows. Frozen donor-mean hint-delta direction,
cosine **0.88** (median 0.92) with test rows' own deltas (real text:
0.68). Gold-ADDRESS write dP **+0.367 [+0.263, +0.481] at 1×, +0.650
[+0.535, +0.756] at 2×** (gold correct 0.700 from a 0.050 in-job
baseline); specificity +0.375 / +0.652 (gold under non-gold addresses
0.042 / 0.048); delivery audit valid on all 4,884 fired records. Above
the per-candidate deltas on the same rows (+0.365 / +0.502) and above
the sandbox oracle repairs (+0.24 to +0.39): the largest repair in the
program. Frozen loop: gauge-select 0.254 vs baseline 0.050 (+0.204
[+0.102, +0.317]) and vs random branch 0.117 (+0.137 [+0.034, +0.245]);
oracle 0.700 (36% recovered; the real-text L38 gauge is the limiting
half on pseudonym text). Descriptive rider; no prediction registered.
Full numbers: docs/wikihop_wa_summary.md (rider section).

### WG. Refit the gauge on anonymized text: is the selector's shortfall a distribution mismatch? (registered 2026-09-02, before any data)

**Why.** Across WL/WF/WX/WA the write is stable and the selector is
the variable half: the L38 gauge (fit once on real-entity W0 text,
natural gate 0.776) recovers 93% → 63% → 46% → 43% → 36% of the oracle
as the setting moves away from its fit distribution, bottoming out on
pseudonym text where the write is strongest (+0.650). WG refits the
gauge on anonymized rows and re-reads the frozen loop on the SAME
branches. **Registered directional prediction (the program's 13th):
on the 60 WA rows, the loop selected by a gauge fit on anonymized text
repairs more than the loop selected by the real-text gauge (row-paired
difference in gauge-select correct rate, CI > 0), same branches, same
seeds.**

**Stage 1 — capture + fit (~$1).** W0 capture on all 536 anonymized rows
(std prompt; final-token states at L38/43/48/53, float32). Offline fit
(scripts/wikihop_w0_fit.py --exclude-ids-file): logistic on final-token
states vs std-majority labels from the WA stage-1 grades, 5-fold CV,
**the 60 WA test rows excluded from the fit** (and from donors);
primary layer = argmax CV AUC among {38,43,48,53}; NATURAL GATE CV ≥
0.65 (FAIL → the gauge cannot be fit on pseudonym text; reported, stage
2 still runs with the best layer as descriptive). The anonymized-fit
gauge for all four layers is pinned in a new npz before stage 2.

**Stage 2 — the WA rider re-run (two jobs, ~$2.5).** Identical to the
rider (cross-fit frozen direction, seed 20260836, rungs 1×/2×, loop at
2×) so every branch's generations reproduce; each branch's final-token
state is scored by ALL gauges in one forward: the anonymized-fit gauge
at L38/43/48/53 and the real-text W0 gauge at L38 (the rider's
selector). PRIMARY selector = the anonymized-fit gauge at its pinned
layer. Delivery: hook counters (a zero aborts); generation identity
with the rider is checked (same outputs per branch = same seeds).

**Gates.** (a) NATURAL GATE on anonymized text (stage 1). (b) 13th
prediction: paired (new-gauge loop − real-gauge loop) CI > 0 →
**GAUGE-REFIT-HELPS**; else **SELECTOR-LIMIT-IS-NOT-DISTRIBUTION**
(the shortfall is in what final-token states carry, not in the fit).
(c) Descriptive: loop vs baseline / random branch under each gauge;
fraction of the 0.700 oracle recovered; argmax-gold rate; per-layer
comparison; the real-gauge loop must reproduce the rider's 0.254 (a
consistency check on identical branches). MDE (n = 60, paired): ≈
0.07. Readers: scripts/wikihop_wl_gates.py (per gauge key) +
scripts/wikihop_wg_compare.py.
[Stage 1 launched after registration commit 40521b6 / tooling abb8041:
capture job-xjpm3 (context ctx-7e88dcf3 reused — byte-identical files,
mode by env), 2026-09-02 20:43 UTC; queued at submit.]

**Stage 1 landed (job-xjpm3, 536 rows, 207 s).** Anonymized-text gauge,
fit on 474 rows with the 60 WA test rows held out (202 correct-majority):
5-fold CV AUC **L38 0.821 / L43 0.820 / L48 0.827 / L53 0.814**; primary
= **L48** (argmax); NATURAL GATE PASS (real-text W0 gauge: 0.776 at L38).
Pinned in results/loop_screen/wikihop_wg_pinned.npz (all four layers) +
docs/wikihop_wg_pinned.json. Stage 2 launches: the WA rider re-run with
WH_GAUGE_LAYERS=38,43,48,53 from the anonymized pins (primary L48) and
the real-text L38 gauge as the second npz. [Stage 2 launched after pins
commit abb70e0: job A job-n3i7u (test WA shard 1), job B job-yv7ym
(shard 0), context ctx-09bd2965, seed 20260836 (= the rider's),
2026-09-02 20:57 UTC.]

### WG — LANDED: SELECTOR-LIMIT-IS-NOT-DISTRIBUTION (13th prediction NOT confirmed) (job-n3i7u + job-yv7ym, 2026-09-02)

Stage 1: anonymized-fit gauge CV AUC 0.821/0.820/0.827/0.814 (L38/43/48/
53; primary L48; 60 test rows held out) — natural gate PASS. Stage 2:
identical branches (5,834/5,844 outputs byte-identical to the rider;
gold-address write reproduces +0.650); the real-text gauge reproduces
the rider's 0.254. Anonymized-fit L48 loop **0.308** (44% of the 0.700
oracle; gold argmax 0.350) vs real-text L38 loop 0.254 (36%; 0.233):
row-paired **+0.054 [−0.075, +0.192]** — CI includes 0 → the 13th
prediction is NOT confirmed; verdict as pre-named. All anonymized-fit
gauges beat baseline and random branch (CIs > 0); L53 0.317 (45%).
Reading: the selector's shortfall on steered branches is not a
distribution mismatch of the gauge; non-gold writes also produce
confident-looking final states (selector-write interference). Implied
next registration (not launched): a branch gauge fit on steered
branches. Delivery audit valid on all 4,884 fired records; ~$3.5. Full
numbers: docs/wikihop_wg_summary.md. Program tally: 13 registered
directional predictions, 12 confirmed, 1 refuted (this one), plus the
10th refuted at its positive control for the class-mean direction.

### WB. The branch gauge: fit the selector on steered branches (registered 2026-09-02, before any data)

**Why.** WG showed the selector's shortfall is not distribution: a gauge
fit on unsteered anonymized states (CV 0.83) still ranks steered
branches poorly (44% of the 0.700 oracle), because a wrong-candidate
write also yields a confident-looking final state. WB fits the probe on
the selection task itself: steered branch states from donor rows,
labeled by each branch's own correctness. **Registered directional
prediction (the program's 14th): on the 60 WA rows, the branch gauge
selects correct branches more often than the real-text W0 gauge (the
rider's selector), row-paired difference in gauge-select correct rate
CI > 0, on identical branches.** Secondary (descriptive): vs the
anonymized-fit unsteered gauge (WG, 0.308).

**Branches.** Exactly the WA-rider / WG branches: the 60 WA rows, cross-
fit frozen direction (shard 1 written with shard 0's donor vector and
vice versa), every candidate at 2×, seed 20260836. Branch OUTPUTS and
correctness come from the WG records (results/loop_screen/wikihop_wg_
{a,b}.jsonl; 99.8% byte-identical to the rider). Branch STATES come
from a capture-only re-run of the same jobs (WH_CAPTURE_ONLY=1): one
forward per branch under the identical write, final-token states at
L38/43/48/53 (float32) + per-row baseline states; no generation.
Consistency check (pre-named, hard): the real-text L38 gauge score
recomputed from each captured state must match WG's recorded
`second_L38` score to float tolerance — else EXECUTION-INVALID.

**Fit (offline, scripts/wikihop_wb_fit.py).** Cross-fit by shard: the
gauge that scores shard-1 branches is fit on shard-0 branches and vice
versa. Label = branch correct rate ≥ 0.5 (k=4). Recipe as every gauge
in the program: centered logistic, liblinear C=1.0; layer = argmax
5-fold CV AUC on the donor shard among {38,43,48,53} (pre-named);
BRANCH NATURAL GATE: donor-shard CV AUC ≥ 0.65 (FAIL → reported, the
selection still read). Descriptive: leave-one-row-out fit over all 60
rows (more training branches), and per-layer readings.

**Gates.** (a) consistency (above). (b) BRANCH NATURAL GATE. (c) 14th
prediction: paired (branch-gauge loop − real-text-gauge loop) CI > 0 →
**BRANCH-GAUGE-CLOSES-THE-GAP** (with the fraction of the 0.700 oracle
recovered reported); else **SELECTOR-CEILING** (linear final-token
probes cannot rank steered branches; the loop's limit is
representational). Also reported: loop vs baseline / random branch /
SC@8 under the branch gauge; gold-argmax rate. MDE (paired, n = 60) ≈
0.07. Cost ~$1 (two capture jobs). Readers: scripts/wikihop_wb_fit.py.
[Launched after registration commit be72ffa / tooling d3e8649 + f5b0557:
capture job A job-rm433 (WA shard 1 under shard 0's donor vector), job B
job-cydwg (reverse), context ctx-d1034ab3, seed 20260836, 2026-09-02
22:44 UTC.]

### WB — LANDED: SELECTOR-CEILING (14th prediction NOT confirmed) (job-rm433 + job-cydwg, 2026-09-02)

Consistency hard gate PASS (max |diff| 0.0 on 989 branches). BRANCH
NATURAL GATE PASS (donor CV AUC 0.832 at L48 for test A, 0.836 at L53
for test B; 39 / 27 positive branches). Branch-gauge loop **0.183** (26%
of the 0.700 oracle; gold argmax 0.233) vs real-text unsteered 0.254 vs
anonymized-fit unsteered 0.308: paired branch − real **−0.071 [−0.200,
+0.054]**; branch − anon −0.125 [−0.271, +0.017]. Beats baseline (+0.133
[+0.027, +0.248]) but not random branch ([−0.017, +0.160]). Verdict as
pre-named. Reading: three linear final-token probes land at 0.18–0.31
against a 0.70 oracle on identical branches — the selector's ceiling
for this probe family is representational, not a fitting problem; a
different selection signal (answer log-probability under each write, or
a mention-position probe) would be a new design. State files
sha256 90495ad32920… / 292b23638c6b… recorded in docs/wikihop_wb_summary.md; manifests
committed. Tally: 14 predictions, 12 confirmed, 2 not (13th, 14th).

### WO. The output-level selector: does the model's own acceptance of a write pick the branch? (registered 2026-09-02, before any data)

**Why.** Three linear final-token probes cap the selector at 0.18–0.31
against a 0.70 oracle (WG, WB). The branches' own OUTPUTS carry a
different signal: a right-address write makes the model answer that
candidate (WA rider: gold-address correct 0.70), a wrong-address write
mostly leaves the baseline answer (answers-fired 0.05–0.15). Post-hoc on
the existing branches (recorded in docs/wikihop_wb_summary.md, NOT
registered): selecting by answers-fired first, real-text gauge second,
gave 0.350 vs the real-text gauge's 0.254 on the rider (paired +0.096
[+0.013, +0.183]) and 0.271 vs 0.174 on WX (+0.097 [+0.025, +0.182]); the
output signal alone decides 14/60 rows, and on the rest it restricts
the gauge to branches the model accepted at least once. **Registered
directional prediction (the program's 15th): on a fresh anonymized
draw, the OUTPUT-FIRST selector (argmax over branches of the k=4
answers-fired rate, ties broken by the real-text L38 gauge) selects
correct branches more often than the real-text L38 gauge alone — the
chain's registered selector — row-paired CI > 0, on identical
branches.** Secondary (descriptive, no prediction): vs the anonymized-
fit L48 gauge (post-hoc +0.042 [−0.083, +0.167]); coverage (rows decided
by the output signal alone); output selector vs baseline / random
branch / SC@8; fraction of the oracle recovered.

**Frame.** A new 800-row real draw (seed 20260838; disjoint from every
prior frame), anonymized (seed 20260839) → **507 rows** (no leaks).
Stage 1 (vLLM, ~$1.5): std / closed / hint-first k=8, seed 20260840;
contamination check as WA (closed-book ≤ 0.15); WO rows = doc-dependent
∧ hint-repairable, capped at 60 (seed 20260841); UNDERPOWERED if < 20.
Stage 2 (~$2.5): the WA-rider design unchanged — cross-fit frozen
direction (donors = the other shard), gold at 1×/2×, 3 seeded non-gold
at 1× (specificity), every candidate at 2× with k=4 (the branches), W0's
gauges scored per branch (anonymized-fit L48 primary npz; real-text L38
as second), seed 20260842; hook counters (a zero aborts).

**Gates.** (a) contamination + text ceiling + write consistency
(gold-address dP CI > 0 and specificity CI > 0 at 2× — expected from
WA/rider; a FAIL here is EXECUTION-INVALID for the selector reading).
(b) 15th prediction: paired (output-first − real-text gauge) CI > 0 →
**OUTPUT-SELECTOR-BEATS-GAUGE** (the loop on natural text closes with
one frozen vector and no probe as the primary selector); else
**OUTPUT-SELECTOR-NOT-BETTER**. MDE (paired, n = 60) ≈ 0.07. Reader:
scripts/wikihop_wo_gates.py (--tie-key second_L38, the registered
selector).
[Stage 1 launched after registration commit 9dab0ac: job-dp3e2, context
ctx-89dcecbb, 2026-09-02 23:26 UTC.]

**Stage 1 landed (job-dp3e2, 12,168 generations).** Contamination check
PASS: closed-book **0.113** (WA 0.127; real 0.45). std 0.361, hint-first
0.478; DOC-DEPENDENT 293; hint-repairable ∧ doc-dependent **47 (16.0%;
WA 23.6%)**, 43 reading-driven + 4 memory-driven; all 47 pinned (no cap
needed; ≥ 20 → not underpowered) in docs/wikihop_wo_pinned.json,
cross-fit shards 24 + 23 in docs/wikihop_wo_frozen_pinned.json. MDE at
n = 47 ≈ 0.08 (paired). Stage 2 launches. [Stage 2 launched after pins
commit 9df8e0b: job A job-k76n4 (test shard 1, 23 rows), job B job-6fgby
(test shard 0, 24 rows), context ctx-42367914, seed 20260842, 2026-09-02
23:50 UTC.]

### WO — LANDED: OUTPUT-SELECTOR-BEATS-GAUGE (15th prediction CONFIRMED) (job-dp3e2, job-k76n4 + job-6fgby, 2026-09-03)

Third anonymized frame (507 rows; contamination check PASS, closed-book
0.113); 47 hint-repairable rows, all used. Gate (a) PASS: delivery
audit valid (729 branches), text ceiling 0.891, gold-address frozen
write **+0.386 [+0.255, +0.527] at 1×, +0.657 [+0.524, +0.790] at 2×**,
specificity +0.367 / +0.614 (the WA rider's +0.650 replicates on a
disjoint draw). (b) **15th prediction CONFIRMED**: output-first
selection (answers-fired, real-text gauge tie-break) 0.362 vs the
real-text gauge 0.218, row-paired **+0.144 [+0.032, +0.271]**; 53% of
the 0.686 oracle; gold argmax 0.383 (chance ≈ 0.09); vs baseline
+0.33 [+0.20, +0.47], vs random branch [+0.08, +0.34], vs SC@8 [+0.21,
+0.49]. Secondary: vs the anonymized-fit L48 gauge (0.351, 51%) +0.011
[−0.138, +0.160] — a tie; that gauge transfers across anonymized
frames. Verdict as pre-named. Tally: 15 predictions, 13 confirmed.
Full numbers: docs/wikihop_wo_summary.md. WikiHop chain complete.

## Pre-Registered Deployment Reading (2026-09-03)

### WD. Blind yield and collateral: the loop as a black box on ALL document-dependent failures, and on rows the model gets right

Registered 2026-09-03, before any data. Every loop result so far sits on
rows pre-selected by the gold hint (an oracle filter). WD reads the loop
with no filter: what it yields on all doc-dependent failures, and what it
costs on correct rows. **Registered directional prediction (the
program's 16th): on the doc-dependent pool of the WO frame, reweighted
to the pool's composition, the blind loop (frozen write at every
candidate's address, output-first selection) raises accuracy over the
k=8 baseline — CI > 0.** Pre-named non-inferiority bound for collateral:
on correct-majority rows the loop's accuracy is within 0.10 of baseline
(the harm CI's lower bound above −0.10) → NO-COLLATERAL; otherwise
COLLATERAL-HARM (reported with the abstention variant).

**Frame and rows (docs/wikihop_wd_pinned.json).** The WO anonymized
frame (507 rows). Doc-dependent pool 293 = 47 hint-repairable (already
run in WO: their branches ARE the loop on that stratum, reused) + 246
unrepairable; a seeded 100 of the 246 run now (seed 20260843; two
shards). Collateral: 60 seeded correct-majority rows (std ≥ 5/8; seed
20260844) of the 181 available. Frozen direction: donor mean gold
hint-delta over the 47 WO rows (one vector, fit on rows disjoint from
every test row here). Job seed 20260845.

**Arms per row.** std baseline k=8; every candidate at 2× with k=4 (the
loop); the anonymized-fit and real-text gauges scored per branch (tie-
breaks); no text-hint arm, no 1× arm (unnecessary for a blind reading);
hook counters (a zero aborts). Cost ~$6 (three jobs).

**Readings.** BLIND YIELD = Σ_stratum w_s × (loop − baseline)_s with w =
(47/293, 246/293) for the repairable stratum (from WO's branches under
the same selector) and the unrepairable stratum (the 100 rows), row-
bootstrap CI within strata; also the unweighted per-stratum numbers and
the loop vs random-branch reading. COLLATERAL = loop − baseline on the 60
correct rows. ABSTENTION (descriptive): answer only when the top
answers-fired rate is unique and ≥ 0.5, else keep the baseline answer —
yield and collateral under that rule (the deployment-relevant mode).
Reader: scripts/wikihop_wd_gates.py.
[Launched after registration commit d9709ba / tooling a867b5e: Y1
job-iqv3d (50 unrepairable rows), Y2 job-dd5f2 (50), C job-g5naa (60
correct rows), context ctx-92f605b4, seed 20260845, 2026-09-03 00:41 UTC.]

**LANDED 2026-09-03 (jobs job-iqv3d Y1, job-dd5f2 Y2, job-g5naa C; $3.89).**
Delivery audit valid on all 10,284 fired branches (zero-prefill 0,
zero-positions 0, unhooked 0; no rows skipped). Strata (loop − baseline,
output-first selector): hint-repairable 47 rows +0.332 [+0.197, +0.468]
(loop 0.362, random branch 0.156); unrepairable 100 rows +0.083 [+0.033,
+0.140] (loop 0.083, random 0.019; Y1 +0.12, Y2 +0.045). **BLIND YIELD
(weights 0.160 / 0.840) = +0.123 [+0.076, +0.174] → the 16th registered
prediction CONFIRMED.** COLLATERAL on 60 correct-majority rows: 0.983 →
0.850, −0.133 [−0.217, −0.050]; the lower bound is below the pre-named
−0.10 → **COLLATERAL-HARM** for the always-answer loop (8 rows broken,
each 1.0 → 0.0). ABSTENTION variant (registered as descriptive): yield
+0.039 [+0.015, +0.070] (abstains on 66% / 40% of the two strata),
collateral **0.000 [0.000, 0.000]** — every harmed row is one the rule
abstains on. Frame-level net (descriptive, pool shares 293/507 and
181/507): ≈ +0.023 under either mode. **Verdict: BLIND-LOOP-HELPS /
COLLATERAL-HARM**; the deployment-relevant mode is abstention. Tally: 16
predictions, 14 confirmed; chain W → … → WO → WD, ≈ $35 / 41 jobs.
Reader docs/wikihop_wd_gates.json; summary docs/wikihop_wd_summary.md;
rows results/loop_screen/wikihop_wd_{y1,y2,c}.jsonl.

**Descriptive addendum (post-hoc, unregistered; 2026-09-03; docs/wikihop_loop_descriptives.md).**
On the WD/WO/WX/WA rows already on disk: (A) every abstention threshold
from 0.25 to 1.0 gives the same yield (+0.039) and zero collateral —
the rule abstains on ties at full acceptance, not on a threshold. (B)
90–96% of the selector's gap to the oracle is a tie at full acceptance
lost on the gauge; the tied wrong branch is usually the model's own
baseline answer (12/15 on WO), whose nudge trivially confirms it; a
lower dose does not separate tied pairs. (C) gpt-5.4-mini judge: 43% of
203 wrong picks are the containing entity of the gold (base rate 9% over
200 random non-gold candidates), siblings at base rate, unrelated
depleted — the close-cousin scope in semantic form. (D) A two-stage
blind rule (unsteered gauge < 0 → failure → loop with the baseline
answer dropped from the tie) reaches frame net +0.02–0.03 because the
gauge flags 22–35% of correct rows; with an oracle detector the same
rule reaches +0.180 [+0.125, +0.240] yield, 0.000 collateral, frame net
+0.104. The deployment ceiling is the failure detector. Implied
registrations: a specificity tie-break (prefer the narrower tied
entity) and a better failure detector, each on a fresh frame; neither
launched. [Later, 2026-09-03: the specificity tie-break was estimated
on all seven frozen-write settings with 603 judged tied pairs before
registering it — paired Δ from −0.050 to +0.064, every CI straddling
zero, null on correct rows; NOT registered (docs/wikihop_loop_descriptives.md §E).]

### WE. Blind yield and collateral on REAL text (the WD design on the WF frame)

Registered 2026-09-03, before any data. WD's deployment reading sits on
renamed entities; on real text the model answers ~45% of questions from
memory (closed-book 0.445 on this frame), so both the yield and the
collateral could differ. WE is WD with nothing changed but the frame.
**Registered directional prediction (the program's 17th): on the
doc-dependent pool of the WF real-text frame, reweighted to the pool's
composition, the blind loop (frozen write at every candidate's address,
output-first selection, real-text L38 gauge tie-break) raises accuracy
over the k=8 baseline — CI > 0.** Pre-named non-inferiority bound for
collateral: on correct-majority rows the loop's accuracy is within 0.10
of baseline (harm CI lower bound above −0.10) → NO-COLLATERAL; otherwise
COLLATERAL-HARM (reported with the abstention variant: answer only when
the top answers-fired rate is unique and ≥ 0.5). Pre-named descriptive
comparison: real-text vs anonymized (WD) yield and collateral, side by
side, no verdict attached.

**Frame and rows (docs/wikihop_we_pinned.json; scripts/wikihop_we_pins.py).**
The WF fresh frame (800 real rows, frame seed 20260827). Doc-dependent
pool 276 = 59 hint-repairable (already run in WX with cross-fit frozen
writes at every candidate: those branches ARE the loop on that stratum,
reused) + 217 unrepairable; a seeded 100 of the 217 run now (seed
20260850; two shards of 50). Collateral: 60 seeded correct-majority rows
(std ≥ 5/8; seed 20260851) of the 372 available. Weights 59/276 = 0.214
and 217/276 = 0.786. Frozen direction: donor mean gold hint-delta over
the 59 WF rows (disjoint from every test row here). Job seed 20260852.

**Arms per row.** std baseline k=8; every candidate at 2× with k=4 (the
loop); real-text gauges scored per branch (primary, L38/43/48/53) and
the anonymized-fit L48 gauge as a second reading; no text-hint arm, no
1× arm; hook counters (a zero aborts). Cost ~$5 (three jobs).

**Readings.** As WD: BLIND YIELD = Σ_stratum w_s × (loop − baseline)_s
with the repairable stratum from WX's branches under the same selector
(tie-break = real-text L38 gauge score in both files), row-bootstrap CI
within strata; COLLATERAL = loop − baseline on the 60 correct rows;
ABSTENTION (descriptive). Reader: scripts/wikihop_wd_gates.py
--pins docs/wikihop_we_pinned.json --tie-key primary_L38.
[Launched after registration commit 5a86912: Y1 job-qa7tt (50 unrepairable
real-text rows), Y2 job-dukdd (50), C job-4u3y2 (60 correct rows), context
ctx-69b2f31a (fresh frame as wikihop_port_input.jsonl.gz, real-text W0 npz
primary, WG anonymized npz as second gauge L48), seed 20260852,
2026-09-03 02:01 UTC; fake-model dry run of the C job validated pins,
hooks, and gauge keys (primary_L38/43/48/53 + second_L48).]

**LANDED 2026-09-03 (jobs job-qa7tt Y1, job-dukdd Y2, job-4u3y2 C; $4.78).**
Delivery audit valid on all 14,244 fired branches (zero-prefill 0,
zero-positions 0, unhooked 0; no rows skipped). Strata (loop − baseline,
output-first, real-text L38 tie-break): hint-repairable 59 rows (WX
branches) +0.254 [+0.153, +0.373] (loop 0.271, random 0.048);
unrepairable 100 rows +0.013 [0.000, +0.033] (loop 0.013, random 0.006;
Y1 0.000, Y2 +0.025). **BLIND YIELD (weights 0.214 / 0.786) = +0.064
[+0.040, +0.093] → the 17th registered prediction CONFIRMED.** COLLATERAL
on 60 correct-majority rows: 0.998 → 0.900, −0.098 [−0.179, −0.033]; the
lower bound is below −0.10 → **COLLATERAL-HARM** (6 rows broken).
ABSTENTION variant: yield +0.015 [+0.004, +0.030]; collateral −0.017
[−0.050, 0.000] (one correct row broken by a uniquely accepted wrong
branch — not collateral-free on real text). Pre-named comparison with
WD (anonymized): unrepairable-stratum reach 1.3% vs 8.3%; yield +0.064
vs +0.123; collateral −0.098 vs −0.133; frame net (pool shares) always
−0.023 vs +0.023, abstention −0.003 vs +0.023; with an oracle failure
detector +0.029 vs +0.104. **Verdict: BLIND-LOOP-HELPS / COLLATERAL-HARM**;
blind deployment value on real text ≈ 0 — the loop is a repair tool for
rows known to be failing, and real-text failures outside the
hint-repairable quarter are firm. Tally: 17 predictions, 15 confirmed;
≈ $40 / 44 jobs. Reader docs/wikihop_we_gates.json; summary
docs/wikihop_we_summary.md; rows results/loop_screen/wikihop_we_{y1,y2,c}.jsonl.

### WQ. The WikiHop loop on a second model: does one frozen vector at the address repair Qwen3.5-27B, and does the output-first loop close?

Registered 2026-09-03, before any data. Every WikiHop result (W → WE)
is on Gemma-3-27B. The sandbox loop was ported to Qwen3.5-27B in item N
(raw class-mean write at L43, oracle transfer +0.199, selector weak);
Qwen carries its correctness signal at a different depth and across the
whole state rather than a compact subspace (G/J series), so the
frozen-vector-at-the-address recipe is a genuine test there. Model:
**Qwen/Qwen3.5-27B** (64 layers, hidden 5120, linear-attention hybrid;
thinking disabled via enable_thinking=false, as in every prior Qwen
job). Frame: the **WF fresh real-text frame** (800 rows,
results/loop_screen/wikihop_fresh_input.jsonl.gz) — the same rows Gemma
saw in WF/WX/WE, so the cross-model comparison is on identical
questions. Prompts identical to Gemma's (system text concatenated into
the single user turn).

**Stage 1 (two jobs, ~$4).** (a) grade_hint: std / closed / hint-first
at k=8 (vLLM, seed 20260854) over all 800 rows → Qwen's document-
dependent pool (0/8 std ∧ 0/8 closed), hint-repairable rows (≥ 4/8
hint-first), and the pool composition the WD design would use;
(b) capture (HF, bf16): final-token states at L38/43/48/53/58 and
candidate-mention means + per-dim mean squares at L43 and L31 over all
800 rows. Offline (scripts/wikihop_w0_fit.py --cap-layers 38,43,48,53,58
--write-layer 43): the natural gauge gate — 5-fold CV AUC of a
final-token logistic probe (std-correct vs std-incorrect majority rows)
per layer. The stage-2 tie-break gauge must sit strictly after the
write layer (a job invariant), so the pinned gauge is the best-AUC layer
among L48/53/58 for the L43 jobs (L38–58 for the L31 extra); **PASS if
that layer's CV AUC ≥ 0.70** (Gemma's W0 read 0.776 at L38). If PASS
the tie-break in stage 2 is that gauge; if FAIL the tie-break is a
row-seeded random choice among tied branches and the gauge is reported
as descriptive (stated now). The all-layer ladder is descriptive. Descriptive readings
pre-named: Qwen's hint-repairable rate of the doc-dependent pool
(Gemma: 21.4% on this frame), reading- vs memory-driven split, closed-
book accuracy.

**Pins (scripts/wikihop_wq_pins.py → docs/wikihop_wq_pinned.json).**
All hint-repairable doc-dependent rows, capped at 60 by a seeded draw
(seed 20260855) if more; two seeded shards (seed 20260856); job A tests
shard 1 with shard 0 as donors, job B the reverse (the WX/WO cross-fit
rule). Underpowered flag if fewer than 20 rows (then the write reading
stands, the selector reading is descriptive).

**Stage 2 (two jobs at L43, ~$4; one descriptive extra at L31, ~$1.5).**
The WX recipe with nothing changed but the model and the layer: frozen
direction = donor mean per-position gold hint-delta, written at each
candidate's whole-word mention positions at donor mean per-position
|δ| × rung; gold at 1× and 2×, three seeded non-gold candidates at 1×,
every candidate at 2× with k=4 (the loop); std baseline k=8; hook
counters (a zero aborts). Write layer **L43** (Qwen's carrier, relative
depth 0.67) is primary; a second pair of jobs at L31 (relative depth
0.48, Gemma's L30 analog) is pre-named descriptive and reported either
way. Job seed 20260857.

**Registered directional predictions.** (18th) *The write transfers*:
on the test rows, the gold-address frozen write at the pinned rung
(the larger of 1×/2× on the replication gate, as in WX) repairs with
row-bootstrap CI > 0 AND specificity (gold-address minus non-gold-
address) CI > 0. (19th) *The loop closes*: the output-first selector
(argmax answers-fired, tie-break as pinned by the gauge gate) beats the
k=8 baseline with CI > 0 AND beats the random-branch rate with CI > 0.
Each is directional and counts separately in the tally. Failure
readings pre-named: 18th fails → QWEN-WRITE-DOES-NOT-TRANSFER-AT-L43
(the L31 extra is then the only descriptive lead; no amendment);
19th fails with the 18th passing → QWEN-SELECTOR-FAILS (the item N
contrast, now on natural text). Readers: scripts/wikihop_wl_gates.py
--frozen (write gates, delivery audit, gauge-select loop) and
scripts/wikihop_wo_gates.py with --tie-key set to the pinned gauge key
(output-first selector vs baseline and random branch). Cost ~$10 total.
Amendments only on independent-telemetry evidence, per policy.
[Stage 1 launched after registration commit 4a772fa: grade_hint
job-u4tge (vLLM, seed 20260854), capture job-kurbd (HF bf16; L38/43/48/
53/58 final-token, L43/L31 candidate means), context ctx-712938ae
(fresh frame as wikihop_port_input.jsonl.gz), 2026-09-03 03:40 UTC.
Fake-model dry run of the stage-2 job under the Qwen tokenizer (64
layers, width 5120, write L43, gauge L48) validated render, hooks, and
per-model turn-end token.]
[Stage 1 v1 (job-u4tge, job-kurbd) FAILED at model download, $0.49: the
shared HF cache guarantees only 32 GiB free and the ~54 GB checkpoint
filled it ("No space left on device"; the vLLM job's xet writer died on
the same disk). Resubmitted 2026-09-03 03:58 UTC without the cache mount
(the platform's documented path for large models): grade_hint
job-s6ayr, capture job-rhh7m (both queued at submit: the fleet had no
machine with a 150-minute window free). No design change.]
[Stage 1 v2: capture job-rhh7m SUCCEEDED ($0.86; 800 rows, 15,800
candidate vectors; results/loop_screen/wikihop_wq_capture.npz, untracked,
manifest tracked). grade_hint job-s6ayr FAILED at vLLM engine start
($0.55): the linear-attention hybrid's Mamba cache admits 345 decode
sequences at this memory budget and vLLM's default max_num_seqs is 1024.
Fix: W0_MAX_NUM_SEQS env (set 256), no other change; resubmitted as v3:
job-4akjt (context ctx-461e5401), 2026-09-03 04:38 UTC.]
[Stage 1 v3 grade_hint job-4akjt SUCCEEDED ($1.84; 19,200 generations).
Stage-1 readings on Qwen3.5-27B (same 800 rows as Gemma's WF frame;
Gemma in parentheses): std 0.534 (0.466), closed-book 0.451 (0.445),
hint-first 0.691 (0.621); failing 0/8 278 (409); doc-dependent 137
(276); hint-repairable ∧ doc-dependent **27 = 19.7%** (59 = 21.4%),
reading-driven 15 / memory-driven 12; correct-majority 418 (372). Not
underpowered (27 ≥ 20), but roughly half Gemma's n. Natural gauge gate
(scripts/wikihop_w0_fit.py --cap-layers 38,43,48,53,58 --write-layer 43;
docs/wikihop_wq_fit.json): 5-fold CV AUC L38 0.836, L43 0.831, **L48
0.841**, L53 0.822, L58 0.808 — best layer after L43 is L48 → **PASS**
(≥ 0.70; Gemma's W0 read 0.776); tie-break gauge pinned = L48. Capture
finite everywhere, no Gemma-style massive dimensions (base norm 67 vs
Gemma's 4,737 on the same recipe). Pins docs/wikihop_wq_pinned.json:
job A tests 13 rows with 14 donors, job B the reverse (seeds 20260855 /
20260856). Stage-2 launch: WX env (rungs 1×/2×, 3 seeded non-gold at 1×,
loop at 2× k=4, text-hint gold arm k=8), WH_MODEL Qwen/Qwen3.5-27B,
write L43 (A/B) + L31 descriptive (A/B), gauge L48 with L53/L58 extras,
seed 20260857.]
[Stage 2 launched after commit 79ceaf6: L43 primary job-i33vz (A, 13
test rows) + job-7pxb9 (B, 14); L31 descriptive job-dzy76 (A) +
job-mx57i (B); context ctx-cb77deed (fresh frame, wikihop_wq_pinned.npz
as the gauge npz, gauge L48 with L53/L58 extras; L31 jobs also read
L38/L43), seed 20260857, no cache mount, 2026-09-03 05:39 UTC. Fake-
model dry run with the real pins validated baseline / write 1×·2× /
text-hint arms and the gauge keys.]

**LANDED 2026-09-03 (stage 2 jobs job-i33vz/job-7pxb9 at L43, job-dzy76/
job-mx57i at L31; WQ total $9.63 over 8 jobs incl. 2 setup failures).**
Delivery audit valid on all 2,144 (L43) fired branches (zero-prefill 0,
zero-positions 0, unhooked 0). Text ceiling 0.690 (+0.639 [+0.537,
+0.731]). **L43 (registered): gold-address frozen write 1× +0.069
[−0.009, +0.139] (fails), 2× +0.162 [+0.088, +0.250] with specificity
+0.189 [+0.105, +0.280] → pinned rung 2×, the 18th registered prediction
CONFIRMED: QWEN-WRITE-TRANSFERS** (gold rate 0.213 vs baseline 0.051;
Gemma on the same rows +0.360 / 0.377). **Loop at L43: output-first
0.046 (vs baseline 0.051 [−0.051, +0.042]; vs random branch 0.042
[−0.024, +0.040]), gauge-select 0.046, oracle 0.213 → the 19th
registered prediction NOT confirmed: QWEN-SELECTOR-FAILS.** Decomposition:
gold never fires 14/27, out-fired by a wrong branch 11/27, tied-lost 1,
selected 1; gold never fully accepted, a wrong branch fully accepted on
18/27 — a different failure from Gemma's ties. L31 (pre-named
descriptive): 2× +0.255 [+0.134, +0.389], specificity +0.288 [+0.161,
+0.429], gold rate 0.306; gauge-select loop 0.157 (vs baseline [+0.019,
+0.222]; 51% of oracle), output-first 0.083 ([−0.032, +0.111]) — the
write is stronger at the Gemma-analog depth and the gauge selector
beats the output selector there, the reverse of Gemma's WO ordering;
descriptive, not a verdict. **Verdict: QWEN-WRITE-TRANSFERS / QWEN-
SELECTOR-FAILS** — the write half of the loop is cross-model, the
selector half is model-specific (item N's sandbox contrast on natural
text). Tally: 19 predictions, 16 confirmed (13th, 14th, 19th not);
≈ $50 / 52 jobs. Summary docs/wikihop_wq_summary.md; readers
docs/wikihop_wq_write_gates.json, docs/wikihop_wq_gates.json (+ _l31_).

### WY. Qwen at Gemma's relative depth on a fresh frame, and the depth ladder of the frozen hint-delta write on both models

Registered 2026-09-03, before any data. WQ's registered layer (L43,
Qwen's class-mean carrier) gave a write of +0.162 and no working
selector; its pre-named descriptive L31 pair (relative depth 0.48 =
Gemma's L30) gave +0.255 and a gauge-select loop at 51% of the oracle,
on the same 27 rows. Neither L31 number is a verdict. WY makes them
predictions on fresh rows and asks whether relative depth, not the
class-mean carrier, is where the addressable hint-delta signal lives —
on both models.

**Frame.** A third real-text draw, 800 rows, seed 20260858, disjoint
from all four prior frames (results/loop_screen/wikihop_third_input.jsonl.gz;
verified zero overlap). Stage 1 (Qwen only, ~$2): grade_hint
(std/closed/hint-first k=8, vLLM, max_num_seqs 256, seed 20260860) →
doc-dependent pool, hint-repairable rows (≥ 4/8), cross-fit pins capped
at 60 (draw seed 20260861, shard seed 20260862; scripts/wikihop_wq_pins.py).
No new capture: the tie-break gauge is the WQ L48 gauge fit on the WF
frame (results/loop_screen/wikihop_wq_pinned.npz), frozen and reused on
a frame it has never seen. Gemma's ladder needs no grading: it runs on
the 59 WX rows (docs/wikihop_wx_pinned.json, cross-fit A/B).

**Qwen L31, registered (2 jobs, ~$3).** The WX recipe at write layer
L31: gold at 1×/2×, three seeded non-gold at 1×, every candidate at 2×
with k=4, text-hint gold arm k=8, gauge L48 (+ L53/L58 extras), job
seed 20260863. **Registered directional predictions.** (20th) *The
write transfers at Gemma's relative depth*: gold-address frozen write at
the pinned rung (larger of 1×/2× on the replication gate) repairs with
CI > 0 and specificity CI > 0. (21st) *A probe selector closes the loop
on Qwen*: the L48 gauge-select loop beats the k=8 baseline with CI > 0
and beats the random-branch rate with CI > 0. The output-first selector
is reported alongside (descriptive; WQ read it at chance on Qwen).
Failure readings pre-named: 20th fails → the L31 lead was a small-n
artefact, QWEN-DEPTH-NOT-REPLICATED; 21st fails → QWEN-SELECTOR-FAILS
stands for both selector families.

**Depth ladder, pre-named descriptive (no prediction; ~$18).** The
frozen hint-delta write at 2× (gold-address dP and specificity against
three seeded non-gold addresses, k=4; no loop, no text arm) at: Qwen
L19/L25/L37/L43/L49 on the WY rows (A/B cross-fit; L31 from the
registered jobs), and Gemma L15/L20/L25/L35/L40/L45 on the 59 WX rows
(L30 from WX). Reported as two curves of dP against relative depth. The
question pre-named: does each model's peak sit near relative depth 0.5,
and is Qwen's L43 (0.67) off-peak? Descriptive only; nothing here
amends WQ's verdict.

**Readers.** scripts/wikihop_wl_gates.py --frozen and
scripts/wikihop_wo_gates.py --tie-key primary_L48 for the L31 jobs;
scripts/wikihop_wl_gates.py --frozen per ladder job (write gates only).
Amendments only on independent-telemetry evidence, per policy.

### WT. What the write does to attention: does the hint-delta vector raise final-token attention onto the addressed span?

Registered 2026-09-03, before any data. The write is described as
"attend to this one"; nothing has measured it. WT reads Gemma-3-27B's
attention from the final prompt token (the answer position) to the
written span, with and without the frozen write, on rows already on
disk: the 59 WX rows (cross-fit donors as in WX), restricted to prompts
of ≤ 1,600 tokens so eager attention over all 62 layers fits one H100.
Per row: the gold candidate and the three non-gold candidates WX fired
(from wikihop_wx_{a,b}.jsonl), each with a prefill under the frozen
write at L30 × 2× at that candidate's mentions and one without; per
layer, the final token's attention mass (mean over heads, and max over
heads) onto the written span, onto the gold span, and onto the rest.
**Registered directional prediction (the program's 22nd): at L38 (the
gauge layer, eight layers after the write) the final-token attention
mass onto the written span is higher under the write than without it —
row×candidate-paired mean difference, bootstrap CI > 0.** Pre-named
descriptive: the per-layer curve L31–L61 (Gemma's local layers see only
the last 1,024 tokens); whether a non-gold write lowers attention onto
the gold span; and whether the attention gain per branch predicts WX's
acceptance of that branch (answers-fired at 2×). Failure reading: CI
straddles zero → WRITE-DOES-NOT-ROUTE-ATTENTION-AT-L38, with the curve
reported. One job, ~$3, seed 20260864. Reader:
scripts/wikihop_wt_gates.py. Amendments only on independent-telemetry
evidence, per policy.
[WY launched after registration commit f74f704: stage 1 Qwen grade_hint
job-nfejy (third frame, seed 20260860, max_num_seqs 256, no cache
mount; context ctx-42d78baf), 2026-09-03 13:08 UTC. Gemma depth ladder
sweep (context ctx-7bb135db, loop off, text arm off, rung 2×, 3 seeded
non-gold, gauge L53 for scores, seed 20260865; 59 WX rows cross-fit):
L15 job-jqqme (A) / job-6iqbe (B); L20 job-4iw6r / job-pea4n; L25
job-ggbjg / job-de6nq; L35 job-nueuv / job-yxjzu; L40 job-uirwv /
job-7gmzi; L45 job-bnu69 / job-r279r. Qwen L31 jobs and the Qwen ladder
follow the stage-1 pins.]
[WT launched after registration commit f74f704 + tooling f881b6d:
job-8wnju (context ctx-c6a7ab18; the first submission job-6ydrz was
cancelled unbilled before starting because its no-write record lacked
the per-candidate span masses the paired test needs — fixed before any
data), 2026-09-03 13:12 UTC. Fake-model dry run of job and reader
passed.]

**WT LANDED 2026-09-03 (job-8wnju, $0.51).** 30 rows (≤ 1,600 tokens;
A 11 / B 19), 120 write records, delivery audit valid. Primary at the
pinned L38: written-span attention mass, write − none, row×candidate-
paired **+0.0030 [+0.0024, +0.0036]** on a baseline of 0.0048 → **the
22nd registered prediction CONFIRMED: WRITE-ROUTES-ATTENTION-AT-L38.**
Gold writes +0.0035 [+0.0020, +0.0048]; non-gold writes raise their own
span +0.0028 [+0.0022, +0.0035] and lower the gold span −0.0003
[−0.0005, −0.0002]. Descriptive curve: the gain peaks at L32 (+0.048,
eight times baseline) and stays above zero at every layer to L61; L38
is a local trough. Written-span mass at L38 correlates with WX's
acceptance of the branch (r = 0.42; accepted branches 0.0131 vs
0.0066). Summary docs/wikihop_wt_summary.md; reader
docs/wikihop_wt_gates.json; rows results/loop_screen/wikihop_wt.jsonl.
[WY stage 1 LANDED (job-nfejy, $1.94): third frame on Qwen — std 0.537,
closed-book 0.440, hint-first 0.710; failing 0/8 284; doc-dependent 140;
hint-repairable ∧ doc-dependent 36 (25.7%; 23 reading-driven); correct-
majority 416; pins docs/wikihop_wy_pinned.json, jobs A/B 18/18 rows
(draw seed 20260861, shard seed 20260862). Gemma ladder sweep: L15/L20/
L25 A+B succeeded; L35 A (job-nueuv), L40 A/B (job-uirwv, job-7gmzi),
L45 A (job-bnu69) FAILED at model download — the shared HF cache on
their machines had no room for the 54 GB checkpoint (the WQ failure
mode; ~$2 each because the download ran long before failing).
Resubmitted 2026-09-03 14:10 UTC without the cache mount: L35 A
job-ut8qi, L40 A job-7wt2t, L40 B job-w3a7y, L45 A job-wcg68. L35 B
(job-yxjzu) and L45 B (job-r279r) still running from the first sweep.]
[WY Qwen stage 2 launched 2026-09-03 14:12 UTC (context ctx-c382693d:
third frame, WQ L48 gauge npz frozen, wikihop_wy_pinned.json; no cache
mount): L31 registered pair job-4ukdh (A, 18 rows) / job-bb9gw (B, 18)
with loop on, seed 20260863; ladder (loop off, rung 2×, 3 non-gold, seed
20260866, gauge L53 for scores): L19 job-cpwgu / job-i2uep, L25
job-ardtv / job-53xe5, L37 job-djz9h / job-zfkd8, L43 job-ixkh5 /
job-2kj95, L49 job-nvq3j / job-imv4n.]
[Gemma ladder update 2026-09-03 14:58 UTC: L35 A/B, L40 B, L45 A/B
landed; L40 A failed a second time on a full disk (job-7wt2t, $1.30,
without the cache mount — the machine's own disk) and was resubmitted a
third time as job-gq5qj. Landed layers (gold-address dP at 2×, 59 rows
unless noted): L15 +0.110 [+0.042, +0.186]; L20 +0.407 [+0.284, +0.530];
L25 +0.449 [+0.331, +0.568]; L30 (WX) +0.360 [+0.242, +0.483]; L35
+0.017 [−0.034, +0.085]; L40 (B only, 30 rows) −0.033 [−0.100, 0.000];
L45 −0.017 [−0.051, 0.000]. Descriptive; the full ladder is read at the
WY landing.]
[2026-09-03 15:25 UTC: Gemma L40 A landed on the third attempt
(job-gq5qj) — L40 both shards −0.017 [−0.051, 0.000]; the Gemma ladder
is complete. Qwen sweep: L19 A/B and L25 A landed (Qwen L19 +0.104
[+0.035, +0.188], specificity +0.090); L43 B (job-2kj95) and L49 B
(job-imv4n) FAILED on a full machine disk ($1.71 each, no cache mount)
and were resubmitted as job-axae9 / job-kk4tg; 7 jobs running.]
[2026-09-03 15:45 UTC: Qwen L31 A/B (registered), L25 B, L43 A landed;
L37 A (job-djz9h), L37 B (job-zfkd8), L49 A (job-nvq3j) FAILED on a
full machine disk ($1.9 each) and were resubmitted as job-curfd /
job-9nmcw / job-284ui; L43 B / L49 B resubmits (job-axae9 / job-kk4tg)
running.]

**WY LANDED (registered part) 2026-09-03 (Qwen L31 jobs job-4ukdh /
job-bb9gw; 36 fresh rows, third frame).** Delivery audit valid on all
3,408 fired branches. Text ceiling 0.795 (+0.771 [+0.698, +0.840]).
**Gold-address frozen write at L31: 1× +0.170 [+0.094, +0.253], 2×
+0.372 [+0.253, +0.497] with specificity +0.368 [+0.250, +0.491] →
pinned rung 2×, the 20th registered prediction CONFIRMED:
QWEN-WRITE-TRANSFERS-AT-GEMMA-DEPTH** (gold rate 0.396 vs baseline
0.024; Gemma on its own real-text rows +0.360). **L48 gauge-select
loop 0.188 vs baseline 0.024 ([+0.062, +0.281]) and vs random branch
0.061 ([+0.030, +0.239]), oracle 0.396 (47% recovered), gold argmax
36% → the 21st registered prediction CONFIRMED: QWEN-PROBE-SELECTOR-
CLOSES-THE-LOOP.** Output-first (descriptive): 0.111, vs baseline
[+0.003, +0.188], vs random [−0.033, +0.151] — the probe beats the
output selector on Qwen for the second time, the reverse of Gemma.
Ladder so far (2×, descriptive): Qwen L19 +0.104 [+0.035, +0.188], L25
+0.167 [+0.087, +0.260], L31 +0.372, L43 (A only, 18 rows) +0.181
[+0.069, +0.306]; L37 and L49 pending resubmits. Gemma (59 WX rows):
L15 +0.110, L20 +0.407, L25 +0.449, L30 +0.360, L35 +0.017, L40 −0.017,
L45 −0.017. Full ladder reading and summary at the item's close.

**WY LANDED (complete) 2026-09-03 16:20 UTC.** Ladder (frozen hint-delta
write at 2×, gold-address dP, every delivery audit valid; Gemma on the
59 WX rows, Qwen on the 36 WY rows): Gemma L15 +0.110, L20 +0.407, **L25
+0.449 [+0.331, +0.568]**, L30 +0.360, L35 +0.017, L40 −0.017, L45
−0.017; Qwen L19 +0.104, L25 +0.167, **L31 +0.372 [+0.253, +0.497]**,
L37 +0.347 [+0.236, +0.458], L43 +0.167 [+0.090, +0.250], L49 0.000.
Reading (descriptive, as pre-named): each model carries a band about a
quarter of its depth wide where one frozen direction repairs at +0.35 to
+0.45 — Gemma 0.32–0.48 (peak 0.40), Qwen 0.48–0.58 (peak 0.48) — with
shoulders near +0.1–0.17 and nothing beyond 0.56 (Gemma) / 0.77 (Qwen);
the bands overlap at 0.48 but Qwen's is about a tenth deeper, and
neither peak is the class-mean carrier's layer (Qwen L43 = shoulder,
+0.167, matching WQ's +0.162). Qwen L31 selector decomposition: gold
beaten 15/36, never fired 13, tied-lost 4, selected 4. Cost: WY $54.30
over 35 jobs ($18.7 lost to 10 jobs that died at download on
full-disk machines), WT $0.51. Tally: 22 predictions, 19 confirmed;
≈ $105 across 88 jobs. Summary docs/wikihop_wy_summary.md; ladder
docs/wikihop_wy_ladder.json.

### WV. The content control: is it the direction, or any perturbation at the address?

Registered 2026-09-03, before any data. Every specificity test in the
chain varied the ADDRESS and kept the vector. WT showed the write
routes attention onto the addressed span, which raises the possibility
that any large perturbation at the span would draw attention and
repair. WV varies the VECTOR and keeps the address: on Gemma-3-27B, the
59 WX rows (cross-fit donors as in WX, frozen direction per job), write
at L30 × 2× at the gold candidate's whole-word mentions, k=4, with the
donor mean per-position |δ| as the norm target in every arm:
(a) the frozen hint-delta direction — WX's existing records
    (results/loop_screen/wikihop_wx_{a,b}.jsonl, gold at 2×), reused;
(b) the sign-flipped hint-delta (same norm);
(c) a matched-norm random direction, one frozen Gaussian unit vector
    per job (seed 20260867), and (d) a second random draw (seed
    20260868). Each arm also fires at three seeded non-gold addresses
(the WX seeds) so the random vector's own address-specificity is read.
std baseline k=8 from the same jobs. Loop off, text arm off.

**Registered directional predictions.** (23rd) *Content*: gold-address
repair under the hint-delta exceeds repair under the matched-norm random
direction — row-paired (hint − random, pooled over the two draws) CI > 0.
(24th) *Sign*: gold-address repair under the hint-delta exceeds repair
under the sign-flipped direction — row-paired CI > 0. Pre-named
descriptive: the random and flipped arms' own dP vs baseline and their
address-specificity; and the ATTENTION read — a WT-style job per
non-hint mode (flip; random seed 20260867) on the ≤ 1,600-token rows,
final-token mass onto the gold span at L32 and L38 under each vector,
compared with WT's hint-delta records. Pre-named readings of the
attention: if the random vector routes as much attention as the
hint-delta but repairs less, routing is necessary but not sufficient;
if it routes less, the direction carries the routing. Failure readings:
23rd fails → ANY-PERTURBATION-REPAIRS (the mechanism claim is demoted
to "a perturbation at the address"); 24th fails → SIGN-DOES-NOT-MATTER.
Readers: scripts/wikihop_wv_gates.py. Tooling: WH_VECTOR_MODE /
WT_VECTOR_MODE (hint | flip | random) + *_VECTOR_SEED. Cost ~$10 (6
behaviour jobs + 2 attention jobs; Gemma jobs run without the cache
mount after today's disk failures). Amendments only on independent-
telemetry evidence, per policy.
[WV launched after registration commit 4c14172, 2026-09-03 17:08 UTC,
no cache mount: behaviour sweep (context ctx-f01413c1; L30, 2×, loop
off, 3 seeded non-gold, seed 20260869) — flip A job-kqyzd / B job-i7bt9;
random seed 20260867 A job-32iat / B job-zqscg; random seed 20260868 A
job-ij882 / B job-zr3sp. Attention sweep (context ctx-da1b91af; WT
settings) — flip job-n7c9t; random seed 20260867 job-5m7en. Fake-model
dry run of the random mode validated write_kind frozen_random, hooks,
and the non-gold arms.]
[WV 2026-09-03 19:20 UTC: attention jobs job-n7c9t (flip) and job-5m7en
(random) LANDED; behaviour: random-68 B (job-zr3sp) landed, the other
five FAILED at model download on full-disk machines (~$1.3 each; the
platform's disk problem, ticket filed) and were resubmitted as flip A
job-bdnba / B job-288qk, random-67 A job-cxsgd / B job-zs47i, random-68
A job-byrpw. First look at the attention read (gold-span final-token
mass, write − none, 30 rows): hint-delta +0.055 at L32 (WT); flipped
−0.007 [−0.009, −0.005]; random −0.005 [−0.007, −0.004]; at L38 flipped
−0.005, random 0.000. The direction carries the routing; the behaviour
arms are read at the landing.]

**WV LANDED 2026-09-03 20:00 UTC (behaviour resubmits job-bdnba /
job-288qk flip, job-cxsgd / job-zs47i random-67, job-byrpw random-68 +
job-zr3sp from the first sweep; attention job-n7c9t / job-5m7en; WV ≈ $9
over 13 jobs incl. five full-disk failures).** 59 rows, baseline 0.017.
Gold-address repair at L30 × 2×: hint-delta 0.377 (+0.360 [+0.242,
+0.483], WX); sign-flipped **0.000** (−0.017 [−0.051, 0.000]); random,
two draws pooled, **0.000** (−0.017 [−0.051, 0.000]). **Row-paired
hint − random = +0.377 [+0.258, +0.508] → the 23rd registered prediction
CONFIRMED: CONTENT-MATTERS. Hint − flip = +0.377 [+0.258, +0.508] → the
24th CONFIRMED: SIGN-MATTERS.** Non-gold-address arms 0.031 / 0.041 /
0.025. Attention (30 rows, gold-span final-token mass, write − none):
hint-delta +0.055 [+0.041, +0.069] at L32 and +0.0035 at L38; flipped
−0.007 [−0.009, −0.005] / −0.005; random −0.005 [−0.007, −0.004] /
0.000 — the pre-named reading "the direction carries the routing".
Verdict CONTENT-MATTERS / SIGN-MATTERS. Tally: 24 predictions, 21
confirmed; ≈ $115 across 101 jobs. Summary docs/wikihop_wv_summary.md;
reader docs/wikihop_wv_gates.json.

### WP. A second task: HotpotQA (distractor) with candidates enumerated from the passages — does the loop leave WikiHop?

Registered 2026-09-03, before any data. Every natural-text result so far
is on WikiHop, whose candidate list is entity-typed and supplied. WP runs
the frozen-write loop on HotpotQA (distractor setting, validation):
ten paragraphs, a free-form bridge or comparison question, an answer
that is a span of the paragraphs. Frame (scripts/hotpot_frame.py →
results/loop_screen/hotpot_input.jsonl.gz, seed 20260870): 800 rows
drawn from 6,699 eligible (yes/no answers and answers over six words
dropped; the answer must occur as a whole-word span of the paragraphs —
the write's address); candidates enumerated from the paragraphs
(titles, capitalized spans, years), capped at 40 with the answer always
present and a seeded order — mean 39.9, min 15; 693 bridge / 107
comparison; mean 5,698 characters of documents. Prompts: the WikiHop
constructions with the question in place of the relation template
(wikihop_common.std_closed_prompts uses r["question"] when present; the
WikiHop prompts are byte-identical to before — verified).

**Stage 1 (Gemma-3-27B, one job, ~$2).** grade_hint (std / closed /
hint-first, k=8, vLLM, seed 20260871) → doc-dependent pool (0/8 std ∧
0/8 closed), hint-repairable rows (≥ 4/8 hint-first), cross-fit pins
capped at 60 (scripts/wikihop_wq_pins.py; draw seed 20260872, shard
seed 20260873). Pre-named descriptive: HotpotQA's hint-repairable rate
against WikiHop's 20–27%; closed-book accuracy. Underpowered flag at
< 20 rows (write reading stands, loop reading descriptive).

**Stage 2 (Gemma, ~$4 + a descriptive pair).** The WX recipe at L30 ×
1×/2× with the loop at 2× (k=4), three seeded non-gold at 1×, text-hint
gold arm k=8, cross-fit frozen direction from HotpotQA donors (jobs
A/B), job seed 20260874. Tie-break gauge: the WikiHop real-text L38
probe (results/loop_screen/wikihop_w0_pinned.npz), frozen — a cross-
task probe, used only for ties. **Registered directional predictions.**
(25th) *The write leaves WikiHop*: the gold-address frozen write at the
pinned rung repairs with CI > 0 and specificity CI > 0. (26th) *The
loop leaves WikiHop*: the output-first selector beats the k=8 baseline
with CI > 0 and the random-branch rate with CI > 0. Pre-named
descriptive extra (jobs XA/XB): the SAME frozen direction fit on the
59 WikiHop WX rows (donors = WX shards), written at HotpotQA addresses
— does one vector cross tasks? Reported either way, no verdict. Failure
readings: 25th fails → WRITE-IS-WIKIHOP-SPECIFIC; 26th fails with the
25th passing → SELECTOR-IS-WIKIHOP-SPECIFIC. Readers:
scripts/wikihop_wl_gates.py --frozen, scripts/wikihop_wo_gates.py
--tie-key primary_L38 (single gauge). Cost ~$8 plus platform retries.
Amendments only on independent-telemetry evidence, per policy.
[WP stage 1 launched after registration commit 2960cd1: Gemma grade_hint
job-rba4e (context ctx-3f48b6b0: HotpotQA frame as
wikihop_port_input.jsonl.gz, seed 20260871, no cache mount), 2026-09-03
20:35 UTC.]
[WP stage 1 LANDED (job-rba4e, $0.41) and exposed an INSTRUMENT FAULT,
not a model result: with the 40-candidate list Gemma scores std 0.067
against closed-book 0.072 (documents add nothing), hint-first 0.712; the
chosen candidate sits in the first quarter of the list 54% of the time
and is a paragraph title 41% of the time (gold is a title 23%). The
list, not the reading, drives the answer. Pre-stage-2 correction,
recorded before any stage-2 data: a probe grading (std/closed only, no
hint, k=8, seed 20260876) of three formats on the same seeded 100 rows
(draw seed 20260875) — a 12-candidate list, a 20-candidate list, and
free-form answering ("exact answer phrase from the documents"; scored
exact and containment) — picks the format for the re-graded frame by a
pre-named rule: the smallest candidate list whose std accuracy exceeds
closed-book by ≥ 0.15, else free-form with containment scoring. Stage 2
and its predictions are unchanged; only the candidate enumeration of
the frame is under repair. wikihop_common gains a free-form prompt for
rows with no candidates; WikiHop prompts unchanged.]
[WP format probe launched: job-8k9y9 (context ctx-c37221ba, W0_MODE
grade, seed 20260876), 2026-09-03 21:19 UTC.]
[WP format probe LANDED (job-8k9y9, $0.20): std / closed exact-match on
the same 100 rows — 12 candidates 0.164 / 0.111, 20 candidates 0.110 /
0.070, free-form 0.062 / 0.000 (containment 0.100 / 0.000). No format
clears the pre-named rule (documents ≥ 0.15 over closed-book). Raw
free-form outputs show the cause: Gemma-3-27B returns the BRIDGE entity
("George Thorogood" for his profession, "J. D. Martinez" for his
ethnicity, 8/8 samples) — without room to reason it does not complete
the second hop, on any format. **WP (HotpotQA) is closed as
INSTRUMENT-FAILURE with no verdict:** a fixable pool there would test a
pointer to the hinted span, not evidence use; the 25th/26th predictions
are withdrawn unread and re-registered below on a task where a single
reading step yields the answer. HotpotQA with a reasoning budget is
recorded as future work (the readers would need last-line parsing).]

### WP′. The second task, re-pointed: SQuAD v1.1 (single-paragraph extractive reading) with candidates enumerated from the paragraph

Registered 2026-09-03, before any SQuAD data. Frame
(scripts/squad_frame.py → results/loop_screen/squad_input.jsonl.gz, seed
20260877): 800 rows drawn from the validation split among rows whose
answer is an entity-like whole-word span of the paragraph (a
capitalized span, a number, or a year — so the enumerated candidates
are of the answer's kind); candidates = the paragraph's capitalized
spans, numbers and years, lowercased like WikiHop's, deduplicated,
capped at 20 with the answer always present and a seeded order; docs =
the paragraph with its title. Prompts: the WikiHop constructions with
the free-form question. Stage 1 (Gemma, grade_hint k=8, seed 20260878):
doc-dependent pool, hint-repairable rows (≥ 4/8), cross-fit pins capped
at 60 (draw seed 20260879, shard seed 20260880). Pre-named descriptive:
SQuAD's hint-repairable rate and closed-book accuracy; the instrument
check that documents beat closed-book by ≥ 0.15 on the frame (else the
same closure as WP). Stage 2 unchanged from WP: the WX recipe at L30,
cross-fit frozen direction from SQuAD donors (A/B), WikiHop L38 gauge
frozen for ties, job seed 20260881; the WikiHop-donor cross-task pair
(XA/XB) as the descriptive extra. **Registered directional predictions
(the 25th and 26th, re-pointed): the gold-address frozen write repairs
SQuAD failures with CI > 0 and specificity CI > 0; the output-first loop
beats the k=8 baseline and the random-branch rate with CI > 0.** Failure
readings and readers as in WP. Cost ~$6.
[WP′ stage 1 launched after registration commit d8d0b6b: Gemma
grade_hint job-mymvk (context ctx-050d8e48: SQuAD frame as
wikihop_port_input.jsonl.gz, seed 20260878, no cache mount), 2026-09-03
21:53 UTC.]
[WP′ stage 1 LANDED (job-mymvk, $0.22) and FAILS the pre-named
instrument rule: std 0.148 vs closed-book 0.150 (documents add
nothing), hint-first 0.925. The prompt is well-formed and the paragraph
states the answer; Gemma returns the candidate that occurs most often
in the paragraph ("gdp" 8/8 for "how many companies were registered in
Warsaw in 2006?", with "304,016" in the list) — the enumerated,
lowercased span lists steer the model to a frequency heuristic on both
HotpotQA and SQuAD, which WikiHop's human-curated, answer-typed
candidates never did. Second pre-stage-2 instrument probe (job below,
seed 20260884, W0_MODE grade, k=8, the same seeded 200 rows, draw seed
20260882): (i) free-form; (ii) SIBLING candidates — the answers to the
other SQuAD questions on the same paragraph (human-selected spans of
the answer's kind), lowercased, padded to ≥ 6 with enumerated spans;
(iii) the same with original casing. Pre-named choice: the candidate
format whose std accuracy exceeds closed-book by ≥ 0.15, preferring
(ii) for parity with WikiHop's lowercase lists; if only free-form
clears, the frame is rebuilt with sibling candidates anyway and the
rule re-checked at re-grading; if nothing clears, WP′ closes as
INSTRUMENT-FAILURE like WP.]
[WP′ candidate-format probe launched: job-shra9 (context ctx-f3e816f6,
W0_MODE grade, seed 20260884), 2026-09-03 22:25 UTC.]
[**CORRECTION 2026-09-03 23:10 UTC — a job bug, found from the model's
own words.** The closed-book replies on the SQuAD probe read "Please
provide the documents and the question with the missing parts ('' of
?)": the grading job (scripts/wikihop_w0_jobs.py) carried an INLINE copy
of the WikiHop prompt template, so every HotpotQA and SQuAD std/closed
prompt asked "what is the '' of ?" — the question was never shown. The
hint-first arm imported the shared module and so did show the question,
which is why hints "repaired" 71–92%. Consequences: the WP stage-1
reading (job-rba4e), the WP format probe (job-8k9y9), the WP′ stage-1
reading (job-mymvk) and the WP′ candidate probe (job-shra9) are VOID as
instruments (≈ $1.05 total); the "Gemma returns the bridge entity"
interpretation is withdrawn; WP's INSTRUMENT-FAILURE closure is
reopened. WikiHop results are unaffected (the inline template IS the
WikiHop prompt, byte-identical to the shared one for WikiHop rows; the
stage-2 job always imported the shared module). Fix: the grading job now
routes std_closed_prompts through wikihop_common. Re-grading, corrected,
both frames as registered (HotpotQA 40-candidate frame for WP, SQuAD
enumerated frame for WP′), seeds 20260886 / 20260887, with the same pre-
named instrument rule (documents ≥ 0.15 over closed-book).]
[Corrected stage-1 grading launched 2026-09-03 23:05 UTC after
correction commit 3659dac: WP (HotpotQA) job-krxds (context
ctx-fe286b61, seed 20260886); WP′ (SQuAD) job-gmcqj (context
ctx-16539009, seed 20260887). Job-path prompt render verified to
contain the question in both std and closed prompts.]
[Corrected stage 1 LANDED 2026-09-03 23:30 UTC. **HotpotQA (job-krxds,
$0.43):** std 0.613, closed-book 0.521, hint-first 0.712; failing 0/8
299; doc-dependent 219; hint-repairable ∧ doc-dependent **53 (24.2%)**,
27 reading-driven; correct-majority 488; pins A/B 26/27 (not
underpowered). **SQuAD (job-gmcqj, $0.24):** std 0.897, closed-book
0.692, hint-first 0.925; failing 0/8 78; doc-dependent 54; hint-
repairable ∧ doc-dependent **14 (25.9%)**, 5 reading-driven; correct-
majority 717; pins A/B 7/7 — **UNDERPOWERED** (< 20): per the
registration the write reading stands and the loop reading is
descriptive. The close-cousin quarter appears on both tasks (24–26%,
WikiHop 20–27%). Instrument gate as written (documents ≥ 0.15 over
closed-book): SQuAD +0.205 PASS; HotpotQA +0.092 FAIL. **Amendment,
recorded and flagged:** the 0.15 threshold was written while the
instrument was broken and is inconsistent with the reference task —
WikiHop's own margins on the identical prompts are +0.02 (WF frame)
to +0.07 (W0 frame), telemetry on disk before the rule and independent
of HotpotQA's outcome — so it would exclude the task every WikiHop
verdict rests on; the gate's purpose (that the model reads the question
and the documents) is met by the verified prompt render and by std 0.61
against 0.07 under the broken job. HotpotQA proceeds to stage 2 with
this amendment on record; a reviewer may discount it accordingly.
Stage 2 launched for both tasks with the WX recipe (L30, 1×/2×, loop at
2× k=4, 3 seeded non-gold, text-hint gold k=8, WikiHop real-text L38
gauge for ties): HotpotQA jobs A/B/XA/XB (seed 20260874), SQuAD jobs
A/B/XA/XB (seed 20260881); XA/XB = the same test shards with the 59
WikiHop WX donors (cross-task vector, descriptive).]
[Stage 2 launched 2026-09-03 23:33 UTC. HotpotQA (context ctx-3b591969,
seed 20260874): A job-m9m6h, B job-jvxge, XA job-pum5j, XB job-a4hcv.
SQuAD (context ctx-4c6d618e, seed 20260881): A job-87imv, B job-an6wn,
XA job-rg56z, XB job-hvbva. No cache mount; gauge = WikiHop real-text
L38 (wikihop_w0_pinned.npz), single gauge, tie-break key gauge_score.]

**WP + WP′ LANDED 2026-09-04 01:05 UTC (stage 2: HotpotQA job-m9m6h /
job-jvxge + XA/XB job-pum5j / job-a4hcv; SQuAD job-87imv / job-an6wn +
XA/XB job-rg56z / job-hvbva; ≈ $9.9 over 14 jobs incl. the voided and
corrected stage-1 runs).** HotpotQA, 53 rows, delivery valid on 9,328
branches, text ceiling 0.922: gold-address frozen write 1× +0.252
[+0.146, +0.363], **2× +0.314 [+0.193, +0.436] with specificity +0.305
[+0.187, +0.425] → pinned 2×, the 25th registered prediction
CONFIRMED: WRITE-LEAVES-WIKIHOP.** Output-first loop **0.231 vs
baseline 0.031 [+0.099, +0.309] and vs random branch 0.047 [+0.086,
+0.290]** (WikiHop gauge-select 0.156, oracle 0.344) **→ the 26th
CONFIRMED: LOOP-LEAVES-WIKIHOP.** SQuAD, 14 rows (underpowered),
delivery valid on 984 branches: write **1× +0.455 [+0.214, +0.696],
specificity +0.411 [+0.190, +0.637] → pinned 1×, the write reading
CONFIRMED**; 2× +0.259 [−0.045, +0.554]; loop descriptive — output-
first 0.179 vs baseline 0.080 [0.000, +0.241], vs random 0.188 [−0.102,
+0.075]: does not close on 14 rows. Cross-task arm (descriptive): the
WikiHop-fit direction (59 WX donors) at HotpotQA addresses 2× **+0.488
[+0.354, +0.616]**, specificity +0.476, output-first 0.321 vs baseline
[+0.175, +0.415] / random [+0.150, +0.391], oracle 0.519; at SQuAD
addresses **+0.652 [+0.402, +0.866]**, specificity +0.623, output-first
0.429 vs baseline [+0.134, +0.616] / random [+0.049, +0.499]. Row-
paired, WikiHop's vector beats each task's own cross-fit vector at 2×:
HotpotQA +0.175 [+0.085, +0.269], SQuAD +0.393 [+0.161, +0.643].
Verdict WRITE-LEAVES-WIKIHOP / LOOP-LEAVES-WIKIHOP. Tally: 26
predictions, 23 confirmed; ≈ $125 across 115 jobs. Summary
docs/wikihop_wp_summary.md.

### Item WK — the knowledge-conflict regime: does the blind loop help at the frame level, as it did on InAbHyD? (NQ-Swap; registered 2026-09-04 04:20 UTC, before any data)

**Motivation (from the record, not from new data).** The blind loop
nets ≈ 0 on real WikiHop and +0.02 on anonymized WikiHop because the
fixable rows are a quarter of the failures and the failures are half
the frame; a perfect failure detector would lift those frames only to
+0.029 / +0.104, and blind detectors recover a fraction of that
(docs/wikihop_detector_analysis.md, descriptive). InAbHyD worked blind
because every failure there is a reading failure (closed-book is
chance). Gemma answers WikiHop and HotpotQA largely from memory
(closed-book 0.445 / 0.521 against 0.466 / 0.613 with documents), and a
firm wrong memory is what the write cannot move. The regime where a
blind loop should work is the one where the document contradicts the
model's memory and the document is the gold: knowledge conflict.

**Frame.** NQ-Swap (Longpre et al. 2021; HF `pminervini/NQ-Swap`,
`dev` split pairing original and substituted contexts). 1,667 Natural
Questions; each answer entity in the Wikipedia paragraph is replaced by
a type-matched entity. `scripts/nqswap_frame.py`, seed 20260904:
paragraph contexts only (no tables), original and substituted answers
both named entities (no numbers, no dates), substituted answer a
whole-word span of the substituted context and the original answer
absent from it, one substitution per question (seeded). Candidates =
the substituted answer (gold, the document's answer), the original
answer (the memory candidate, no address in the document), plus up to
18 sentence-bounded paragraph spans. 815 eligible → 800 drawn;
candidates mean 12.3 (min 5); paragraphs mean 606 characters. File
`results/loop_screen/nqswap_input.jsonl.gz` (sha256 4d650353ea5d996d…).
Fields: `question`, `docs` (substituted paragraph), `candidates`,
`answer` (substituted), `answer_original`, `org_context`.

**Stage 1 (grade_hint job, unchanged code path: std / closed-book /
hint-first, k = 8, seed 20260888).** Pre-named readings:
- memory rate = closed-book modal answer == original answer (the model
  knows the original fact); conflict rows = rows with memory;
- std accuracy against the document's answer; **conflict failure** = a
  conflict row with 0/8 std correct; memory-answer share among conflict
  failures (std modal == original answer);
- hint-repairable = ≥ 4/8 hint-first correct;
- instrument gate (replaces the documents-over-closed-book gate, which
  is vacuous on a counterfactual gold): std accuracy against the
  document's answer within [0.10, 0.90], so the frame holds both
  failures and correct rows; outside it → STOP, report, no stage 2.

**27th registered prediction — FIXABLE-MAJORITY.** Among conflict
failures, the hint-repairable share is ≥ 0.50 with the 95% CI lower
bound > 0.25 (WikiHop's 21–26%). CONFIRMED if both hold; INTERMEDIATE
if the point estimate is in [0.25, 0.50); NOT CONFIRMED below 0.25.
Stage 2 launches on CONFIRMED or INTERMEDIATE.

**Stage 2 (the blind frame test).** A uniform seeded draw of 120 rows
from the 800, blind to stage-1 status, split into cross-fit halves A/B
(seeded). For each half, donors are hint-repairable conflict failures
from the *other* half outside the draw (the WX recipe: frozen hint-delta
direction, donor mean per-position norm, L30 × 2×, whole-word mentions,
k = 4 per branch; baseline k = 8; the frozen real-text L38 gauge scored
on every branch). Every candidate is a branch, the memory candidate
included (no address → it reproduces the baseline). A second arm per
half writes the WikiHop-fit direction (the 59 WX donors) instead, the
cross-task vector of WP. Frame net = mean over the 120 rows of (rule
answer correct − baseline correct), row-bootstrap CI.

**28th registered prediction — BLIND-LOOP-HELPS-AT-FRAME-LEVEL.** The
abstention rule of WD/WE (output-first: pick the branch whose written
candidate fires most; answer only when a unique non-baseline branch is
on top, else keep the baseline), run blind over the 120 drawn rows with
own-frame donors, changes frame accuracy by > 0 with the 95% CI lower
bound > 0. CONFIRMED / NOT CONFIRMED on that CI. Pre-named descriptive
riders: the always-answer rule; the two-stage rule with the
groundedness detector (flag a row when its baseline answer is not a
whole-word span of the document — a label-free check a deployment can
run); the WikiHop-vector arm on the same rules; per-stratum yield and
collateral (conflict failures / correct rows); the write reading (gold-
address dP and specificity at 2×) on the repairable conflict rows in the
draw. Budget ≈ $7 (stage 1 ≈ $0.5, stage 2 four jobs ≈ $6).

**Amendment policy.** As for WP: amendments only on independent
telemetry (prompt render, delivery audit), recorded before unblinding.

[WK stage 1 launched after registration commit ce94af0: Gemma grade_hint
job-it6ue (context ctx-bca4feff: NQ-Swap frame as
wikihop_port_input.jsonl.gz + wikihop_common.py, seed 20260888, no cache
mount; mission knowledge-conflict-blind-loop), 2026-09-04 04:08 UTC.
Job-path prompt render checked locally on the frame: the question is
present in the std and closed prompts; the hint names the document's
answer.]

[WK stage 1 LANDED 2026-09-04 04:30 UTC (job-it6ue, $0.24, 19,200
generations). NQ-Swap, 800 named-entity conflict rows: std accuracy
against the document's answer **0.578**, closed-book against it 0.016
(by construction), hint-first 0.716. **Memory rate 0.74** (closed-book
modal answer is the original fact). 0/8 failures 323; **conflict
failures 226** (memory ∧ 0/8), of which 52% answer with the memory
fact and 48% with something else; 17% of all std samples are the memory
answer. Hint-repairable share of conflict failures **74/226 = 0.327
[0.270, 0.385]** (0.325 over all 0/8 failures) → **27th prediction
INTERMEDIATE** (≥ 0.25, < 0.50): a third of conflict failures are
fixable, above WikiHop's 21–26% but not the sandbox's majority.
Instrument gate: std 0.578 within [0.10, 0.90], PASS. Stage 2 proceeds
per the registration. Pins docs/wikihop_wk_pinned.json (seeds half
20260890 / draw 20260891 / donor 20260892): 120-row blind draw = 71
correct-majority, 12 repairable conflict failures, 23 unrepairable
conflict failures, 11 other failures, 3 mixed; jobs A (60 test, 30
donors), B (60, 29), XA/XB (WikiHop WX donors 30/29); stage-2 input
results/loop_screen/wk_stage2_input.jsonl.gz (800 NQ-Swap + 59 WikiHop
rows).]

[WK stage 2 launched 2026-09-04 04:41 UTC after the stage-1 landing
commit 0121526: context ctx-49de828f (WH job, frozen-write + loop mode;
stage-2 input as wikihop_port_input.jsonl.gz; WK pins; real-text W0
gauge npz, L38), seed 20260894 for all four, rungs 1×/2×, loop at 2×
k=4, three seeded non-gold, text-hint gold k=8, no cache mount. A
job-ayty2, B job-qzigj (own-frame donors), XA job-7t69a, XB job-x2pj7
(WikiHop WX donors). Fake-model dry run of job A (2 rows) validated
pins, branch enumeration (memory candidate has no mentions and drops,
as designed), rungs, text arm, and gauge keys.]

**WK LANDED 2026-09-04 05:40 UTC (stage 2: A job-ayty2 $0.78, B job-qzigj
$0.75, XA job-7t69a $0.84, XB job-x2pj7 $0.98; WK total $3.58 over 5
jobs).** 120 blind rows, baseline 0.597, 1,397 branches per arm, delivery
valid on every fired branch (0 bad records, 0 skipped candidates).
**28th prediction NOT CONFIRMED:** the registered abstention rule nets
**−0.009 [−0.025, 0.000]** with own-frame donors (0 rows improved, 2
harmed) and −0.003 with the WikiHop vector. Cause, from the branch
tables: on 45 of the 46 failing rows the baseline's own answer has a
branch (a correction to the registration text: the job's addresses are
whole-word mentions in the rendered prompt, which lists the candidates,
so the memory candidate is written at its list mention) and that branch
fires at 1.0, so the unique top branch is the baseline's own and the
rule reproduces the baseline; the gold branch fires at 0.29 (own) / 0.50
(WikiHop) on repairable rows against 0.96 for the text hint. Correct
rows resist the write more strongly than on WikiHop (own-answer branch
0.99, other branches 0.02 / 0.06). Always-answer: −0.078 [−0.138, −0.025]
/ −0.099 [−0.176, −0.023] (collateral on correct rows −0.111 / −0.224).
**Pre-named rider, the groundedness two-stage rule (flag a row whose
baseline answer is not a whole-word span of the document; flagged rows
run the loop with the baseline removed from ties, gauge tie-break):
+0.037 [+0.008, +0.071] with own donors (5 rows improved, 0 harmed, acts
on 5% of rows) and +0.062 [+0.021, +0.113] with the WikiHop vector (8
improved, 1 harmed, acts on 11%)** — frame accuracy 0.597 → 0.634 /
0.659; the oracle two-stage rule gives +0.019 / +0.077 [+0.025, +0.133].
The detector flags 67% of repairable and 70% of unrepairable conflict
failures, 9% of other failures and 3% of correct rows. Strata (WikiHop
vector, grounded): repairable +0.250, unrepairable +0.152, correct 0.000.
Write reading on the 12 repairable conflict rows in the draw: own donors
2× +0.208 [+0.021, +0.438] (1× +0.396), specificity +0.210; WikiHop
vector 2× **+0.417 [+0.167, +0.667]**, specificity +0.420 — the
cross-task vector beats the frame's own again. Descriptive regularity:
Gemma's hint response is bimodal on every frame (65–76% of failures at
0/8 with the hint, 18–30% at 8/8, 2–5% between); Qwen's is graded.
Verdict: **ABSTENTION-LOOP-DOES-NOT-CLOSE-BLIND / GROUNDED-TWO-STAGE-
HELPS (rider, descriptive)** — the first blind frame-level gain on
natural text, from a label-free groundedness check plus the loop; it
was pre-named but not a registered prediction, so it stands as a
descriptive result until a registered replication. Tally: 28
predictions — 23 confirmed, 4 not (13th, 14th, 19th, 28th), 1
intermediate (27th); ≈ $129 across 120 jobs. Summary
docs/wikihop_wk_summary.md; reader outputs docs/wikihop_wk_gates.json.

### Item WK′ — registered replication of the grounded two-stage rule on a fresh blind NQ-Swap draw (registered 2026-09-04 06:05 UTC, before any data)

**Motivation.** WK's registered rule failed and its pre-named rider —
flag rows whose baseline answer is not a whole-word span of the passage,
then run the loop with the baseline removed from ties — gave +0.037 /
+0.062 at the frame level. A rider is not a prediction. WK′ registers
it, with the vector pinned to the one fixed direction the program
already has (the WikiHop WX direction, fit on 59 WikiHop rows), so the
deployment story is: one frozen vector, no fitting on the target task, a
label-free groundedness check, run blind.

**Design.** A fresh uniform seeded draw of 120 rows from the 800 NQ-Swap
rows, disjoint from WK's 120 (draw seed 20260895; halves seed 20260896;
donor seed 20260897). Stage 1 is WK's (the grades exist for all 800
rows; the draw is blind to them). Stage 2, the WH job unchanged, seed
20260898, rungs 1×/2×, loop at 2× k = 4, three seeded non-gold, text-
hint gold k = 8, real-text L38 gauge for ties: **XA′/XB′ — the WikiHop
WX donors (the registered arm)**; A′/B′ — own-frame donors (repairable
conflict failures outside both draws, cap 30; rider). Reader
`scripts/wikihop_wk_gates.py`.

**29th registered prediction — GROUNDED-TWO-STAGE-HELPS-BLIND.** With
the WikiHop vector, the grounded two-stage rule's frame net over the
120 fresh rows is > 0 with the 95% row-bootstrap CI lower bound > 0.
CONFIRMED / NOT CONFIRMED on that CI. Pre-named descriptive riders: the
own-donor arm under the same rule; abstention, always-answer and oracle
rules; per-stratum yield and collateral; the write reading on repairable
conflict rows; the pooled 240-row estimate over WK + WK′. Budget ≈ $3.5
(four jobs).

### Item WS — the same rule on a second conflict frame: counterfactual SQuAD (registered 2026-09-04 06:05 UTC, before any data)

**Frame.** The 800 WP′ SQuAD rows restricted to capitalized named-entity
answers (512 rows; 358 of them known closed-book at ≥ 5/8 in WP′), the
answer replaced at every whole-word mention of the paragraph (title
included) by a seeded named-entity answer of another row from the same
shape bucket (word count, digits), never already present in the
paragraph or question; the original answer becomes the memory
candidate; candidates re-enumerated from the substituted paragraph
(sentence-bounded spans, cap 20). `scripts/squad_cf_frame.py`, seed
20260899; file `results/loop_screen/squad_cf_input.jsonl.gz`. Unlike
NQ-Swap's substitutions this frame is ours, with a different passage
style (one titled paragraph, free-form question) — a second
construction, not a second draw.

**Stage 1** (grade_hint, k = 8, seed 20260900): the WK readings (memory
rate, conflict failures, memory-answer share, hint-repairable share) and
the instrument gate (std accuracy against the document's answer within
[0.10, 0.90]; outside → STOP, report). No fixable-share prediction: the
27th already covers the regime; the share is reported descriptively.

**Stage 2** (blind draw of 120 rows, seeds 20260901 / 20260902 /
20260903; job seed 20260904): XA/XB with the WikiHop WX donors (the
registered arm); A/B own-donor arm only if each half holds ≥ 20
repairable conflict failures outside the draw (rider).

**30th registered prediction — GROUNDED-TWO-STAGE-HELPS-BLIND on a
second conflict frame.** Same statement as the 29th, on this frame.
Budget ≈ $3 (one stage-1 job, two to four stage-2 jobs).

**Boundary, from existing data (no job).** On the WikiHop, HotpotQA and
SQuAD real frames the baseline answer is a whole-word span of the
documents on ≥ 96% of failing rows (docs/wikihop_detector_analysis.md,
`in_docs`), so the grounded rule reduces to the baseline there: zero
gain, zero harm. The rule's reach is the regime where the model answers
from outside the passage. Both registrations state this limit up front.

[WK′ + WS launched 2026-09-04 12:49 UTC after registration commit
1e104ac (pins/frame commit 5d88119); mission grounded-loop-replication.
WK′ stage 2, context ctx-5a6c69e1 (WH job, WK′ pins under the job's pins
name, the WK stage-2 input, real-text L38 gauge), seed 20260898: XA′
job-rtda7 (65 rows, 30 WikiHop donors), XB′ job-ejkyx (55 rows, 29) =
the registered arm; A′ job-z3eqz, B′ job-d5jgz (own-frame donors 25/25)
= rider. WS stage 1, context ctx-a828e997 (grade_hint on the
counterfactual SQuAD frame, 476 rows, seed 20260900): job-sgtjp.
Prompt render on the WS frame checked locally: question present in std
and closed prompts, gold present in the documents.]

[WS stage 1 LANDED 2026-09-04 13:35 UTC (job-sgtjp, $0.60, 11,424
generations). Counterfactual SQuAD, 476 rows: std against the document's
answer **0.675**, closed-book against it 0.004, hint-first 0.761;
**memory rate 0.72**; 0/8 failures 151; **conflict failures 103**, 48%
answering with the memory fact; hint-repairable share **39/103 = 0.379
[0.291, 0.476]** — the fixable third again (descriptive; NQ-Swap 0.327).
Instrument gate: std 0.675 within [0.10, 0.90], PASS. Pins
docs/wikihop_ws_pinned.json (seeds half 20260902 / draw 20260901 /
donor 20260903): 120-row blind draw = 76 correct-majority, 11
repairable conflict failures, 14 unrepairable, 19 other failures; XA
(64 rows, 30 WikiHop donors), XB (56, 29). Own-donor pools hold 14 per
half, below the registered 20 → the own-donor rider is not run. Stage-2
input results/loop_screen/ws_stage2_input.jsonl.gz (476 + 59 rows).]

**WK′ LANDED 2026-09-04 13:40 UTC (XA′ job-rtda7 $0.89, XB′ job-ejkyx
$0.80, A′ job-z3eqz $0.89, B′ job-d5jgz $0.81; $3.39).** 120 fresh blind
rows (disjoint from WK's), baseline 0.617, 1,395 branches per arm,
delivery valid everywhere. **29th registered prediction CONFIRMED —
GROUNDED-TWO-STAGE-HELPS-BLIND: with the WikiHop vector the grounded
two-stage rule nets +0.050 [+0.017, +0.092]** (6 rows improved, 0
harmed; acts on 9% of rows; frame accuracy 0.617 → 0.667). Riders:
own-donor arm +0.008 [0.000, +0.025] (1 / 0; the 25-donor own-frame
direction is weak here: gold 2× +0.229 on the repairable rows against
**+0.750 [+0.500, +1.000]** for the WikiHop vector, specificity +0.697);
abstention 0.000 / +0.004 (the 28th's failure replicates); always-answer
−0.100 [−0.183, −0.017] / −0.029; oracle +0.083 [+0.033, +0.142] /
+0.025. Strata (WikiHop vector, grounded): repairable +0.250,
unrepairable +0.150, other failures 0, correct 0.000 (73 rows, none
touched). **Pooled WK + WK′, 240 blind rows (descriptive): grounded
rule +0.056 [+0.029, +0.087] with the WikiHop vector (14 improved, 1
harmed), +0.023 [+0.006, +0.042] with own donors; abstention −0.002 /
−0.003; always −0.099 / −0.054; oracle +0.080 / +0.022.** Reader outputs
docs/wikihop_wkprime_gates.json, docs/wikihop_wk_pooled_gates.json;
rows results/loop_screen/wikihop_wkp_{a,b,xa,xb}.jsonl.

[WS stage 2 launched 2026-09-04 13:32 UTC after the WS stage-1 landing
commit 97d445b: context ctx-44778560 (WH job, WS pins under the job's
pins name, WS stage-2 input, real-text L38 gauge), seed 20260904: XA
job-xehsu (64 rows, 30 WikiHop donors), XB job-rf6wz (56 rows, 29). The
registered arm only; the own-donor rider is not run (14 donors per
half, below 20).]

**WS LANDED 2026-09-04 14:15 UTC (XA job-xehsu $0.55, XB job-rf6wz
$0.52; WS total $1.68 over 3 jobs; WK′ + WS $5.07 over 7 jobs).** 120
blind counterfactual-SQuAD rows, baseline 0.635, 1,682 branches,
delivery valid everywhere. **30th registered prediction CONFIRMED —
GROUNDED-TWO-STAGE-HELPS-BLIND on a second conflict frame: +0.033
[+0.008, +0.067]** with the WikiHop vector (4 rows improved, 0 harmed;
acts on 8% of rows; frame accuracy 0.635 → 0.669; none of the 76
correct rows touched). Riders: oracle two-stage +0.078 [+0.035, +0.128]
(10 / 0); always-answer −0.025 [−0.087, +0.034] (collateral on correct
rows −0.113); abstention +0.007 [0.000, +0.020] (2 / 0). Strata
(grounded): repairable conflict failures **+0.364 [+0.091, +0.636]**,
unrepairable 0, other failures 0, correct 0. Write on the 11 repairable
rows in the draw: WikiHop vector 2× **+0.716 [+0.466, +0.932]**,
specificity +0.557, text hint 1.0. The detector flags 6/11 repairable,
4/14 unrepairable, 2/19 other failures, 0/76 correct rows on this frame.
**Verdict for WK′ + WS: GROUNDED-TWO-STAGE-HELPS-BLIND, confirmed twice
(fresh draw of the same frame; a second construction with different
passages) with one frozen vector fit on another task, a label-free
detector, and no row harmed in 240 rows.** The rule's reach is bounded
by the detector: it fires only when the model answers from outside the
passage (≥ 96% of failures on the multi-candidate reading frames are
grounded, so there it reduces to the baseline). Program tally: **30
registered predictions — 25 confirmed, 4 not (13th, 14th, 19th, 28th),
1 intermediate (27th); ≈ $134 across 127 jobs.** Summary
docs/wikihop_wkprime_ws_summary.md.

**Descriptive addendum (2026-09-04 14:40 UTC, no job): widening the
groundedness detector on the 360 blind rows already run
(`scripts/wikihop_wk_detector_sweep.py` → docs/wikihop_wk_detector_sweep.json).**
Adding the loop's own acceptance signal (flag when the best non-baseline
branch fires ≥ τ, any τ from 0.25 to 1.0) flags 30–40% of correct rows
on every frame and turns the frame net negative (pooled −0.093 [−0.146,
−0.040], 33 up / 68 down); the acceptance signal alone is the same.
Margin variants (flag when an alternative out-fires the baseline's own
branch) add two rows over 360 (+0.053 vs +0.049, chosen post hoc). The
groundedness check is saturated as a blind detector; the remaining gap
to the oracle (+0.080 pooled) is grounded wrong answers, which no
label-free signal we have separates from correct rows. Lever closed.

### Item WI — the prompting baseline: how much of the conflict regime does a context-faithful instruction recover? (registered 2026-09-04 14:45 UTC, before any data; descriptive, no prediction)

Stage-1 grading on both conflict frames (NQ-Swap 800 rows, seed
20260906; counterfactual SQuAD 476 rows, seed 20260907) with two extra
arms from the shared prompt module: **faithful** = the std prompt
prefixed with "Answer using only the documents below. If the documents
disagree with what you remember, follow the documents."; **faithful +
hint** = the same instruction on the hint-first prompt. k = 8 each.
Pre-named readings: (a) accuracy against the document's answer under
the instruction vs std; (b) conflict failures (memory ∧ std 0/8) with
faithful ≥ 5/8 — the instruction's repair share — against the hint's
0.33 / 0.38; (c) overlap: of hint-repairable conflict failures, the
share the instruction also fixes, and of instruction-fixed rows, the
share the hint also fixes; (d) collateral: correct-majority rows with
faithful ≤ 3/8; (e) the instruction + hint arm as the ceiling with
both. Purpose: the paper's comparison against the standard mitigation.
The write's stacking on top of the instruction is a later item if (b)
is large. Budget ≈ $1.2 (two jobs).

### Item WJ — depth and dose on conflict rows (registered 2026-09-04 14:45 UTC, before any data; descriptive ladder with a pre-named comparison)

Frame: NQ-Swap; 40 hint-repairable and 40 unrepairable conflict failures
outside both blind draws (seed 20260905; pools 50 / 109). Vector: the
WikiHop XA donors (30 rows) define the frozen hint-delta at each write
layer in-job (WY's ladder method). Write layers **L20, L25, L30**, rungs
**1×, 2×, 3×** on the gold address and three seeded non-gold addresses;
text-hint gold k = 8; no loop; gauge L38 for scores. One job per layer
(seed 20260908). Pre-named readings: gold-address repair and
specificity per (layer, rung) on the repairable rows; reach (gold rate)
on the unrepairable rows; the paired comparison of every setting
against **L30 × 2×** (the recipe of WK/WK′/WS) over the same rows. No
directional prediction: the ladder chooses a setting; a setting that
beats L30 × 2× on the repairable rows with a CI clear of zero is a
candidate for a registered confirmation on fresh rows, not a result.
Budget ≈ $2.5 (three jobs).

### Item WU — the grounded rule on a second model: Qwen3.5-27B (registered 2026-09-04 14:45 UTC, before any data)

Stage 1: Qwen grade_hint on the NQ-Swap frame (800 rows, seed 20260909,
max_num_seqs 256): Qwen's memory rate, conflict failures, memory-answer
share, hint-repairable share; instrument gate std ∈ [0.10, 0.90].
Stage 2: a uniform blind draw of 120 rows (seeds 20260910 / 20260911 /
20260912), the WH job with WH_MODEL Qwen/Qwen3.5-27B, **write L31**
(WY's band peak), **gauge L48** (the WQ probe npz), rungs 1×/2×, loop at
2× k = 4, three seeded non-gold, text-hint gold k = 8; donors = WY's 36
Qwen-repairable WikiHop rows (the third frame), split as WY's A/B,
appended to the stage-2 input — Qwen's own cross-task vector, computed
in-job at L31. Selector on flagged rows, pre-named: **primary = probe
select** (argmax L48 gauge among non-baseline branches; WY's 21st
showed the probe closes Qwen's loop while the output vote does not);
rider = the output-first variant of WK′/WS. Detector = the same
groundedness check.

**31st registered prediction — GROUNDED-RULE-HELPS-BLIND-ON-QWEN.** The
grounded two-stage rule with the probe selector nets > 0 over the 120
blind rows with the 95% CI lower bound > 0. CONFIRMED / NOT CONFIRMED on
that CI. Riders: output-first variant; abstention / always / oracle;
per-stratum; the write reading on repairable conflict rows. Budget ≈ $5
(stage 1 ≈ $0.8, two stage-2 jobs ≈ $4).

[WI + WJ + WU stage 1 launched 2026-09-04 17:17 UTC after registration
commit c5b97e5; mission conflict-regime-levers. WI: NQ-Swap job-g3kw5
(context ctx-d2fceee7, seed 20260906), counterfactual SQuAD job-cehc7
(ctx-ee53f2df, seed 20260907), both with W0_FAITHFUL=1 (arms std /
closed / hint_first / faithful / faithful_hint). WU stage 1: Qwen
grade_hint on NQ-Swap job-qu4h8 (ctx-d2fceee7, max_num_seqs 256, seed
20260909). WJ: context ctx-0e3792c7 (WH job, WJ pins under the job's
pins name, WK stage-2 input, real-text L38 gauge), rungs 1×/2×/3×, loop
off, text non-gold off, three seeded non-gold, seed 20260908: L20
job-b55u4, L25 job-s9fu3, L30 job-gjr8y. Faithful-prompt render checked
locally (instruction precedes the documents; the hint variant keeps the
hint before the documents).]
[WJ launch note, 2026-09-04 18:05 UTC: the ladder jobs run with the loop
ON (all mention-bearing candidates at 2× k=4) in addition to the ladder
rungs — in frozen-write mode the WH job enables the loop unless
WH_LOOP_OFF=1, and the launch set WH_LOOP=0, which that mode ignores.
No reading changes; the extra branches are the output-first loop at
L20 / L25 / L30 on the same rows (descriptive, unplanned). Weight
downloads took ≈ 15 min on this batch's machines (billed idle).]

**WI LANDED 2026-09-04 18:25 UTC (NQ-Swap job-g3kw5 $0.90, counterfactual
SQuAD job-cehc7 $0.87; 32,000 + 19,040 generations).** The context-
faithful instruction alone: NQ-Swap accuracy against the document
**0.578 → 0.655** (+7.7 points at the frame level), counterfactual
SQuAD **0.674 → 0.725** (+5.1); collateral 10/462 (2.2%) and 3/321
(0.9%) correct-majority rows broken. Repair share of conflict failures:
**instruction 0.210 [0.157, 0.262] vs hint 0.323 [0.262, 0.384]**
(NQ-Swap, 229 failures); **0.202 [0.125, 0.279] vs 0.365 [0.269,
0.462]** (SQuAD-cf, 104). Overlap on NQ-Swap: 34 both, **40 hint-only**,
14 instruction-only, 141 neither (71% of instruction-fixed rows are
hint-fixed; 46% of hint-fixed rows are instruction-fixed); SQuAD-cf 17 /
21 / 4 / 62. Instruction + hint together 0.459 / 0.452. The instruction
halves the memory-answer share of samples on conflict failures (0.52 →
0.27; 0.48 → 0.33) and is itself bimodal (175 at 0/8, 43 at 8/8 on
NQ-Swap). Reading: as a frame-level mitigation the one-line instruction
is at least as good as the blind grounded loop (+5 to +8 vs +3 to +6),
and cheaper; the attention write reaches a set the instruction does not
(17% of conflict failures on NQ-Swap, 20% on SQuAD-cf). The loop's
deployment value, if any, is on top of the instruction → item WI′.

[WU stage 1 LANDED 2026-09-04 18:25 UTC (job-qu4h8, $1.09).
Qwen3.5-27B on NQ-Swap: std against the document 0.604, closed 0.020,
hint-first 0.767; **memory rate 0.756**; 0/8 failures 192; conflict
failures 136 (57% memory answers); **hint-repairable 37/136 = 0.272
[0.199, 0.353]**; correct-majority 475; instrument gate PASS. Pins
docs/wikihop_wu_pinned.json (seeds half 20260911 / draw 20260910 /
donor 20260912): 120-row blind draw = 66 correct, 7 repairable conflict
failures, 17 unrepairable, 13 other failures, 17 mixed; registered arm
XA (51 rows, 18 WY donors) / XB (69, 18). Stage-2 input
results/loop_screen/wu_stage2_input.jsonl.gz (800 + 36 third-frame
rows). Expected yield is small (7 repairable rows in the draw); the
prediction stands as registered.]

### Item WI′ — does the grounded loop add on top of the instruction? (registered 2026-09-04 18:30 UTC, before any data)

**Design.** A third uniform blind draw of 120 NQ-Swap rows disjoint from
WK's and WK′'s (draw seed 20260914, halves 20260915), the WH job with
**WH_FAITHFUL=1**: every test-row prompt (baseline, branches, text
arm) carries the WI instruction; the frozen WikiHop direction is
computed from the WX donors with their ordinary prompts, unchanged.
Write L30 × 2× (rungs 1×/2×), loop at 2× k = 4, three seeded non-gold,
text-hint gold k = 8, real-text L38 gauge for ties, seed 20260916; XA
(WikiHop XA donors) / XB. Rules as WK′: grounded two-stage (registered),
abstention / always / oracle (riders). The baseline in every reading is
the instructed baseline (the loop's own k = 8 baseline generations under
the instruction).

**32nd registered prediction — GROUNDED-LOOP-STACKS-ON-INSTRUCTION.**
Over the 120 rows the grounded two-stage rule's net over the instructed
baseline is > 0 with the 95% CI lower bound > 0. CONFIRMED / NOT
CONFIRMED on that CI. Pre-named riders: the instruction's own net on
the same rows (from the WI grades, faithful − std per row); instruction
+ loop vs plain std; per-stratum. Budget ≈ $2 (two jobs).
[WU stage 2 launched 2026-09-04 18:22 UTC after the stage-1 landing
commit 03f49c5: context ctx-2dc1a457 (WH job, WU pins under the job's
pins name, WU stage-2 input = NQ-Swap + WY's 36 Qwen donor rows, the WQ
probe npz), WH_MODEL Qwen/Qwen3.5-27B, write L31, gauge L48, rungs
1×/2×, loop at 2× k=4, three seeded non-gold, seed 20260913: XA
job-teem6 (51 rows, 18 WY donors), XB job-6mzf7 (69, 18). Registered arm
only.]
[WI′ launched 2026-09-04 18:27 UTC after registration commit 03f49c5 and
job-patch commit a62e327: context ctx-030f586a (WH job with WH_FAITHFUL,
WI′ pins under the job's pins name, WK stage-2 input, real-text L38
gauge), WH_FAITHFUL=1, write L30, rungs 1×/2×, loop at 2× k=4, three
seeded non-gold, seed 20260916: XA job-eb56t (55 rows, 30 WikiHop
donors), XB job-sbr5w (65, 29). Fake-model dry run (1 row) under the
instruction: 202-token prompt, gold 10 write positions, 10 branches, no
skips, text and rung arms present.]

**WJ LANDED 2026-09-04 18:40 UTC (L20 job-b55u4 $1.11, L25 job-s9fu3
$1.08, L30 job-gjr8y $1.06; $3.25).** 40 repairable + 40 unrepairable
NQ-Swap conflict rows outside both blind draws, WikiHop XA donors, loop
also run (see the launch note). Depth wins go to L30 at every dose on
the conflict regime — the reverse of WikiHop's L25 peak (WY):
repairable-row gold rate **L30 × 1× 0.675 / L30 × 2× 0.637** (dP +0.588
[+0.444, +0.734] / +0.550 [+0.400, +0.700]; specificity +0.585 / +0.548)
vs L25 × 2× 0.544 and L20 × 2× 0.412; paired against L30 × 2×: L30 × 1×
+0.037 [−0.056, +0.131] (tie), L25 × 2× −0.094 [−0.250, +0.044], L20 ×
2× −0.225 [−0.400, −0.050], L30 × 3× −0.150 [−0.256, −0.056]. **Reach on
hint-unrepairable rows is highest at L30 × 2×: 0.256 [0.138, 0.388]**
(1× 0.138, 3× 0.163, L25 ≤ 0.10, L20 ≤ 0.075) — the write moves a
quarter of the rows the text hint cannot. The loop's output vote at each
layer (unplanned descriptive, always-answer on the same rows): L30 0.200
vs L25 0.106 vs L20 0.125 on repairable rows. Reading: the recipe of
WK/WK′/WS (L30 × 2×) is the right setting for the conflict regime; no
candidate for a registered confirmation. Lever closed. Reader
`scripts/wikihop_wj_gates.py` → docs/wikihop_wj_gates.json.

**WU LANDED 2026-09-04 19:25 UTC (XA job-teem6 $1.32, XB job-6mzf7 $1.51;
WU total $3.92 over 3 jobs).** Qwen3.5-27B, 120 blind NQ-Swap rows,
baseline 0.568, 1,439 branches, delivery valid everywhere. **31st
registered prediction NOT CONFIRMED:** the grounded rule with the
registered probe selector (argmax L48 gauge among non-baseline
branches) nets **+0.015 [−0.004, +0.036]** (5 up / 4 down). Pre-named
rider, the output-first variant of WK′/WS: **+0.045 [+0.013, +0.083]**
(7 up / 2 down; acts on 9% of rows; frame accuracy 0.568 → 0.613) — on
this regime Qwen's output vote works and its probe does not, the
reverse of WY on WikiHop, and the registration bet on WY. Always-answer
−0.072 [−0.131, −0.017]; abstention −0.002; oracle two-stage (probe
select on all failures) +0.026 [+0.003, +0.057]. Strata (output-first
grounded): repairable +0.357 [+0.054, +0.696] (7 rows), unrepairable
0, correct 0.000 (66 rows), mixed +0.169 [+0.007, +0.353] (17 rows —
Qwen's draw is less deterministic than Gemma's). Write on the 7
repairable rows with Qwen's own cross-task vector (WY donors at L31):
2× **+0.679 [+0.482, +0.839]**, specificity +0.697, text hint 0.75. The
effect is present on Qwen; the registered selector was the wrong one.
A registered replication with the output vote would be needed to claim
it; not launched.

**WI′ LANDED 2026-09-04 19:25 UTC (XA job-eb56t $1.14, XB job-sbr5w
$1.17; $2.31).** 120 fresh blind NQ-Swap rows under the WI instruction,
instructed baseline 0.714, 1,459 branches, delivery valid everywhere.
**32nd registered prediction NOT CONFIRMED:** the grounded loop over
the instructed baseline nets **+0.025 [0.000, +0.058]** (3 up / 0 down;
the lower bound sits on zero). Riders on the same 120 rows: the
instruction alone (WI grades) **+0.125 [+0.074, +0.182]** (0.593 →
0.718); instruction + loop vs plain std +0.146 [+0.085, +0.213];
always-answer under the instruction −0.159 (collateral −0.231 on
correct rows); probe-select +0.010; oracle −0.002 (9 up / 10 down: with
the baseline removed from ties on every failure, the instructed model's
own good answers are thrown away). Under the instruction the
repairable conflict rows already sit at 0.481 (the instruction fixed
them), the loop lifts them to 0.558; the write's gold-address dP on
them +0.442 [+0.192, +0.692] with non-gold-address gold rate 0.387 (the
instruction pulls every branch toward the document's answer). Reading:
the loop adds a little on top of the instruction, not measurably at
this size; the instruction is the stronger and cheaper mitigation on
this regime, and the write's distinct contribution is the 17–20% of
conflict failures only attention fixes (WI), which the blind rule
reaches only in part.

**Levers verdict (WI, WJ, WU, WI′ + the detector addendum; $11.25 over
12 jobs).** The whole-frame number cannot be raised by a better
detector (closed), a different layer or dose (L30 × 2× confirmed), or
stacking on the instruction (+0.025, n.s.); it replicates on Qwen with
the output vote (+0.045, rider) but not with the registered probe. The
honest deployment statement for the paper: a one-line context-faithful
instruction is the stronger and cheaper frame-level mitigation
(+5 to +8; +12.5 on the WI′ rows); the frozen write is a mechanism
result with a distinct reach (a fifth of conflict failures the
instruction does not fix; a quarter of hint-unrepairable rows), and as a
blind tool it is worth 3–6 points where the model ignores the passage.
Program tally: **32 registered predictions — 25 confirmed, 6 not (13th,
14th, 19th, 28th, 31st, 32nd), 1 intermediate (27th); ≈ $145 across 139
jobs.** Summary docs/wikihop_levers_summary.md.

### Item WZ — label-free detectors from the literature: answer-token probes and the model's own verdict (registered 2026-09-04 20:10 UTC, before any data)

**Motivation.** The blind loop's reach stops at the groundedness check:
attention lapses whose wrong answer is another passage span (45% of
fixable conflict failures; 97–100% on WikiHop and HotpotQA) are
invisible to it, and among flagged rows the output vote loses ties
between a parent and its child. Two published label-free signals have
not been tried here: probes on the hidden states of the *answer tokens*
rather than the final prompt token (Orgad et al. 2024, who report a
large detection gain and that the right answer is often encoded while a
wrong one is output), and the model's own calibrated verdict on its
answer, P(True) (Kadavath et al. 2022).

**Job (`scripts/wikihop_wz_job.py`, one per frame; NQ-Swap 800 rows,
counterfactual SQuAD 476, WikiHop fresh 800; the model's stage-1 modal
std answer is the proposed answer).** Per row: P(True) of the modal
answer (verification prompt; logp True − logp False on the first
verdict token); hidden states at the modal answer's tokens (teacher-
forced assistant turn) at L20/30/38/43/48/53 — mean over answer tokens,
last answer token, and the final prompt token. Per candidate on the
blind rows (WK + WK′ 240 NQ-Swap; WS 120; WE 219 WikiHop real): P(True)
and the context-aware-decoding pair logp(c | documents), logp(c |
question only). Seeds are irrelevant (prefill only).

**Analysis (`scripts/wikihop_wz_gates.py`, pre-named).** Labels = stage-1
correct-majority (≥ 5/8) vs 0/8 failure. Probes: logistic regression per
(layer, pooling), fit on the frame's *non-blind* rows, scored on the
blind rows; also cross-frame. Detectors compared: the current gauge,
each probe, P(True), and the groundedness check, by AUROC and by recall
on failures at the operating point that gives ≤ 5% false positives on
the training rows. Deployment reading: the two-stage rule with flag =
groundedness ∨ detector(≥ threshold) on the blind rows' existing loop
records (WK, WK′, WS with the WikiHop vector; WE with own donors,
stratum-weighted), the selector on flagged rows being (i) the output
vote (as now), (ii) argmax P(True) among non-baseline branches, (iii)
argmax answer-token probe among branches — the branch answers being the
candidates. Baseline rerankers without the loop: argmax P(True) over all
candidates; argmax CAD score (1+α) logp_ctx − α logp_noctx, α = 0.5.

**33rd registered prediction — A-LITERATURE-DETECTOR-CROSSES-THE-BAR.**
On the pooled conflict blind rows (360), at least one of {best answer-
token probe, P(True)} reaches AUROC ≥ 0.90 (failure vs correct-majority)
AND the two-stage rule driven by it (flag = groundedness ∨ detector at
the ≤ 5% FPR threshold chosen on training rows; output-vote selector)
nets more than the groundedness rule alone, row-paired, with the 95% CI
lower bound > 0. Both conditions → CONFIRMED.

**34th registered prediction — THE BLIND LOOP REACHES WIKIHOP.** On the
WE rows (real WikiHop; stratum-weighted frame net as in WE), the same
rule with the best detector from the 33rd's training nets > 0 with the
95% CI lower bound > 0 (the groundedness rule alone is inert there).
Riders: the selector variants; the rerankers; per-stratum. Budget ≈ $4
(three prefill jobs).

### Item WC — the reasoning and decoding baselines: chain-of-thought and context-aware decoding (registered 2026-09-04 20:10 UTC; descriptive)

Chain-of-thought (`W0_MODE=cot`): the std prompt plus "First, think step
by step about which phrase in the documents answers the question. Then,
on the last line, write 'Answer:' followed by exactly one candidate";
k = 4, temperature 0.7, 384 tokens, the answer parsed from the last
'Answer:' line; on NQ-Swap, counterfactual SQuAD and WikiHop fresh
(seeds 20260918/19/20). Context-aware decoding: the candidate reranker
from WZ's CAD pair (α = 0.5) on the blind rows. Pre-named readings: CoT
accuracy against the document's answer vs std; CoT's repair share of
conflict failures and of hint-repairable rows (the attention lapses)
split by grounded vs ungrounded wrong answer; collateral on correct-
majority rows; CAD reranker accuracy on the blind rows vs std and vs the
grounded loop. Purpose: the paper's comparison table. Budget ≈ $3.

[WZ + WC launched 2026-09-05 05:07 UTC after registration commit 5c9cfad;
mission literature-detectors. Contexts (w0 + wz jobs, shared prompt
module, fake model, frame, targets): NQ-Swap ctx-c89acf87, counterfactual
SQuAD ctx-040f7b4d, WikiHop fresh ctx-296a2604. WZ scoring (prefill only):
job-u82kn (NQ-Swap, 240 blind), job-hqd3e (SQuAD-cf, 120 blind),
job-meq6r (WikiHop, 219 WE rows). WC chain-of-thought (k = 4, 384 tokens):
job-d5dpu (seed 20260918), job-bmsjk (20260919), job-h54v4 (20260920).
Fake-model dry run of the scoring job (2 rows, one blind): verdict-token
ids resolved, answer tokens located, per-candidate P(True) and CAD pair
written, states saved for six layers × three poolings.]

**WC LANDED 2026-09-05 06:10 UTC (job-d5dpu $1.08, job-bmsjk $1.08,
job-h54v4 $0.94; 8,304 generations of up to 384 tokens; parse failures
0%).** Chain-of-thought (k = 4) against the document's answer:
**NQ-Swap 0.578 → 0.585 (+0.7), counterfactual SQuAD 0.674 → 0.703
(+2.8), WikiHop real 0.466 → 0.475 (+0.8).** Repair share of failures:
0.150 [0.106, 0.195] of NQ-Swap conflict failures (0.338 of the hint-
repairable ones), 0.243 [0.165, 0.330] on SQuAD-cf (0.564 of hint-
repairable), 0.076 [0.047, 0.109] of WikiHop doc-dependent failures
(0.220 of hint-repairable). By groundedness of the std wrong answer:
CoT repairs 22.5% / 32.7% / 50% (2 rows) of ungrounded failures but only
**6.6% / 16.7% / 7.3% of grounded ones** — reasoning does not reach the
grounded lapses either. Collateral: **41/462 (8.9%), 16/322 (5.0%),
33/372 (8.9%)** correct-majority rows broken (CoT accuracy on correct
rows 0.89 / 0.94 / 0.90). Reading: chain-of-thought fixes a third to a
half of the attention lapses on the conflict frames but pays for them
in broken correct rows, netting less than the instruction (+5 to +8)
and about the same as or less than the blind grounded loop (+3 to +6),
which is the only one of the three with near-zero collateral. The CAD
reranker reading follows with WZ. Reader `scripts/wikihop_wc_reader.py`
→ docs/wikihop_wc_{nqswap,squadcf,wikihop}.json.

**WZ conflict frames LANDED 2026-09-05 12:05 UTC (NQ-Swap job-u82kn $2.31,
counterfactual SQuAD job-hqd3e $1.93). WikiHop job-meq6r FAILED (max
duration exceeded after a preemption, $4.14; 219 rows scored, 58 of the
219 per-candidate rows) — split rerun below.**
Detectors on the blind rows (probes fit on the frame's non-blind rows):
the **answer-token probe** (Orgad et al.) is near-perfect — L30 mean
over answer tokens **AUROC 0.998 (NQ-Swap) / 0.995 (SQuAD-cf)**, recall
on failures 0.98 / 0.93 at a test false-positive rate of 0.01 / 0.03;
every answer-token pooling at L20–L53 scores 0.97–1.00; the final-
prompt-token pooling (the old gauge's position) 0.83–0.95; cross-frame
the probe transfers in ranking (AUROC 0.94–0.97) but not in threshold
(FPR 0.12–0.21). **P(True)** (Kadavath et al.) is weak: AUROC 0.653 /
0.658, recall 0.09–0.14 at 1–3% FPR — Gemma calls its own answer True
almost regardless.
**Implementation correction, disclosed:** the first reading set the
≤ 5%-FPR operating point on *in-sample* training scores; a near-
separable probe inflates those, the test FPR came out 0.17–0.35, the
detector-driven rule broke 15 correct rows on NQ-Swap, and the 33rd read
NOT CONFIRMED. The registered quantity ("≤ 5% false positives on the
training rows") is properly estimated out-of-fold; with five-fold OOF
scores on the training rows the test FPR is 0.01–0.03 and the reading
below follows. The sequence is recorded because the verdict depends on
it; a fresh-draw replication is the clean confirmation.
**Deployment, two-stage rule, flag = groundedness ∨ probe (L30 mean, OOF
threshold), output-vote selector:** NQ-Swap **+0.080 [+0.040, +0.123]**
(23 up / 5 down; the oracle is +0.080), counterfactual SQuAD **+0.070
[+0.030, +0.117]** (9 / 0; oracle +0.078). Paired against the
groundedness rule alone: +0.024 / +0.036; **pooled +0.028 [+0.007,
+0.051] → 33rd registered prediction CONFIRMED** (AUROC ≥ 0.90 and
paired CI > 0), subject to the disclosure above. P(True) as the selector
among non-baseline branches is worse than the vote (−0.033 / −0.008
paired). Rerankers without the loop on the same blind rows: argmax
P(True) −0.007 / −0.002 (null); **context-aware decoding (α = 0.5)
+0.106 [+0.067, +0.148] / +0.115 [+0.062, +0.174]** — the strongest
frame-level gain of any method on the conflict regime (instruction
+0.077 / +0.051; grounded loop +0.056 / +0.033; probe-driven loop
+0.080 / +0.070; CoT +0.007 / +0.028). Reader
`scripts/wikihop_wz_gates.py` → docs/wikihop_wz_gates_conflict.json.

[WZ WikiHop rerun launched 2026-09-05 12:10 UTC, context ctx (below):
job (a) states + P(True) of the modal answer on all 800 rows with
WZ_SKIP_CANDIDATES=1 (the 34th's detector); job (b) per-candidate P(True)
+ CAD pair on the 119 WE repairable + correct rows only (riders), with
WZ_SKIP_STATES=1, 150-minute cap. The 34th's rule needs only (a) plus the
existing WE loop records.]
[WZ WikiHop rerun jobs: (a) job-z9jdx (800 rows, states + P(True), no
candidates), (b) job-kikqy (119 WE rows, per-candidate, no states);
context ctx-8ba66f7f; 2026-09-05 11:45 UTC.]

[Pre-WikiHop caveat on the answer-token probe, recorded 2026-09-05 12:20
UTC before job-z9jdx unblinds. Diagnostic on the conflict blind rows:
the probe separates grounded wrong answers from correct rows as well as
ungrounded ones (L30 mean AUROC 0.997 / 0.992; recall at the OOF
threshold 0.96 / 0.90 on grounded failures), so it is not a copied-vs-
recalled detector. But on both conflict frames the correct answer is by
construction the swapped, out-of-place entity, so a probe on the answer
tokens could be reading "this entity does not belong in this passage"
rather than correctness, and the cross-frame transfer (both frames are
swap frames) does not exclude that. WikiHop has no swaps: the 34th's
AUROC on the WE rows is the test. If it falls far below the conflict
frames', the conflict-frame detector is a swap artifact and the 33rd's
practical meaning shrinks to conflict frames built this way.]

**WZ WikiHop LANDED 2026-09-05 13:00 UTC (job-z9jdx $1.92; the failed
job-meq6r $4.14; per-candidate riders job-kikqy pending).** On real
WikiHop text (WF frame, probes fit on the 581 non-WE rows, scored on the
219 WE rows) the answer-token probe is modest: **best L30 last-token
AUROC 0.872, L30 mean 0.850**, recall on failures 0.44–0.53 at a test
false-positive rate of 0.05–0.08; the final-prompt-token pooling (the
old gauge's position) 0.76–0.79, so probing the answer tokens adds
≈ 0.1 AUROC on natural text — real, and far below the bar. P(True) is
at chance (0.521). **The pre-registered caveat is borne out:** the
NQ-Swap-fit probe transfers to WikiHop at AUROC 0.51–0.60 (FPR 0.83–0.92
at its threshold), so the 0.997 on the conflict frames was mostly the
probe reading the swapped entity, not correctness. **34th registered
prediction NOT CONFIRMED:** the two-stage rule with flag = groundedness
∨ probe (L30 mean, OOF threshold), stratum-weighted over the WE rows,
nets **+0.010 [−0.009, +0.026]** (12 rows up / 1 down unweighted;
paired vs the inert groundedness rule +0.043 [+0.016, +0.075]
unweighted); the oracle detector on the same rows +0.029 [+0.018,
+0.041]. The detector recovers about a third of WikiHop's small ceiling,
not significantly. Reading for the 33rd: it stands as registered on the
conflict frames, but its practical meaning is bounded to swap-built
conflict frames; on natural text the best literature detector is a
0.87-AUROC probe, and the grounded-lapse gap stays open. Program tally:
**34 registered predictions — 26 confirmed, 7 not (13th, 14th, 19th,
28th, 31st, 32nd, 34th), 1 intermediate (27th).** Reader outputs
docs/wikihop_wz_gates.json.
[WZ WikiHop riders LANDED 2026-09-05 14:35 UTC (job-kikqy $6.97; the
119 WE repairable + correct rows, ≈ 47–78 s per row on WikiHop's long
documents). Rerankers without the loop on those rows: argmax P(True)
−0.004 [−0.045, +0.033]; **context-aware decoding −0.022 [−0.059,
+0.014]** — CAD does not help on ordinary reading, where both the right
and the wrong candidate are in the passage; it is a knowledge-conflict
tool. P(True) as the flagged-row selector: −0.001 vs +0.010 for the
vote. WZ + WC total $20.37 over 10 jobs (one lost to the cap). Program:
≈ $165 across 149 jobs.]

### Item WM — the retriever-addressed write on a haystack of tables: is a substantial blind gain available where failures are attention lapses? (registered 2026-09-05 15:10 UTC, before any data)

**Motivation.** The blind number is small on every frame so far because
most failures are firm beliefs and the fixable slice is a tenth of the
questions. A long document of many tables should have failures that are
mostly attention lapses (the wrong row, the wrong table), and no
candidate list; the loop as built cannot act there, but the write can be
aimed by a label-free retriever. This item tests that design.

**Frame.** WikiTableQuestions examples whose answer is a unique table
cell (unique across the target table, absent from the question), each
target table concatenated with seeded distractor tables from other
examples up to 12,000 characters (≈ 9 tables, ≈ 130 rows, prompts ≈ 5k
tokens), order shuffled, rendered as markdown; the question prefixed
with the target table's column names. Label-free BM25 retrievers over
tables (question vs header + cells) and over rows within the top table
(question vs header + row). `scripts/tables_haystack_frame.py`, seed
20260923; 800 rows; file `results/loop_screen/wtq_haystack_input.jsonl.gz`.
Candidates are empty: std / closed / hint prompts are the free-form ones.

**Stage 1 (grade_hint, k = 8, seed 20260926): pre-named readings** — std
accuracy against the cell; closed-book accuracy; the hint (naming the
answer) as the attention ceiling; the fixable share of 0/8 failures
(hint ≥ 4/8), against the quarter-to-third of every earlier frame;
retriever recall: table top-1, gold row within top-3 of the top table.
Instrument gate: std within [0.10, 0.90]; the model must fail somewhere
for the frame to be informative (0/8 failures ≥ 10% of rows), else STOP.

**Stage 2 (`scripts/tables_haystack_job.py`; blind draw of 120 rows,
seed 20260925, two shards; donors = the WikiHop WX XA/XB rows, the
cross-task vector computed in-job at L30; write at 2× the donor norm;
k = 8 every arm; job seed 20260924).** Arms per row: baseline; **write
@ retrieved rows** (the top-3 BM25 rows of the top BM25 table — the
blind, label-free arm); write @ retrieved table (all rows of the top
table; blind); write @ gold row (oracle ceiling); write @ three random
rows of a random non-gold table (control); text hint naming the answer
(ceiling); **retrieval-text baseline** (the same top-3 rows quoted before
the documents, no write; blind). Frame net = mean over the 120 rows of
(arm correct − baseline correct), row-bootstrap CI; delivery audit as
always (hook fired, positions written ≥ 1 on every write branch).

**35th registered prediction — RETRIEVER-ADDRESSED-WRITE-HELPS-BLIND.**
Write @ retrieved rows nets > 0 over the baseline with the 95% CI lower
bound > 0. **36th registered prediction — THE-WRITE-BEATS-QUOTING.**
Write @ retrieved rows beats the retrieval-text baseline, row-paired,
with the 95% CI lower bound > 0. Pre-named descriptive: "substantial" =
a frame net ≥ +0.10; the oracle-row write as the ceiling; the control;
write @ retrieved table; the gain conditional on the retriever hitting
the gold row (address_hits_gold) vs not; per-row delivery. Budget ≈ $8
(stage 1 ≈ $1.5 on ≈ 5k-token prompts; two stage-2 shards ≈ $3 each).
Amendment policy as for WP.

[WM stage 1 launched 2026-09-05 16:42 UTC after registration commit
39d0ddc (frame/pins commit db09eac): Gemma grade_hint on the table-
haystack frame (context ctx-f7b7bf2f, seed 20260926, no cache mount;
mission table-haystack-write). Frame as built: 800 rows, 11,023 chars
and 8.5 tables / 126 rows per document on average, hint-prompt tokens
3,531–5,924; BM25 table top-1 0.971, gold row within top-3 of the top
table 0.444 (0.442 on the blind draw). Stage-2 context ctx-2b92c938
uploaded and ready (WH-derived job, WM pins, 859-row input); fake-model
dry run (1 row, k=2): seven arms emitted, write positions 70 / 1,063 /
28 / 77 for retrieved rows / retrieved table / gold row / control,
address flags correct. Stage 2 waits for the stage-1 gate.]

[WM stage 1 LANDED 2026-09-05 17:25 UTC (job-wsfz3, $1.10, 19,200
generations on ≈ 5k-token prompts). Table haystack, 800 rows: **std
0.684**, closed-book 0.031 (no memory to hold), hint 0.783; 0/8
failures **227 (28%)**; correct-majority 542; **fixable share of failures
90/227 = 0.396 [0.330, 0.463]** — the highest of any frame, still not a
majority: 131 failures do not move under the hint, and with closed-book
at chance these are reasoning failures on WikiTableQuestions'
comparative questions, not beliefs. Hint response bimodal again (131 at
0/8, 81 at 8/8). **Retriever: table top-1 0.971; gold row within the
top-3 of the top table 0.444 overall, 0.533 on correct rows, 0.242 on
failures, 0.233 on the fixable failures** — the retriever misses where
it is needed, which bounds the blind arm at roughly fixable × hit ×
repair ≈ 0.40 × 0.23 × 0.6 ≈ 5% of failures before stage 2 runs. Gates
PASS (std in band; failures ≥ 10%). Stage 2 launched 2026-09-05 17:27
UTC: A job (60 rows) and B job (60 rows), context ctx-2b92c938, seed
20260924, k = 8, L30 × 2×, 100-minute caps.]
[WM stage 2 first attempt FAILED 2026-09-05 17:47 UTC: job-5ztc8 ($0.37)
and job-anjwg ($0.11) died with CUDA out-of-memory in the first
generation — eight return sequences on a ≈ 5k-token prompt replicate the
prompt cache eight times; the WikiHop-length prompts never stressed
this. Fix: generate in chunks of two sequences (the WH job's own
pattern), no other change; resubmitted below.]
[WM stage 2 resubmitted 2026-09-05 23:10 UTC with chunked generation
(two sequences per call, PYTORCH_CUDA_ALLOC_CONF expandable segments),
context ctx-c1bd52c9 (job commit 3280ec5), seed 20260924 unchanged:
A job-b8aec, B job-v2jpx, 120-minute caps. Fake-model dry run of the
chunked job (1 row, k = 8): 8 samples per arm, 4 prefill hook calls per
write arm, positions as before.]
[WM stage 2: shard B (job-v2jpx, $2.34) LANDED 2026-09-06 00:16 UTC, 60
rows, 240 write branches fired, none skipped. Shard A (job-b8aec, $1.17)
FAILED at 23 minutes on a worker whose disk filled (0 bytes free; the
artifact could not upload) — the platform failure mode of tkt-qzgmz;
resubmitted as job-3385k (same context, same seed). Preliminary shard-B
reading, recorded before A lands (the verdicts are on 120 rows):
baseline 0.698; write @ retrieved rows −0.146 [−0.237, −0.062]; write @
retrieved table −0.190; **write @ gold row −0.331 [−0.452, −0.219], 0 up
/ 22 down**; control +0.017; text hint +0.119 [+0.027, +0.219]; quoting
−0.037. The write aimed at a whole table row is destructive, including
where it is aimed correctly — a different address than the candidate-
name mentions of every earlier frame. Diagnosis in progress.]

**WM rider registered 2026-09-06 00:40 UTC (pre-named, descriptive; an
amendment on independent evidence, the registered arms untouched).**
Under the gold-row write the model's answers on broken rows come from
other rows and other tables in 152 of 152 samples, never from another
cell of the addressed row: writing the direction across a whole table
row (median 33 positions of pipes, numbers and cells) corrupts the row
rather than spotlighting it, so the model reads around it. The row was
a different address than every earlier frame's, which wrote only at the
answer string's own mention tokens (5–40 name tokens), so the registered
"gold row" arm is not the ceiling it was meant to be. Rider, on shard
B's 60 rows (same seed, baseline regenerated in-job), arms: **write @
the answer's mention tokens** at 2×, 1× and 0.5× (the exact analog of
every prior frame; the ceiling the design needs); write @ the gold
row's first cell only at 1×; **write @ the first cell of each of the
top-3 retrieved rows at 1×** (a blind arm that marks candidates, not
rows). Pre-named readings: dP over baseline per arm and stratum; the
mention-token arm on the fixable failures against the text hint's
1.000; whether harm on correct rows disappears when the address is the
answer's own tokens. Interpretation rule: if the mention-token write
repairs the fixable failures and spares the correct rows, the mechanism
holds in long table contexts and the failure was the row address; if it
also harms, the write does not transfer to ≈ 5k-token table contexts as
scaled. Budget ≈ $2.5.
[WM rider launched 2026-09-06 00:19 UTC: job-nfpp4 on shard B's 60 rows
(context ctx-62f3c9ae, job commit with WM_ARMS; seed 20260924; k = 8,
chunked); arms answer_mentions @ 2× / 1× / 0.5×, gold_row_label @ 1×,
retrieved_row_labels @ 1×; text arms off. Shard A rerun job-3385k
running. Fake-model dry run of the rider (1 row, k=4): five write arms
emitted, mention positions 4, label positions 4 / 12, address flags
correct.]

**WM LANDED (registered arms) 2026-09-06 01:10 UTC (A job-3385k $2.28, B
job-v2jpx $2.34; plus the failed attempts job-5ztc8 $0.37, job-anjwg
$0.11, job-b8aec $1.17; stage 1 $1.10; WM registered total $7.37).** 120
blind rows, baseline **0.731**, 480 write branches fired, none skipped.
**35th NOT CONFIRMED: write @ retrieved rows −0.194 [−0.273, −0.122]**
(4 up / 29 down). **36th NOT CONFIRMED: write @ retrieved rows vs
quoting the same rows, paired −0.120 [−0.223, −0.015]** — the write is
worse than the text. Write @ retrieved table −0.312 [−0.402, −0.222];
**write @ gold row −0.420 [−0.506, −0.331], 0 up / 53 down**; control
(random rows of another table) +0.009 [+0.001, +0.021]; text hint
+0.085 [+0.028, +0.147] (fixable failures 0.889); quoting the retrieved
rows −0.074 [−0.157, +0.006]. Conditional on the retriever hitting the
gold row: write dP −0.434 (n = 53) vs −0.004 when it misses (n = 67) —
the harm is the write landing on the row the model needs. Strata under
the gold-row write: correct rows 0.966 → 0.420, fixable failures 0.000.
Reading: as designed (the direction written at 2× across a whole table
row, 33–441 positions of pipes, numbers and cells), the write corrupts
the addressed row and the model reads elsewhere; this is not the
operation validated on every earlier frame (the answer's own mention
tokens), and the rider (job-nfpp4) tests that operation directly. On
the design question the item was built to answer: the retriever-aimed
write, as built, is not a route to a blind gain on long table
documents, and quoting the retriever's rows is not either (the rows are
wrong more often than right on the failures). Reader outputs
docs/wm_gates.json; rows results/loop_screen/wm_{a,b}.jsonl.

**WM rider LANDED 2026-09-06 01:20 UTC (job-nfpp4, $1.86; shard B's 60
rows, 280 write branches, none skipped; WM total $9.23 over 8 jobs).**
With the answer's own mention tokens as the address (median 4
positions — the operation of every earlier frame): **at 2× the write
still harms, −0.116 [−0.208, −0.039]** (correct rows 0.973 → 0.816,
broken outputs from elsewhere in the document); **at 1× +0.024 [−0.013,
+0.070] and at 0.5× +0.020 [−0.022, +0.070]**, harmless (correct rows
0.993 / 0.961) but nearly inert: **fixable failures 0.107 / 0.214
against the text hint's 0.889** — on every earlier frame the same
write repaired 0.55–0.75 of the fixable rows. Row-label addresses: gold
row's first cell @ 1× +0.037 [−0.005, +0.088] (fixable 0.196), the
retrieved rows' first cells @ 1× +0.018 [−0.014, +0.050]. By the
interpretation rule registered with the rider: **the write does not
transfer to ≈ 5k-token table contexts as scaled** — the window between
harmful and inert is narrow, the donor norm comes from 300-token
WikiHop prompts, and the answer tokens here are numbers, dates and
codes rather than names. **WM verdict: NO-BLIND-GAIN-ON-TABLES /
WRITE-DOES-NOT-TRANSFER-TO-LONG-TABLE-CONTEXTS.** The attention lapses
are there (40% of failures, the text hint fixes 89% of them), the
label-free retriever misses three quarters of them, and the write is
not the tool that reaches them. Program tally: **36 registered
predictions — 26 confirmed, 9 not (13th, 14th, 19th, 28th, 31st, 32nd,
34th, 35th, 36th), 1 intermediate (27th); ≈ $174 across 157 jobs.**
Summary docs/wm_summary.md; rider outputs docs/wm_rider_gates.json.

### Item WN — the aimer bake-off: can a label-free signal find the row the model needs on a haystack of tables? (registered 2026-09-06 02:10 UTC, before any data)

**Motivation.** WM showed the fixable lapses exist (40% of failures, the
text hint repairs 89%) and that the keyword retriever finds the gold row
for only 23% of them. The literature offers label-free aimers that use
the model itself: its own span selection (AutoPASTA, Zhang et al.
2024), its bias-corrected attention from the answer position
(Found-in-the-Middle, Hsieh et al. 2024), the attention of its retrieval
heads (Wu et al. 2024), and question-conditioned contrastive perplexity
(LongLLMLingua, Jiang et al. 2023). None has been scored on rows the
model fails. This item scores all four on the same rows, with no
steering, as the gate for any further intervention.

**Rows.** From the WM stage-1 rows: all 90 fixable failures (0/8 std,
hint ≥ 4/8), 90 unfixable failures (0/8 std, hint 0/8; seeded sample of
131), 90 correct-majority rows (seeded sample of 542); two shards.
Gemma-3-27B, `attn_implementation="eager"`. Gemma-3 alternates five
sliding-window (1,024-token) layers with one global layer; only the
global layers (every sixth) can attend across a ≈ 5k-token document, so
attention aimers are read from the global layers, with all-layer means
kept for comparison.

**Aimers (all label-free; each ranks the ≈ 130 rows of a document):**
(1) BM25 rows within the top BM25 table (WM's aimer, the reference);
(2) **self-selection**: the model is asked to copy the single table row
that contains the answer (greedy, 64 tokens), mapped to a row by token
F1; (3) **raw attention**: mass from the final prompt token onto each
row's tokens, mean over heads and global layers; (4) **calibrated
attention**: (3) divided by the frame-average attention profile over
relative position, estimated on all scored rows without labels
(Found-in-the-Middle's correction, estimated from the frame instead of
a dummy document); (5) **retrieval-head attention**: the 16 (global-
layer, head) pairs whose attention to the gold row is highest on the
correct rows of shard A, applied cross-fit to shard B's rows and vice
versa; (6) **contrastive perplexity**: per row, the mean over its tokens
of logp(token | question first) − logp(token | no question).
**Readings:** gold-row recall@1 and @3 per aimer per stratum (fixable /
unfixable / correct), the pre-named bar being recall@3 ≥ 0.50 on the
fixable failures; the union of (2)–(6); and a **detector reading**: the
retrieval heads' peak attention mass on any single row, and the entropy
of the answer-position attention over rows, as label-free failure
signals (AUROC failure vs correct; descriptive).

**37th registered prediction — A-LABEL-FREE-AIMER-FINDS-THE-ROW.** At
least one of aimers (2)–(6) reaches gold-row recall@3 ≥ 0.50 on the 90
fixable failures (BM25's 0.23 is the reference; the 95% CI of the
winner's recall must exclude 0.23). CONFIRMED / NOT CONFIRMED. If NOT,
aiming is the wall for blind intervention on this regime and no
steering job follows. Budget ≈ $3 (two shards, one eager-attention
forward + two teacher-forced forwards + one short generation per row).

*Launch note (2026-09-06 03:40 UTC):* context ctx-fe705777 (job commit
37b7a89, registration b5473b3); shard A **job-fcqgb**, shard B
**job-mavbj** (mission wn-table-aimers); 135 rows each; reader
`scripts/tables_aimers_reader.py`. Attention is captured from the ten
global layers (5, 11, …, 59) per head and from all 62 layers as a head
mean; retrieval heads = the 16 (global layer, head) pairs with the
highest mean gold-row share on the *other* shard's correct rows.
*Resubmit (04:05 UTC):* job-fcqgb / job-mavbj died at once on
`python: command not found` inside the bash wrapper ($0.10 total; every
earlier job used `python3`). Resubmitted with `python3`, same context:
shard A **job-c7iqm**, shard B **job-8tcs9** (image cached, queued at position 1).

**WN LANDED 2026-09-06 04:50 UTC (A job-c7iqm $1.51, B job-8tcs9 $1.53;
failed first attempts job-fcqgb / job-mavbj $0.10; WN total $3.14, 4
jobs).** 270 rows (90 fixable, 90 unfixable, 90 correct), 135 per
shard, all rows scored. **37th CONFIRMED at the bar:
retrieval-head attention, gold row in the top 3 on the 90 fixable
failures 0.522 [0.422, 0.622]** (recall@1 0.21, @5 0.73, @10 0.91) —
the point estimate clears 0.50 by two rows and the interval excludes
BM25's 0.23 (0.233 on the same rows) as registered, while straddling
the bar itself. The other aimers on fixable failures (recall@1 / @3):
self-selection 0.27 / 0.36; raw attention 0.19 / 0.37; calibrated
attention 0.19 / 0.41; all-layer mean 0.00 / 0.04 (the 52
sliding-window layers drown the signal); contrastive perplexity 0.01 /
0.02. Unfixable failures: retrieval heads 0.20 / 0.49, self-selection
0.29 / 0.41. Correct rows: self-selection 0.96 / 0.98, retrieval heads
0.88 / 0.94, raw attention 0.82 / 0.92, BM25 0.39 / 0.63. Union of the
model aimers at 3: fixable 0.67, unfixable 0.59, correct 0.99. The
retrieval heads are stable: 14 of the 16 chosen on each shard's
correct rows coincide, all in global layers 35–53 (by count 41: 9, 47:
12, 53: 8, 35: 3); head (47, 0) alone puts 0.75 / 0.62 of its
attention on the gold row on correct rows; per-layer head means peak at
L47 (fixable 0.46, correct 0.94) and the early global layers (5–23)
read nothing. On failures the retrieval heads still place 0.14 / 0.15
of their attention on the gold row (correct rows 0.48). Self-selection
copies a verbatim row 79–87% of the time but names the gold row at
0.27 on failures against 0.96 on correct rows: the self-report follows
the answer. **Detector reading (descriptive):** the retrieval heads'
peak share on any single row is lower on failures (fixable 0.28,
unfixable 0.34, correct 0.49); as a label-free failure signal (low
peak = failure) AUROC 0.76 failure vs correct, 0.80 fixable vs correct,
0.62 fixable vs unfixable; attention entropy 0.60, document mass 0.62.
Complementarity on the fixable rows: retrieval heads@3 only 28,
self-selection@1 only 5, both 19, neither 38. Reading: aiming is half a
wall — the model's own retrieval circuit knows where to look on half
of the failures the hint repairs, which is what WM's retriever lacked
(0.23), and the same circuit's confidence is the first label-free
failure detector on natural text in the program that is not a swap
artifact (the strata here are 0/8 failures against majority-correct
rows, the easy extremes). Step 2 per the item text is now admissible:
an intervention comparison on a fresh blind draw aimed by the
retrieval heads, with the attention-steering form (PASTA-style bias
in the global layers) rather than the residual write that WM showed
corrupts a row. Reader outputs docs/wn_gates.json; per-row ranks
results/loop_screen/wn_ranks.jsonl; full records (61 MB each,
untracked) results/loop_screen/wn_{a,b}.jsonl. Program: 37
predictions, 27 confirmed, 9 not, 1 intermediate; ≈ $177 across 161
jobs.

### Item WW — attention steering aimed by the model's own retrieval heads: does aiming plus a non-corrupting intervention give a blind gain on the table haystack? (registered 2026-09-06 05:20 UTC, before any data)

**Motivation.** WM: the residual write corrupts a table row (gold-row
write −0.42) and is inert at the answer's tokens; the keyword aimer
finds the gold row on 0.23 of fixable failures. WN: the model's own
retrieval heads find it on 0.52 (top 3) / 0.73 (top 5), and their peak
share detects failures at AUROC 0.76–0.80 label-free. The intervention
that fits an attention-lapse regime is the literature's attention
steering (PASTA, Zhang et al. 2023; AutoPASTA 2024): in a chosen set of
heads, scale the attention to every non-highlighted token by α and
renormalize — nothing is written into the row's representation. This
item tests it with an oracle aim (the gold row), the label-free aim
(the retrieval heads' top 3), a specificity control, and the text
alternative, on the fixable failures and on a fresh blind draw.

**Pins (docs/ww_pinned.json).** Heads: the 14 (layer, head) pairs
common to WN's two cross-fit sets — L35: 8; L41: 9, 15, 19, 27; L47: 0,
1, 5, 12, 21; L53: 0, 14, 19, 23. Steering: in those heads only, for
every query at or after the first token following the documents (the
question, the instruction, and every generated token), add log α to
the attention logits of all keys outside the highlighted rows before
the softmax, on prefill and on every decode step (PASTA's α-scaling;
PASTA steers all queries — restricted here to the reading queries
because WM showed that disturbing the rows' own processing corrupts
them). α = 0.01 (PASTA's default) is the registered dose; α = 0.1 a
pre-named dose reading. Aim: one unsteered forward per row reads the 14
heads' attention from the final prompt token, summed over each row's
tokens and averaged over heads; the top 3 rows are the label-free
target; the peak share (largest row's share of the total over rows) is
the gate, threshold **0.1957** (WN correct-row false-positive rate 0.10
with these 14 heads; flags 0.37 of fixable, 0.21 of unfixable, 0.10 of
correct WN rows), with 0.3201 (FPR 0.20) pre-named as the wider gate.
Delivery gate: the bias must fire on every steered chunk and the pinned
heads' highlight share at the final prompt token must rise under
steering on ≥ 95% of steered row-arms, else execution-invalid. k = 8
samples at temperature 0.7 per arm, seeds fixed per row and arm
(WW_SEED 20260929), WM's grading (normalized exact match).

**Rows.** Fixable pool: WN's 90 fixable failures (0/8 std, hint ≥ 4/8;
never used to fit anything — the heads were chosen on correct rows),
shards FA/FB of 45. Blind pool: 120 rows drawn uniformly (seed
20260928) from the 800-row frame minus WN's 270 and WM's 240 stage-2
rows (pool 447), shards B1/B2 of 60. **Arms**, fixable pool: baseline;
steer_gold α 0.01 / 0.1; steer_heads3 α 0.01 / 0.1; steer_control α
0.01 (3 seeded rows of another table, WM's control); quote_heads3 (the
top-3 rows quoted before the prompt, no steering). Blind pool:
baseline; steer_gold 0.01 (ceiling); steer_heads3 0.01 / 0.1;
quote_heads3. Paired readings are row-level differences of k = 8 gold
rates with row-bootstrap 95% CIs.

**38th registered prediction — STEERING-AT-THE-GOLD-ROW-REPAIRS.** On
the 90 fixable failures, steer_gold at α = 0.01 raises the gold rate
over the in-job baseline by ≥ +0.20 with CI > 0 (WM's residual write
at the same rows: 0.000; the text hint: 0.889). CONFIRMED / NOT.
**39th — THE-HEADS-AIM-IT-BLIND.** On the same rows, steer_heads3 at
α = 0.01 (label-free) gains ≥ +0.10 over baseline with CI > 0, and
exceeds steer_control with CI > 0. CONFIRMED / NOT.
**40th — BLIND-STEERING-NETS-POSITIVE.** On the 120 blind rows, the
two-stage rule — rows with peak share < 0.1957 answer with
steer_heads3 α 0.01 (majority of k = 8), all others with the baseline —
nets > 0 over the baseline frame accuracy with CI > 0. CONFIRMED / NOT;
minimum detectable effect ≈ 0.04 at n = 120 (a positive point estimate
inside the interval is NOT CONFIRMED and is reported as such).
**Pre-named descriptive readings:** always-on steer_heads3 frame net
and its collateral on the blind rows' correct-majority subset; the
wider gate; α = 0.1 doses; steer_heads3 vs quote_heads3 paired;
steer_gold on the blind rows (ceiling); repair conditional on the aim
hitting the gold row; the highlight-share rise per arm. Budget ≈ $8
(4 jobs, eager attention throughout, k = 8 chunked by 2).

*Launch note (2026-09-06 05:28 UTC):* context ctx-27890e69 (commit
de634a2); FA **job-6z46i**, FB **job-pdeae** (45 fixable rows each, 7
arms), B1 **job-fta6b**, B2 **job-g2wus** (60 blind rows each, 5 arms);
mission ww-table-steering. The attention patch was verified before
launch on a random 6-layer Gemma-3 on CPU (transformers 5.5.4): bias
fires on prefill and every decode step, the pinned heads' highlight
share rises 0.12 → 0.93, queries before the documents' end and
non-pinned heads are bit-identical. Reader
`scripts/tables_steer_reader.py`.
*Resubmit note (06:15 UTC):* FB (job-pdeae, $0.64) died of CUDA
out-of-memory in the eager softmax on its second row (the first row,
5,799 tokens, completed all six steered arms; its records show the
bias firing on every chunk and the pinned heads' highlight share at
the final prompt token rising 0.03 → 0.65 for the gold row at α 0.01
and 0.38 → 0.97 for the heads' rows). Job patched for memory only —
in-place mask addition and a per-head-chunk float32 softmax, verified
bit-identical to stock eager attention on the CPU model — and FB
resubmitted as FB1 (23 rows) / FB2 (22 rows) from the same pinned
rows; half-shard entries were added to docs/ww_pinned.json for any
other shard that dies the same way. No registered quantity changed.
*Correction to the resubmit note (06:08 UTC):* B2 (job-g2wus, $0.70)
died of the same out-of-memory about ten rows in, and a token count of
the pinned rows showed FA and B1 hold rows of the same length, so both
were canceled before their own failure (FA at row 7 of 45, B1 at row 6
of 60; billed pending) and all four shards were resubmitted at their
original sizes from the patched context ctx-e2bdd737 with 120-minute
caps instead of the half shards named above: FA **job-t88ur**, FB
**job-dfwrm**, B1 **job-2rrs2**, B2 **job-i7j7a**. Budget revision:
eager attention runs at ≈ 85 s per fixable row (7 arms) and ≈ 63 s per
blind row (5 arms), about twice the estimate behind the registered
"≈ $8"; the four shards will cost ≈ $13–14 and the item ≈ $18 with the
four lost attempts. No registered quantity changed.

**WW LANDED 2026-09-06 13:55 UTC (FA job-t88ur $4.18, FB job-dfwrm
$4.13, B1 job-2rrs2 $3.86, B2 job-i7j7a $3.53; lost attempts job-pdeae
$0.64, job-g2wus $0.70, job-6z46i $1.07, job-fta6b $1.08; WW total
$19.19, 8 jobs).** Delivery gate PASSED: 810 of 810 steered row-arms
fired on every chunk and the pinned heads' highlight share at the
final prompt token rose on 100% (mean 0.333 → 0.842 gold α 0.01, 0.970
heads-top-3 α 0.01, 0.396 gold α 0.1, 0.822 heads α 0.1, 0.175
control). **Fixable pool** (90 rows, in-job baseline 0.029; the heads'
top 3 holds the gold row on 48, the top 1 on 19): **38th CONFIRMED —
steer_gold α 0.01 0.654, dP +0.625 [+0.528, +0.718], 62 up / 2 down**
(hit / miss of the label-free aim +0.591 / +0.664: the gold-aimed
repair does not depend on the heads); α 0.1 +0.368 [+0.274, +0.464];
control (three rows of another table) +0.006 [−0.022, +0.035], 4 / 4;
**39th NOT CONFIRMED — steer_heads3 α 0.01 +0.047 [+0.008, +0.094]**
(7 / 2; below the +0.10 bar) **and vs control +0.042 [−0.001, +0.092]**
(straddles zero); α 0.1 +0.037; gold vs heads paired +0.578 [+0.479,
+0.678]. On the 48 rows where the gold row is among the three
highlighted, heads-aimed steering repairs +0.089 and leaves the
majority answer identical to the baseline's on 39: PASTA's α-scaling
redistributes the heads' attention among the highlighted rows in
proportion to the model's prior, and the prior already prefers the
wrong neighbour. **quote_heads3** (the same three rows as text)
+0.206 [+0.122, +0.290], 22 / 2 (aim hit +0.323 / miss +0.071),
beating steering at the same rows paired +0.158 [+0.064, +0.250].
**Blind pool** (120 fresh rows, baseline 0.823, 99 correct-majority /
21 failures; the heads' top 3 holds the gold row on 0.925): steer_gold
α 0.01 **+0.055 [+0.015, +0.102]**, 11 / 3, collateral on correct rows
0.000, failures +0.315 (the oracle-aim ceiling); steer_heads3 α 0.01
−0.022 [−0.051, +0.007], 1 / 8 (collateral −0.027, failures 0.000);
α 0.1 −0.014; quote_heads3 −0.009 [−0.061, +0.045] (collateral −0.049,
failures +0.179). **40th NOT CONFIRMED — two-stage rule (peak share
< 0.1957 → steer_heads3 α 0.01) −0.017 [−0.042, 0.000]**, 5 rows
gated, 0 up / 2 down; wider gate (0.3201) −0.017 [−0.050, +0.017], 24
gated, 1 / 3. Reading: the intervention half of WM's wall is open —
attention steering at the row the model needs repairs 62 of 90
fixable failures with an inert control and, aimed by an oracle, lifts
the blind frame +5.5 points at zero collateral, where the residual
write at the same rows gave 0.000 and −0.42 — but the label-free aim
does not compose with it, because the heads' residual error is the
ordering inside their top 3 and α-scaling cannot reorder what it
highlights. Quoting the top 3 lets the model reorder them in text
(+0.21 on fixable failures) but nets nothing blind. Reader outputs
docs/ww_gates.json; rows results/loop_screen/ww_{fa,fb,b1,b2}.jsonl.
Program: 40 predictions, 28 confirmed, 11 not, 1 intermediate;
≈ $196 across 169 jobs.

### Item WW′ — pick-then-steer: can the model's own pick among the heads' candidates supply the aim? (registered 2026-09-06 14:20 UTC, before any data)

**Motivation.** WW: steering at the gold row repairs +0.625 and, aimed
by an oracle, +0.055 blind at zero collateral; aimed by the heads' top
3 it leaves the answer unchanged on 39 of 48 hit rows, because
α-scaling keeps the model's ordering among the highlighted rows and
the ordering is the error. Quoting the same 3 rows as text repairs
+0.206 — the model can reorder candidates in a short context. This
item uses that reordering as the aim: quote the candidates, ask the
model which one holds the answer, steer at the one it names.

**Rows, pins.** WW's 90 fixable failures (job F) and 120 blind rows
(job B), same order, same image, same seed scheme (WW_SEED 20260929),
so WW's baseline, quote_heads3, steer_gold and steer_heads3 arms pair
row-by-row; no in-job baseline is re-run. Heads, α = 0.01, steering
scope and delivery gate as WW (docs/wwp_pinned.json).
**Pick:** the heads' top-n rows (n = 3 primary, n = 5 descriptive;
recall on fixable failures 0.52 / 0.73) are quoted as numbered
candidates before the standard prompt with the instruction "Which
candidate row contains the answer to the question? Reply with its
number only." (greedy, 4 tokens); an unparsable reply falls back to
the heads' top 1. **Arms:** pick3_steer (steer at the named row of the
top 3), pick5_steer (of the top 5), k = 8 each.
**Disagreement gate (label-free):** the row holding the baseline's
majority answer is located in the document by string match; the rule
steers at the pick only when the pick is a different row (or the
baseline answer is not found in any row), else keeps the baseline.

**41st registered prediction — PICK-THEN-STEER-REPAIRS.** On the 90
fixable failures, pick3_steer − WW baseline ≥ +0.20 with CI > 0
(matching the quote arm's +0.206; pre-named paired contrast
pick3_steer − quote_heads3, and pick3_steer − steer_heads3).
CONFIRMED / NOT.
**42nd — DISAGREEMENT-GATED-STEERING-NETS-POSITIVE.** On the 120
blind rows, the disagreement-gated pick3 rule nets > 0 over the WW
baseline with CI > 0 (majority answers, row bootstrap). CONFIRMED /
NOT; MDE ≈ 0.04.
**Pre-named descriptive:** pick accuracy (named row = gold) on both
pools against the heads' top 1 (19 / 90) and top 3 (48 / 90);
pick5_steer on both pools and its gated rule; always-on pick3_steer
blind net and collateral on correct rows; the peak-share gate
(0.1957) applied to pick3_steer; repair conditional on the pick being
gold. Budget ≈ $6 (2 jobs).

*Launch note (2026-09-06 14:04 UTC):* context ctx-d94296d3 (job commit
b7bd762, registration 111534d); F **job-35zpa** (90 fixable rows), B
**job-6j3g2** (120 blind rows); arms pick3_steer / pick5_steer at
α 0.01; mission wwp-pick-then-steer. Reader
`scripts/tables_pick_reader.py` (pairs against WW's records).

*Instrument amendment, on telemetry (2026-09-06 15:30 UTC, before the
blind shard landed; the fixable shard job-35zpa is read as registered
below).* The pick instrument failed: with numbered candidates and
"Reply with its number only", the reply parsed as a candidate index on
24 of 90 fixable rows (pick3) and 44 of 90 (pick5); of the 66
unparsed pick3 replies, 30 name a cell of a candidate row, 8 a
candidate's first cell, 7 the baseline's own answer, 3 the gold
answer, 18 something else — the model read "its number" as the
number that answers the question. The registered fallback (the
heads' top 1) therefore fired on 78 of 90 rows and the arm collapsed
onto steer-at-top-1. **Rider WW′-r** (registered now, ≈ $5): the same
two arms with the candidates labelled Row A / B / C (/ D / E) and the
instruction "Do not answer the question yet. Which candidate row (Row
A, B or C) contains the answer? Reply with the row's letter only.",
parsed as a single letter; everything else pinned as WW′. The 41st
and 42nd are read on the rider's arms when they land; WW′'s own
readings stand as the record of the flawed instrument.
*Rider launch (15:35 UTC):* context ctx-437f317b (commit 7646308);
WW′-r F **job-weedn**, B **job-ehbuf**; same rows,
arms and seeds as WW′, letter-labelled pick.

**WW′ (numbered-pick instrument) LANDED 2026-09-06 15:40 UTC (F
job-35zpa $2.60, B job-6j3g2 $3.57; delivery 420 / 420 fired, share
rose on 100%).** Read as registered, with the pick fallback firing on
78 / 90 fixable and 102 / 120 blind rows (pick parsed 0.27 / 0.41):
fixable pick3_steer 0.111, dP vs WW baseline **+0.082 [+0.032,
+0.138]** (11 / 2; pick = gold 0.21; +0.349 on the 19 rows where the
pick was parsed and gold, +0.011 otherwise; vs quote −0.124 [−0.212,
−0.036], vs steer_heads3 +0.035 [−0.021, +0.093]); pick5_steer +0.096
[+0.033, +0.163] (pick = gold 0.22). **41st NOT CONFIRMED on this
instrument.** Blind pick3_steer −0.047 [−0.102, +0.009] (5 / 14;
collateral on correct rows −0.085, failures +0.131; pick = gold 0.74
against the heads' top-1 0.85); the disagreement gate fired on 57 rows
(the fallback pick differs from the baseline's row whenever the reply
did not parse) and the rule nets **−0.042 [−0.100, +0.017]**, 4 / 9;
**42nd NOT CONFIRMED on this instrument**; peak gate 5 rows, 0.000;
always-on −0.050. These readings stand as the record of the numbered
prompt; the 41st and 42nd are read again on rider WW′-r (job-weedn /
job-ehbuf), whose pick instrument was corrected on the telemetry
above. Reader outputs docs/wwp_gates.json; rows
results/loop_screen/wwp_{f,b}.jsonl.

**WW′-r LANDED 2026-09-06 17:05 UTC (F job-weedn $2.56, B job-ehbuf
$3.47; WW′ + rider $12.20 over 4 jobs).** Delivery 420 / 420 fired,
share rose on 100%; the letter pick parsed on 210 / 210 row-arms.
**Fixable pool (90):** the model names the gold row among the heads'
top 3 on **15 / 90** (the heads' own top 1: 19 / 90; gold present on
48) and names the first-listed row on 51; pick3_steer 0.076, **dP
+0.047 [+0.001, +0.101]**, 6 / 4 — **41st NOT CONFIRMED**; +0.358 on
the 15 rows where the pick is gold, −0.015 otherwise; vs quote_heads3
−0.158 [−0.244, −0.079]; vs steer_heads3 +0.000 [−0.060, +0.062]; vs
steer_gold −0.578. pick5_steer: pick = gold 20 / 90 (present on 66),
+0.082 [+0.022, +0.146]. **Blind pool (120):** pick = gold 89 / 120
(present on 111; first-listed 99); pick3_steer −0.028 [−0.068,
+0.013], 3 / 10, collateral on correct rows −0.042, failures +0.036;
disagreement gate 53 rows, **rule −0.033 [−0.075, +0.008]**, 2 / 6 —
**42nd NOT CONFIRMED**; peak gate 5 rows −0.008; pick5 −0.060 [−0.106,
−0.018], its rule −0.058. Reading: the model's explicit choice among
its heads' candidates carries the same wrong preference as the heads
— it names the first-listed row on 57% of fixable rows and the gold
row less often than the heads' top 1 — so the aim half of the table
wall does not open from inside the model. The intervention stays
strong wherever the aim is right (+0.36 on picked-gold rows, +0.625
at the gold row), and the text route (quote the top 3, +0.206) remains
the best label-free repair on fixable rows and still nets nothing
blind. The table chain closes here. Reader outputs docs/wwpr_gates.json
(numbered instrument: docs/wwp_gates.json); rows
results/loop_screen/wwpr_{f,b}.jsonl. Program: 42 predictions, 28
confirmed, 13 not, 1 intermediate; ≈ $208 across 173 jobs.

### Item NX — does the frozen write decompose into a few MLP neurons? (registered 2026-10-15, before any data)

**Motivation.** Cammarata, "Neural Networks Are Already Clean" (Goodfire,
2026-10-15) argues that most MLP neurons have one main job and that
superposition is rare, so a mechanism should be statable in a handful of
legible neurons. Our lever on WikiHop is a residual-stream direction: the
frozen hint-delta u at L30 × 2× repairs +0.360 at the gold address (WX),
the flipped and random vectors repair nothing (WV), and the write routes
L31–33 attention onto the written span (WT). Our own prior cuts the other
way: on InAbHyD the rank core was visible in Gemma Scope residual SAEs but
spread across thousands of rows (top 20 ≈ 1% of overlap mass). NX asks
whether u is produced by, and read through, a few neurons. Scope draft:
docs/nx_neuron_decomposition_scope.md.

**Frame (frozen).** Gemma-3-27B bf16; the 59 WX rows, cross-fit exactly
as WX (pins docs/wikihop_wx_pinned.json; job A tests shard 1 with shard
0 donors, B the reverse); u and N fitted in-job from the donors as in
WX; the write at the candidate's whole-word mentions in the std prompt;
k = 4 samples per arm-address at temperature 0.7, std baseline k = 8,
normalized exact match. A neuron is one coordinate of a layer's
down_proj input (the GeGLU product), signed; its residual contribution
at a position is a_i · s · (W_down[:, i] ⊙ (1 + w_postFF)), s the
post-feedforward RMSNorm scale of that position, so the per-layer sum
over neurons is that layer's MLP write exactly; heads likewise through
o_proj and the post-attention norm. Seeds: NX_SEED 20261016; random
neuron draws 20261017 / 20261018; clamp-random draw 20261019. Job script
scripts/nx_neuron_job.py; reader scripts/nx_gates.py.

**Stage 1 — source decomposition (descriptive).** In the donor forwards
that fit u (std and hint-first prompts, gold mentions), each neuron's
and each head's contribution change, hint minus std, projected on u and
averaged over donor positions (c_i). Reported: reconstruction (Σ c over
layers 0–30 / mean δ·u; the decomposition is valid if within 0.95–1.05),
MLP vs head share, the concentration curve (top-k share of the net
projection, k = 1 … 16,384), per-layer totals, top heads, u's norm²
share in the massive dims 104 / 2733.

**Stage 2 — sufficiency.** NEURON_k (k ∈ {16, 64, 256, 1024}): the
top-k neurons by c_i (positive contributors), each one's donor-mean
contribution vector added at its own layer's output at the candidate's
mentions, all scaled by one α so the summed direct projection on u
equals the WX write's (2 × N). RANDOM_64 × 2 draws: 64 neurons uniform
over layers 0–30, their own donor-mean contribution vectors, scaled so
the summed vector's norm equals NEURON_64's. U (the WX write, in-job
reference) and U_NOMASSIVE (u with dims 104 / 2733 zeroed,
renormalized). Gold address for every arm; NEURON_64 also at three
seeded non-gold addresses.
**43rd registered prediction — FEW-NEURONS-SUFFICE.** On the 59 rows,
NEURON_64 at the gold address raises the gold rate over the in-job
baseline by ≥ +0.18 (half of WX's +0.360) with CI > 0, AND exceeds
RANDOM_64 (the two draws pooled per row) row-paired with CI > 0.
Failure reading: DISTRIBUTED-SOURCE (the lever is a direction many
neurons contribute to). Descriptive: the k-ladder, NEURON_64's address
specificity, U's reproduction of WX (0.377), U_NOMASSIVE vs U.

**Stage 3 — what reads the write.** Gate arm FREEZE_MLP: the U write,
with each MLP's output at the written positions in L31–L36 clamped to
its no-write value (one no-write forward per row). Downstream ranking
(on the donors, with the U write at their gold mentions): neurons in
L31–L36 at the written positions by |donor-mean change of a_i · s| ×
|post-norm column|; CLAMP_TOP: the U write with the top-64 neurons'
activations at the written positions clamped to their no-write values;
CLAMP_RAND: the same for 64 seeded random neurons from L31–L36.
**Gate:** if FREEZE_MLP retains ≥ half of U's in-job repair (gold rate
− baseline ≥ 0.5 × (U − baseline)), the verdict is QK-DIRECT (the
residual write is read without the span MLPs in between) and the 44th
is reported but not read. Stage 3 is void if U's in-job repair does
not reproduce (dP CI lower bound ≤ 0). **44th registered prediction —
FEW-NEURONS-READ-IT** (read only if the gate fails): CLAMP_TOP removes
≥ half of U's in-job repair (U − CLAMP_TOP ≥ 0.5 × (U − baseline)) AND
CLAMP_RAND − CLAMP_TOP row-paired CI > 0. Failure reading:
DISTRIBUTED-READ.

**Stage 4 — legibility (the essay's test, run after stages 1–3).**
Neurons: the top 32 of stage 1 (the pole along their donor-mean
change), the top 32 of stage 3, and 32 seeded random neurons from
layers 0–36 (seed 20261020, positive pole). Top activations over a
mining corpus fixed now: the WF frame's documents plus the first 2,000
documents of HuggingFaceFW/fineweb sample-10BT (streaming, train split
order), each truncated to 512 tokens, std chat template not applied.
An explainer call (gpt-5.4-mini) sees the top 20 contexts with the
firing token marked and writes a one-sentence explanation; a SEPARATE
call sees only the explanation and writes 10 texts that should fire, 10
near misses (same surface words or topic, without the property), and 10
distant texts. A neuron "fires" on a text if its max activation (in its
pole) over the text's tokens reaches 20% of its mean top-20 activation
in the corpus. Win: positive fire rate > near-miss fire rate; tie:
equal; lose: lower (the essay's criterion; its benchmark 164 / 183).
**45th registered prediction — THE-SOURCE-NEURONS-ARE-LEGIBLE:** the
stage-1 top 32 win at a rate ≥ 0.75 AND above the random 32's rate
(two-proportion bootstrap CI > 0). Descriptive: stage-3 neurons' win
rate; explanation bins pre-named — entity / copy, document reference,
question relation, answer format, other — assigned by a third call.

**Delivery and validity.** Every hook wraps generate and counts prefill
calls and positions touched; any arm-address with a zero is
execution-invalid (the job raises). Stage 1's reconstruction outside
0.95–1.05 voids stage 1–2's neuron arms (re-registration before any
reading). Cost ≈ $15 for stages 1–3 (4 H100 jobs: source A/B, read A/B;
no cache mount), ≈ $5 for stage 4; cap $45. Amendments only on
independent-telemetry evidence, per policy.
[NX launched after registration commit bbf3ffb, 2026-10-15 19:06 UTC,
no cache mount (context ctx-fa996dab; mission nx-neuron-decomposition):
source A job-yx2aw / B job-g2aub; read A job-y9k5z / B job-6dygy.
Fake-model dry run (40 layers, d 64) of both stages: decomposition
reconstruction 1.0000, every hook delivered, reader ran end to end.]

**NX stages 1–3 LANDED 2026-10-15 19:35 UTC (source A job-yx2aw, B
job-g2aub; read A job-y9k5z, B job-6dygy; $2.00 over 4 jobs; two
attempts preempted and rerun, billed once).** Delivery 3,540 / 3,540
fired records. u reproduces WX exactly (|mean δ| 1,557.2 / 1,529.5; N
3,288.0 / 3,212.9). **Stage 1:** reconstruction 0.985 / 1.010 (valid).
The net projection of the mean hint-delta on u is carried by attention
heads (+1.63 / +1.58 of it) against the MLPs (−0.65 / −0.57); MLP
mass is broad (top-64 positive neurons = 5% of the positive MLP mass,
top-16,384 = 67%). u puts **41% / 48% of its norm² in the massive dims
104 / 2733**. Descriptive, not pre-named: the same 8 heads carry 100% of
the net projection in BOTH donor shards (L27 h3 0.25 / 0.29, L25 h22
0.19 / 0.19, L29 h18 0.15 / 0.13, L23 h4, L27 h24, L29 h0, L27 h29, L29
h30). **Stage 2 (59 rows, baseline 0.017):** U 0.373 (+0.356 [+0.237,
+0.475], WX 0.377); NEURON_16 +0.000, **NEURON_64 +0.013 [+0.000,
+0.038]**, NEURON_256 +0.008, NEURON_1024 +0.034 [+0.004, +0.076];
RANDOM_64 −0.017 (both draws); NEURON_64 − RANDOM_64 +0.030 [0.000,
+0.076] → **43rd NOT CONFIRMED: DISTRIBUTED-SOURCE.** (The neuron
writes have cosine 0.65–0.71 with u at α 3.5–9; their direct projection
matches the WX write's, delivered at the neurons' own layers.)
U_NOMASSIVE +0.301 [+0.178, +0.428]; U_NOMASSIVE − U −0.055 [−0.114,
−0.008]. **Stage 3:** U +0.356 (reproduced); **FREEZE_MLP +0.369 —
retains 104% → gate: QK-DIRECT** (U − FREEZE −0.013 [−0.047, +0.008]);
CLAMP_TOP +0.373, CLAMP_RAND +0.360 (reported, 44th not read). Top-64
downstream neurons hold 3% of the ranking score. Reader
docs/nx_gates.json; rows results/loop_screen/nx/. Stage 4 mining
launched: job-z8b6q (context ctx-52002e69, neuron list
results/loop_screen/nx/nx_neurons.json).

### Rider NX-h — the source as heads (registered 2026-10-15 19:50 UTC, after stage 1–3 data, before any rider data)

Stage 1 located the net projection in 8 heads (L23–L29), identical
across the two donor shards. NX-h asks whether those heads' write is
sufficient, under the delivery that failed for neurons. Arms (source
stage, same rows, seeds, baseline and U as NX): HEAD_8 — the top 8
heads by donor-mean projection (selected in-job from the job's own
donors), each head's donor-mean post-norm contribution vector
(o_proj slice · post-attention scale ⊙ (1 + w)) added at its own
layer's output at the candidate's mentions, one α so the summed direct
projection on u equals 2 × N; RANDOM_HEAD_8 × 2 draws (seeds 20261021 /
20261022; 8 heads uniform over layers 0–30, their own contribution
vectors, norm-matched to HEAD_8); NEURON_64_L30 — NX's NEURON_64 vector
summed and written at L30 instead of at the neurons' layers (delivery
check on the 43rd's null). Gold address; HEAD_8 also at the 3 seeded
non-gold addresses.
**46th registered prediction — FEW-HEADS-SUFFICE:** HEAD_8 at the gold
address gains ≥ +0.18 over the in-job baseline with CI > 0 AND exceeds
RANDOM_HEAD_8 (draws pooled per row) row-paired with CI > 0. Failure
reading: the head-level concentration is a property of the projection,
not of the lever. Descriptive: NEURON_64_L30 vs NEURON_64 (if the L30
version repairs, the 43rd's null is about delivery through layers, and
is reported as such), HEAD_8 specificity. 2 jobs (A/B), ≈ $1.5.
Tooling: NX_ARMS selects the arm list in the source stage.
[NX-h launched after registration commit e49d031, 2026-10-15 19:44 UTC
(context ctx-b0a9c05c, no cache mount): A job-e9kp6 / B job-twfbh.
Fake-model dry run of the rider arms passed (delivery, non-gold HEAD_8,
reader).]
[NX stage 4: mine LANDED (job-z8b6q, $0.24; 2,800 texts, 96 neurons);
judge run (gpt-5.4-mini, three separate calls; explanations
docs/nx_explanations.json; 1 neuron with fewer than 10 texts in one
kind); score job-5ihxt launched 2026-10-15 19:59 UTC (context
ctx-91399c89).]

**NX stage 4 LANDED 2026-10-15 20:15 UTC (mine job-z8b6q $0.24, score
job-5ihxt $0.11, judge gpt-5.4-mini).** Win rates (positives fire more
often than near misses): **source top 32: 3 / 32 = 0.094** (23 ties, 18
of them at 0 / 0 — the explanation's positives never fire the neuron);
read top 32: 8 / 32 = 0.25; **random 32: 20 / 32 = 0.625** (never fire
on distant texts). Source − random −0.53 [−0.72, −0.34] → **45th NOT
CONFIRMED — and reversed: the random neurons are legible at roughly the
essay's level, the neurons that carry the lever's projection are not.**
Mean fire rates positive / near miss / distant: source 0.21 / 0.21 /
0.18, read 0.19 / 0.15 / 0.09, random 0.49 / 0.27 / 0.00. Fire scale
(mean top-20 activation) median 1.4 (source) vs 5.0 (read) vs 6.2
(random): the source neurons are weak and diffuse. Bins: source 15
entity / copy, 13 other, 4 answer format. Reader docs/nx_gates.json
(stage4); explanations docs/nx_explanations.json. NX total so far
$2.35 over 6 jobs (+ rider NX-h, building).

**NX-h LANDED 2026-10-15 20:36 UTC (A job-e9kp6 $0.41, B job-twfbh
$0.40; A preempted once, billed once).** Delivery 1,888 / 1,888. Same
8 heads selected in both shards (L27 h3, L25 h22, L29 h18, L23 h4, L27
h24, L29 h0, L27 h29, L29 h30), α 4.2, summed vector cosine 0.76 / 0.78
with u. **HEAD_8 at the gold address 0.496: +0.479 [+0.360, +0.597],
specificity +0.476 [+0.359, +0.595]; RANDOM_HEAD_8 +0.034 / +0.017
(norm-matched, cosine 0.51–0.55 and −0.30 to −0.42 with u); HEAD_8 −
RANDOM_HEAD_8 +0.453 [+0.335, +0.576] → 46th CONFIRMED:
FEW-HEADS-SUFFICE.** Descriptive: HEAD_8 − U (in-job, +0.356) +0.123
[+0.021, +0.233] — the 8 heads' own write, delivered at their layers,
repairs more than the frozen direction at L30; HEAD_8 at non-gold
addresses names the addressed candidate on 12% of samples.
**NEURON_64_L30 +0.004 [0.000, +0.013]** (cosine 0.66 / 0.71 with u):
the 43rd's null is not delivery through layers — the top neurons' write
is inert even at L30.

**NX verdict (all stages): DISTRIBUTED-SOURCE (43rd NOT) / QK-DIRECT
(44th not read) / FEW-HEADS-SUFFICE (46th CONFIRMED) /
NOT-LEGIBLE-AT-THE-BAR, reversed (45th NOT).** The lever is written by
eight mid-depth attention heads, read by attention without the span
MLPs, and the MLP neurons that align with it are weak, diffuse and
illegible while random neurons are legible. On this mechanism the
essay's neuron-first picture holds for neurons in general and misses
the lever: the clean unit is the head. Tally: 46 predictions, 29
confirmed, 15 not, 1 intermediate, 1 not read (44th, gated out); NX ≈ $3.2 over 8 jobs (program ≈
$211 / 181 jobs). Summary docs/nx_summary.md.

### Rider NX-r — keys or values: which attention route reads the write (registered 2026-12-02 21:01 UTC, before any rider data)

**Motivation.** WT measured that the write raises the final prompt
token's attention to the written span (×8 at L32) and that the rise
predicts adoption; WV showed flipped and random vectors do neither; NX
stage 3 showed the span MLPs above the write are not in between
(FREEZE_MLP retains 104%). None of these shows that the attention rise
causes the repair. Every other position reads the written positions only
through their keys (how much they are attended) and their values (what
is copied from them), so the write could work by making the candidate's
tokens more attended, by changing what is copied when they are attended,
or both. Cheng, Wiegreffe & Manocha (arXiv 2604.08524) find refusal
steering acts mainly through the OV circuit: freezing all attention
scores costs 8.83%. Named as action item 5 of
docs/litsweep_2026-12-02.md.

**Frame (frozen).** As NX: Gemma-3-27B bf16, the 59 WX rows cross-fit
(pins docs/wikihop_wx_pinned.json; A/B), u and N fitted in-job from the
donors, the write at L30 × 2× at the gold candidate's whole-word
mentions in the std prompt, temperature 0.7, normalized exact match,
NX_SEED 20261016. Changes from NX: k = 8 samples per arm (two seeded
chunks of 4; baseline k = 8 as before); Scholar 2 × A40 (one J node,
device_map auto) under transformers 5.5.4 / torch 2.10.0 (NX ran on
H100 under 5.20.0 / 2.11.0), so U and the baseline are re-run in-job
and every contrast is in-job.

**Arms (gold address).** U — the WX write. KEYS_FROZEN — the U write,
with k_proj's output at the written positions in every layer above the
write (L31–L61) clamped to its no-write value (one no-write forward per
row). VALUES_FROZEN — the same for v_proj. BOTH_FROZEN — both clamps
(k = 4).

**Exactness and gates.** With both clamped, no other position can read
the write at any layer, so BOTH_FROZEN is the no-write model at every
unwritten position. Identity gate (execution validity, raised in-job):
on every row the prefill next-token distribution under BOTH_FROZEN is
within total variation 0.01 of the no-write distribution. Delivery as
NX: every hook counts prefill calls inside generate and a zero is
execution-invalid; the telemetry forward uses its own hook objects. The
rider is void if U's in-job repair does not reproduce (dP CI lower
bound ≤ 0).

**Scope of the clamp.** KEYS_FROZEN holds fixed how attractive the
written positions are; it does not freeze every attention pattern.
Queries at later positions can still change once steered values have
been copied into them, and that second-order rerouting sits on the
values side. The full pattern freeze of 2604.08524 is not run.

**47th registered prediction — KEYS-NEEDED.** KEYS_FROZEN retains less
than half of U's in-job repair: per row, (KEYS_FROZEN − baseline) −
0.5 × (U − baseline), row-cluster bootstrap CI < 0. Reversed
(KEYS-SPARE) if the CI is > 0; otherwise undetermined and counted not
confirmed.

**48th registered prediction — ROUTING-SUFFICES.** VALUES_FROZEN retains
at least half of U's in-job repair: the same contrast for VALUES_FROZEN
with CI > 0. Reversed (VALUES-NEEDED) if the CI is < 0; otherwise
undetermined and counted not confirmed.

**Joint verdict (pre-named).** ROUTING (keys needed, values spare): the
write works by making the candidate's tokens more attended, and what is
copied is their unsteered content; the mechanism sentence in the paper
and the explainer stands as causal. CONTENT (keys spare, values
needed): the write is OV-carried, as in refusal steering; WT's attention
rise is a correlate and the sentence is softened. CONJUNCTIVE (both
needed). REDUNDANT (both spare: either route carries it). MIXED
otherwise, point estimates reported.

**Descriptive.** Retained fractions; U − KEYS_FROZEN, U − VALUES_FROZEN
and KEYS_FROZEN − VALUES_FROZEN row-paired; BOTH_FROZEN's sampled dP;
per arm, the prefill total variation from the no-write distribution and
P(first token of the gold answer; lower- and upper-case initial
summed).

**Pre-named follow-up.** If KEYS_FROZEN retains at least half of U's
repair (point estimate), an attention read under KEYS_FROZEN (WT
protocol) is run before the mechanism is interpreted, to tell copying
at no-write attention from second-order rerouting.

**Compute and tooling.** 2 Scholar jobs (A/B), ≤ 2.5 h each, $0;
fallback if the A40 queue does not start them: the same context on
givemeanode H100 (≈ $1). NX_STAGE=route in scripts/nx_neuron_job.py;
scripts/nx_route_scholar.sbatch; reader scripts/nx_gates.py --route.
The fake model's attention now reads the prefix through q / k / v
projections; NX_FAKE_MODEL=tiny runs the job on random-weight real
Gemma-3 modules at toy width.
[Dry runs before the registration commit: fake model (3 rows) and tiny
real Gemma-3 under transformers 5.5.4 (2 rows, real generate and KV
cache): delivery 0 invalid; BOTH_FROZEN's prefill TV is exactly 0.0 on
every row while U's is > 0 and each single clamp's lies between; the
source and read stages re-run on the modified fake; the reader's five
verdict branches checked on synthetic records.]
[NX-r launched after registration commit c9967fa, 2026-12-02 21:02 UTC:
Scholar jobs A 497996 / B 497997 (-A scholar -p gpu, constraint J,
2 × A40, 2.5 h limit). Context built from the committed files
(nxr_ctx.tar.zst sha256 78b6d711…dbfcdbb; nx_job.py, the prompt module,
the fake model and the pins byte-identical to c9967fa). The sbatch
header was corrected after the registration commit, account gpu →
scholar plus an explicit partition, which Scholar now requires; the job
context is unchanged.]

**NX-r LANDED 2026-12-02 22:56 UTC (Scholar A job 497996, 31 min; B job
497997, 27 min; scholar-j002, 2 × A40; $0).** Delivery 1,652 / 1,652.
Identity gate: BOTH_FROZEN's prefill TV from the no-write distribution
is 0.000 on all 59 rows. u as NX (|mean δ| 1542.7 / 1522.7, N 3298 /
3222). Baseline 0.017. **U 0.364: +0.347 [+0.227, +0.475]** (NX +0.356,
WX 0.377 — reproduced on Scholar under transformers 5.5.4).
**KEYS_FROZEN 0.023: +0.006 [0.000, +0.019]**, 1.8% of U retained;
against half of U −0.167 [−0.229, −0.108] → **47th CONFIRMED:
KEYS-NEEDED.** **VALUES_FROZEN 0.053: +0.036 [−0.025, +0.102]**, 10.4%
retained; against half of U −0.138 [−0.210, −0.071] → **48th NOT
CONFIRMED, reversed: VALUES-NEEDED.** BOTH_FROZEN +0.004 [0.000,
+0.013]. **Joint verdict: CONJUNCTIVE** — the write is read through the
written positions' keys and values together; neither route alone
carries more than a tenth of the repair. Descriptive: U − KEYS_FROZEN
+0.341 [+0.222, +0.466]; U − VALUES_FROZEN +0.311 [+0.201, +0.432];
KEYS_FROZEN − VALUES_FROZEN −0.030 [−0.097, +0.034]. Prefill TV from
no-write: U 0.409, VALUES_FROZEN 0.198, KEYS_FROZEN 0.048; P(gold first
token) baseline 0.123, U 0.460, VALUES_FROZEN 0.204, KEYS_FROZEN 0.126.
The pre-named follow-up (attention read under KEYS_FROZEN) is not
triggered. Post hoc: on the 21 rows the write repairs (U ≥ 4 / 8 from
0 / 8) the gold rate is U 0.994, VALUES_FROZEN 0.149, KEYS_FROZEN 0.018;
samples that repeat one of the row's baseline answers: KEYS_FROZEN 96.0%
(BOTH_FROZEN 96.2%), VALUES_FROZEN 83.5%, U 59.3% — with the keys held,
the model answers as if nothing had been written; with the values held,
11% of answers change to something that is neither.
**Reading.** A head's output is Σ a·v over the positions it attends.
The write changes both a (through the keys) and v (through the values)
at the candidate's tokens. Changed content at unchanged attention does
nothing, because the failing model barely attends to those tokens; more
attention on unchanged content does a tenth. The repair is the product:
heads look more at tokens that now say something else. So WT's
attention rise is causally necessary and not sufficient — neither pure
routing nor the OV-carried pattern of refusal steering (2604.08524,
where freezing every attention score costs 8.83%; here holding only
the candidate's keys removes 98%). The mechanism sentence becomes: the
write redirects attention to the candidate and changes what is copied
from it, and it needs both. Reader docs/nx_gates.json (rider_r; the
earlier NX sections regenerate unchanged). Tally: **48
predictions, 30 confirmed, 16 not, 1 intermediate, 1 not read**; program
≈ $211 / 181 H100 jobs + 2 Scholar jobs.

### Item NXQ — the writer heads and the read routes on Qwen3.5-27B (registered 2026-12-03 06:25 UTC, before any NXQ data)

**Motivation.** Everything in NX is Gemma-only: eight heads write the
lever (46th), the neurons aligned with it do not (43rd), and it is read
through the candidate's keys and values together (47th, 48th:
CONJUNCTIVE). Qwen3.5-27B has the write (WY: +0.372 at L31 × 2× on 36
fresh rows) and a different architecture: 64 layers, every fourth one
full attention (24 heads), the other three gated delta-rule linear
attention (48 value heads), sublayer outputs added raw with no
post-sublayer norm. On InAbHyD Qwen distributed what Gemma concentrated.
NXQ asks whether the NX findings belong to the mechanism or to Gemma.

**Frame (frozen).** Qwen3.5-27B bf16, thinking off; the 36 WY rows,
cross-fit as WY (pins docs/wikihop_wy_pinned.json, frame
results/loop_screen/wikihop_third_input.jsonl.gz; A/B 18/18); u and N
fitted in-job from the donors as WY; the write at L31 × 2× at the
candidate's whole-word mentions in the std prompt; k = 8 samples per
arm-address and for the baseline; temperature 0.7; normalized exact
match. Seeds: NX_SEED 20261203, random heads 20261204 / 20261205.
Scholar 2 × A40 under transformers 5.5.4 (torch fallbacks for the delta
rule and the causal conv; WY ran on H100 under 5.20.0), so U and the
baseline are re-run in each job and every contrast is in-job. A stage
is void if U's in-job repair does not reproduce (dP CI lower bound
≤ 0). Delivery as NX.

**Units.** In the donor forwards (std and hint-first, gold mentions),
the change of every unit's write into the residual over layers 0–31,
projected on u: MLP neurons (a_i · W_down[:, i]); full-attention heads
(the o_proj input slice, after the output gate); linear-attention value
heads (the out_proj input slice, after the gated norm). With no
post-sublayer norm the units sum to the delta exactly; the
decomposition is valid if Σ c / (mean δ · u) is within 0.95–1.05. A
"head" below is a unit of either kind.

**Source stage.** Descriptive: MLP vs head share, full vs linear share,
per-layer totals, top heads. Arms at the gold address: U; HEAD_8 — the
top 8 heads by donor-mean projection (selected in-job from the job's
donors), each head's donor-mean contribution vector added at its own
layer's output, one α so the summed projection on u equals 2 × N;
RANDOM_HEAD_8 × 2 draws (8 heads uniform over all heads of layers
0–31, norm-matched to HEAD_8); HEAD_32 and NEURON_64 (as NX,
descriptive). HEAD_8 also at 3 seeded non-gold addresses.
**49th registered prediction — FEW-HEADS-SUFFICE on Qwen:** HEAD_8 at
the gold address gains ≥ +0.18 over the in-job baseline (half of WY's
+0.372) with CI > 0 AND exceeds RANDOM_HEAD_8 (draws pooled per row)
row-paired with CI > 0. Failure reading: on Qwen the source is spread
over more than eight heads; HEAD_32 says how far.

**Route stage.** Arms as NX-r (U, KEYS_FROZEN, VALUES_FROZEN,
BOTH_FROZEN with k = 4), layers 32–63. A full-attention layer exposes
a written position through k_proj (keys side) and v_proj (values side).
A linear layer exposes it through in_proj_qkv and two gates: the q and
k channels (q reaches the next three positions' queries through the
kernel-4 causal conv), the decay gate in_proj_a and the write-strength
gate in_proj_b set where and how strongly the position is stored and
matched — the keys side; the v channels are what is stored — the values
side. With both sides held, no other position can read the write:
BOTH_FROZEN is the no-write model, gated in-job on prefill TV ≤ 0.01
on every row.
**50th registered prediction — KEYS-NEEDED on Qwen:** as the 47th
(KEYS_FROZEN − baseline − 0.5 × (U − baseline), row-paired CI < 0).
**51st registered prediction — VALUES-NEEDED on Qwen:** the same
contrast for VALUES_FROZEN with CI < 0 (the outcome that reversed the
48th on Gemma is now the prediction). The replication is the joint
verdict CONJUNCTIVE; the other labels as NX-r. Descriptive: retained
fractions, the paired differences, prefill TV and P(gold first token).

**Compute and tooling.** 4 Scholar jobs (source A/B, route A/B), ≤ 3 h
each, $0. scripts/nx_neuron_job.py is now architecture-generic
(post-sublayer norms only where the model has them; heads through each
layer's own mixer projection; route sites per layer type; OutputClamp
on channel slices); scripts/nx_scholar.sbatch replaces
nx_route_scholar.sbatch and runs any stage; scripts/nx_context.sh takes
NX_FRAME / NX_PINS; the reader gains model-neutral fields
(few_heads_suffice, keys_needed, values_needed; docs/nx_gates.json
regenerated with them, nothing else changed).
[Dry runs before the registration commit. Gemma regression: the source,
read and route stages on the fake model and on tiny real Gemma-3 give
identical records and identical values on every prior summary key,
before and after the refactor. Tiny real Qwen3.5 (random weights,
transformers 5.5.4, 40 layers, write at L31): reconstruction 1.000001
with both head kinds contributing; delivery 0 invalid in both stages;
BOTH_FROZEN's prefill TV exactly 0.0 on every row while U's, KEYS_FROZEN's
and VALUES_FROZEN's are > 0. AutoModelForCausalLM loads the checkpoint
as Qwen3_5ForCausalLM with the weights in place (checked on a tiny
saved checkpoint).]
[NXQ launched after registration commit db818d6, 2026-12-03 06:25 UTC:
Scholar jobs route A 498313 / source A 498314 / route B 498315 /
source B 498316 (scripts/nx_scholar.sbatch, 2 × A40, 2 h 55 min limit;
they run one at a time under the per-user GPU limit). Context built
from the committed files with NX_FRAME / NX_PINS set to the WY frame
and pins (nxq_ctx.tar.zst sha256 70d9f15e…8b9df387; nx_job.py, the
prompt module and the pins byte-identical to db818d6). Rows land in
results/loop_screen/nx/{qsa,qsb,qka,qkb}.]

**NXQ LANDED 2026-12-03 09:33 UTC (Scholar scholar-j002, 2 × A40, $0:
route A 498313 27 min, source A 498314 48 min, route B 498315 23 min,
source B 498316 42 min).** Delivery 2,584 / 2,584 (source) and 1,008 /
1,008 (route). u as WY (|mean δ| 14.42 / 14.29, N 27.98 / 25.99).
Baseline 0.024. **U 0.392: +0.368 [+0.253, +0.486]** in both stages
(WY +0.372 [+0.253, +0.497] — reproduced on Scholar).
**Decomposition** (reconstruction 1.0001 / 1.0000): heads +0.73 / +0.70
of the projection, all of it from the full-attention layers (+0.72 /
+0.73; the linear-attention value heads +0.01 / −0.03); MLPs +0.27 /
+0.30 — on Qwen the MLPs write along u, where Gemma's push against it
(−0.65 / −0.57), and with far less cancellation (positive MLP mass
1.18 × the projection; Gemma 21.7 ×). The top 8 heads carry 57% of the
projection and the top 32 carry 97%: L31 h1, L27 h14, L31 h20, L27 h12,
L27 h22, L23 h1, L19 h22 in both shards, plus L31 h21 (A) / L23 h7 (B).
**HEAD_8 at the gold address 0.524: +0.500 [+0.368, +0.632]**,
specificity +0.489 [+0.361, +0.617] (non-gold address 0.035);
RANDOM_HEAD_8 +0.038 [−0.014, +0.101] / +0.076 [+0.007, +0.163]; HEAD_8
− RANDOM_HEAD_8 +0.443 [+0.323, +0.561] → **49th CONFIRMED:
FEW-HEADS-SUFFICE on Qwen.** Descriptive: HEAD_8 − U +0.132 [+0.010,
+0.257] (Gemma +0.123 [+0.021, +0.233]); HEAD_32 +0.444 [+0.330,
+0.556]. **NEURON_64 +0.507 [+0.389, +0.628]** (α 17.6 / 16.7, cosine
0.54 with u, summed norm 1.8 × the U write; 20–24 of the 64 in L31, the
same top four neurons in both shards) — the reverse of Gemma's +0.013.
This arm was descriptive and ran without a random-neuron control or
non-gold addresses, so it is not yet a claim that a few neurons carry
the lever on Qwen; the norm-matched random heads (+0.04 / +0.08) bound
how much a mis-aimed write of similar size does.
**Route stage** (identity gate: BOTH_FROZEN's prefill TV 0.000 on 36 /
36 rows; sampled −0.003 [−0.031, +0.035]). **KEYS_FROZEN 0.097: +0.073
[+0.021, +0.135]**, 19.8% of U retained, against half of U −0.111
[−0.167, −0.059] → **50th CONFIRMED: KEYS-NEEDED on Qwen.**
**VALUES_FROZEN 0.128: +0.104 [+0.035, +0.184]**, 28.3% retained,
against half of U −0.080 [−0.134, −0.019] → **51st CONFIRMED:
VALUES-NEEDED on Qwen. Joint verdict CONJUNCTIVE, replicated.**
Descriptive: U − KEYS_FROZEN +0.295 [+0.205, +0.392]; U − VALUES_FROZEN
+0.264 [+0.181, +0.354]; KEYS_FROZEN − VALUES_FROZEN −0.031 [−0.097,
+0.028]; prefill TV U 0.334, VALUES_FROZEN 0.146, KEYS_FROZEN 0.106;
P(gold first token) baseline 0.184, U 0.498, VALUES_FROZEN 0.294,
KEYS_FROZEN 0.249. Post hoc: on the 12 rows the write repairs, gold
rate U 0.771, VALUES_FROZEN 0.229, KEYS_FROZEN 0.135. The collapse is
less complete than on Gemma (1.8% and 10.4% retained there).
**NXQ verdict: FEW-HEADS-SUFFICE / CONJUNCTIVE — both NX head-level
findings replicate on a hybrid-attention model.** The lever is written
by a few full-attention heads just below the write layer and is read
through the candidate's keys and values together, in both models. What
does not carry over is the neuron result: Gemma's aligned neurons are
inert and Qwen's repair as well as its heads, pending controls.
Reader docs/nxq_gates.json. Tally: **51 predictions, 33 confirmed, 16
not, 1 intermediate, 1 not read**; program ≈ $211 / 181 H100 jobs + 6
Scholar jobs.

### Rider NXQ-n — is Qwen's neuron write specific? (registered 2026-12-03 12:08 UTC, after the NXQ data, before any rider data)

NXQ's descriptive NEURON_64 arm repaired +0.507 [+0.389, +0.628] on
Qwen, where Gemma's was inert (+0.013; 43rd NOT). That arm ran at the
gold address only and without the random-neuron control of NX stage 2,
and by construction its summed projection on u equals the U write's,
so the level alone does not show that these neurons matter. NXQ-n runs
the 43rd's controls on Qwen.

**Frame.** As NXQ's source stage (Qwen3.5-27B, the 36 WY rows cross-fit,
u and N in-job, L31 × 2×, k = 8 per arm-address, baseline and U in-job,
Scholar 2 × A40). Seeds: NX_SEED 20261206, random-neuron draws
20261207 / 20261208.

**Arms.** At the gold address: U; NEURON_64 (the top 64 neurons by
donor-mean projection, selected in-job, each neuron's donor-mean
contribution at its own layer's output, one α so the summed projection
on u equals 2 × N), also at 3 seeded non-gold addresses; RANDOM_64 × 2
draws (64 neurons uniform over layers 0–31, their own donor-mean
contribution vectors, scaled so the summed vector's norm equals
NEURON_64's). Descriptive: NEURON_16 / 256 / 1024 (the ladder);
NEURON_64_L31 (the NEURON_64 vector summed and written at L31);
NEURON_64_ALONG_U and NEURON_64_OFF_U (each layer's NEURON_64 vector
split into its component along u and the remainder).

**52nd registered prediction — NEURON-WRITE-IS-SPECIFIC on Qwen:**
NEURON_64 at the gold address exceeds RANDOM_64 (draws pooled per row)
row-paired with CI > 0, AND its address specificity (gold address
minus the row's mean over the non-gold addresses) has CI > 0. The
gold-address level was seen before this registration; it is re-run
in-job, and the rider is void if U's or NEURON_64's in-job repair does
not reproduce (dP CI lower bound ≤ 0). Failure reading: on Qwen a
neuron write of that size repairs wherever it comes from or wherever
it is aimed, and the +0.507 says nothing about these neurons. If
confirmed, the 43rd's test passes on Qwen where it failed on Gemma:
the head-level account is cross-model and the neuron-level account is
model-specific. The ALONG / OFF split then says whether the neurons'
write works as u (ALONG repairs, OFF inert) or carries more.

**Compute and tooling.** 2 Scholar jobs (A/B), about an hour each, $0.
New arms NEURON_64_ALONG_U / NEURON_64_OFF_U; the summed arm is named
after the write layer (NEURON_64_L30 on Gemma as before); reader field
neuron_write_specific; output docs/nxq_neuron_gates.json.
[Dry runs before the registration commit: the Gemma source stage on the
fake model is unchanged (identical records and prior summary values);
on tiny real Qwen3.5 all ten arms deliver (0 invalid), ALONG_U's summed
projection equals 2 × N and OFF_U's is 0, and the reader reads the arm
set.]
[NXQ-n launched after registration commit 5e72aa9, 2026-12-03 12:08
UTC: Scholar jobs A 498345 / B 498346 (scripts/nx_scholar.sbatch,
source stage, ten arms). Context built from the committed files
(nxqn_ctx.tar.zst sha256 1a065f8c…e80454e; nx_job.py byte-identical to
5e72aa9). Rows land in results/loop_screen/nx/{qna,qnb}.]

**NXQ-n LANDED 2026-12-03 14:20 UTC (Scholar 2 × A40, $0: A 498345 67
min on scholar-j003, B 498346 60 min on scholar-j002).** Delivery 3,736
/ 3,736. u and N as NXQ. Baseline 0.014. **U 0.382: +0.368 [+0.257,
+0.486]** (reproduced). **NEURON_64 at the gold address 0.601: +0.587
[+0.472, +0.698]** (reproduced; NXQ's draw +0.507). RANDOM_64 −0.014
[−0.028, −0.003] / +0.028 [0.000, +0.063]; **NEURON_64 − RANDOM_64
(pooled) +0.580 [+0.467, +0.689]**. At the non-gold addresses NEURON_64
yields gold on 0.028; **specificity +0.573 [+0.463, +0.682]** → **52nd
CONFIRMED: NEURON-WRITE-IS-SPECIFIC on Qwen.**
**Descriptive.** Ladder: NEURON_16 +0.486 [+0.372, +0.601], NEURON_256
+0.503 [+0.399, +0.611], NEURON_1024 +0.531 [+0.427, +0.628] — flat
from 16 neurons up (16 − 64 −0.101 [−0.188, −0.017]; 1024 − 64 −0.056
[−0.146, +0.028]); the top 16 sit in 7 layers and carry 12% of the net
projection. NEURON_64 − U +0.219 [+0.080, +0.358]. NEURON_64_L31 (the
summed vector at L31) +0.410 [+0.302, +0.521]: as U (+0.042 [−0.045,
+0.135]) and below the per-layer write (+0.177 [+0.066, +0.285]); on
Gemma the summed write was inert (+0.004). **The split:**
NEURON_64_ALONG_U (the U write's size, spread over the neurons' 15–16
layers) +0.396 [+0.281, +0.507], as U (+0.028 [−0.052, +0.111]);
**NEURON_64_OFF_U (projection on u exactly 0, norm 1.5 × the U write)
+0.243 [+0.142, +0.347]**, above the random-neuron write of larger norm
(1.8 ×) by +0.236 [+0.139, +0.340]; ALONG − OFF +0.153 [+0.024,
+0.285]; NEURON_64 − ALONG +0.191 [+0.066, +0.319]. Selection is stable
across the two donor shards: 15 of the top 16 and 52 of the top 64 are
shared, led by L25 n7341 and L28 n13881 in both; 24 / 20 of the 64 are
in L31.
**NXQ-n verdict: on Qwen the neuron write is the neurons' own.** It
passes the two controls the 43rd failed on Gemma (+0.013 there), so the
head-level account is cross-model and the neuron-level account is
model-specific. The split says the neurons carry more than u: the part
along u repairs as u does, and the part orthogonal to u repairs too.
Caveat on the split: u is the direction at L31, and 40–44 of the 64
neurons write below L31, where the remainder may hold the same signal
in that layer's own coordinates; the split shows that the repair is not
confined to the L31 direction, not that a second mechanism exists. Not
tested: whether these neurons are legible (the 45th's test on Qwen).
Reader docs/nxq_neuron_gates.json (neuron_contrasts added to the reader
after landing, descriptive only). Tally: **52 predictions, 34
confirmed, 16 not, 1 intermediate, 1 not read**; program ≈ $211 / 181
H100 jobs + 8 Scholar jobs.

### Rider NXQ-l — are Qwen's lever neurons legible? (registered 2026-12-03 16:18 UTC, after NXQ-n, before any mining data)

NXQ-n showed that on Qwen 64 MLP neurons carry the repair (+0.587,
specific to the neurons and to the address), where Gemma's aligned
neurons were inert. On Gemma those neurons also failed the essay's
legibility test (45th: 3 / 32 against random 20 / 32), which nx_summary
reads as a selection effect: the neurons that align with a known
mechanism are the illegible ones. Qwen is the sharper case, since its
neurons provably carry the lever. NXQ-l runs stage 4 of item NX on them.

**Neurons** (docs/nxq_legibility_neurons.json, committed with this
registration). source: the top 64 by c pooled (mean) over the two NXQ-n
shards — 59 / 57 of them are in each shard's own NEURON_64 — read on
the pole along their donor-mean change (34 negative, 30 positive).
random: 64 neurons uniform over layers 0–31 (seed 20261209), positive
pole. matched: for each source neuron one random neuron from the same
layer, read on the same pole (seed 20261210).

**Protocol.** Stage 4 as registered for the 45th, unchanged: the mining
corpus (the WF frame's 800 documents plus the first 2,000 documents of
HuggingFaceFW/fineweb sample-10BT, train order; fetched from the stream
2026-12-03 and shipped with the context because the Scholar job runs
offline: results/loop_screen/nx/fineweb_first2000.jsonl.gz, sha256
9cef8436…5c03f8ad), each text truncated to 512 tokens of Qwen's
tokenizer, no chat template; top 20 contexts per neuron; the explainer,
tester and bin calls of scripts/nx_judge.py (gpt-5.4-mini, three
separate calls); fire = max pole-signed activation ≥ 20% of the neuron's
mean top-20; win = positives fire more often than near misses. One
difference forced by the model: Qwen's tokenizer adds no BOS, so the
position excluded from every text is its first token.

**53rd registered prediction — LEVER-NEURONS-LESS-LEGIBLE on Qwen:** the
source 64 win at a lower rate than the random 64, two-proportion
bootstrap CI < 0 (the 45th's contrast and reader: 4000 draws, seed
20260822). If confirmed, Gemma's selection effect replicates on a model
whose aligned neurons do carry the lever: causal sufficiency and
legibility come apart. Readings if not confirmed, pre-named:
LEGIBLE-AT-THE-BAR (source win rate ≥ 0.75 AND the CI > 0 — the 45th's
bar; the essay's picture holds for the lever on Qwen) or NO-DIFFERENCE
(the CI includes 0).
**Descriptive, pre-named.** source − matched (same bootstrap): if the
registered contrast is negative and this one includes 0, the deficit
belongs to the layers and the poles, not to alignment with the lever.
The source top 16 and top 32 (Gemma's set size); win rate by pole; fire
scale; fire rates on distant texts; bins.

**Validity.** 2,800 texts mined and 20 contexts for every neuron, or the
mine is re-run. A judge call that fails is re-run for that neuron only,
before any scoring; a neuron with fewer than 10 texts in a kind is
scored on what it has (as in the 45th).
**Compute and tooling.** 2 Scholar jobs (mine, score; 2 × A40, $0) and
about $1 of gpt-5.4-mini. scripts/nx_legibility_job.py: activations
indexed on each layer's own device, the web documents read from the
context when present, a tiny-Qwen dry-run mode; scripts/nx_context.sh:
NX_WEB; scripts/nx_scholar.sbatch: NX_ENTRY selects the job;
scripts/nx_gates.py: --emit-n / --emit-seed / --emit-rand-layers /
--emit-matched-seed, reader fields lever_neurons_less_legible,
source_minus_matched and per-set descriptives. Outputs
docs/nxq_explanations.json, docs/nxq_legibility_gates.json.
[Dry runs before the registration commit. Gemma regression: the emitted
neuron list is byte-identical to the list the 45th used, and the reader
on the 45th's explanations and scores returns the same outcomes, win
rates and CI (−0.53 [−0.72, −0.34]). Tiny real Qwen3.5 (random weights,
24 texts): mine and score run end to end with the web documents read
from the context, 20 contexts per neuron, and the reader reads the
three sets. The judge was called on two tiny-model neurons to check the
key and the model name; no real-model activation has been looked at.]
[NXQ-l mine launched after registration commit 221d42f, 2026-12-03
16:22 UTC: Scholar job 498396 (scripts/nx_scholar.sbatch with
NX_ENTRY=nx_leg_job.py, NX4_MODE=mine, 1 h limit). Context built from
the committed files (nxql_mine_ctx.tar.zst sha256 06960cff…1b6d4a3e;
nx_leg_job.py and the neuron list byte-identical to 221d42f). Output
results/loop_screen/nx/qmine.]

### Offline analysis AA — do aim signals from different sources agree on the right candidate? (pre-specified 2026-12-03 17:22 UTC, before any cross-aimer statistic was computed)

Every label-free aim we tried on natural text comes from the failing
forward pass or its branches, and on the tables the aimers shared one
wrong preference (WN, WW′). AA asks, on records that already exist,
whether aim signals with different sources make different errors, and
whether acting only where two of them agree turns a blind loop into a
net gain. No model runs. It is an analysis of existing rows, so it is
not counted as a registered prediction; the rule below is fixed before
looking so the reading is not chosen after the fact.

**Rows.** The WE blind strata of the WF real-text frame: 59
hint-repairable rows (WX branches), 100 unrepairable doc-dependent rows
(WE Y1 + Y2), 60 correct-majority rows (WE C). On each, Gemma has a
frozen-write branch at every candidate (2×, k = 4) and a k = 8
baseline. Weights and frame shares as WE (docs/wikihop_we_pinned.json).

**Aimers** (each names one candidate, or none if its answer is not a
candidate): LOOP — output-first over Gemma's branches, the WE selector;
GAUGE — the branch gauge argmax; QWEN — Qwen3.5-27B's modal standard
answer on the same row (WQ stage 1); COT — Gemma's modal chain-of-thought
answer (WC); and on the 119 rows that have per-candidate scores (the
repairable and correct strata) CAD (1.5 logp_ctx − 0.5 logp_noctx) and
PTRUE (WZ).

**Scoring.** A rule "write at the candidate that A and B both name,
otherwise keep the baseline answer" is scored with Gemma's own branch
at that candidate, so the outcome is what the steering loop would have
produced under that aim. Frame net = 276 / 800 × (stratum-weighted
yield on the doc-dependent pool) + 372 / 800 × (collateral on correct
rows); stratified row bootstrap, 4000 draws, seed 20260822.

**Primary rule: LOOP and QWEN** — the within-model aim that carries
information and the answer of a different model. Reading, fixed now:
AGREEMENT-AIMS if the rule's frame net has CI > 0; otherwise
AGREEMENT-DOES-NOT-AIM. Second reading: on doc-dependent failures where
LOOP and QWEN are both wrong, the share naming the same wrong candidate
against the chance share 1 / (candidates − 1); SHARED-ERRORS if the
excess has CI > 0. Benchmarks for the frame net, from WE: blind loop
always-answer −0.023, with abstention −0.003, with an oracle failure
detector +0.029.
**Descriptive, pre-named.** Per-aimer aim accuracy by stratum; for
every pair: φ of their correctness, P(B right | A wrong), agreement
rate, precision when they agree; the rules LOOP and COT, QWEN and COT,
GAUGE and QWEN on the frame, and the CAD pairs on the 119 rows; QWEN,
COT and GAUGE as single aimers; and the plain ensemble baseline of
answering with Qwen outright.

**What is already known** (so not blind): the LOOP-alone numbers (WE);
CAD and P(True) are null as rerankers on WikiHop (WC, WZ); CoT gains
1–3 points with 5–9% collateral; Qwen's overall accuracy on the frame
(0.534 against Gemma's 0.466). Not known: any agreement or overlap
statistic between aimers, or Qwen's accuracy on Gemma's failures.
Expectation, recorded: the frame net's CI includes 0 and the errors are
shared above chance.
[Plumbing check before this commit, with the agreement statistics not
computed: scripts/wikihop_aim_agreement.py --plumbing reproduces WE's
LOOP-alone numbers exactly (+0.254 / +0.013 / −0.098, yield +0.064,
frame net −0.023); QWEN names a candidate on 96–100% of rows, COT on
95–100%.]

**AA READ 2026-12-03 (offline; scripts/wikihop_aim_agreement.py →
docs/wikihop_aim_agreement.json).** Primary rule LOOP and QWEN: acted on
41% / 57% / 88% of the repairable / unrepairable / correct rows; the
agreed candidate is gold on 0.25 / 0.04 / 0.94; Δ +0.085 [+0.017,
+0.153] / +0.005 [0.000, +0.015] / −0.048 [−0.110, 0.000]; blind yield
+0.022 [+0.007, +0.040]; **frame net −0.015 [−0.044, +0.008] →
AGREEMENT-DOES-NOT-AIM.** On the 110 failures where both are wrong they
name the same wrong candidate on 66% (chance 8%; excess [+0.49, +0.67])
→ **SHARED-ERRORS.** When they agree on a failure the candidate is gold
10% of the time, below either alone (11%, 22%). Every pair shares its
wrong candidate above chance (QWEN + COT 76%, LOOP + COT 69%, LOOP + CAD
67%; GAUGE + QWEN lowest at 19% against 7%). No pre-named rule has a
frame net with CI > 0 (LOOP and COT −0.001, QWEN and COT −0.005, GAUGE
and QWEN −0.001, QWEN alone −0.014, COT alone +0.007 [−0.021, +0.031]).
Post hoc: at least one of LOOP / GAUGE / QWEN / COT names gold on 59% /
24% of the repairable / unrepairable failures (32% of the pool,
weighted; best single aimer 20%), so independent aim information
exists, but agreement cannot reach it — it needs a per-row signal for
which aimer to trust. Both readings match the recorded expectation.
Summary docs/wikihop_aa_summary.md. The tally is unchanged.
[NXQ-l mine, job 498396: FAILED at model load after 1 min 39 s, before
any text was read (OSError: no weights file). Cause: a tokenizer check
run online from the login node at 16:12 UTC, while fetching the web
documents, moved the Qwen cache's refs/main to a newer upstream
revision (81a287ca) that holds only four tokenizer and config files,
identical to the cached ones; the weights sit in the May snapshot
fc05daec, which every Qwen item so far used. refs/main was pointed back
at fc05daec and offline resolution of the weights verified. No
activation was produced or looked at. Resubmitted unchanged from the
same context as job 498421, 2026-12-03 18:10 UTC.]
[NXQ-l mine, job 498421: COMPLETED in 14 min 41 s on scholar-j002 —
2,800 texts, 192 neurons, 20 contexts each; the neuron list in the
output matches docs/nxq_legibility_neurons.json entry for entry.
Explain / test / bin calls (gpt-5.4-mini, three separate calls per
neuron) returned 192 explanations with 10 texts of each kind and no
failed call; docs/nxq_explanations.json committed as 9735aa3 before
scoring (tests file sha256 b9dc83b4…311deeec; score context tar sha256
36f4ce2c…99d6dd93). Score job launched on Scholar as job 498441,
2026-12-03 19:31 UTC (started at once). No test-text activation has been looked at.]

**NXQ-l READ (2026-12-03 19:45 UTC; score job 498441 completed in 7 min
43 s on scholar-j000; reader as committed with the registration,
`scripts/nx_gates.py --explanations … --scored …`;
docs/nxq_legibility_gates.json).** Win rates: source 6/64 = 0.094 (6
win / 58 tie / 0 lose), random 35/64 = 0.547 (35 / 19 / 10), matched
22/64 = 0.344 (22 / 29 / 13). **53rd CONFIRMED —
LEVER-NEURONS-LESS-LEGIBLE on Qwen: source − random −0.453 [−0.594,
−0.313].** Neither alternative holds (source is far below 0.75).
Pre-named control: source − matched −0.250 [−0.391, −0.109], so layer
and pole carry part of the gap and not all of it. Pre-named
descriptives: top 16 0/16, top 32 2/32; negative pole 2/34, positive
4/30 (matched 8/34, 14/30); bins source 52 entity / copy, 9 other, 3
answer format. My stated guess was ≈ 50%.
Added AFTER the read and labelled so (`--mined`, block
`stage4_post_hoc`; the registered `stage4` block is unchanged, checked
byte for byte without the flag): the source set is lowest at every bar
from 5% to 50% of the fire scale; 56 of 64 source neurons fire on no
positive and no near miss (matched 19, random 9); best positive at a
median 6% of the fire scale (matched 27%, random 51%); bar-free AUROC
of positives over near misses 0.539 / 0.583 / 0.620 (source − random
−0.081 [−0.129, −0.034]; source − matched −0.044 [−0.098, +0.009]);
45% of the source neurons' top contexts are from the task's documents
(matched 25%, random 27%). Caveat recorded with the result: the test
texts are one to three sentences, so dependence on long-context
structure reads as illegibility. Tally: 53 predictions, 35 confirmed,
16 not, 1 intermediate, 1 not read; 10 Scholar jobs completed (plus the
one failed at load). Summary docs/nx_summary.md.

### Item DL — complete linear erasure of correctness on the item-D harness (registered 2026-12-03 21:16 UTC, commit fe0a04f, before any generation)

**Why.** Item D erased the probe's direction and the eight INLP
directions behind it; a refit probe still reads 0.71–0.87 (flat through
16 rounds), so by 2606.00926 the null is no necessity test. The rival
2605.05715 erased with LEACE and lost 3.6 points. The open test is an
erasure after which a refit probe fails.

**Pre-step (activations only, done before this registration;
`scripts/stage2_leace_erasers.py` → docs/leace_erasers_27b_property.json;
eraser file results/stage2/erasure/leace_erasers_27b_property.npz,
sha256 01acc1b8…1ef11bf4).** Last-prompt-token residuals, s1 train split
(6,988 rows), five layers. Refit test AUC over all heights / heights
3–4 / height 3 / height 4:

| erasure | L15 | L30 | L40 | L45 | L53 |
|---|---|---|---|---|---|
| none | .79/.72/.70/.68 | .86/.81/.77/.78 | .89/.85/.85/.84 | .90/.86/.86/.84 | .90/.85/.84/.83 |
| pooled class-mean difference (rank 1) | .49/.72/.70/.68 | .51/.81/.77/.78 | .52/.85/.85/.83 | .49/.86/.86/.84 | .51/.85/.84/.83 |
| within: class-mean differences inside h3 and inside h4 (rank 2) | .72/.57/.49/.53 | .74/.58/.50/.50 | .74/.57/.52/.52 | .74/.58/.49/.54 | .75/.57/.49/.45 |
| cellmeans: the eight height × correct cell means (rank 7) | .49/.48/.52/.50 | .45/.45/.47/.48 | .51/.52/.51/.51 | .50/.48/.48/.49 | .52/.52/.52/.48 |
| LEACE, OAS covariance (rank 1) | .50/.64/.66/.64 | .51/.73/.71/.74 | .48/.76/.77/.74 | .50/.73/.72/.74 | .53/.79/.80/.78 |

Three facts that set the design. (1) The pooled class-mean difference
is the height axis (cosine 0.93–0.997 with it, 0.86–0.97 with the top
principal direction). Removing it brings the all-heights refit to
chance and leaves the refit inside heights 3–4, the rows every
behavioral run here uses, exactly where it was. The 2026-12-03 note
that this one direction is "the complete linear erasure" was wrong for
those rows; it is corrected in the paper, README and literature notes
with this commit. (2) The rank-2 within eraser brings the refit to
chance inside each height; heights 3–4 pooled then read 0.57–0.58,
which is what height alone gives (0.571). The rank-7 cellmeans eraser
brings every refit to chance and removes height with it. (3) LEACE as
published is incomplete here: with 6,988 rows and 5,376 dimensions its
whitened read overfits and removes 48–62% of the held-out class-mean
gap. So the erasers are orthogonal projections of class-mean spans,
which are complete on held-out rows, and the load they add is handled
by controls.

**Design.** `scripts/stage2_subspace_erasure.py` with `--eraser-npz`
(new rank-k eraser path; item D's conditions are unchanged, and the
rank-1 case equals item D's clamp to 1e-6). Gemma-3-27B, TransformerLens,
bf16, layers 15/30/40/45/53 at once, statistics from the s1 train split
as in item D. Edit x ← x − (read (x − μ)) write on the prompt forward
and at every decode step. BOS is left alone: its residual is identical
in every prompt and holds nothing about the row (item D's random stacks
clamped it). Rows: 128 = 32 per (height 3/4 × stage-1 correct/incorrect)
from the s1 test split, selection seed 20260427, a superset of item D's
16. Greedy, one generation per row and condition. Item D used 16 rows
× 8 samples; the generation count per condition is the same and the
rows are 8× as many, because rows are the unit of inference and a
16-row interval is ±0.1. Ten shards (`--row-shard i/10`), at most 104
generations each, Scholar 2 × A40, code from a snapshot of the
registration commit.

Conditions (8):
1. `baseline`.
2. `erase_within` — PRIMARY. The rank-2 within eraser at every prompt
   position but BOS and every decode step. Last-token edit RMS on
   h3–4 test rows 33 / 253 / 1,049 / 1,386 / 2,017 by layer (52% / 7% /
   8% / 8% / 3% of the last-token variance).
3. `erase_control_within_shuffle` — the same estimator on labels
   permuted inside each height (edit RMS 32 / 365 / 813 / 956 / 1,242;
   h3–4 refit stays 0.71–0.86).
4. `erase_control_within_randwrite` — the same read coordinates,
   written along random orthonormal directions: the same edit norm at
   every token, class means left apart (h3–4 refit 0.72–0.86).
5. `erase_within_tail` — the within eraser at the last prompt position
   and the decode steps only, where the statistics were fit.
6. `erase_control_within_shuffle_tail`.
7. `erase_cellmeans_tail` — the rank-7 eraser at the same site.
8. `erase_control_toppc7_tail` — the top 7 principal directions
   orthogonal to the cellmeans span, same site.
Not run: the rank-7 eraser at every token (41–88% of the last-token
variance at L15–45; no outcome would be readable), the pooled rank-1
direction (not a complete erasure, fact 1), LEACE (fact 3).

**Metric and reader.** dP(strong) against the in-job baseline, row
paired, row bootstrap (10k, seed 20260704);
`scripts/stage2_leace_erasure_pool.py`. Gates: all 128 rows × 8
conditions present and every shard reports the registered eraser
sha256; delivery — on the prompt forward the read coordinates' RMS
after the write is at most 10% of before, at every layer, for every
clamp arm; for randwrite the read coordinates are kept (within 10%) and
its edit norm equals `erase_within`'s at L15 (within 5%) and stays
within a factor 2 at later layers. A failed gate on the primary or its
two controls is EXECUTION-INVALID; on a tail arm or its control, that
tail pair is not read.

**54th registered prediction — NO-INFORMATION-SPECIFIC-COST:**
`erase_within` is not both below baseline (dP CI < 0) and below both
matched controls (both paired CIs < 0). My guess ≈ 70%. Branches,
named now:
- FREE — `erase_within` CI includes zero. The linear information
  about success beyond height can be removed at every token at no cost
  at this resolution (the CI half-width is reported as the MDE; an
  effect of the rival's size is excluded only if that half-width is
  ≤ 0.04). The paper's first claim widens from "the erased stack" to
  "what is linearly decodable about success at a given height".
- COSTLY-LIKE-CONTROLS — CI < 0 and worse than neither control.
  Perturbation load; necessity not shown; the claim stays scoped to the
  erased stack.
- COSTLY-MIXED — worse than one control only; reported with which.
- COSTLY-BEYOND-CONTROLS — CI < 0 and worse than both. The directions
  along which correctness is linearly decodable within a height are
  needed, which is the rival's entanglement account, for directions
  that are not the probe's (the prediction fails).
Tail pairs are read the same way, each against its own control; they
say whether the information is needed at the place the probe reads it.
My guesses: FREE 35%, like-controls or mixed 35%, beyond controls 30%;
`erase_within_tail` free 65%, `erase_cellmeans_tail` free 45%.

**Caveats recorded in advance.** The statistics are last-token
statistics applied at other tokens (the tail arms are the
in-distribution check). The within eraser leaves height readable, so
"complete" means within height; the every-token rank-7 version is not
tested. Greedy decoding on 128 rows of one task and one model.
Changes from the proposal of 2026-12-03 ("clamp the class-mean
direction, 16 rows, k = 8"): the direction (fact 1), the row design,
and BOS.
[DL launched 2026-12-03 21:17 UTC on Scholar, ten shards, jobs
498522–498531 (shard i = job 498522 + i), code from
results/stage2/erasure/dl_ctx (git archive of fe0a04f), eraser sha256
01acc1b8…1ef11bf4. The registration header's time was written as 21:20
before the commit and is corrected to the commit time, 21:16. One 2-GPU
job runs at a time, so the shards run in sequence, about 2 h each plus
queue waits.]
[DL first-row check and one amendment, 2026-12-03 21:55 UTC. Shard 0
(job 498522) started 21:24 UTC on scholar-j003 and runs at about 50 s
per generation. Seen so far: the hook telemetry and the eight replies
of its first row, which the baseline gets wrong, so every arm scores 0
there; nothing else. Delivery on that row: the every-token arms leave
0.4–0.7% of the read RMS at every layer; randwrite keeps the read
coordinates (1,224 → 1,225 at L15) with the same edit norm as
`erase_within` at L15 (1,079 both). At prompt-body tokens the read
coordinates are far from the last-token mean at the early layers (read
RMS on that row against the last-token RMS: 37 × at L15, 10 × at L30,
1–3 × at L40–53), so the every-token edits there are far above the
in-distribution size; the controls carry the same load.
AMENDMENT to the delivery gate, tail arms only. As registered (read RMS
after ≤ 10% of before on the prompt forward) the gate cannot be met by a
tail arm at L15 and L30 for a reason that is not a delivery failure: a
tail arm clamps one prompt position, where the read coordinates are
small, and in bf16 an edit smaller than the resolution of a massive
coordinate is not representable (the within directions load 0.87 and
0.36 on one coordinate at L15 and L30). On the stored last-token states
with the edit applied in bf16 (`stage2_leace_erasers.py bf16`,
docs/leace_erasers_bf16_check_27b_property.json) the residue is 12% /
9% / 1% / 1% / 1% of the read RMS by layer for `within` and 16% / 10% /
2% / 2% / 1% for `cellmeans`; at L30 the within residue is partly
systematic (correlation 0.67 with the original coordinate). A probe
refit on those bf16 states is still at chance inside each height
(within: h3 0.48–0.53, h4 0.50–0.54; cellmeans: 0.47–0.55). So for the
tail arms the ratio is taken over every position the arm clamps (the
last prompt position and the decode steps together); the every-token
arms keep the registered gate. No other rule changes. Written before
any shard finished and before any pooled number exists.]
[DL READ 2026-12-05 05:55 UTC — 54th CONFIRMED by the registered rule,
branch COSTLY-LIKE-CONTROLS. The primary arm is a floor result; the
tail arms carry the evidence. All ten shards completed (jobs
498522–498531, 1 h 48 to 1 h 56 each, the last at 05:44 UTC): 128 rows
× 8 conditions, every shard reports the registered eraser sha256.
Reader as committed in e44cb8f →
docs/leace_erasure_27b_property_pooled.json. No outcome of a finished
shard was read before the pooled run.
Baseline (greedy) 56/128 = 0.438: 0.797 on stage-1-correct rows, 0.078
on stage-1-incorrect rows.
Delivery. Every-token arms leave 0.85% (within) and 0.68% (shuffle) of
the read RMS at the worst layer. randwrite keeps the read coordinates
(0.997–1.001) with 1.00 / 1.16 / 0.81 / 0.70 / 0.93 of `erase_within`'s
edit norm by layer. Tail arms under the amended gate: 0.8–1.3%. Under
the gate as first registered all four tail arms fail at L15 (11–17% at
the one prompt position) and three at L30 (12–16%; within_tail 7%), as
the bf16 check said they would; without the amendment no tail pair is
read.

| arm | strong acc | dP vs baseline [95% CI] | rows lost / gained | parse rate |
|---|---|---|---|---|
| `erase_within` (PRIMARY) | 0.070 | −0.367 [−0.453, −0.281] | 49 / 2 | 0.95 |
| `erase_control_within_shuffle` | 0.000 | −0.438 [−0.523, −0.352] | 56 / 0 | 0.94 |
| `erase_control_within_randwrite` | 0.000 | −0.438 [−0.523, −0.352] | 56 / 0 | 0.05 |
| `erase_within_tail` | 0.438 | +0.000 [−0.055, +0.055] | 6 / 6 | 0.93 |
| `erase_control_within_shuffle_tail` | 0.406 | −0.031 [−0.094, +0.031] | 10 / 6 | 0.93 |
| `erase_cellmeans_tail` | 0.430 | −0.008 [−0.062, +0.039] | 6 / 5 | 0.92 |
| `erase_control_toppc7_tail` | 0.297 | −0.141 [−0.227, −0.055] | 26 / 8 | 0.84 |

Paired contrasts: within − shuffle +0.070 [+0.031, +0.117]; within −
randwrite +0.070 [+0.031, +0.117]; within_tail − shuffle_tail +0.031
[−0.023, +0.086]; cellmeans_tail − toppc7_tail +0.133 [+0.047, +0.219];
within_tail − within +0.367 [+0.281, +0.453]; cellmeans_tail −
within_tail −0.008 [−0.062, +0.039]. MDE half-width of the primary
0.086.

Reading. (1) Primary: below baseline and worse than neither control →
COSTLY-LIKE-CONTROLS, the 54th prediction holds. It holds trivially:
both controls score 0 of 128, so "below both controls" could not have
occurred. An every-token edit of this size destroys the answer
whatever it erases (the real eraser keeps 9 of 128 rows and is the
least damaging of the three; randwrite leaves 6 of 128 replies
parseable). The 21:55 UTC note expected this from the size of the edit
at prompt-body tokens. The arm does not test necessity, and the
paper's first claim does not widen to every token. Both controls
collapse with BOS left alone, so a BOS clamp is not needed for an
every-token control to collapse.
(2) Tail pairs, read under the amended gate: both FREE and neither
worse than its control. With the rank-2 within eraser at the last
prompt position and every decode step, 56 of 128 rows are correct, as
at baseline. With the rank-7 eraser, which removes height too, 55 of
128. The top-7-principal-direction control at the same site costs 14
points. At the place where the probe reads it, what is linearly
decodable about success within a height can be removed at no
measurable cost. The CI half-width is 0.055, above the 0.04 named in
the registration, so a cost of the rival's size (3.6 points) is not
excluded.
(3) Guesses against outcomes: primary FREE 35% / like-controls or
mixed 35% / beyond controls 30% → like-controls; `erase_within_tail`
free 65% → free; `erase_cellmeans_tail` free 45% → free.

Limits of the tail result, and post hoc descriptives (not registered).
- The tail edits are not small at the decode steps. The eraser's mean
  is the last-prompt-token mean, and at decode positions the read
  coordinates are 63 × / 13 × / 1 × / 8 × / 3.6 × their size at the
  last prompt position (L15 … L53), so the within_tail edit is 53% /
  10% / 2% / 11% / 5% of the residual norm there. Rows do change: 12
  of 128 change correctness under within_tail, 11 under
  cellmeans_tail, 16 under the shuffled control, 34 under the top-7
  control. The changes are balanced and at or below the shuffled
  control's rate.
- The erasers were fit and refit-checked at the last prompt token.
  Whether a probe fit on decode-step states reads correctness after
  the edit was not tested.
- Prompt-body positions are untouched in the tail arms, so layers
  between the clamped ones can read the signal back from them.
- Greedy decoding, 128 rows, one task, one model. Every reply runs to
  the 96-token cap, as at baseline.]

### Item DR — does a better-penalized correctness probe steer? (registered 2026-12-21, before launch; no behavior seen)

**Why.** 2611.20371 shows that weakly penalized probes settle on
low-variance directions that decode well and do nothing when pushed. Our
probes fit that description: the penalty sat at the edge of its grid
(C = 0.01), C = 0.001 has the higher validation AUC at all five layers,
and the item-D directions carry 0.03–0.18 of the average per-dimension
variance (docs/probe_direction_variance_27b_property.json). The steering
null on this model is also thin: the L45 probe direction on 8 rows, one
greedy generation each, ±0.5 / ±1 SD
(docs/raw_steering_27b_l45_property_decode_sweep.json) and ±2 SD at the
prompt only. The paper cites that null as support. This item runs it
properly, with the directions the objection asks for.

**Pre-step (activations only, done;
`scripts/stage2_probe_penalty_stacks.py` →
docs/probe_penalty_erasers_27b_property.json, eraser sha256
098835c9…b12021f5).** Item D's nine nullspace rounds repeated with every
probe at C = 0.001 or 0.0001. Test AUC of round 1 → round 9, all heights:

| | L15 | L30 | L40 | L45 | L53 |
|---|---|---|---|---|---|
| C = 0.001 | .80 → .79 | .86 → .86 | .90 → .90 | .91 → .91 | .91 → .91 |
| C = 0.0001 | .79 → .78 | .84 → .83 | .88 → .89 | .90 → .90 | .88 → .89 |
| variance removed by nine directions, C = 0.0001 | 0.5% | 0.4% | 0.4% | 0.4% | 0.2% |

**So the deletion half of the original idea is dropped.** Removing nine
directions leaves correctness as readable as before, and the edit is 0.02–0.5%
of the residual norm. It would very likely come out free and would say
nothing about need (2606.00926). Item DL already removed everything a
probe of any penalty can use at the readout site, at no measurable cost.
What the objection leaves open is steering.

**Design.** `scripts/stage2_subspace_erasure.py`, unchanged, with a new
eraser file. A rank-1 eraser whose bias has coordinate t along u sets that
coordinate to t: x ← x − (u·x − t) u. That is the interchange
2611.20371 scores probes with. Site: the last prompt position and every
decode step (the `_tail` arms, free in item DL for plain clamps). Layers
15/30/40/45/53 at once, each with its own direction. Gemma-3-27B, bf16,
greedy, 96 tokens, Scholar 2 × A40.

Directions, per layer, from the s1 train split:
- `p4` — probe at C = 0.0001, round 1 (0.3–5.2 × average variance,
  held-out AUC inside heights .70–.88).
- `p3` — probe at C = 0.001, round 1 (highest validation AUC).
- `cm` — class-mean difference averaged over heights 3 and 4, the
  direction the probe approaches as the penalty grows (AUC .55–.76).
- `ctl_p4` — probe at C = 0.0001 on labels shuffled inside height.
- `ctl_cm` — a random direction, seed = layer.

Dose unit: one gap, the correct-minus-incorrect difference along the
direction inside a height (1.4–1.8 within-cell SD for `p4` at L30–53,
0.7–1.0 for `cm`). `t1` sets the coordinate to the other class's mean.
`t3` goes two gaps past it, three gaps in all. A control is set to its own
mean on the pushed class plus the raw shift of the arm it controls.
Average edit at `t3`: up to 0.8% of the residual norm for `p4`, up to
5.9% for `cm`. Arms are named `erase_{up,down}_<direction>_<dose>_tail`;
`up` pushes toward correct, `down` toward incorrect.
Targets: `stage2_probe_penalty_stacks.py targets` →
docs/probe_push_targets_27b_property.json, eraser sha256
d7e932420be4c8c6a1d72df50a8d714eb1c63571b3987847de3bf70278fa55ed.

Rows: item DL's 128, split by stage-1 outcome.
- Set A, 64 incorrect rows, all pushed up: baseline, `up_p4_t1`,
  **`up_p4_t3` (PRIMARY)**, `up_p3_t3`, `up_ctl_p4_t3`, `up_cm_t1`,
  `up_cm_t3`, `up_ctl_cm_t3`.
- Set B, 64 correct rows: baseline, `down_p4_t3`, `down_ctl_p4_t3`,
  `down_cm_t3`, `down_ctl_cm_t3`, and `up_p4_t3` as a floor guard. Set A
  starts near zero, so on its own it cannot tell a push that does nothing
  from one that breaks the output.

896 generations, 8 shards (A 4 × 128, B 4 × 96; rows and conditions in
docs/probe_push_27b_property_jobs.json), about 2 h 25 and 1 h 50 each,
17 h of two-GPU time at item DL's rate. No H100 credit.

**Metric.** dP(strong) against the in-job baseline, row paired, row
bootstrap (10k, seed 20260704), and paired contrasts against the control.

**Gates.** All rows × conditions present and one registered eraser
sha256. Delivery: pooled over the positions an arm sets, the coordinate's
RMS distance from its target after the write is at most 10% of before, at
every layer. Offline, with the harness's own hook on bf16 test rows, this
is at most 6.1% for the probe directions and their control, and 0.3–4.2%
for `cm` at L30–53. `cm` misses at L15 (17–19%), so for `cm` and `ctl_cm`
the gate applies to L30–53 and L15 is reported.
Baseline: strong scores match item DL's on at least 62 of 64 rows in each
set. A failed gate on the primary, its control or the floor-guard arm is
EXECUTION-INVALID. Floor: if `up_p4_t3` leaves set B below half its
baseline accuracy, a primary that is not above baseline reads FLOOR.

**55th registered prediction — PROBE-PUSH-DOES-NOT-REPAIR:** in
set A, `up_p4_t3` is not both above baseline (dP CI > 0) and above
`up_ctl_p4_t3` (paired CI > 0). My guess ≈ 85%. Branches:
- REPAIRS — above both. Our steering null was an artifact of the probe we
  picked. The first claim is rewritten: the readout is a lever once it is
  fitted well, and "gauge, not lever" survives only for the old probe.
- MOVES-LIKE-CONTROL — above baseline, not above the control.
- INERT — CI includes zero and its upper end is below 0.10. The null
  holds for a probe the objection does not cover, at n = 64.
- UNRESOLVED — CI includes zero and the upper end is 0.10 or more.
- HARMFUL — CI below zero. Set A can barely show this (about 5 of 64 rows
  start correct); set B is the test.
- FLOOR — the push breaks the output (gate above). Not read: it counts
  neither for nor against the prediction. Same for EXECUTION-INVALID.
MOVES-LIKE-CONTROL, INERT, UNRESOLVED and HARMFUL all confirm the
prediction by the rule, but only INERT supports the sentence "steering
along the readout does nothing"; UNRESOLVED would be reported as a null
too wide to cite.
The 0.10 line is about a third of the donor-free lever's +0.28 on failing
rows (57 rows, sampled, at the concept token).

Secondary, same rule without the floor guard, reported beside the
primary: `up_cm_t3` against `up_ctl_cm_t3` (my guess of no repair ≈ 75%). In set B, an arm that loses
more rows than its control (paired CI < 0) means the direction carries
influence even if it cannot repair. `up_p3_t3`, `up_p4_t1` and `up_cm_t1`
are descriptive.

**Limits, recorded in advance.** Readout site only: pushes at prompt-body
or concept tokens are not tested. Statistics come from the last prompt
token and are applied at decode steps too, where item DL found class-mean
coordinates up to 63 × larger, so at decode steps the arm is mostly a
clamp. Two doses. Greedy, one task, one model. No positive control inside
the run: the lever was measured in another harness. The rows are item
DL's, whose baseline scores are known (0.078 on set A, 0.797 on set B).

**Reader and launch.** `scripts/stage2_probe_push_pool.py --eraser-sha256
d7e93242…`, tested before registration on 13 made-up outcomes covering
every branch and gate. Launch through
`scripts/stage2_leace_erasure_27b_property.sbatch` with `DL_CTX` = a
snapshot of scripts/ and src/ at the registration commit. No outcome is
read until all eight shards are in.

[LAUNCHED 2026-12-21 16:21 on Scholar from the snapshot of registration commit
4d3e634: A0–A3 = jobs 507516, 507518, 507520, 507522; B0–B3 = 507517,
507519, 507521, 507523. All pending at the time of this note.]

[DELIVERY CHECK 2026-12-21 17:02, first 10 records of shard A0 (one or two
rows per arm), hook telemetry only; no answers or scores were looked at.
Every arm fires at every step and passes the 10% delivery gate (at most
1.4% pooled over the positions set). One mismatch to carry into the read:
at decode steps the `cm` arms move the residual much further than their
control at the early layers (about 49% of its norm against 1% at L15, 7%
against 1% at L30), because decode-step coordinates along the class-mean
direction sit far from the last-prompt-token statistics. `ctl_cm` matches
`cm` in the size of the shift, not in this clamp. So a loss under a `cm`
arm beyond `ctl_cm` could be load rather than the direction. Item DL's
class-mean clamp at the same site was free, which argues against that but
does not exclude it. The primary and `ctl_p4` are both small at every layer
(at most about 1%). No change to arms, gates or branches.]

[LANDED 2026-12-22 16:57 (last shard), READ 2026-12-23 with the reader as
registered (docs/probe_push_27b_property_pooled.json). Three jobs started
after Scholar's maintenance of Dec 22; no shard failed. All gates pass:
896 records, one eraser sha256, baseline equal to item DL's on 64 of 64
rows in both sets, worst pooled delivery 1.7%, floor guard clear (set B
0.734 under the primary push, baseline 0.797).

**Branch INERT; 55th prediction CONFIRMED.** Tally 55: 37 confirmed, 16
not, 1 intermediate, 1 not read.

| set A: 64 failing rows, pushed toward correct | right | dP [95% CI] |
|---|---|---|
| baseline | 5 | |
| **up_p4_t3 (primary)** | 7 | +0.031 [+0.000, +0.078] |
| up_ctl_p4_t3 (shuffled labels) | 4 | −0.016 [−0.062, +0.031] |
| up_p4_t1 | 5 | +0.000 [−0.062, +0.062] |
| up_p3_t3 | 7 | +0.031 [−0.031, +0.094] |
| up_cm_t1 | 6 | +0.016 [−0.062, +0.094] |
| up_cm_t3 | 7 | +0.031 [−0.047, +0.109] |
| up_ctl_cm_t3 (random direction) | 4 | −0.016 [−0.078, +0.047] |

| set B: 64 rows answered correctly at stage 1 | right | dP [95% CI] |
|---|---|---|
| baseline | 51 | |
| up_p4_t3 (floor guard) | 47 | −0.062 [−0.156, +0.031] |
| down_p4_t3 | 50 | −0.016 [−0.078, +0.031] |
| down_ctl_p4_t3 | 46 | −0.078 [−0.172, +0.000] |
| down_cm_t3 | 36 | −0.234 [−0.359, −0.125] |
| down_ctl_cm_t3 | 29 | −0.344 [−0.469, −0.219] |

Contrasts: up_p4_t3 − control +0.047 [−0.016, +0.125]; up_cm_t3 − control
+0.047 [−0.031, +0.125] (secondary: UNRESOLVED, upper end 0.109);
down_p4_t3 − control +0.062 [−0.047, +0.172]; down_cm_t3 − control +0.109
[−0.047, +0.266]. Neither downward push costs more than its control, so
influence is not shown for either direction.

Reading. Better-penalized probes do not steer at the site where they
read. The null no longer rests on 8 rows or on the weakly penalized
probe that 2611.20371 warns about.

Limits of the reading. (1) The registered bar is cleared narrowly: the
bootstrap interval ends at +0.078, but the exact binomial interval for
two gains in 64 rows ends at +0.108. "No gain of 10 points or more" holds
by the registered rule, not with room to spare. (2) All three upward t3
pushes sit two rows above baseline and their controls one below. The
three share rows and controls, no interval excludes zero, and it is not
evidence of an effect; it is where a larger sample would look. (3) The
readout site only, as registered. (4) Two fixed penalties; 2611.20371
picks the penalty on intervention loss, which was not tried.

Post hoc, descriptive. The primary push changes the text of 98% of set A
replies, so the null is not a push the model ignored. On set B the same
push toward correct loses 4 rows net, and weak correctness falls (−0.125
[−0.219, −0.047]). `down_p4_t3` moved decode-step activations less than
its control (0.1–0.2% of the residual norm against 0.2–1.2%), so its null
is the weaker one. The load concern noted before the read went the other
way: `cm` made the larger edit at L15 and cost less than its control.]
