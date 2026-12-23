# Bibliography — Gauge, Not Lever (living doc, started 2026-07-06)

One entry per source: ID · what it shows · where we cite it · verification
provenance (which sweep verified quotes: L1 = July-4 litreview, L2 = July-5
novelty check, L3 = Codex disconfirmation sweep; UNV = not yet
quote-verified — verify before the camera-ready). Keep sorted within
sections; add new sources here FIRST, then cite.

## A. Co-closest rivals (readable-but-unsteerable; §1, §4 block 1)

- **2605.05715** — "Decodable but Not Corrected": failure decodable 71.6%,
  29 linear-steering configs null, LEACE erasure destructive −3.6pp →
  entanglement account. Our item D discriminates it. [L1]
- **2604.13068** — detection-without-correction in 7/7 models incl.
  Qwen-2.5; clean negative. [L1]
- **2605.23315** — coins "epiphenomenal correctness" (cross-model CKA
  convergence; top-PC ablation 1.5–5.5%). Cite at first use of the word.
  [L1]
- **2610.25464 Nwadike et al.** — "On Reasoning Correctness Directions":
  3M-parameter model on ChainSearch; on-track status decodable, probe /
  mean-difference / optimised directions all fail to improve reasoning.
  Fourth readable-but-unsteerable entry; bib key `reasoningdirs2026`;
  cited in §4 block 1. [arXiv abstract 2026-12-03; UNV]

## B. Diff-in-means / steering-for-reasoning lineage (§4 block 2)

- **2601.19847 AdaRAS** — mean-diff Reasoning-Critical MLP neurons,
  Qwen3-1.7B/4B; AIME-24 +13, HumanEval +21; failure-probe gating (AUROC
  0.8347). Closest overall; gauge-gating precedent. [L2]
- **2509.18116 ALS** — raw full-dim class-mean, penultimate layer,
  per-token; MATH-500 76→91 (3.5→68.5 degraded prompt). Their raw vector
  works where ours nulls. [L2]
- **2505.12189 Valentino et al.** — diff-in-means from correct vs
  content-bias-incorrect syllogism runs; +15% (K-CAST variant); static
  per-model results mixed. [L2]
- **2604.05655** — trajectory steering; mid-reasoning correctness
  predictor (ROC-AUC 0.87) gates rank-32 PCA steering on 12.3% of GSM8K;
  hardest-slice gains ~8pts. Also correlational-probing background. [L2]
- **2509.23799 SAE-RSV** — raw diff-in-means vectors 93.6% noise; SAE
  filtering improves 45.6→56.4%. Filtering helps ≠ necessary. [L2]
- **2510.05498 PDS** — CoT-prototype prompt-contrast steering, GSM8K
  68→74; no outcome labels. [L2]
- **2506.15882 Fractional Reasoning** — PC1 of prompt contrasts,
  20-strength ensembles. [L2]
- **2405.09719 SEA** — spectral editing for truthfulness; HURTS GSM8K
  (−1.52). Verified NOT prior art (refuted 0-3 twice). [L2]
- **2306.03341 ITI (Li et al.)** — truthfulness intervention lineage
  root; truthfulness/helpfulness tradeoff. [L3]

- **2612.23653 Tang, Wang, Lu & Tao** — "Beyond Voting" (MBCC): one
  fixed direction from the mean gradient of the reference-vs-recurring-
  wrong-answer margin, added at the last prompt token over five layers;
  Pass@10 +2.80 pp macro over 12 context-QA settings (probe direction
  +0.04, endpoint difference +0.21); 1,160 instances gained, 433 lost;
  random −0.4 and reversed −23.1 on Qwen×MuSiQue. Reference answers
  needed to build it, none at inference. No erasure test. Bib key
  `branchcontrast2026`; cited in §4 block 2. [arXiv HTML 2026-12-21,
  cited numbers checked]

## C. Steering-rigor critiques (§4 block 4; appendix checklist)

- **2407.12404 Tan et al.** — per-input anti-steerability under aggregate
  gains → our per-row deltas (16↑/0↓). [L3]
- **2410.17245 Pres et al.** — evaluation-protocol critique → our
  parse-conditional + weak-match endpoints. [L3]
- **2501.17148 AxBench** — prompting outperforms steering → our
  self-consistency 0.000 / best-of-8 0.192 baselines. [L3]
- **2505.22637 Braun et al.** — item-level sign/coherence diagnostics.
  [L3]
- **2507.11771 Ali et al.** — CAA shrinks with model size; our 27B result
  runs against the trend. [L3]
- **2411.07213 Brumley et al.** — ICV unpredictability/brittleness →
  limitations. [L3]
- **2406.15518 Stickland et al.**; **2411.11296 O'Brien et al.** — side
  effects on general capabilities → limitations. [L3]
- **2312.06681 CAA (Panickssery)**; **2308.10248 ActAdd (Turner)** —
  technique roots + token-separation confound notes. [L3]
- **2406.11717 Arditi et al.** — refusal single direction; add-direction
  side effects. [L3]
- **2602.06801** — steering-vector non-identifiability → "an identified
  sufficient channel" wording. [L3]
- **2605.05973 Xu et al.** — winner's-curse in layer/scale search → our
  provenance discipline. [L3]
- **Gelman & Carlin 2014** — Type-S/M errors at small n → stats sidebar.
  [L3]

## D. Methods bar & precedents (§3, §4 block 3)

- **2611.20371 Emneby, Yocum & Allen** — "Pretty Linear Liars"
  (NeurIPS'26 workshop): unregularized regression probes load on
  low-variance directions that decode best and are inert under
  intervention; ridge with the penalty picked on intervention loss lands
  near the DAS direction. Theory covers regression probes on continuous
  targets, one LLM (Llama-2-7B). Applies to item D's probes (see
  docs/probe_direction_variance_27b_property.json); answered for steering
  by item DR (probes at C = 0.001 and 0.0001 do not repair). Bib key
  `linearliars2026`; cited in §4 block 3 and §erasure. [arXiv HTML
  2026-12-21, cited claims checked]
- **2507.08802** — causal-abstraction vacuity (NeurIPS'25 spotlight) →
  state encoding assumptions explicitly. [L1]
- **2511.04638** — harmless vs pernicious divergence; behavioral
  null-space vocabulary (ICLR'26 oral). [L1]
- **2506.11673** — mean-projection/LEACE over INLP (ACL'25 Findings) →
  item-D operation choice. [L1]
- **2606.00926 Jiang** — "Refit the Probe: Single-Direction Ablation Is
  Not a Necessity Test": a refit probe recovers after the probe's whole
  row space is deleted, so neither a large nor a near-zero task drop
  shows necessity; INLP scored against matched-dimension random
  subspaces reverses inertness conclusions. The foil for item D, which
  meets the control half and not the convergence half (refit AUC
  0.71–0.87 behind the 9-direction stack). Bib key `refitprobe2026`;
  cited in §3 methods bar, §erasure, limits. [arXiv abstract
  2026-12-03; UNV]
- **2311.17030 Makelov, Lange & Nanda** — subspace-patching illusions;
  **2401.12631 Wu et al.** — counterpoint. [L1]
- **2504.05419**, **2602.06022 CORAL** — correlational correctness
  probing background. [L1]
- **2509.06608**, **2505.15634**, **2506.18167** — low-rank causal
  carrier precedents. [L1]
- **2604.03867** — per-input optimal steering layers; **2605.03907** —
  token-position-dependent steering. [L1]

## E. Concurrent convergence (§4 block 5)

- **Anthropic, transformer-circuits.pub/2026/workspace** — "Verbalizable
  Representations Form a Global Workspace": J-space carries 6-7% of
  variance yet is causally dominant (59% vs 5% swaps; non-J → 0 under
  clamping); decodable-but-inert cases; "ignition" commitment at relative
  depth 0.38–0.92. Cite as convergence; differentiate on variable/repair/
  controls. Also methodologically load-bearing for the Qwen mystery
  (§6/next paper): Tuned Lens (linear regression on states) substantially
  underperforms J-Lens — linear probes under-read consumption-staged
  content (see qwen_jspace_connection.md). [WebFetch summary 2026-07-06;
  UNV — verify quotes against the page before camera-ready]
- **Nanda, "A review of Anthropic's Global Workspace paper"
  (lesswrong.com/posts/zFJ3ZdQwrTWE9jT5S)** — independent skeptical
  review endorsing the core claim ("overwhelming amount of evidence for
  the existence of this cognitive space") with a **Qwen 3.6 27B
  replication** (Jacobians to penultimate layer, 25 Pile prompts, 128
  tokens; most probing/causal effects reproduce, weaker but positive;
  poetry/arithmetic fail on capability grounds). Cite: (i) as
  third-party validation of the workspace machinery in the Qwen family;
  (ii) for the explicit probing-vs-Jacobian reading distinction; (iii)
  for the cheap replication recipe our J-aware F(i)-analog would use.
  [WebFetch summary 2026-07-07; UNV — verify quotes before camera-ready]
- **2610.21708 Zavattari, Tommasi & Prencipe** — "Human Interventions as
  Labels": agent over-asking, five eligible models; in four families
  the belief "the request is unambiguous" is decodable, causally inert
  and orthogonal to the decision; a learned direction flips 72–100% of
  held-out over-asks. One behaviour, no erasure test. Bib key
  `interventionlabels2026`; cited in §4 block 5. [arXiv abstract
  2026-12-03; UNV]
- **2609.18080 Tiwari et al.** — "Decodability is Not Causality"
  (Gemma2-9B): probe-aligned and gradient-sensitive SAE feature
  rankings overlap ~12%; shared features flip the output up to 27% vs
  6% probe-only and 1% random. Bib key `decodnotcausal2026`; cited in
  §4 block 5. [arXiv abstract 2026-12-03; UNV]
- **2606.29490 Kumaran** — "Reported Confidence in LLMs Tracks
  Commitment More Than Correctness": verbal confidence predicts
  commit / abstain better than correctness; in Gemma 3 and 4 the two
  are approximately orthogonal. Bib key `kumaran2026`; cited in the
  discussion's verbal-channel paragraph. [arXiv abstract 2026-12-03;
  UNV]

- **2612.00761 Jin et al.** — "Knowing Without Saying" (NeurIPS'26):
  knowledge conflict in multi-hop QA, three 7–8B models × three
  datasets. The probe direction for the final answer preference and the
  unembedding contrast between the two answers are nearly orthogonal;
  suppression along them flips the preference in 0% vs 52.7% of 360
  cases (answers repaired 6.4% vs 15.3%). Stronger suppression reaches
  46.4% repaired and turns 17.5% of correct clean answers wrong. Bib key
  `knowingsaying2026`; cited in §4 block 5. [arXiv HTML 2026-12-21,
  cited numbers checked]
- **2612.01038 Huang, He & Cui** — "Right Fact, Wrong Person": two-hop
  lookups with two people sharing a fact; editing one person's fact
  spills onto the other. Own-token fact intact in 97.8% of spillovers;
  fixed 3D query offsets in 8–20 late heads repair 79–100% in six 7B–32B
  transformers (Gemma3-27B included), random heads 0–3%. Induced errors,
  not natural ones. Bib key `sharedsource2026`; cited in §4 block 5.
  [arXiv HTML 2026-12-21, cited numbers checked]

## F. Task, tooling, and infrastructure

- **2509.03345 InAbHyD / beyond-deduction** (Sun & Saparov; v3 2026-08-26
  retitled "Do Language Models Follow Occam's Razor? An Evaluation of
  Parsimony in Inductive and Abductive Reasoning"; accepted at EMNLP 2026
  main) — task generator, scoring conventions, system prompt (we use the
  upstream v2 conventions). Bib key `inabhyd2025`; cited in §1 and
  §Dataset. [repo; arXiv record 2026-12-02; UNV]
- **TransformerLens** — Gemma intervention harness. [repo]
- **Gemma Scope** — public SAEs for the claim-9 geometry rider. [repo]
- **INLP (Ravfogel et al.)**; **LEACE (Belrose et al.)** — erasure
  operations lineage. [UNV — pull canonical IDs]
- **Gemma 3 / Qwen3.5 model reports**. [UNV]
- **Global workspace theory primary sources (Baars; Dehaene)** — only if
  we lean on the workspace framing; otherwise cite via the Anthropic
  paper. [UNV]

## Maintenance rules

1. New source → entry here first (with sweep provenance), then cite in
   drafts.
2. Before submission: every UNV entry gets a quote-verification pass; the
   scoop re-check appends anything new to §A/§B.
3. Numbers quoted in the paper must match this file's one-liners; if they
   diverge, the pooled verdict docs win and this file gets corrected.
