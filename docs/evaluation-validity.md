# Evaluation validity and reporting

This page records the threats to validity in our evaluation and the rules we
follow when a result is used to choose a checkpoint or a release. It exists
because the project now improves in fractions of a percentage point, where
run-to-run noise and repeated use of one test set are the same size as the
effects we are trying to measure. It also records what the literature says about
each threat, and what we changed after the December 2026 review.

The short version:

- A single training run is one draw. Report seeds and variance.
- A test set can be reused only a limited number of times before it becomes a
  selection set.
- FLORES `≤20`-character items are truncated sentences, not real short messages.
- `bs`/`hr` is a label-definition question, not a data-volume question.
- Our hash table is two orders of magnitude smaller than fastText's; capacity is
  an open hypothesis, decided by a training run.

## 1. Run-to-run variance (seeds)

**What the literature says.** Bouthillier et al., *Accounting for Variance in
Machine Learning Benchmarks* (MLSys 2021), model the whole benchmarking process
and show that uncontrolled factors — data sampling, weight initialisation,
augmentation, hyperparameter search — "can impact these measures and dominate
the meaningful difference between the methods". They recommend randomising every
source of variation, reporting the variance, and deciding between methods by the
probability that one outperforms the other in a single run, not by comparing
averages. Dodge et al., *Show Your Work* (EMNLP 2019), make the NLP version of
the same point: "test-set performance scores alone are insufficient for drawing
accurate conclusions about which model performs best"; they report expected
validation performance as a function of the tuning budget.

**What we have.** Every experiment A–G is one seed. McNemar and the bootstrap
interval measure sampling noise on the test items, not variation between
trainings. Two measurements of that variation:

- Exp F's control A, trained with the v22 recipe on the rebuilt corpus, is
  **+0.07 pp** above v22 on FLORES devtest full sentences — the same difference
  v23 shows. The word-row gain is the part that survives the control:
  **+2.28 pp at ≤20 characters** over A.
- A deliberate second seed of the v23 recipe (`--seed 43`) is worse than seed 42
  on **every** devtest slice: −0.10 pp full, −0.14 at ≤20, −0.06 at 21–50,
  −0.09 at 51–100, −0.11 above 100. The run-to-run spread is therefore about
  0.1–0.15 pp, and it can be systematic rather than random.

That second result changes how small wins are read: in
[v23 versus GlotLID](glotlid-comparison.md), the +1.33 pp short-text lead
survives a bad seed, while the +0.16 pp full-sentence lead does not.

**Rule.** From 2026-12-04, an effect smaller than 0.3 pp on a slice needs either
two seeds of the variant or one seed plus a second-seed control of the recipe it
is compared against. A single-run win of 0.1–0.2 pp is reported as "not
distinguishable from run variance", not as an improvement.

## 2. Reusing the test set

**What the literature says.** Dwork et al., *The Reusable Holdout* (Science
2015), formalise the problem: "reusing a holdout set adaptively multiple times
can easily lead to overfitting to the holdout set itself", and give mechanisms
for controlled reuse. Kapoor and Narayanan, *Leakage and the Reproducibility
Crisis in ML-based Science* (Patterns 2023), survey 20 papers across 17 fields
that found leakage, collectively affecting 329 papers, and argue that reporting
must make the train/selection/test separation explicit.

**What we have.** FLORES **dev** selects the epoch and the acceptance thresholds;
devtest is described as reporting-only. In practice, experiments A–G were each
evaluated on devtest, and the v23 release was chosen after seeing those numbers.
The paired statistics are correct, but the set is no longer untouched: repeated
reporting is an implicit selection channel.

**Rule.** Devtest remains the release-reporting set, but a new decision — another
release, a new architecture, a data change — is not justified by a devtest delta
alone. We need one untouched set per decision. The candidate is a product set
(Section 6), collected once and scored once.

## 3. Short-text proxies

The `≤20` slice is built from FLORES sentences truncated at 20 characters on a
word boundary (`tools/evaluate_flores.py`), plus their 50- and 100-character
prefixes. This is a useful stress test, and it is where E1.0 helped most, but it
is not a sample of real short messages: no abbreviations, no typos, no
identifiers, no chat syntax, and the prefix always starts at the beginning of a
well-formed sentence.

**Consequence.** A `≤20` gain is evidence that the feature bag works with less
text, not evidence that the product handles short messages better. Product short
text must be measured on product data.

## 4. Label definitions: Bosnian and Croatian

`bs`, `hr` and `sr` are separate ISO 639-3 codes but also members of the `hbs`
(Serbo-Croatian) macrolanguage, and FLORES translates the same sentences into
Bosnian and Croatian norms. The ceiling is low for everyone: NLLB lid218e reaches
F1 0.596 for `bs` and 0.734 for `hr` on devtest. FastSpell reports F1 0.370 for
`bs`, 0.541 for `hr` and 0.493 for `sr`, against **0.983 for the `hbs`
macrolanguage**. OpenLID-v3 merged several indistinguishable clusters and added a
`not-a-language` class; its authors conclude that effort belongs in better
annotated data for the group, not in a hierarchical model.

Our v23 raw accuracy is 71.3% for `bs` and 73.0% for `hr`, with accepted coverage
of 2.6% and 5.6%: the product effectively withholds both unless it is sure.

**Decision (2026-12-04, product).** The product does not need to distinguish
`bs` from `hr`. A swap between them is therefore a group-level result, not two
independent errors, and buying curated BCMS data (E2.3) is off the queue. The API
still returns both codes. The same question is still open for `ms`/`id`, which
are mutually intelligible and remain our largest accepted confusion.

## 5. Capacity and hash collisions

Our table has 131,072 buckets for character 1–5-grams plus whole words. fastText
(Joulin et al., 2016) uses the hashing trick with "10M bins if we only used
bigrams, and 100M otherwise". GlotLID trains with 1M buckets for more than 2,000
labels; LiteLID increased that to 2M for 125 labels and notes that collisions at
1M for 2,000+ labels "may explain some of GlotLID's erroneous predictions".

So 131k is two orders of magnitude below fastText's space and eight times below
GlotLID's. The table is certainly overfull at 131k; Exp C also showed that bucket
count and embedding width trade off (262k × 32 matched 131k × 64 in parameters and
gained +0.23 pp at ≤20 but lost 0.11 pp above 100 characters).

**Consequence.** "More buckets will help" is plausible but unproven. A collision
census cannot settle it: with tens of millions of distinct features, both 131k and
262k are overfull, and what matters is whether *frequent* and *discriminative*
features collide. Only a training run with a seed control decides it (E2.1).

## 6. Reporting checklist

Every future experiment note states:

1. **Seeds.** How many, and whether a second-seed control exists.
2. **Selection.** What chose the checkpoint and the epoch (FLORES dev), and how
   many times devtest was read.
3. **Holdout.** Which set is untouched for this decision.
4. **Raw and calibrated.** Raw accuracy at 100% coverage, and coverage/accepted
   precision with the fitted policy. A product model is the calibrated one.
5. **Short text.** Both the FLORES prefix slice and, when available, real short
   messages.
6. **Label definitions.** Any merge/group/top-2 decision, and who made it.
7. **Product set.** Results on the held-out product sample, not only FLORES.

**Product set (P1).** The only product evaluation today is 84 AI-authored,
human-unverified tickets. A set of 300–500 real, human-labelled support tickets,
collected once and never used for tuning, would say more about the product than
another +0.2 pp on FLORES. It is a human-cost task, not a compute task.

## 7. What changed after the review

- The v23 full-sentence claim was corrected: the +0.07 pp over v22 also appears
  in the control without word rows, so it is the corpus rebuild, not E1.0
  ([Exp F](experiments.md)).
- A seed-control rule was added to the research plan; a second seed of the v23
  recipe is the next experiment.
- E0.3 was narrowed to a frequency-weighted diagnostic for E2.2, not a gate for
  E2.1.
- E1.2 (distillation) is explicitly queued as the cheaper content lever before
  more architecture work.
- `bs`/`hr` moved from "buy data" to a product decision, then licensing.

## References

- Bouthillier et al. *Accounting for Variance in Machine Learning Benchmarks*.
  MLSys 2021. arXiv:2103.03098.
- Dodge et al. *Show Your Work: Improved Reporting of Experimental Results*.
  EMNLP 2019. arXiv:1909.03004.
- Dwork et al. *The Reusable Holdout: Preserving Validity in Adaptive Data
  Analysis*. Science 2015. arXiv:1506.02629.
- Kapoor, Narayanan. *Leakage and the Reproducibility Crisis in ML-based
  Science*. Patterns 2023. arXiv:2207.07048.
- Joulin et al. *Bag of Tricks for Efficient Text Classification*. EACL 2017.
  arXiv:1607.01759.
- Kargaran et al. *GlotLID*. Findings of EMNLP 2023. arXiv:2310.16248.
- Radoła et al. *Improving Language Identification for Code-Switched Utterances
  with Integer Linear Programming* (LiteLID). Findings of EMNLP 2026.
  arXiv:2609.05099.
- Fedorova et al. *OpenLID-v3*. VarDial 2026. arXiv:2602.13139.
- Bañón et al. *FastSpell*. LREC-COLING 2024.
- Internal: [experiments](experiments.md), [label-noise audit](label-noise-audit.md),
  [model card](model-card.md).
