# Controlled experiments for R2-1, R2-4, R3-1, R3-5

Run completed 17 October 2026. This report concerns the four comments about
methodological novelty and the contribution of individual components. It does
not replace the main nested benchmark. No manuscript or response file was
changed during this run.

## Design and validation

- Five primary datasets; the frozen ten outer folds, fold-local Min–Max
  scaling, inner-selected ReSQu `L,C`, and five outer seeds (0–4) were reused.
  Ecoli was excluded because its two-instance minority class prevents the same
  nested procedure.
- The matched-pair control has 1,500 fold/seed/mode records: four single rules,
  an equal-count fixed pair-to-rule mapping, and an equal-count shuffled
  mapping. Eligible unequal-label pairs were held fixed within Strategies 1/2;
  eligible equal-label pairs were held fixed within Strategies 3/4. The fixed
  and shuffled mixtures used exactly the same pairs in exactly the same
  column positions, changing only difference/sum rule assignment within each
  pair category.
- The common-output control has 1,250 fold/seed/model records. ReSQu, CDELM,
  CSELM, MELM, and DELM hidden constructors were fitted at the same selected
  `L,C`; their hidden outputs were then refitted with the same sigmoid,
  one-hot targets, and pseudoinverse cutoff. This removes output coding and
  solver as explanations for *this* construction-only comparison. It does not
  harmonize the separate MetaDELM/MetaMELM ensemble architecture.
- A separate post hoc `C=1000` matched-pair check has 1,500 records. It holds
  each fold's selected `L` but overrides the selected `C`; it is a numerical
  diagnostic, not a primary performance estimate.
- All records are complete with no duplicate fold/seed/mode keys. The new
  common-output ReSQu Weighted-F1 matches every archived ReSQu outer score
  exactly (maximum difference 0 across all five datasets). Code, dataset
  hashes, package versions, and selected-C counts are in `RUN_MANIFEST.json`.

## Matched-pair rule control

Mean held-out Weighted-F1, averaged over five seeds within each outer fold:

| Dataset | Equal fixed | Equal shuffled | Best single rule | Best single F1 |
|---|---:|---:|---|---:|
| WaveformEW | 0.8545 | 0.8555 | Strategy 1 | 0.8612 |
| BreastCancer | 0.9669 | 0.9683 | Strategy 2 | 0.9688 |
| Madelon | 0.5729 | 0.5663 | Strategy 1 | 0.5748 |
| Hill-Valley | 0.8885 | 0.8816 | Strategy 4 | 0.9133 |
| Digits | 0.9779 | 0.9775 | Strategy 1 | 0.9816 |

Shuffled minus fixed ranges from -0.0069 to +0.0014 across datasets. None of
the five paired outer-fold contrasts is significant even before Holm
adjustment (raw p from 0.1309 to 0.6953). These observations do not support
an improvement caused by shuffling rule assignments. A pure hidden-column
permutation is mathematically invariant; the new test specifically varies
which already sampled pair receives a difference versus sum rule.

The equal-count mixture is not the top mean F1 configuration on any of these
five datasets in this fixed-capacity diagnostic. A single-rule winner is
dataset dependent. The control therefore cannot support a general superiority
or an irreducible four-rule synergy claim. The twenty-five exploratory paired
fold contrasts are in `table_pairs_contrasts.csv`; overlapping CV training
sets limit inferential interpretation.

## Common-output hidden-construction control

| Dataset | ReSQu | CDELM | CSELM | MELM | DELM |
|---|---:|---:|---:|---:|---:|
| WaveformEW | 0.8535 | 0.8586 | 0.8631 | 0.8603 | 0.8622 |
| BreastCancer | 0.9694 | 0.9665 | 0.9669 | 0.9677 | 0.9674 |
| Madelon | 0.5740 | 0.5717 | 0.3799 | 0.5768 | 0.5823 |
| Hill-Valley | 0.8888 | 0.7283 | 0.9357 | 0.8434 | 0.7248 |
| Digits | 0.9787 | 0.9826 | 0.9859 | 0.9838 | 0.9811 |

CSELM exceeds ReSQu on WaveformEW, Hill-Valley, and Digits under the common
output layer. ReSQu exceeds it on BreastCancer and Madelon. The Madelon CSELM
collapse is sensitive to forcing the ReSQu-selected `C` onto CSELM; the
separately inner-tuned author-aligned CSELM benchmark reports 0.5880 instead.
Use the separately tuned Table 10 for the fair end-to-end ranking and this
table only for the hidden-construction control. The supplied DELM MATLAB file
has a commented unequal-class selection loop and has not been directly
executed against this Python port. The common-output fit-time records include
the constructors' original solve followed by the harmonized solve, so they
must not be used for efficiency comparisons.

## Post hoc cutoff diagnostic

Holding `C=1000` throughout changes the results markedly: the fixed mixture
drops from 0.8885 to 0.5618 on Hill-Valley and from 0.9779 to 0.9346 on
Digits. Some sum-only variants also collapse at this cutoff. Thus the
single-rule ranking depends on the output-weight cutoff; the selected-C
results above should not be generalized across solver settings.

## What these experiments resolve

- **R2-1 / R3-1:** A construction-only comparison under a shared output layer
  is now available. Together with the separately tuned close-method table,
  it supports describing ReSQu as a specified combination of existing rules,
  without claiming broad superiority or a new constraint equation.
- **R2-4 / R3-5:** The matched-pair controls isolate the difference/sum rule
  assignment more tightly than the original ablation. They show no consistent
  gain from shuffling and no consistent advantage for the four-rule mixture.
  The component evidence is now explicit, but it argues for a restrained
  conclusion rather than a stronger claim.

Direct MATLAB-versus-Python output agreement for the author code and a
fully harmonized meta-ensemble experiment remain unverified. These limits
should be stated in the manuscript and response if the new diagnostics are
incorporated.
