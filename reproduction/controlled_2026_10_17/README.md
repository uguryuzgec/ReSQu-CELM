# Reviewer component controls (17 October 2026)

The scripts and archived fold/seed CSV records are in this directory. The
original run used `D:\IntelELM`; paths in the archived manifest record that
machine and are not required to read the bundled results.

The primary nested experiment remains frozen. The new controls reuse its outer
folds and its fold-selected ReSQu-CELM `L,C`, so they do not use outer test
labels for model selection. Five seeds (0–4) are evaluated in each fold.

`controlled.py` makes two separate comparisons:

1. **Matched pairs:** the same bank of eligible unequal-label pairs is used
   for Strategies 1/2 and the same bank of equal-label pairs for Strategies
   3/4. The mixed model uses half of each bank. Fixed versus shuffled assigns
   difference/sum rules to those *same* pairs with equal rule counts. Pair
   indices, pair order, `L`, `C`, sigmoid, one-hot targets, and solver remain
   fixed. This isolates rule-to-pair assignment; a pure column permutation
   cannot change the mathematical model. The four single-rule controls also
   reuse their category's pair bank.
2. **Common output layer:** ReSQu, CDELM, CSELM, MELM, and DELM hidden-node
   construction is compared with the same selected `L,C`, sigmoid, one-hot
   target encoding, and pseudoinverse cutoff `1/C`. The MATLAB-aligned hidden
   constructors are copied from the prior audited port. This is a diagnostic
   construction control, not a faithful end-to-end benchmark of the original
   author programs or of the meta ensemble architecture.

Scores are Weighted-F1 on the held-out outer fold. Results are descriptive;
overlapping CV training sets limit formal significance interpretation.

`fixed_c_sensitivity.py` is a **post hoc diagnostic**, using the same pair
banks and selected `L` but setting `C=1000` in every fold. It helps identify
whether extreme pseudoinverse cutoffs drive individual-rule failures. It is
not a replacement for the inner-selected primary `C`.
