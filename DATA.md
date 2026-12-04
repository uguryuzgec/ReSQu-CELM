# Data files

These are the six unchanged CSV files from the local
`IntelELM/intelelm/data/cls` directory used in the revision run. They are
numeric, have no header row, and put the class label in the last column.

| File | Rows | Model features | Classes | SHA-256 |
| --- | ---: | ---: | ---: | --- |
| `BreastCancer.csv` | 699 | 9 | 2 | `bef99a25326296b87719f20eb342bb0f1b6afd41c6d67a4e0b02bca241143855` |
| `Digits.csv` | 1,797 | 64 | 10 | `d5184e8cf6476c79e2cf1f8845e9ba96550927fc74f013c376ec45b4eb07d703` |
| `ecoli.csv` | 336 | 7 | 7 | `6941138ad8b8d0558aa8d41bf81433ec0d971d50a9c0a1c5ef59bacd739a4bf5` |
| `Hill-valley.csv` | 645 | 100 | 2 | `aef4c4a469398c999efffd26f90d043f2a244d99e63852bf366d276215e27dda` |
| `Madelon.csv` | 2,600 | 500 | 2 | `da9d9ebffb1f2e4a1e6dd9ff635098274aaea7b76821e6869dda8caf70d2370e` |
| `WaveformEW.csv` | 5,000 | 40 | 3 | `98911aee4ec829536a9884ae8f523a73da3557857a9a2d86ccb95a959c66d1f7` |

`BreastCancer.csv` has one additional first column containing a sample ID.
The runner removes it from predictors and groups folds by ID. Its underlying
dataset is [Breast Cancer Wisconsin (Original)](https://archive.ics.uci.edu/dataset/15/breast+cancer+wisconsin+original).

For the other five files, the available provenance in this project is the
[IntelELM data collection](https://github.com/thieu1995/IntelELM/tree/master/intelelm/data/cls).
The hashes pin the exact local copies used in the experiments.

The local `ecoli.csv` merges the original `im` and `imS` labels into seven
classes. Its rarest class has two rows, so its repeated two-fold evaluation
uses prespecified settings and is reported separately from the five nested
cross-validation datasets.

The separately evaluated `Dry_Bean_Dataset.arff` is the original UCI Dry Bean
file (13,611 rows, 16 measured features, seven classes), SHA-256
`b2a4a76a2aedfb8ed415adfc1bfc70b5f202cb00cb72e500766e364c14834014`.
Source: [UCI Dry Bean dataset](https://archive.ics.uci.edu/dataset/602/dry%2Bbean),
DOI `10.24432/C50S4B`, licensed CC BY 4.0. The ARFF was not modified.
