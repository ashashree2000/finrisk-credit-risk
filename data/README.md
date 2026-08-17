# Data Acquisition — Home Credit Default Risk

## Source

Kaggle competition: **Home Credit Default Risk**
https://www.kaggle.com/competitions/home-credit-default-risk/data

This is the original, legitimate source for this project. No synthetic data,
no unrelated datasets, and no preprocessed/third-party mirrors are used.

## Why this must be downloaded manually

The automated development environment used to build this project runs in a
network-restricted sandbox that cannot reach `kaggle.com` (it is not on the
sandbox's domain allowlist), and Kaggle requires an authenticated account
even when the network is open. So the dataset must be downloaded by hand
(or via the Kaggle CLI on **your own machine**, not inside the sandbox) and
placed into `data/raw/`.

## Option A — Manual download via the website (simplest)

1. Create a free Kaggle account if you don't have one: https://www.kaggle.com
2. Go to https://www.kaggle.com/competitions/home-credit-default-risk/data
3. Click **"Join Competition"** / accept the competition rules if prompted
   (Kaggle requires this before it will let you download files, even though
   the competition itself is closed).
4. Click **"Download All"**. This downloads a single zip
   (`home-credit-default-risk.zip`, roughly 0.7 GB compressed).
5. Unzip it, then copy the CSVs directly into `data/raw/` (no subfolders).

## Option B — Kaggle API / CLI (on your own machine)

```bash
pip install kaggle
# Get an API token from https://www.kaggle.com/settings -> "Create New Token"
# This downloads kaggle.json — place it at ~/.kaggle/kaggle.json (chmod 600)

kaggle competitions download -c home-credit-default-risk -p data/raw/
cd data/raw && unzip home-credit-default-risk.zip && rm home-credit-default-risk.zip
```

Never commit `kaggle.json` to git — it is already covered by `.gitignore`.

## Expected files in `data/raw/`

| File | Purpose |
|---|---|
| `application_train.csv` | Current loan applications with known outcome (`TARGET`) |
| `application_test.csv` | Current loan applications to be scored (no `TARGET`) |
| `bureau.csv` | Applicant's previous credits reported to the Credit Bureau |
| `bureau_balance.csv` | Monthly balance history of the bureau credits |
| `previous_application.csv` | Applicant's previous loan applications at Home Credit |
| `POS_CASH_balance.csv` | Monthly snapshots of previous POS/cash loans |
| `credit_card_balance.csv` | Monthly snapshots of previous credit card loans |
| `installments_payments.csv` | Repayment history for previous credits at Home Credit |
| `HomeCredit_columns_description.csv` | Official column-level data dictionary (included in the Kaggle zip) |
| `sample_submission.csv` | Kaggle submission format (not used for this project's modeling) |

## After placing the files

Tell the assistant the files are in place (or just leave them there — the
ingestion pipeline in `src/ingestion/` checks for them automatically) so
Phase 1 validation and database loading can proceed.

## Checksums

Not published by Kaggle for this competition, so exact-checksum validation
isn't possible. Instead, `src/ingestion/validate_files.py` validates each
file by expected row-count order of magnitude, required key columns, and
`TARGET` distribution once the files are present — see
`reports/phase_1/PHASE_1_VALIDATION.md` once generated.
