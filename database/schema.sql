-- =============================================================================
-- FinRisk — PostgreSQL schema (Phase 1: raw/staging layer)
-- =============================================================================
-- STATUS: CONFIRMED — drafted from published Home Credit Default Risk
-- documentation, then verified column-for-column and row-count-for-row-count
-- against the real CSV files by src/ingestion/inspect_schema.py on
-- 2026-08-16. Zero corrections were required for the 6 tables below. See
-- reports/phase_1/PHASE_1_SCHEMA.md and PHASE_1_VALIDATION.md for the
-- verification evidence.
--
-- The `application` table (from application_train.csv / application_test.csv)
-- has ~122 columns and is intentionally NOT hand-written here — hand-typing
-- that many column names from memory risks silent transcription errors. It is
-- instead generated programmatically from the verified CSV header by
-- src/ingestion/generate_application_schema.py, which emits
-- database/schema_application_generated.sql. That generated file is included
-- at the bottom of this file via psql's \i once it exists.
--
-- All other tables below (bureau, bureau_balance, previous_application,
-- POS_CASH_balance, credit_card_balance, installments_payments) have small,
-- well-documented column sets and are drafted directly, but are still
-- re-diffed against the real headers during ingestion.
--
-- Identifier semantics (documented per project Rule 7):
--   SK_ID_CURR   — surrogate key for one CURRENT loan application. Present in
--                  `application`, and as a foreign key in every historical
--                  table (denormalized back-reference to the current app).
--   SK_ID_BUREAU — surrogate key for one credit reported to the Credit Bureau
--                  (external, non-Home-Credit credit). Primary key of
--                  `bureau`; foreign key in `bureau_balance`.
--   SK_ID_PREV   — surrogate key for one PREVIOUS application at Home Credit
--                  itself. Primary key of `previous_application`; foreign key
--                  in POS_CASH_balance, credit_card_balance, and
--                  installments_payments.
-- =============================================================================

CREATE SCHEMA IF NOT EXISTS finrisk;
SET search_path TO finrisk, public;

-- -----------------------------------------------------------------------------
-- bureau: applicant's credits reported to the Credit Bureau (external to
-- Home Credit). One row per external credit. Source: bureau.csv
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS bureau (
    sk_id_bureau                BIGINT PRIMARY KEY,
    sk_id_curr                  BIGINT NOT NULL,
    credit_active                TEXT,
    credit_currency               TEXT,
    days_credit                  INTEGER,
    credit_day_overdue           INTEGER,
    days_credit_enddate          INTEGER,
    days_enddate_fact             INTEGER,
    amt_credit_max_overdue       NUMERIC,
    cnt_credit_prolong            INTEGER,
    amt_credit_sum                NUMERIC,
    amt_credit_sum_debt           NUMERIC,
    amt_credit_sum_limit          NUMERIC,
    amt_credit_sum_overdue        NUMERIC,
    credit_type                  TEXT,
    days_credit_update            INTEGER,
    amt_annuity                  NUMERIC
);

-- -----------------------------------------------------------------------------
-- bureau_balance: monthly balance/status history for each bureau credit.
-- Source: bureau_balance.csv. No natural single-column PK — composite key.
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS bureau_balance (
    sk_id_bureau     BIGINT NOT NULL,
    months_balance   INTEGER NOT NULL,
    status           TEXT,
    PRIMARY KEY (sk_id_bureau, months_balance)
);

-- -----------------------------------------------------------------------------
-- previous_application: applicant's previous loan applications at Home
-- Credit itself. One row per previous application. Source: previous_application.csv
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS previous_application (
    sk_id_prev                    BIGINT PRIMARY KEY,
    sk_id_curr                    BIGINT NOT NULL,
    name_contract_type             TEXT,
    amt_annuity                    NUMERIC,
    amt_application                NUMERIC,
    amt_credit                     NUMERIC,
    amt_down_payment               NUMERIC,
    amt_goods_price                NUMERIC,
    weekday_appr_process_start     TEXT,
    hour_appr_process_start        INTEGER,
    flag_last_appl_per_contract    TEXT,
    nflag_last_appl_in_day         INTEGER,
    rate_down_payment              NUMERIC,
    rate_interest_primary          NUMERIC,
    rate_interest_privileged       NUMERIC,
    name_cash_loan_purpose         TEXT,
    name_contract_status           TEXT,
    days_decision                  INTEGER,
    name_payment_type              TEXT,
    code_reject_reason              TEXT,
    name_type_suite                 TEXT,
    name_client_type                TEXT,
    name_goods_category             TEXT,
    name_portfolio                  TEXT,
    name_product_type               TEXT,
    channel_type                    TEXT,
    sellerplace_area                 INTEGER,
    name_seller_industry             TEXT,
    cnt_payment                     NUMERIC,
    name_yield_group                 TEXT,
    product_combination              TEXT,
    days_first_drawing               INTEGER,
    days_first_due                   INTEGER,
    days_last_due_1st_version        INTEGER,
    days_last_due                    INTEGER,
    days_termination                 INTEGER,
    nflag_insured_on_approval        INTEGER
);

-- -----------------------------------------------------------------------------
-- pos_cash_balance: monthly snapshots of previous point-of-sale / cash loans.
-- Source: POS_CASH_balance.csv
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS pos_cash_balance (
    sk_id_prev                  BIGINT NOT NULL,
    sk_id_curr                  BIGINT NOT NULL,
    months_balance               INTEGER NOT NULL,
    cnt_instalment                NUMERIC,
    cnt_instalment_future         NUMERIC,
    name_contract_status           TEXT,
    sk_dpd                        INTEGER,
    sk_dpd_def                    INTEGER,
    PRIMARY KEY (sk_id_prev, months_balance)
);

-- -----------------------------------------------------------------------------
-- credit_card_balance: monthly snapshots of previous revolving credit cards.
-- Source: credit_card_balance.csv
-- NOTE: AMT_RECIVABLE is a known misspelling in the *original* Kaggle column
-- name (kept intentionally per project Rule 7 — "do not rename source
-- identifiers/columns unnecessarily"; to be confirmed once the real header
-- is inspected).
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS credit_card_balance (
    sk_id_prev                     BIGINT NOT NULL,
    sk_id_curr                     BIGINT NOT NULL,
    months_balance                  INTEGER NOT NULL,
    amt_balance                     NUMERIC,
    amt_credit_limit_actual          NUMERIC,
    amt_drawings_atm_current         NUMERIC,
    amt_drawings_current              NUMERIC,
    amt_drawings_other_current        NUMERIC,
    amt_drawings_pos_current          NUMERIC,
    amt_inst_min_regularity           NUMERIC,
    amt_payment_current               NUMERIC,
    amt_payment_total_current         NUMERIC,
    amt_receivable_principal          NUMERIC,
    amt_recivable                     NUMERIC,
    amt_total_receivable              NUMERIC,
    cnt_drawings_atm_current          NUMERIC,
    cnt_drawings_current              NUMERIC,
    cnt_drawings_other_current        NUMERIC,
    cnt_drawings_pos_current          NUMERIC,
    cnt_instalment_mature_cum         NUMERIC,
    name_contract_status               TEXT,
    sk_dpd                             INTEGER,
    sk_dpd_def                         INTEGER,
    PRIMARY KEY (sk_id_prev, months_balance)
);

-- -----------------------------------------------------------------------------
-- installments_payments: actual repayment history for previous Home Credit
-- loans (both scheduled and actual payment amounts/dates).
-- Source: installments_payments.csv
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS installments_payments (
    sk_id_prev                BIGINT NOT NULL,
    sk_id_curr                BIGINT NOT NULL,
    num_instalment_version      NUMERIC,
    num_instalment_number        INTEGER,
    days_instalment              NUMERIC,
    days_entry_payment            NUMERIC,
    amt_instalment                NUMERIC,
    amt_payment                    NUMERIC
);

-- -----------------------------------------------------------------------------
-- application: generated dynamically from the real, verified CSV header
-- (122 columns, confirmed 2026-08-16). See:
--   src/ingestion/generate_application_schema.py
--   database/schema_application_generated.sql  (generated DDL, committed)
-- -----------------------------------------------------------------------------
-- \i schema_application_generated.sql
