-- =============================================================================
-- FinRisk — Phase 2 SQL feature engineering
-- =============================================================================
-- Builds `applicant_features`: one row per SK_ID_CURR, combining application-
-- time fields with independently-aggregated historical features from every
-- other raw table. See reports/phase_2/FEATURE_PROPOSAL.md for the full
-- justification of every feature, and reports/phase_2/FEATURE_CATALOG.md for
-- the final as-built catalog.
--
-- ARCHITECTURE (per project rule: aggregate each source independently, then
-- LEFT JOIN back to application on SK_ID_CURR — never chain historical
-- tables together with INNER JOIN before aggregating):
--
--   application_base
--   bureau_features            (bureau, grouped by sk_id_curr directly)
--   bureau_balance_features    (bureau_balance -> bureau -> sk_id_curr; SAFE + ABLATION variants)
--   previous_application_features (previous_application, grouped by sk_id_curr directly)
--   pos_features                (pos_cash_balance, grouped by sk_id_curr directly -- NOT via previous_application, see note below)
--   credit_card_features        (credit_card_balance, grouped by sk_id_curr directly -- NOT via previous_application, see note below)
--   installment_features        (installments_payments, grouped by sk_id_curr directly)
--   applicant_features          (final: application_base LEFT JOIN every *_features view)
--
-- NOTE on orphan keys (Phase 1 §3/§8): pos_cash_balance, credit_card_balance,
-- and installments_payments all carry SK_ID_CURR directly on the raw table.
-- They are aggregated by SK_ID_CURR directly rather than by first joining to
-- previous_application on SK_ID_PREV, because that join would silently drop
-- 3.41% / 28.20% / 9.19% of rows respectively (measured orphan rates against
-- previous_application.SK_ID_PREV) even though those rows belong to real,
-- still-existing applicants.
--
-- Tested and validated against DuckDB (this environment's working database,
-- see database/README.md). Written in ANSI-SQL-compatible syntax intended to
-- also run on PostgreSQL 16 unmodified; NOT yet executed against a live
-- Postgres server (see reports/phase_2/PHASE_2_REPORT.md).
-- =============================================================================


-- -----------------------------------------------------------------------------
-- 1. application_base: selected + derived application-time features.
--    Grain: SK_ID_CURR (already unique -- no aggregation).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE VIEW application_base AS
WITH app AS (
    -- Explicit column lists (not SELECT *) so this UNION ALL aligns by name,
    -- not position -- application_test has no TARGET column, and a
    -- positional SELECT * union here would silently misalign every column
    -- after it. Only the columns application_base actually uses are listed.
    SELECT
        sk_id_curr, target,
        amt_income_total, amt_credit, amt_annuity, amt_goods_price,
        name_contract_type, code_gender, flag_own_car, flag_own_realty,
        cnt_children, cnt_fam_members, name_income_type, name_education_type,
        name_family_status, name_housing_type, region_population_relative,
        region_rating_client, days_birth, days_employed, own_car_age,
        days_registration, days_id_publish, days_last_phone_change,
        ext_source_1, ext_source_2, ext_source_3,
        flag_document_2, flag_document_3, flag_document_4, flag_document_5,
        flag_document_6, flag_document_7, flag_document_8, flag_document_9,
        flag_document_10, flag_document_11, flag_document_12, flag_document_13,
        flag_document_14, flag_document_15, flag_document_16, flag_document_17,
        flag_document_18, flag_document_19, flag_document_20, flag_document_21,
        obs_30_cnt_social_circle, def_30_cnt_social_circle,
        amt_req_credit_bureau_year, hour_appr_process_start,
        TRUE AS is_train_flag
    FROM application_train
    UNION ALL
    SELECT
        sk_id_curr, NULL AS target,
        amt_income_total, amt_credit, amt_annuity, amt_goods_price,
        name_contract_type, code_gender, flag_own_car, flag_own_realty,
        cnt_children, cnt_fam_members, name_income_type, name_education_type,
        name_family_status, name_housing_type, region_population_relative,
        region_rating_client, days_birth, days_employed, own_car_age,
        days_registration, days_id_publish, days_last_phone_change,
        ext_source_1, ext_source_2, ext_source_3,
        flag_document_2, flag_document_3, flag_document_4, flag_document_5,
        flag_document_6, flag_document_7, flag_document_8, flag_document_9,
        flag_document_10, flag_document_11, flag_document_12, flag_document_13,
        flag_document_14, flag_document_15, flag_document_16, flag_document_17,
        flag_document_18, flag_document_19, flag_document_20, flag_document_21,
        obs_30_cnt_social_circle, def_30_cnt_social_circle,
        amt_req_credit_bureau_year, hour_appr_process_start,
        FALSE AS is_train_flag
    FROM application_test
)
SELECT
    sk_id_curr                                                       AS sk_id_curr,
    target                                                           AS target,
    is_train_flag                                                    AS is_train,

    amt_income_total                                                 AS amt_income_total,
    amt_credit                                                       AS amt_credit,
    amt_annuity                                                      AS amt_annuity,
    amt_goods_price                                                  AS amt_goods_price,
    name_contract_type                                               AS name_contract_type,
    code_gender                                                      AS code_gender,
    flag_own_car                                                     AS flag_own_car,
    flag_own_realty                                                  AS flag_own_realty,
    cnt_children                                                     AS cnt_children,
    cnt_fam_members                                                  AS cnt_fam_members,
    name_income_type                                                 AS name_income_type,
    name_education_type                                              AS name_education_type,
    name_family_status                                               AS name_family_status,
    name_housing_type                                                AS name_housing_type,
    region_population_relative                                       AS region_population_relative,
    region_rating_client                                             AS region_rating_client,

    (-1.0 * days_birth) / 365.25                                     AS age_years,

    -- DAYS_EMPLOYED sentinel handling (raw column left untouched elsewhere;
    -- see reports/phase_2/DATA_CLEANING_DECISIONS.md)
    CASE WHEN days_employed = 365243 THEN NULL ELSE days_employed END AS days_employed_clean,
    CASE WHEN days_employed = 365243 THEN 0 ELSE 1 END                AS is_employed,

    -- OWN_CAR_AGE left as-is (raw); null is structural for FLAG_OWN_CAR='N',
    -- see DATA_CLEANING_DECISIONS.md
    own_car_age                                                      AS own_car_age,

    days_registration                                                AS days_registration,
    days_id_publish                                                  AS days_id_publish,
    days_last_phone_change                                           AS days_last_phone_change,

    ext_source_1                                                     AS ext_source_1,
    ext_source_2                                                     AS ext_source_2,
    ext_source_3                                                     AS ext_source_3,
    (COALESCE(ext_source_1, 0) + COALESCE(ext_source_2, 0) + COALESCE(ext_source_3, 0))
        / NULLIF((CASE WHEN ext_source_1 IS NOT NULL THEN 1 ELSE 0 END
                + CASE WHEN ext_source_2 IS NOT NULL THEN 1 ELSE 0 END
                + CASE WHEN ext_source_3 IS NOT NULL THEN 1 ELSE 0 END), 0) AS ext_source_mean,

    (COALESCE(flag_document_2,0)  + COALESCE(flag_document_3,0)  + COALESCE(flag_document_4,0)
   + COALESCE(flag_document_5,0)  + COALESCE(flag_document_6,0)  + COALESCE(flag_document_7,0)
   + COALESCE(flag_document_8,0)  + COALESCE(flag_document_9,0)  + COALESCE(flag_document_10,0)
   + COALESCE(flag_document_11,0) + COALESCE(flag_document_12,0) + COALESCE(flag_document_13,0)
   + COALESCE(flag_document_14,0) + COALESCE(flag_document_15,0) + COALESCE(flag_document_16,0)
   + COALESCE(flag_document_17,0) + COALESCE(flag_document_18,0) + COALESCE(flag_document_19,0)
   + COALESCE(flag_document_20,0) + COALESCE(flag_document_21,0))              AS document_count,

    obs_30_cnt_social_circle                                         AS obs_30_cnt_social_circle,
    def_30_cnt_social_circle                                         AS def_30_cnt_social_circle,
    def_30_cnt_social_circle / NULLIF(obs_30_cnt_social_circle, 0)   AS social_circle_default_ratio,

    amt_req_credit_bureau_year                                       AS amt_req_credit_bureau_year,
    hour_appr_process_start                                          AS hour_appr_process_start,

    amt_credit / NULLIF(amt_income_total, 0)                         AS credit_to_income_ratio,
    amt_annuity / NULLIF(amt_income_total, 0)                        AS annuity_to_income_ratio,
    amt_credit / NULLIF(amt_goods_price, 0)                          AS credit_to_goods_ratio,
    amt_income_total / NULLIF(cnt_fam_members, 0)                    AS income_per_family_member,
    amt_annuity / NULLIF(amt_credit, 0)                              AS annuity_to_credit_ratio
FROM app;


-- -----------------------------------------------------------------------------
-- 2. bureau_features: external credit bureau history, grain SK_ID_CURR.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE VIEW bureau_features AS
SELECT
    sk_id_curr                                                        AS sk_id_curr,
    COUNT(*)                                                          AS bureau_credit_count,
    SUM(CASE WHEN credit_active = 'Active' THEN 1 ELSE 0 END)         AS bureau_active_count,
    SUM(CASE WHEN credit_active = 'Closed' THEN 1 ELSE 0 END)         AS bureau_closed_count,
    SUM(CASE WHEN credit_active = 'Bad debt' THEN 1 ELSE 0 END)       AS bureau_bad_debt_count,
    SUM(CASE WHEN credit_active = 'Active' THEN 1 ELSE 0 END) * 1.0
        / NULLIF(COUNT(*), 0)                                         AS bureau_active_ratio,
    SUM(CASE WHEN credit_type = 'Consumer credit' THEN 1 ELSE 0 END)  AS bureau_consumer_credit_count,
    SUM(CASE WHEN credit_type = 'Credit card' THEN 1 ELSE 0 END)      AS bureau_credit_card_count,
    SUM(CASE WHEN credit_type = 'Car loan' THEN 1 ELSE 0 END)         AS bureau_car_loan_count,
    SUM(CASE WHEN credit_type = 'Mortgage' THEN 1 ELSE 0 END)         AS bureau_mortgage_count,
    SUM(amt_credit_sum)                                               AS bureau_total_credit_sum,
    SUM(amt_credit_sum_debt)                                          AS bureau_total_debt,
    SUM(amt_credit_sum_debt) / NULLIF(SUM(amt_credit_sum), 0)         AS bureau_debt_to_credit_ratio,
    SUM(amt_credit_sum_overdue)                                       AS bureau_total_overdue,
    MAX(amt_credit_max_overdue)                                       AS bureau_max_overdue_ever,
    SUM(CASE WHEN amt_credit_sum_overdue > 0 THEN 1 ELSE 0 END)       AS bureau_overdue_credit_count,
    SUM(cnt_credit_prolong)                                           AS bureau_prolonged_count,
    MAX(days_credit)                                                  AS bureau_most_recent_credit_days,
    MIN(days_credit)                                                  AS bureau_oldest_credit_days,
    AVG(CASE WHEN days_credit_enddate IS NOT NULL
             THEN days_credit_enddate - days_credit END)              AS bureau_avg_credit_duration_days
FROM bureau
GROUP BY sk_id_curr;


-- -----------------------------------------------------------------------------
-- 3. bureau_balance_features: monthly bureau-credit status history.
--    bureau_balance has no SK_ID_CURR -- roll up to SK_ID_BUREAU first, join
--    to bureau (many-to-one, no row multiplication) to get SK_ID_CURR, then
--    re-aggregate. 11.43% of bureau_balance rows (orphaned SK_ID_BUREAU, not
--    present in `bureau`) are unavoidably excluded here -- see Phase 1 §8 and
--    reports/phase_2/PHASE_2_REPORT.md.
--
--    SAFE variant: MONTHS_BALANCE < 0 only (strictly before current application).
--    ABLATION variant: MONTHS_BALANCE <= 0 (includes the ambiguous month-0
--    snapshot, 2.24% of bureau_balance rows -- see Phase 1 §6/§9 and
--    reports/phase_2/LEAKAGE_DECISIONS.md).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE VIEW bureau_balance_by_bureau AS
SELECT
    sk_id_bureau                                                      AS sk_id_bureau,
    -- SAFE (< 0)
    SUM(CASE WHEN months_balance < 0 THEN 1 ELSE 0 END)                                       AS months_observed_safe,
    SUM(CASE WHEN months_balance < 0 AND status IN ('1','2','3','4','5') THEN 1 ELSE 0 END)    AS dpd_months_safe,
    SUM(CASE WHEN months_balance < 0 AND status IN ('3','4','5') THEN 1 ELSE 0 END)            AS severe_dpd_months_safe,
    MAX(CASE WHEN months_balance < 0 THEN
            CASE status WHEN '1' THEN 1 WHEN '2' THEN 2 WHEN '3' THEN 3
                        WHEN '4' THEN 4 WHEN '5' THEN 5 ELSE 0 END
        END)                                                                                   AS max_status_severity_safe,
    -- ABLATION (<= 0)
    SUM(CASE WHEN months_balance <= 0 THEN 1 ELSE 0 END)                                       AS months_observed_ablation,
    SUM(CASE WHEN months_balance <= 0 AND status IN ('1','2','3','4','5') THEN 1 ELSE 0 END)   AS dpd_months_ablation,
    SUM(CASE WHEN months_balance <= 0 AND status IN ('3','4','5') THEN 1 ELSE 0 END)           AS severe_dpd_months_ablation,
    MAX(CASE WHEN months_balance <= 0 THEN
            CASE status WHEN '1' THEN 1 WHEN '2' THEN 2 WHEN '3' THEN 3
                        WHEN '4' THEN 4 WHEN '5' THEN 5 ELSE 0 END
        END)                                                                                   AS max_status_severity_ablation
FROM bureau_balance
GROUP BY sk_id_bureau;

CREATE OR REPLACE VIEW bureau_balance_features AS
SELECT
    b.sk_id_curr                                                      AS sk_id_curr,
    SUM(bb.months_observed_safe)                                      AS bb_months_observed_safe,
    SUM(bb.dpd_months_safe)                                           AS bb_dpd_months_count_safe,
    SUM(bb.severe_dpd_months_safe)                                    AS bb_severe_dpd_months_count_safe,
    SUM(bb.dpd_months_safe) * 1.0 / NULLIF(SUM(bb.months_observed_safe), 0) AS bb_dpd_ratio_safe,
    MAX(bb.max_status_severity_safe)                                  AS bb_max_status_severity_safe,

    SUM(bb.months_observed_ablation)                                  AS bb_months_observed_ablation,
    SUM(bb.dpd_months_ablation)                                       AS bb_dpd_months_count_ablation,
    SUM(bb.severe_dpd_months_ablation)                                AS bb_severe_dpd_months_count_ablation,
    SUM(bb.dpd_months_ablation) * 1.0 / NULLIF(SUM(bb.months_observed_ablation), 0) AS bb_dpd_ratio_ablation,
    MAX(bb.max_status_severity_ablation)                              AS bb_max_status_severity_ablation
FROM bureau_balance_by_bureau bb
INNER JOIN bureau b ON b.sk_id_bureau = bb.sk_id_bureau  -- many-to-one, safe: each bb row maps to exactly one bureau row
GROUP BY b.sk_id_curr;


-- -----------------------------------------------------------------------------
-- 4. previous_application_features: prior Home Credit applications, grain SK_ID_CURR.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE VIEW previous_application_features AS
SELECT
    sk_id_curr                                                        AS sk_id_curr,
    COUNT(*)                                                          AS prev_app_count,
    SUM(CASE WHEN name_contract_status = 'Approved' THEN 1 ELSE 0 END)     AS prev_approved_count,
    SUM(CASE WHEN name_contract_status = 'Refused' THEN 1 ELSE 0 END)      AS prev_refused_count,
    SUM(CASE WHEN name_contract_status = 'Canceled' THEN 1 ELSE 0 END)     AS prev_canceled_count,
    SUM(CASE WHEN name_contract_status = 'Unused offer' THEN 1 ELSE 0 END) AS prev_unused_offer_count,
    SUM(CASE WHEN name_contract_status = 'Approved' THEN 1 ELSE 0 END) * 1.0
        / NULLIF(COUNT(*), 0)                                         AS prev_approval_rate,
    SUM(CASE WHEN name_contract_status = 'Refused' THEN 1 ELSE 0 END) * 1.0
        / NULLIF(COUNT(*), 0)                                         AS prev_refusal_rate,
    SUM(CASE WHEN name_contract_type = 'Cash loans' THEN 1 ELSE 0 END)      AS prev_cash_loan_count,
    SUM(CASE WHEN name_contract_type = 'Consumer loans' THEN 1 ELSE 0 END)  AS prev_consumer_loan_count,
    SUM(CASE WHEN name_contract_type = 'Revolving loans' THEN 1 ELSE 0 END) AS prev_revolving_loan_count,
    AVG(amt_application)                                              AS prev_avg_amt_application,
    AVG(amt_credit)                                                   AS prev_avg_amt_credit,
    SUM(amt_credit)                                                   AS prev_total_amt_credit,
    AVG(amt_credit / NULLIF(amt_application, 0))                      AS prev_avg_credit_to_application_ratio,
    AVG(amt_down_payment)                                             AS prev_avg_down_payment,
    AVG(amt_annuity)                                                  AS prev_avg_annuity,
    AVG(cnt_payment)                                                  AS prev_avg_cnt_payment,
    MAX(days_decision)                                                AS prev_most_recent_days
FROM previous_application
GROUP BY sk_id_curr;


-- -----------------------------------------------------------------------------
-- 5. pos_features: previous POS/cash loan monthly history, grain SK_ID_CURR.
--    Aggregated directly (not via previous_application) -- see file header note.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE VIEW pos_features AS
SELECT
    sk_id_curr                                                        AS sk_id_curr,
    COUNT(DISTINCT sk_id_prev)                                        AS pos_loan_count,
    COUNT(*)                                                          AS pos_record_count,
    AVG(sk_dpd)                                                       AS pos_avg_dpd,
    MAX(sk_dpd)                                                       AS pos_max_dpd,
    SUM(CASE WHEN sk_dpd > 0 THEN 1 ELSE 0 END) * 1.0
        / NULLIF(COUNT(*), 0)                                         AS pos_dpd_incidence,
    SUM(CASE WHEN sk_dpd >= 30 THEN 1 ELSE 0 END) * 1.0
        / NULLIF(COUNT(*), 0)                                         AS pos_severe_dpd_incidence,
    SUM(CASE WHEN name_contract_status = 'Active' THEN 1 ELSE 0 END) * 1.0
        / NULLIF(COUNT(*), 0)                                         AS pos_active_ratio,
    SUM(CASE WHEN name_contract_status = 'Completed' THEN 1 ELSE 0 END) * 1.0
        / NULLIF(COUNT(*), 0)                                         AS pos_completed_ratio,
    AVG(cnt_instalment_future)                                        AS pos_avg_instalments_remaining,
    MAX(cnt_instalment_future)                                        AS pos_max_instalments_remaining
FROM pos_cash_balance
GROUP BY sk_id_curr;


-- -----------------------------------------------------------------------------
-- 6. credit_card_features: previous credit-card monthly history, grain SK_ID_CURR.
--    Aggregated directly (not via previous_application) -- see file header note
--    (28.20% orphan rate is the largest in the dataset, Phase 1 §3).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE VIEW credit_card_features AS
SELECT
    sk_id_curr                                                        AS sk_id_curr,
    COUNT(DISTINCT sk_id_prev)                                        AS cc_account_count,
    COUNT(*)                                                          AS cc_record_count,
    AVG(amt_balance)                                                  AS cc_avg_balance,
    MAX(amt_balance)                                                  AS cc_max_balance,
    AVG(amt_credit_limit_actual)                                      AS cc_avg_credit_limit,
    AVG(amt_balance / NULLIF(amt_credit_limit_actual, 0))             AS cc_avg_utilization,
    MAX(amt_balance / NULLIF(amt_credit_limit_actual, 0))             AS cc_max_utilization,
    AVG(amt_payment_total_current)                                    AS cc_avg_payment,
    AVG(amt_drawings_atm_current)                                     AS cc_avg_drawings_atm,
    SUM(CASE WHEN sk_dpd > 0 THEN 1 ELSE 0 END) * 1.0
        / NULLIF(COUNT(*), 0)                                         AS cc_dpd_incidence,
    MAX(sk_dpd)                                                       AS cc_max_dpd,
    SUM(CASE WHEN name_contract_status = 'Active' THEN 1 ELSE 0 END) * 1.0
        / NULLIF(COUNT(*), 0)                                         AS cc_active_ratio
FROM credit_card_balance
GROUP BY sk_id_curr;


-- -----------------------------------------------------------------------------
-- 7. installment_features: actual Home Credit repayment history, grain SK_ID_CURR.
--    Aggregated directly (9.19% orphan rate against previous_application, Phase 1 §3).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE VIEW installment_features AS
WITH base AS (
    SELECT
        sk_id_curr                                                        AS sk_id_curr,
        amt_instalment,
        amt_payment,
        days_instalment,
        days_entry_payment,
        (days_entry_payment - days_instalment)                        AS payment_delay
    FROM installments_payments
),
most_recent AS (
    SELECT sk_id_curr, payment_delay,
           ROW_NUMBER() OVER (PARTITION BY sk_id_curr ORDER BY days_instalment DESC) AS rn
    FROM base
    WHERE payment_delay IS NOT NULL
)
SELECT
    b.sk_id_curr                                                      AS sk_id_curr,
    COUNT(*)                                                          AS inst_count,
    SUM(b.amt_instalment)                                             AS inst_total_prescribed,
    SUM(b.amt_payment)                                                AS inst_total_paid,
    SUM(b.amt_payment) / NULLIF(SUM(b.amt_instalment), 0)             AS inst_payment_completion_ratio,
    SUM(b.amt_instalment) - SUM(COALESCE(b.amt_payment, 0))           AS inst_total_shortfall,
    AVG(b.payment_delay)                                              AS inst_avg_payment_delay,
    MAX(b.payment_delay)                                              AS inst_max_payment_delay,
    SUM(CASE WHEN b.payment_delay > 0 THEN 1 ELSE 0 END)              AS inst_late_payment_count,
    SUM(CASE WHEN b.payment_delay > 0 THEN 1 ELSE 0 END) * 1.0
        / NULLIF(SUM(CASE WHEN b.payment_delay IS NOT NULL THEN 1 ELSE 0 END), 0) AS inst_late_payment_ratio,
    SUM(CASE WHEN b.payment_delay > 30 THEN 1 ELSE 0 END)             AS inst_severe_late_count,
    SUM(CASE WHEN b.amt_payment < b.amt_instalment THEN 1 ELSE 0 END) AS inst_underpayment_count,
    SUM(CASE WHEN b.amt_payment < b.amt_instalment THEN 1 ELSE 0 END) * 1.0
        / NULLIF(SUM(CASE WHEN b.amt_payment IS NOT NULL THEN 1 ELSE 0 END), 0)   AS inst_underpayment_ratio,
    SUM(CASE WHEN b.amt_payment IS NULL THEN 1 ELSE 0 END)            AS inst_unpaid_record_count,
    AVG(b.amt_instalment)                                             AS inst_avg_instalment_amt,
    MAX(CASE WHEN mr.rn = 1 THEN mr.payment_delay END)                AS inst_most_recent_delay
FROM base b
LEFT JOIN most_recent mr ON mr.sk_id_curr = b.sk_id_curr AND mr.rn = 1
GROUP BY b.sk_id_curr;


-- -----------------------------------------------------------------------------
-- 8. applicant_features: final analytical table. One row per SK_ID_CURR.
--    application_base LEFT JOIN every *_features view -- never inner-joined,
--    so no current application is ever dropped for lacking history.
--    Count-type columns from historical views default to 0 (structural
--    absence = "no history"); ratio/avg/max/min columns are left NULL
--    (genuinely unknown) -- see reports/phase_2/DATA_CLEANING_DECISIONS.md.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE applicant_features AS
SELECT
    ab.*,

    COALESCE(bf.bureau_credit_count, 0)        AS bureau_credit_count,
    COALESCE(bf.bureau_active_count, 0)        AS bureau_active_count,
    COALESCE(bf.bureau_closed_count, 0)        AS bureau_closed_count,
    COALESCE(bf.bureau_bad_debt_count, 0)      AS bureau_bad_debt_count,
    bf.bureau_active_ratio,
    COALESCE(bf.bureau_consumer_credit_count, 0) AS bureau_consumer_credit_count,
    COALESCE(bf.bureau_credit_card_count, 0)   AS bureau_credit_card_count,
    COALESCE(bf.bureau_car_loan_count, 0)      AS bureau_car_loan_count,
    COALESCE(bf.bureau_mortgage_count, 0)      AS bureau_mortgage_count,
    bf.bureau_total_credit_sum,
    bf.bureau_total_debt,
    bf.bureau_debt_to_credit_ratio,
    bf.bureau_total_overdue,
    bf.bureau_max_overdue_ever,
    COALESCE(bf.bureau_overdue_credit_count, 0) AS bureau_overdue_credit_count,
    bf.bureau_prolonged_count,
    bf.bureau_most_recent_credit_days,
    bf.bureau_oldest_credit_days,
    bf.bureau_avg_credit_duration_days,

    COALESCE(bbf.bb_months_observed_safe, 0)      AS bb_months_observed_safe,
    COALESCE(bbf.bb_dpd_months_count_safe, 0)     AS bb_dpd_months_count_safe,
    COALESCE(bbf.bb_severe_dpd_months_count_safe, 0) AS bb_severe_dpd_months_count_safe,
    bbf.bb_dpd_ratio_safe,
    bbf.bb_max_status_severity_safe,
    COALESCE(bbf.bb_months_observed_ablation, 0)  AS bb_months_observed_ablation,
    COALESCE(bbf.bb_dpd_months_count_ablation, 0) AS bb_dpd_months_count_ablation,
    COALESCE(bbf.bb_severe_dpd_months_count_ablation, 0) AS bb_severe_dpd_months_count_ablation,
    bbf.bb_dpd_ratio_ablation,
    bbf.bb_max_status_severity_ablation,

    COALESCE(pf.prev_app_count, 0)             AS prev_app_count,
    COALESCE(pf.prev_approved_count, 0)        AS prev_approved_count,
    COALESCE(pf.prev_refused_count, 0)         AS prev_refused_count,
    COALESCE(pf.prev_canceled_count, 0)        AS prev_canceled_count,
    COALESCE(pf.prev_unused_offer_count, 0)    AS prev_unused_offer_count,
    pf.prev_approval_rate,
    pf.prev_refusal_rate,
    COALESCE(pf.prev_cash_loan_count, 0)       AS prev_cash_loan_count,
    COALESCE(pf.prev_consumer_loan_count, 0)   AS prev_consumer_loan_count,
    COALESCE(pf.prev_revolving_loan_count, 0)  AS prev_revolving_loan_count,
    pf.prev_avg_amt_application,
    pf.prev_avg_amt_credit,
    pf.prev_total_amt_credit,
    pf.prev_avg_credit_to_application_ratio,
    pf.prev_avg_down_payment,
    pf.prev_avg_annuity,
    pf.prev_avg_cnt_payment,
    pf.prev_most_recent_days,

    COALESCE(posf.pos_loan_count, 0)           AS pos_loan_count,
    COALESCE(posf.pos_record_count, 0)         AS pos_record_count,
    posf.pos_avg_dpd,
    posf.pos_max_dpd,
    posf.pos_dpd_incidence,
    posf.pos_severe_dpd_incidence,
    posf.pos_active_ratio,
    posf.pos_completed_ratio,
    posf.pos_avg_instalments_remaining,
    posf.pos_max_instalments_remaining,

    COALESCE(ccf.cc_account_count, 0)          AS cc_account_count,
    COALESCE(ccf.cc_record_count, 0)           AS cc_record_count,
    ccf.cc_avg_balance,
    ccf.cc_max_balance,
    ccf.cc_avg_credit_limit,
    ccf.cc_avg_utilization,
    ccf.cc_max_utilization,
    ccf.cc_avg_payment,
    ccf.cc_avg_drawings_atm,
    ccf.cc_dpd_incidence,
    ccf.cc_max_dpd,
    ccf.cc_active_ratio,

    COALESCE(instf.inst_count, 0)              AS inst_count,
    instf.inst_total_prescribed,
    instf.inst_total_paid,
    instf.inst_payment_completion_ratio,
    instf.inst_total_shortfall,
    instf.inst_avg_payment_delay,
    instf.inst_max_payment_delay,
    instf.inst_late_payment_count,
    instf.inst_late_payment_ratio,
    instf.inst_severe_late_count,
    instf.inst_underpayment_count,
    instf.inst_underpayment_ratio,
    instf.inst_unpaid_record_count,
    instf.inst_avg_instalment_amt,
    instf.inst_most_recent_delay

FROM application_base ab
LEFT JOIN bureau_features bf               ON bf.sk_id_curr = ab.sk_id_curr
LEFT JOIN bureau_balance_features bbf      ON bbf.sk_id_curr = ab.sk_id_curr
LEFT JOIN previous_application_features pf ON pf.sk_id_curr = ab.sk_id_curr
LEFT JOIN pos_features posf                ON posf.sk_id_curr = ab.sk_id_curr
LEFT JOIN credit_card_features ccf         ON ccf.sk_id_curr = ab.sk_id_curr
LEFT JOIN installment_features instf       ON instf.sk_id_curr = ab.sk_id_curr;
