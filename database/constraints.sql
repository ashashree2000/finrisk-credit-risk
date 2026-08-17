-- =============================================================================
-- FinRisk — Foreign key constraints (Phase 1 staging layer)
-- STATUS: PROVISIONAL — see schema.sql header. Applied after data load and
-- after FK integrity is checked in Python (src/ingestion/validate_files.py),
-- because raw Kaggle data is known to contain some orphaned foreign keys
-- (e.g. previous_application rows referencing an SK_ID_CURR not present in
-- application_train/test because it belongs to the held-out application_test
-- split). Constraints are added with NOT VALID first where orphan rates are
-- non-zero, documented, and only VALIDATE'd if the orphan rate is judged
-- acceptable and explained in PHASE_1_VALIDATION.md.
-- =============================================================================

SET search_path TO finrisk, public;

-- application <- bureau (every bureau.sk_id_curr should reference an application)
ALTER TABLE bureau
    ADD CONSTRAINT fk_bureau_application
    FOREIGN KEY (sk_id_curr) REFERENCES application (sk_id_curr)
    NOT VALID;

-- bureau <- bureau_balance
ALTER TABLE bureau_balance
    ADD CONSTRAINT fk_bureau_balance_bureau
    FOREIGN KEY (sk_id_bureau) REFERENCES bureau (sk_id_bureau)
    NOT VALID;

-- application <- previous_application
ALTER TABLE previous_application
    ADD CONSTRAINT fk_previous_application_application
    FOREIGN KEY (sk_id_curr) REFERENCES application (sk_id_curr)
    NOT VALID;

-- previous_application <- pos_cash_balance
ALTER TABLE pos_cash_balance
    ADD CONSTRAINT fk_pos_cash_balance_previous_application
    FOREIGN KEY (sk_id_prev) REFERENCES previous_application (sk_id_prev)
    NOT VALID;

-- previous_application <- credit_card_balance
ALTER TABLE credit_card_balance
    ADD CONSTRAINT fk_credit_card_balance_previous_application
    FOREIGN KEY (sk_id_prev) REFERENCES previous_application (sk_id_prev)
    NOT VALID;

-- previous_application <- installments_payments
ALTER TABLE installments_payments
    ADD CONSTRAINT fk_installments_payments_previous_application
    FOREIGN KEY (sk_id_prev) REFERENCES previous_application (sk_id_prev)
    NOT VALID;

-- To promote a constraint to fully validated once orphan rate is confirmed
-- acceptable:
--   ALTER TABLE <table> VALIDATE CONSTRAINT <constraint_name>;
