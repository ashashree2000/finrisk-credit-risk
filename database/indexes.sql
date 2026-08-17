-- =============================================================================
-- FinRisk — Indexes (Phase 1 staging layer)
-- STATUS: PROVISIONAL — see schema.sql header.
-- Indexes are on the FK join columns that Phase 2 SQL feature-engineering
-- will use heavily (GROUP BY / JOIN on sk_id_curr and sk_id_prev).
-- =============================================================================

SET search_path TO finrisk, public;

CREATE INDEX IF NOT EXISTS ix_bureau_sk_id_curr ON bureau (sk_id_curr);
CREATE INDEX IF NOT EXISTS ix_bureau_balance_sk_id_bureau ON bureau_balance (sk_id_bureau);

CREATE INDEX IF NOT EXISTS ix_previous_application_sk_id_curr ON previous_application (sk_id_curr);

CREATE INDEX IF NOT EXISTS ix_pos_cash_balance_sk_id_curr ON pos_cash_balance (sk_id_curr);
CREATE INDEX IF NOT EXISTS ix_pos_cash_balance_sk_id_prev ON pos_cash_balance (sk_id_prev);

CREATE INDEX IF NOT EXISTS ix_credit_card_balance_sk_id_curr ON credit_card_balance (sk_id_curr);
CREATE INDEX IF NOT EXISTS ix_credit_card_balance_sk_id_prev ON credit_card_balance (sk_id_prev);

CREATE INDEX IF NOT EXISTS ix_installments_payments_sk_id_curr ON installments_payments (sk_id_curr);
CREATE INDEX IF NOT EXISTS ix_installments_payments_sk_id_prev ON installments_payments (sk_id_prev);

-- Index on application(sk_id_curr) is implicit via its PRIMARY KEY, defined
-- in the generated application schema (see schema.sql footer).
