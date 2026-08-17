# Sample applicant records

Three example applicant records for exercising `POST /predict` without a
frontend — see the main `README.md`'s "Example usage" section.

Each file is a real, historical internal-validation-set feature vector
(122 required model features) with `sk_id_curr` replaced by a synthetic
demo label (`DEMO-LOW-001`, `DEMO-MED-001`, `DEMO-HIGH-001`). They are not
fabricated from scratch — hand-crafting 122 internally-consistent,
correlated engineered features without inventing feature semantics is not
practical — and they are not live individual predictions about a real
person. They were selected because the locked model places them in the
stated risk band:

| File | Risk band | Risk score |
|---|---|---|
| `low_risk.json` | Low model-risk band | 0.010 |
| `medium_risk.json` | Medium model-risk band | 0.447 |
| `high_risk.json` | High model-risk band | 0.965 |

```bash
curl -X POST "http://localhost:8000/predict?explain=false" \
  -H "Content-Type: application/json" \
  -d @examples/sample_applicants/medium_risk.json
```
