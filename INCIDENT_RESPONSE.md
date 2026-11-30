# Incident Response

## Severity examples

- **High:** harmful or prescription-like advice, confirmed HLB diagnosis implied, exposed participant data, or widespread dangerous predictions.
- **Medium:** repeated misleading predictions, model outage, privacy-control failure, or uncontrolled API abuse.
- **Low:** isolated user confusion or a recoverable upload error.

## Immediate actions

1. Record the time, affected model/advice versions, scope, and first observed symptom.
2. For dangerous advice or misleading model behavior, stop pilot access and disable the affected model.
3. Preserve only the minimum operational log data needed to investigate; do not export image contents.
4. Notify the named project owner, pilot partner, and agricultural adviser.
5. Restore the previous known-safe model/advice pair or keep the service unavailable.
6. Review corrected wording or data and require expert approval before re-enabling.

## Data exposure

- Revoke exposed credentials and investigate access logs.
- Stop the source of the exposure.
- Identify affected people and records.
- Use counsel and the pilot partner to determine notification obligations.
- Record remediation and retention changes.

## Service recovery

- Verify `/health`, `/readyz`, upload validation, and `/models`.
- Confirm the model output count matches configured class names.
- Run a small representative smoke test without user data.
- Document the incident, owner, timeline, root cause, user impact, and follow-up actions.
