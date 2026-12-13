# Full-state validation for RQ1

QAMC and the independent full-state calculation evaluate the 35 conditions
listed for the 22 models in Table 1. The audit compares both the judgments
and the 91 distributions observed at the selected positions. It checks each
outcome probability with an absolute tolerance of `1e-9`. The archived report
records both distributions, their maximum absolute difference for each
condition, and the hashes of the model and property sources.

The [JSON report](reference_results.json) is the original output of this
command, run from the repository root:

```sh
OPENBLAS_NUM_THREADS=1 python validation/rq1_property_audit/verify_rq1.py --output runs/rq1-reference.json
```

The archived report has SHA-256 `90404ba0b01cec998aa8538d6a13a57b2c11add5aa4cfd27b4c438c055d987d2`.
The [run manifest](../../experiment_data/paper_results/manifest.json) records
the measured checker revision.
