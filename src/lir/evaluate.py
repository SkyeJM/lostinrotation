"""GPU stage: patched forward passes, one batch row per condition, scored per token.

Milestone M5. Spec: Method steps 3, 4 and 6, Metrics. Stage command:
``lir evaluate --direction A2B|B2A``. Writes ``results/tokens.parquet``,
``tokens_isolated.parquet`` and ``gallery_preds.parquet``. Not built yet.
"""
