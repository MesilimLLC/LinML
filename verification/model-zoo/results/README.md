# Measured-run evidence

A sanitized summary of the three counted runs in [`docs/compatibility.md`](../../../docs/compatibility.md#measured-model-zoo-runs). Each run directory has:

- `provenance.json`: the `linml` source SHA, the harness SHA, and the runs that came before.
- `env.json`: the freeze state (`rehearsal` must be `false`), GPU, OS, kernel, Python, `linml` version and the providers it saw.
- `gates.json`: the six gate results, as gated.
- `triage.json`: the class and evidence for each failing cell, if the run has any.
- `cells.csv`: one row per planned cell with its status, selected provider, providers that ran profiled kernels, artifact use and a short reason.
- `notes.md`, where a run's counts need explaining. Run 3 has one.

Not included: the raw per-cell JSON (verdicts plus full stderr). It is several megabytes per run and stays with the run on the reference host. Local paths and the host name are removed from every file here.

The corpus, thresholds and harness are pinned in [`../freeze.json`](../freeze.json). Anything here is measured evidence only while those hashes match.
