# Results

Aggregates only. Raw attempts, logs and telemetry stay on the benchmark host.

- **baseline/** — original, untuned profiles measured before any optimization. Write-once. The reference for every before-and-after claim.
- **experiments/** — measurements after a change, each with its parent commit and control.

In baseline/as-found-20261212, `configs/` are the original launch profiles with the home directory replaced by `${HOME}`. Hashes in PROVENANCE.txt and in result files refer to the unmodified originals on the host. To run a spec, expand `${HOME}` and place the four files in baseline/as-found-20261212/configs at the repository root. The hashes will differ if your home path differs.

`macro_dev_families` averages the five development families. Guard tasks are reported separately.
