# TODO

Open questions about `calculate-loq`, plus settled decisions recorded so they are not
reopened. Last checked against the code and the issue tracker 2026-12-31.

## Open

- **Small real example files for each input format.** matrix-matched_calcurves#40.
  EncyclopeDIA (`data/one_protein.csv`) and the DIA-NN 1.x report
  (`data/example_diann_report.tsv`) have one. The Skyline, Spectronaut and DIA-NN
  `pr_matrix` tests still build their input from `data/one_protein.csv`.
- **DIA-NN 2.x `report.parquet` on a real report.** The reader follows the DIA-NN
  documentation and was tested on 1.8.1 data saved as parquet, not on a report written by
  DIA-NN 2.x.
- **`std_sat` in `calculate_uloq`.** The ULOQ is backed off by the plateau's standard
  deviation, so a noisier plateau gives a lower ULOQ. Not measured on the paper's
  datasets. Details in `2026_calcurve_paper/docs/diagnostics.md`.
- **The plateau rule on short curves.** A trilinear fit needs at least 5 distinct levels,
  and the plateau can hold at most half of them. At exactly 5 levels only a 2-level
  plateau passes at the default settings. Same write-up.

## Settled: the `notes` column stays in figuresofmerit.csv

Closed in matrix-matched_calcurves#38. The column holds a closed set of codes (#24), plus
`fit_error: <detail>` for any other fit failure. Since #43 a peptide with no LOD gets
`no_lod`, so an empty note means a finite LOD and LOQ. The README lists the codes.

## Settled: how the LOQ is read off the CV curve

Decided and implemented in matrix-matched_calcurves#23 (`6a017bb`, closes #21). The LOQ is
the interpolated point where the bootstrap CV crosses the threshold, on a grid matched to
the dilution design (geometric for log-spaced, uniform for linear). A CV that never crosses
is reported as `loq_no_crossing`.

Before this, the LOQ was the lowest point under the threshold on a uniform 100-point grid.
That was too coarse at the low end of a log-spaced series, and it returned a value even when
the CV never crossed.

The change removes grid artifacts; it does not make the LOQ precise. In simulation it was
still about 50% high, and it declined to report in 22% of the experiments that had a true
LOQ. The evidence, the limits of the evidence, and the effect on the paper's datasets are in
[`loq_note.md`](https://github.com/lindsaypino/2026_calcurve_paper/blob/master/docs/loq_note.md).
See the CHANGELOG for the effect on the sample dataset.

## Settled: do not change the bootstrap resampling scheme

Recorded so this is not reopened. `_bootstrap_once` uses case resampling -- rows drawn
across the whole curve -- which lets a replicate lose every measurement of a
concentration level (on a 14x3 curve, half of all replicates lose at least one level,
and the blank vanishes from about 5%). That looks like a defect, and stratified, wild
and Bayesian resampling were all implemented and evaluated as replacements.

Scored against a simulated ground truth, where the real sampling variability is known,
case resampling is the **best calibrated of the four**: bootstrap CV divided by true CV
was 0.96-0.97 across two error models, against 0.80-0.81 stratified, 0.86-0.90 wild and
0.85-0.88 Bayesian. The alternatives all *understate* uncertainty by 10-20%, which would report
the assay as more precise than it is. The likely mechanism is small-sample bootstrap
bias -- with 3 replicates per level, within-stratum resampling cannot express the true
variance.

A `--bootstrap {case,stratified}` flag was implemented during this evaluation and
deliberately reverted; the tool should keep case resampling only. One practical note if
it is ever revisited: stratified resampling cannot work on a curve with a single
measurement per level, because drawing within a one-row level returns that row, every
replicate reproduces the curve exactly, the CV is identically zero and the LOQ
collapses onto the LOD.

Figure: `SUPP_bootstrap_calibration` from `figures/supp_bootstrap_calibration.py` in
`2026_calcurve_paper`.

## Small defects: all fixed

None of these change any reported figure of merit. Kept as a pointer list.

- **Unrecognized input filetype raised `UnboundLocalError`.** Fixed in `d80f50e`;
  `read_input` now raises a "filetype not recognized" error.
- **The fit weight cap of 1000 was an undocumented magic number.** Documented as a
  floor-guard in `d80f50e`. See `2026_calcurve_paper/docs/fit_weighting_note.md`.
- **`build_plots` resampled without a seed.** matrix-matched_calcurves#18; fixed in
  #26 by seeding the plot resample per call.
- **Stale `bench_process_nonquant_peptide` benchmark.** matrix-matched_calcurves#17;
  fixed in #29. The call is current, and a caught error now fails the test.
- **No round-trip test for the reader.** matrix-matched_calcurves#19; added in #30.
- **`test_issues.py` failed on Windows (cp1252 decode of subprocess output).**
  matrix-matched_calcurves#27; fixed by decoding the child's output as UTF-8.

## Settled: downstream copies of the bootstrap seeded one global RNG

Filed as matrix-matched_calcurves#20. Found 2026-09-03 in a separate session on a different dataset. `calculate-loq.py` is
not affected; this is recorded here because the tool is the reference the copies are
checked against, and because the same defect survives in the frozen 2021 script in
this repo.

**Symptom.** In a protein-level derivative of this tool
(`scripts/calculate-loq-protein-level.py`, in a downstream repository), the LOQ and
`avg_cv` are not reproducible across input sets. A small subset run to generate figures
reproduced LOD, `slope_linear`, `intercept_linear` and `r2_linear` from the full run
exactly, but not the LOQ, which moved by several percent or more.

**Cause.** That script sets one global `np.random.seed(8888)` at import and the
bootstrap draws with `df.sample()` off the global RNG. The stream a given protein sees
therefore depends on how many proteins were processed before it, so the answer changes
with the set and its order. Everything that does not touch the bootstrap (LOD, the
linear fit) is unaffected, which is exactly the split observed.

`bin/calculate-loq.py` does not have this problem: `_bootstrap_once` seeds each
replicate from its own `SeedSequence` (see the note near the imports and the
`default_rng(SeedSequence(seed))` call), and a 6-precursor subset reproduced the full
run exactly once run coverage was matched.

**Same pattern in this repo.** `bin/calculate-loq_2021diann.py` has the identical
construction: `np.random.seed(8888)` / `random.seed(8888)` at module level and
`df.sample(n=len(df), replace=True)` with no `random_state` in `bootstrap_once`. It is
a frozen copy kept for the v1-vs-v2 benchmark, so it should probably not be changed,
but any comparison against it should note that its LOQs are order- and subset-dependent
and are only reproducible for a full run over the same input in the same order.

**Done in this repo (#31).** `test_figures_of_merit_do_not_depend_on_the_peptide_set`
runs `calculate-loq.py` on a subset of `data/one_protein.csv` and on the full file and
asserts the shared peptides match; it fails on LOQ when the global-RNG bootstrap is put
back. The README BENCHMARK section now states the caveat for the 2021 script.

**Done downstream.** The protein-level script, and a precursor-level script with the same
defect, now seed each replicate the way `_bootstrap_once` does. A subset run matches the
full run to the printed precision in every column, including LOQ and `avg_cv`.
