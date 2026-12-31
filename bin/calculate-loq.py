from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
import pandas as pd
import math
import os
import re
import sys
import traceback
import numpy as np
import matplotlib.pyplot as plt
import pyarrow.parquet as pq
from tqdm import tqdm
import argparse
from lmfit import Minimizer, Parameters
from lmfit.models import LinearModel
from scipy.optimize import leastsq

DEFAULT_MIN_LINEAR_POINTS = 1
DEFAULT_MIN_NOISE_POINTS = 2
DEFAULT_MIN_SATURATION_POINTS = 2  # curve points required in the saturation plateau for a trilinear (ULOQ) fit
# Minimum number of dilution levels a peptide must have been *actually reported at*
# (before the missing-cell zero-fill) for the tool to return a finite LOD/LOQ. Guards
# against fabricated limits on sparse inputs: a search engine like DIA-NN writes no row
# where a precursor is not identified, so those cells get backfilled to zero; a peptide
# seen at only one or two levels then gets a line fit through backfilled zeros and a
# confident LOD pinned to a dilution step. Three = two points to fit the line plus one
# to anchor the noise. Set to 0 to disable the gate. Dense inputs (EncyclopeDIA
# integrates the window at every run) report all levels, so the gate is a no-op there.
DEFAULT_MIN_DETECTIONS = 3
DIANN_FDR_WARNING = 0.01  # warn about DIA-NN rows with a Q.Value above this; never filters

# Set the plot style, tolerating both the modern name (matplotlib >=3.6) and the
# legacy 'seaborn-whitegrid'. This runs at import time in every worker process,
# so a hard failure here would kill workers on startup and surface only as an
# opaque BrokenProcessPool (see issue #11).
try:
    plt.style.use('seaborn-v0_8-whitegrid')
except OSError:
    try:
        plt.style.use('seaborn-whitegrid')
    except OSError:
        pass  # style is cosmetic; never let it break a run

# Note: global np.random.seed removed; each bootstrap replicate uses an
# independent SeedSequence for thread-safe, reproducible resampling.
# Note: std_noise in calculate_lod uses ddof=1 (sample std, Bessel-corrected).
# np.std() defaults to ddof=0; ddof=1 is analytically correct for estimating
# a population noise parameter from a small sample (consistent with legacy/loq_by_cv.py).

# Force warnings (other than FutureWarning) to kill the script; this allows debugging numpy warnings.
#import warnings
#warnings.simplefilter("error")
#warnings.simplefilter("ignore", FutureWarning)
#warnings.filterwarnings("ignore")

# Assume input file source, read in the data, and return a standard-format melted dataframe
# output of this function is a melted dataframe with columns: peptide, curvepoint, area
def _validate_conc_map(col_conc_map_file):
    """Warn if the concentration map is empty or contains unannotated rows."""
    try:
        _map = pd.read_csv(col_conc_map_file)
    except Exception:
        return  # let the main read raise its own error
    if _map.empty or 'concentration' not in _map.columns:
        sys.stderr.write(
            'WARNING: the concentration map appears to be blank or is missing '
            'a "concentration" column. No curve points will be mapped.\n'
        )
        return
    blank = _map['concentration'].isna() | (_map['concentration'].astype(str).str.strip() == '')
    n_blank = int(blank.sum())
    if n_blank:
        sys.stderr.write(
            f'WARNING: {n_blank} row(s) in the concentration map have a blank/unannotated '
            f'concentration value and will be skipped:\n'
        )
        fname_col = 'filename' if 'filename' in _map.columns else _map.columns[0]
        for fname in _map.loc[blank, fname_col].tolist():
            sys.stderr.write(f'  {fname}\n')


def _read_conc_map(col_conc_map_file):
    """Read the filename->concentration map down to the rows that can define a curve
    point: one row per filename, blank/unparseable concentrations dropped (they are
    warned about by _validate_conc_map, and the README documents them as skipped)."""
    col_conc_map = pd.read_csv(col_conc_map_file)
    col_conc_map = col_conc_map[['filename', 'concentration']].drop_duplicates('filename')
    return col_conc_map[pd.to_numeric(col_conc_map['concentration'], errors='coerce').notna()]


def _complete_grid(df_long, peptide_col='peptide', run_col='filename', value_col='area'):
    """Complete a long-format report into a dense peptide x run grid, filling the
    unobserved cells with 0 (issue #15).

    A wide-format report starts from a matrix, so every peptide x run cell already
    exists. DIA-NN's report.tsv is long format and carries a row only where the
    precursor was identified, so a peptide that drops out of the low-concentration
    runs has no rows there at all rather than zeros. That erases the noise plateau
    the LOD is fit from, and shrinks the distinct-curve-point count the 'auto' model
    uses to decide whether a saturation segment -- and hence a ULOQ -- is supported.

    Only runs that actually appear in df_long are used as grid columns: a run
    missing from the report entirely was never measured (or never searched), and
    inventing an all-zero column for it would fabricate data rather than restore it.
    """
    peptides = df_long[peptide_col].unique()
    runs = df_long[run_col].unique()
    grid = pd.MultiIndex.from_product([peptides, runs], names=[peptide_col, run_col])

    areas = df_long.set_index([peptide_col, run_col])[value_col]
    if areas.index.has_duplicates:
        # one row per precursor per run is expected; if the report carries more
        # (e.g. several reports concatenated), sum them rather than fail the reindex
        n_dup = int(areas.index.duplicated().sum())
        sys.stderr.write('WARNING: %d duplicate peptide/run row(s) in the report; '
                         'their areas will be summed.\n' % n_dup)
        areas = areas.groupby(level=[peptide_col, run_col]).sum()

    return areas.reindex(grid, fill_value=0).reset_index()


# Canonical row order. Sorting on curvepoint alone is not enough: replicates tie on
# it, and sort_values defaults to a non-stable quicksort, so tie order is whatever
# the reader happened to emit. That matters because _bootstrap_once resamples by
# *position* (df.sample draws positional indices), so a permuted frame under the
# same seed selects entirely different rows and moves the LOQ -- by up to 240% on
# the sample dataset. Adding 'area' gives a total order up to value-equality: rows
# tying on both keys are identical in value and therefore interchangeable, so the
# resample is the same either way.
SORT_KEYS = ['curvepoint', 'area']


def _normalize_input(df_long, col_conc_map):
    """Bring every reader's output to one shape, so no input format can drift from
    another: rows restricted to mapped runs, a dense peptide x run grid with
    unobserved cells zeroed, curve points attached, and a canonical row order.

    Returns the melted dataframe the rest of the tool expects: peptide, curvepoint,
    area.
    """
    # drop anything the map doesn't annotate; only mapped runs define a curve point
    df_long = df_long[df_long['filename'].isin(col_conc_map['filename'])]

    # detection count BEFORE the zero-fill: how many distinct dilution levels the peptide
    # was actually reported at (a real, non-null value). This is the search engine's own
    # detection call -- a reported row in DIA-NN, an integrated value in EncyclopeDIA --
    # and it is lost once _complete_grid backfills the missing cells with zero. The gate
    # in _process_peptide_core reads it to refuse a finite LOD/LOQ on sparse peptides.
    _pre = pd.merge(df_long[df_long['area'].notna()], col_conc_map, on='filename', how='left')
    n_detected = _pre.groupby('peptide')['concentration'].apply(
        lambda s: pd.to_numeric(s, errors='coerce').nunique())

    # every peptide spans every measured run, missing cells read as zero
    df_long = _complete_grid(df_long)

    df = pd.merge(df_long, col_conc_map, on='filename', how='left')
    df_melted = pd.DataFrame({
        'peptide': df['peptide'],
        'curvepoint': pd.to_numeric(df['concentration']),
        'area': df['area'],
    })

    # replace NaN values with zero
    # TODO: is this appropriate? it's required for lmfit in any case
    df_melted = df_melted.fillna({'area': 0})

    # carry the pre-fill detection count as a per-peptide constant column
    df_melted['n_detected'] = df_melted['peptide'].map(n_detected).fillna(0).astype(int)

    return df_melted.sort_values(by=['peptide'] + SORT_KEYS,
                                 kind='mergesort').reset_index(drop=True)


def _is_parquet(filename):
    """True if the file is parquet, from its magic bytes rather than its name."""
    with open(filename, 'rb') as f:
        return f.read(4) == b'PAR1'


def _warn_loose_fdr(report):
    """Warn if a DIA-NN report holds rows above 1% precursor FDR. Every row is kept.

    DIA-NN 1.x reports are normally cut at 1%, but the DIA-NN 2.x default is 5%, so the
    same data can give different limits with no other sign of why.
    """
    if 'Q.Value' not in report.columns:
        return
    n_above = int((report['Q.Value'] > DIANN_FDR_WARNING).sum())
    if n_above:
        sys.stderr.write(
            'WARNING: %d of %d rows in the DIA-NN report have a Q.Value above %g. They are '
            'kept and used in the fit. For a stricter cutoff, set it in DIA-NN '
            '(--qvalue %g).\n' % (n_above, len(report), DIANN_FDR_WARNING, DIANN_FDR_WARNING))


def _read_diann_parquet(filename, col_conc_map):
    """Read a DIA-NN 2.x main report (report.parquet) into peptide / filename / area.

    It holds the same long-format rows as the older report.tsv, but names the run only
    in 'Run' (no path, no extension), so that is what the concentration map must list.
    Rows are not filtered on q-value, the same as for report.tsv; _warn_loose_fdr warns.
    """
    needed = ['Precursor.Id', 'Run', 'Precursor.Quantity']
    present = pq.read_schema(filename).names
    if not set(needed) <= set(present):
        raise ValueError(
            'Input filetype not recognized for %s. A parquet input must be a DIA-NN main '
            'report with the columns %s.' % (filename, ', '.join(needed)))
    df_long = pd.read_parquet(filename, columns=needed + [c for c in ['Q.Value'] if c in present])
    _warn_loose_fdr(df_long)

    if not df_long['Run'].isin(col_conc_map['filename']).any():
        raise ValueError(
            'No run in %s is in the concentration map. DIA-NN parquet reports name runs '
            'without a path or file extension, for example "%s"; the "filename" column of '
            'the map must match that.' % (filename, df_long['Run'].iloc[0] if len(df_long) else ''))

    df_long = df_long.rename(columns={'Run': 'filename',
                                      'Precursor.Id': 'peptide',
                                      'Precursor.Quantity': 'area'})
    # DIA-NN stores quantities as 32-bit floats; fit in 64-bit like every other format
    df_long['area'] = df_long['area'].astype('float64')
    # remove colons in Unimod description, as the report.tsv reader does
    df_long['peptide'] = df_long['peptide'].astype(str).str.replace(':', '', regex=False)
    return df_long[['peptide', 'filename', 'area']]


def read_input(filename, col_conc_map_file):
    _validate_conc_map(col_conc_map_file)

    # parquet is binary, so it has no header line to detect the format from
    if _is_parquet(filename):
        sys.stdout.write('Input assumed to be DIA-NN report.parquet filetype.\n')
        col_conc_map = _read_conc_map(col_conc_map_file)
        return _normalize_input(_read_diann_parquet(filename, col_conc_map), col_conc_map)

    with open(filename, 'r') as f:
        header_line = f.readline()

    col_conc_map = _read_conc_map(col_conc_map_file)

    # Each branch below is responsible for one thing only: turning its filetype into
    # a long frame of peptide / filename / area. Density, curve-point mapping and row
    # order are handled once, for every format alike, by _normalize_input.

    # if numFragments is a column, it's an Encyclopedia file
    if 'numFragments' in header_line:
        sys.stdout.write('Input assumed to be EncyclopeDIA *.elib.peptides.txt filetype.\n')

        df = pd.read_csv(filename, sep=None, engine='python')
        df = df.drop(['numFragments', 'Protein'], axis="columns")  # make a quantitative df with just curve points and peptides
        df = df.rename(columns={'Peptide': 'peptide'})

        df_long = pd.melt(df, id_vars=['peptide'], var_name='filename', value_name='area')

    # if Skyline file, require columns for File Name, Total Area Fragment, Peptide Sequence
    # TODO: option for Total Area Ratio?
    elif all(col in header_line for col in ['Total Area Fragment', 'Peptide Sequence', 'File Name']):
        sys.stdout.write('Input assumed to be Skyline export filetype. \n')

        df_long = pd.read_csv(filename)

        # clean up column names to match downstream convention
        df_long = df_long.rename(columns={'File Name': 'filename',
                                          'Total Area Fragment': 'area',
                                          'Peptide Sequence': 'peptide'})
        df_long = df_long[['peptide', 'filename', 'area']]

    # If dia-nn *.pr_matrix.tsv input file, supply warning about normalizations
    # and suggest using diann_report.tsv instead
    elif 'Stripped.Sequence' in header_line and 'Precursor.Quantity' not in header_line:
        sys.stdout.write('Input assumed to be DIA-NN *.pr_matrix.tsv filetype.\n')
        sys.stdout.write('WARNING! Use DIA-NN diann_report.tsv instead of pr_matrix!\n')

        df = pd.read_table(filename, sep=None, engine='python')

        # create unique precursor entries so precursors aren't double-counted for curve fitting
        df['Precursor.Charge'] = df['Precursor.Charge'].astype(str)
        df['Modified.Sequence'] = df['Modified.Sequence'].astype(str)
        df['peptide'] = df['Modified.Sequence'] + "_" + df['Precursor.Charge']

        df = df.drop(['Protein.Group',
            'Modified.Sequence',
            'Protein.Ids',
            'Protein.Names',
            'Genes',
            'First.Protein.Description',
            'Proteotypic',
            'Stripped.Sequence',
            'Precursor.Charge',
            'Precursor.Id'], axis=1)  # make a quantitative df with just curve points and peptides

        df_long = pd.melt(df, id_vars=['peptide'], var_name='filename', value_name='area')

        # remove colons in Unimod description, e.g. "AAVDC(UniMod:4)EC(UniMod:4)EFQNLEHNEK.png"
        df_long['peptide'] = df_long['peptide'].str.replace(':', '')

    # If dia-nn diann_report.tsv input file, check for BOTH Stripped.Sequence AND Precursor.Quantity
    elif 'Stripped.Sequence' in header_line and 'Precursor.Quantity' in header_line:
        sys.stdout.write('Input assumed to be DIA-NN diann_report.tsv filetype.\n')

        df_long = pd.read_table(filename, sep=None, engine='python')

        _warn_loose_fdr(df_long)

        # Drop all other columns in the report
        df_long = df_long[['Precursor.Id', 'File.Name', 'Precursor.Quantity']]

        # Clean up the column names to match downstream convention
        df_long = df_long.rename(columns={'File.Name': 'filename',
                                          'Precursor.Id': 'peptide',
                                          'Precursor.Quantity': 'area'})

        # remove colons in Unimod description, e.g. "AAVDC(UniMod:4)EC(UniMod:4)EFQNLEHNEK.png"
        df_long['peptide'] = df_long['peptide'].str.replace(':', '')

    # Spectronaut output
    elif "PEP.StrippedSequence" in header_line:
        sys.stdout.write('Input identified as Spectronaut output.\n')

        df = pd.read_table(filename, sep=None, engine='python')

        # create unique precursor entries so precursors aren't double-counted for curve fitting.
        # EG.PrecursorId is "_SEQUENCE_.charge"; split at the LAST dot, because a
        # modification written as a mass (C[+57.0214635]) has a dot of its own
        precursor = df['EG.PrecursorId'].str.rsplit(".", n=1, expand=True)
        df['peptide'] = precursor[0].str.strip("_") + "_" + precursor[1]

        df = df.drop(["PG.ProteinGroups",
                      "PG.Organisms",
                      "PG.ProteinNames",
                      "PEP.StrippedSequence",
                      "PEP.PeptidePosition",
                      "EG.PrecursorId",
                      "EG.ModifiedSequence"], axis="columns")  # make a quantitative df with just curve points and peptides

        df_long = pd.melt(df, id_vars=['peptide'], var_name='filename', value_name='area')

        # remove colons in Unimod description, e.g. "AAVDC(UniMod:4)EC(UniMod:4)EFQNLEHNEK.png"
        df_long['peptide'] = df_long['peptide'].str.replace(':', '')

    else:
        raise ValueError(
            'Input filetype not recognized for %s. Expected an EncyclopeDIA '
            '*.elib.peptides.txt, Skyline export, DIA-NN *.pr_matrix.tsv or '
            'diann_report.tsv or report.parquet, or Spectronaut output.' % filename)

    return _normalize_input(df_long, col_conc_map)


# associates a multiplier value to the curvepoint a la single-point calibration
def associate_multiplier(df, multiplier_file):
    mutliplier_df = pd.read_csv(multiplier_file)

    # merge the multiplier with the data frame. Left join, not inner: an inner join
    # silently deleted every peptide absent from the multiplier file, so it never
    # reached figuresofmerit.csv at all -- no row, no note, just a quietly smaller
    # peptide count. Peptides with no multiplier are kept, their curve points go to
    # NaN (they cannot be scaled), and the fit records them as noted rows.
    merged_df = pd.merge(df, mutliplier_df, on='peptide', how='left')

    unmatched = sorted(merged_df.loc[merged_df['multiplier'].isna(), 'peptide'].unique())
    if unmatched:
        sys.stderr.write(
            'WARNING: no multiplier provided for %d peptide(s); their curve points '
            'cannot be scaled and their figures of merit will be non-finite:\n'
            % len(unmatched)
        )
        for peptide in unmatched:
            sys.stderr.write('  %s\n' % peptide)

    merged_df['curvepoint_multiplied'] = merged_df['curvepoint'] * merged_df['multiplier']
    multiplied_df = merged_df[['peptide', 'curvepoint_multiplied', 'area']]
    multiplied_df.columns = ['peptide', 'curvepoint', 'area']

    return multiplied_df

# Every bootstrap replicate is two small least-squares fits, and lmfit spends nearly all
# of their time on its own bookkeeping (parameter copies, constraint expressions, error
# bars) rather than on the arithmetic. _leastsq_direct hands the same problem straight to
# the solver lmfit uses, with the options lmfit passes it, so the solver takes the same
# steps to the same answer, bit for bit (tests/test_fast_fit.py checks this).
_LMFIT_LEASTSQ_OPTIONS = dict(full_output=1, ftol=1.5e-8, xtol=1.5e-8, gtol=0.0,
                              epsfcn=1.e-10, factor=100)


class _UseLmfit(Exception):
    """The direct fit hit a case that lmfit handles itself; redo the fit with lmfit."""


def _leastsq_direct(resid, start):
    """Minimize resid from start; raises _UseLmfit unless the fit converged normally."""
    def checked(v):
        r = resid(v)
        if not np.isfinite(r).all():
            raise _UseLmfit
        return r

    # stop well short of lmfit's own evaluation limit (2000 per parameter, plus one)
    out = leastsq(checked, start, maxfev=1000 * (len(start) + 1), **_LMFIT_LEASTSQ_OPTIONS)
    if out[-1] not in (1, 2, 3, 4):
        raise _UseLmfit
    return out[0]


def _linregress_lmfit(x, y, w):
    model = LinearModel()

    pars = model.guess(y, x=x)
    result = model.fit(y, pars, x=x, weights=w)

    return result.params["slope"].value, result.params["intercept"].value


# makes an educated guess for better "fit_by_lmfit_yang" starting parameters
def linregress(x, y, w):
    def resid(v):
        slope, intercept = v.tolist()
        return (y - (slope * x + intercept)) * w

    try:
        with np.errstate(all='ignore'):
            slope, intercept = _leastsq_direct(resid, np.polyfit(x, y, 1)).tolist()
        return slope, intercept
    except _UseLmfit:
        return _linregress_lmfit(x, y, w)


# residual for the unified segmented model. The bilinear (noise + linear) models
# leave c_high == +inf, so np.minimum(..., inf) collapses back to the original
# np.maximum(c, a*x + b); the trilinear model adds a finite saturation ceiling.
def _unified_resid(params, x, data, weight):
    a = params['a'].value
    b = params['b'].value
    c = params['c'].value
    c_high = params['c_high'].value if 'c_high' in params else np.inf
    model_vals = np.minimum(np.maximum(a * x + b, c), c_high)
    return (model_vals - data) * weight


# seth's improved initialization for the noise + linear (bilinear) model
def _initialize_params_auto(x, y, weights):
    x, y, weights = (np.asarray(v, dtype=float) for v in (x, y, weights))

    # Initial guess for where noise is: the lowest two curve points
    noise_mask = np.isin(x, np.unique(x)[:2])
    noise_intercept = np.mean(y[noise_mask])

    # Use linear regression above intersection
    reg = ~noise_mask
    # A bootstrap resample can land entirely in the lowest two curve points,
    # leaving no points above the noise region to regress. Fall back to the full
    # resample so the linear guess stays defined (np.polyfit needs a non-empty x).
    if np.count_nonzero(reg) < 2:
        reg = np.ones(len(x), dtype=bool)
    linear_slope, linear_intercept = linregress(x[reg], y[reg], weights[reg])

    # if the noise intercept is lower than the linear intercept, increase it to the linear
    if noise_intercept <= linear_intercept:
        noise_intercept = linear_intercept * 1.05

    return linear_slope, linear_intercept, noise_intercept


# 2019 Pino model uses slope from two highest points, intercept at lowest
def _initialize_params_legacy(x, y):
    subsetdf = pd.DataFrame({'curvepoint': pd.to_numeric(x), 'area': y})
    mean_y = subsetdf.groupby('curvepoint')['area'].mean()  # find the mean response area for each curve point

    # find the top point, second-top point, and bottom points of the curve data
    conc_list = list(set(x))
    top_point = max(conc_list)
    conc_list.remove(top_point)
    second_top = max(conc_list)
    bottom_point = min(conc_list)

    # using the means, calculate a slope (y1-y2/x1-x2)
    linear_slope = (mean_y[second_top]-mean_y[top_point]) / (second_top-top_point)
    # find the noise intercept using average of bottom three points
    noise_intercept = mean_y[bottom_point]
    # find the linear intercept using linear slope (b = y-mx) and the top point
    linear_intercept = mean_y[top_point] - (linear_slope*top_point)

    # edge case catch?
    if noise_intercept < linear_intercept:
        noise_intercept = linear_intercept * 1.05

    return linear_slope, linear_intercept, noise_intercept


# starting values for one concrete model: slope, intercept, the height of the noise plateau
# above the intercept and, for 'trilinear' only (else None), of the ceiling above the noise
def _starting_values(x, y, weights, model):
    if model == 'piecewise':
        initial_a, initial_b, initial_c = _initialize_params_legacy(x, y)
    else:  # 'bilinear' and 'trilinear' both use seth's improved initialization
        initial_a, initial_b, initial_c = _initialize_params_auto(x, y, weights)

    init_chigh_minus_c = None
    if model == 'trilinear':
        # initialize the saturation ceiling from the mean of the top two points
        mean_y = pd.DataFrame({'x': np.asarray(x, float), 'y': np.asarray(y, float)}) \
            .groupby('x')['y'].mean().sort_index()
        chigh0 = float(mean_y.iloc[-2:].mean())
        init_chigh_minus_c = max(chigh0 - initial_c, np.finfo(float).eps)

    return initial_a, initial_b, initial_c - initial_b, init_chigh_minus_c


# fit a single concrete model. 'piecewise'/'bilinear' fit a noise plateau + linear
# segment; 'trilinear' adds a high-signal saturation plateau (to capture the ULOQ).
# The returned result's params always expose a, b, c (noise/low plateau) and
# c_high (saturation ceiling; +inf for the bilinear models).
def _fit_one_model(x, y, weights, model):
    params = Parameters()
    initial_a, initial_b, init_c_minus_b, init_chigh_minus_c = _starting_values(x, y, weights, model)

    params.add('a', value=initial_a, min=0.0, vary=True)  # slope signal
    params.add('b', value=initial_b, vary=True)  # intercept signal
    params.add('c_minus_b', value=init_c_minus_b, min=0.0, vary=True)
    params.add('c', expr='b + c_minus_b')  # noise/low plateau

    if model == 'trilinear':
        params.add('chigh_minus_c', value=init_chigh_minus_c, min=0.0, vary=True)
        params.add('c_high', expr='c + chigh_minus_c')  # saturation ceiling > noise
    else:
        params.add('c_high', value=np.inf, vary=False)  # no ceiling -> bilinear

    minner = Minimizer(_unified_resid, params, fcn_args=(x, y, weights))
    return minner.minimize(), minner


# lmfit keeps a parameter with min=0 non-negative by fitting an unbounded stand-in for it
# (the MINUIT transform). These are lmfit's two directions of that for a minimum of zero.
def _to_unbounded(value):
    return np.sqrt((max(value, 0.0) + 1.0) ** 2 - 1)


def _from_unbounded(v):
    return -1.0 + math.sqrt(v * v + 1)


def _fit_params_direct(x, y, weights, model):
    """Same fit as _fit_one_model without lmfit's overhead, returning only (a, b, c, c_high).

    Used for the bootstrap replicates, which need nothing else from the fit. model must be
    a concrete model, not 'auto'.
    """
    a0, b0, c_minus_b0, chigh_minus_c0 = _starting_values(x, y, weights, model)
    start = [_to_unbounded(a0), b0, _to_unbounded(c_minus_b0)]
    trilinear = model == 'trilinear'
    if trilinear:
        start.append(_to_unbounded(chigh_minus_c0))

    def unpack(v):
        v = v.tolist()
        b = v[1]
        c = b + _from_unbounded(v[2])
        return _from_unbounded(v[0]), b, c, (c + _from_unbounded(v[3]) if trilinear else np.inf)

    def resid(v):
        a, b, c, c_high = unpack(v)
        model_vals = np.maximum(a * x + b, c)
        if trilinear:
            model_vals = np.minimum(model_vals, c_high)
        return (model_vals - y) * weights

    try:
        with np.errstate(all='ignore'):
            return unpack(_leastsq_direct(resid, start))
    except _UseLmfit:
        params = _fit_one_model(x, y, weights, model)[0].params
        return tuple(params[name].value for name in ('a', 'b', 'c', 'c_high'))


# always compute weights. 1/sqrt(x) is a proportional-error model; the cap of
# 1000 is a floor-guard, not a derived value -- it keeps the x=0 (blank) point
# finite rather than +inf. It gives blanks ~1e6x the squared leverage of a
# top-of-curve point, but results barely depend on it: changing 1000 -> 100
# moves the typical LOD by 0.49% (max 2.65%). See
# 2026_calcurve_paper/docs/fit_weighting_note.md.
def _fit_weights(x):
    return np.minimum(1.0 / (np.sqrt(x) + np.finfo(float).eps), 1000)


# yang's solve for the segmented fit using lmfit Minimize function.
# model: 'piecewise' (legacy-init bilinear), 'bilinear' (improved-init bilinear),
#        'trilinear' (noise + linear + saturation), or 'auto' (pick bilinear vs
#        trilinear by AIC, adding a saturation ceiling only when the top of the
#        curve actually bends over -- i.e. an upper limit of quantitation).
def fit_by_lmfit_yang(x, y, model, min_saturation_points=None):
    if min_saturation_points is None:
        min_saturation_points = DEFAULT_MIN_SATURATION_POINTS

    weights = _fit_weights(x)

    if model in ('piecewise', 'bilinear', 'trilinear'):
        return _fit_one_model(x, y, weights, model)

    # model == 'auto': fit the bilinear baseline, then try trilinear and keep it
    # only if the saturation plateau is real (better AIC + supported by the data).
    res_bi, min_bi = _fit_one_model(x, y, weights, 'bilinear')

    x_arr = np.asarray(x, dtype=float)
    if len(np.unique(x_arr)) < 5:
        # too few distinct points to justify a third (saturation) segment
        return res_bi, min_bi

    try:
        res_tri, min_tri = _fit_one_model(x, y, weights, 'trilinear')
    except Exception:
        return res_bi, min_bi

    a = res_tri.params['a'].value
    b = res_tri.params['b'].value
    c_high = res_tri.params['c_high'].value
    # saturation onset = where the linear segment reaches the ceiling
    onset = (c_high - b) / a if a > 0 else np.inf
    n_distinct = len(np.unique(x_arr))
    n_saturated = len(np.unique(x_arr[x_arr >= onset]))  # distinct curve points in the plateau

    y_max = np.max(y)
    supported = (
        np.isfinite(c_high)
        and c_high < y_max                           # ceiling actually below the top signal
        and c_high >= 0.5 * y_max                    # ...but a genuinely HIGH plateau, not a low spurious one
        and onset > 0                                # saturation onset at a positive concentration
        and n_saturated >= min_saturation_points     # enough points in the plateau
        and 2 * n_saturated <= n_distinct            # plateau is a top-end minority, not most of the curve
        and getattr(res_tri, 'aic', np.inf) < getattr(res_bi, 'aic', np.inf)
    )
    return (res_tri, min_tri) if supported else (res_bi, min_bi)


# find the intersection of the noise and linear regime
def calculate_lod(model_params, df, std_mult, min_noise_points, min_linear_points, x, model='auto'):

    """
    Compute LOD (limit of detection) from model_params and bootstraps.
    model='new'      => apply your improved min_point logic
    model='original' => simple intersection+std as in 2021 script
    Returns (LOD, std_noise).
    """
    m_noise, b_noise, m_linear, b_linear = model_params
    
    if model == 'piecewise':

        # calculate the standard deviation for the noise segment.
        # No divide-by-zero guard here on purpose: the 2021 original has none
        # (calculate-loq_2021diann.py), and 'piecewise' exists to reproduce it. A
        # degenerate fit gives an infinite intersection and the edge cases below
        # catch it, exactly as the legacy code did.
        intersection = (b_linear-b_noise) / (m_noise-m_linear)
        std_noise = np.std(df['area'].loc[(df['curvepoint'].astype(float) < intersection)], ddof=1)  # sample std (Bessel-corrected)

        if m_linear < 0:  # catch edge cases where there is only noise in the curve
            LOD = float('Inf')
        else:
            LOD = (b_noise + (std_mult*std_noise) - b_linear) / m_linear
        lod_results = [LOD, std_noise]

        # LOD edge cases
        curve_points = set(list(df['curvepoint']))
        curve_points.remove(min(curve_points))
        curve_points.remove(max(curve_points))  # now max is 2nd highest point
        if LOD > max(x):  # if the intersection is higher than the top point of the curve or is a negative number,
            lod_results = [float('Inf'), float('Inf')]
        elif LOD < float(min(curve_points)):  # if there's not at least two points below the LOD
            lod_results = [float('Inf'), float('Inf')]

        # return lod_results, not (LOD, std_noise): the 2021 original returns the
        # edge-case-corrected list, so returning the raw LOD here silently dropped
        # both overrides above and made 'piecewise' *less* faithful to the legacy
        # model it exists to reproduce.
        return lod_results

    # calculate the standard deviation for the noise segment
    if (m_noise - m_linear) == 0:
        intersection = np.inf
    else:
        intersection = (b_linear-b_noise) / (m_noise-m_linear)

    std_noise = np.std(df['area'].loc[(df['curvepoint'].astype(float) < intersection)], ddof=1)  # sample std (Bessel-corrected)

    curvepoints = np.sort(df["curvepoint"].astype(float).unique())
    min_curvepoint = curvepoints[0]
    # Lowest *nonzero* curve point = smallest quantity actually spiked in. When
    # the noise/signal intersection collapses at or below this point, the fit
    # resolved no noise plateau (the linear range covers all spiked points). The
    # initializer floors the noise intercept at 1.05*linear_intercept, so for a
    # curve with a 0-concentration point this intersection lands at a tiny
    # *positive* value rather than <= 0; comparing against min_curvepoint (=0)
    # would never trigger. Compare against the lowest spiked point instead so
    # the min_noise_points=0 rescue fires as intended (see paper Methods).
    spiked = curvepoints[curvepoints > 0]
    lowest_spiked = spiked[0] if len(spiked) else min_curvepoint
    if intersection <= lowest_spiked and min_noise_points < 1:
        LOD = lowest_spiked  ## no noise plateau resolved: LOD is the lowest tested dilution
        std_noise = np.nan
    elif m_linear <= 0:  # catch edge cases where there is only noise in the curve
        LOD = float('Inf')
    else:
        LOD = (b_noise + (std_mult*std_noise) - b_linear) / m_linear
    lod_results = [LOD, std_noise]

    # LOD edge cases
    mask = df["curvepoint"].astype(float) >= LOD
    if df["curvepoint"][mask].nunique() < min_linear_points:
        # if the intersection is higher than the top point of the curve
        lod_results = [np.inf, np.inf]
    elif df["curvepoint"][~mask].nunique() < min_noise_points:
        # if there's not enough below the LOD
        lod_results = [np.inf, np.inf]

    return lod_results


def detect_spacing(x):
    """Classify a dilution design as 'log' or 'linear' from its curve points.

    A log-spaced series has near-constant successive *ratios*; a linear series has
    near-constant successive *differences*. Compare the coefficient of variation of the
    ratios against that of the differences and pick whichever is more regular. The blank
    (0) and any non-finite or duplicate points are dropped first. With fewer than three
    distinct nonzero levels there is not enough to tell, so fall back to 'log' -- the
    wide-dynamic-range calibration curves this tool targets are log-spaced.

    The result selects the readout grid and the space the LOQ crossing is interpolated
    in (see calculate_loq): geomspace / log-x for 'log', linspace / linear-x for 'linear'.
    """
    u = np.unique(np.asarray(x, dtype=float))
    u = u[np.isfinite(u) & (u > 0)]
    if u.size < 3:
        return 'log'

    def _cv(v):
        m = np.mean(v)
        return np.std(v) / m if m else np.inf

    return 'linear' if _cv(np.diff(u)) < _cv(u[1:] / u[:-1]) else 'log'


def calculate_loq(model_params, boot_results, cv_thresh=0.2, spacing='log'):
    """Read the LOQ off the bootstrap CV curve: the concentration where the CV first
    crosses below cv_thresh, moving up from the LOD.

    The crossing is *interpolated* between the two grid points that bracket it, not
    snapped to the lower grid point -- snapping made the reported value an artifact of
    the grid's point count (up to a ~16% shift between a 100- and 400-point grid). It is
    interpolated in log-x for a log-spaced design and in linear-x for a linear one, so
    `spacing` must match the grid the CV was evaluated on.

    Returns (LOQ, note):
      - finite LOQ, note ''              an ordinary interpolated crossing (fit OK)
      - the LOD, note 'loq_at_lod'       CV is already below threshold at the bottom of
                                         the range: quantifiable down to detection
      - inf, note 'loq_no_crossing'      CV never drops below threshold in [LOD, upper];
                                         there is no LOQ, and the tool does not invent one
    """
    LOD = model_params[4]

    if boot_results.empty:
        return float('Inf'), 'loq_no_crossing'

    # the quantifiable range sits strictly above the LOD; keep it in ascending x order
    sub = boot_results[boot_results['boot_x'] > LOD].sort_values('boot_x')
    x = sub['boot_x'].to_numpy(dtype=float)
    cv = sub['boot_cv'].to_numpy(dtype=float)
    finite = np.isfinite(x) & np.isfinite(cv)
    x, cv = x[finite], cv[finite]

    if x.size == 0:
        return float('Inf'), 'loq_no_crossing'

    below = cv < cv_thresh
    if not below.any():
        # the CV curve stays above threshold everywhere above the LOD -> no LOQ exists
        return float('Inf'), 'loq_no_crossing'
    if below[0]:
        # already under threshold at the first point above the LOD: the crossing sits at
        # or below the LOD, so the curve is quantifiable down to its detection limit
        return float(LOD), 'loq_at_lod'

    # first grid point that dips under threshold; the crossing lies in (x[i-1], x[i])
    i = int(np.argmax(below))
    x0, x1, c0, c1 = x[i - 1], x[i], cv[i - 1], cv[i]
    if spacing == 'log' and x0 > 0 and x1 > 0:
        log_loq = np.log(x0) + (cv_thresh - c0) * (np.log(x1) - np.log(x0)) / (c1 - c0)
        LOQ = float(np.exp(log_loq))
    else:
        LOQ = float(x0 + (cv_thresh - c0) * (x1 - x0) / (c1 - c0))

    # ordinary interpolated crossing: leave the note empty (an empty note means fit OK),
    # so only the two non-standard outcomes above are flagged for downstream analysis
    return LOQ, ''


# find the upper limit of quantitation from the saturation plateau of a trilinear
# fit -- the mirror image of the LOD calculation at the top of the curve. Where the
# rising linear segment reaches the saturation ceiling (c_high), the response is no
# longer proportional to concentration. Bilinear fits (c_high == +inf) have no ULOQ.
def calculate_uloq(slope_linear, intercept_linear, c_high, df, std_mult, min_saturation_points):
    if not np.isfinite(c_high) or slope_linear <= 0:
        return float('inf')  # no saturation ceiling -> no upper limit detected

    onset = (c_high - intercept_linear) / slope_linear  # linear segment meets the ceiling
    cps = df['curvepoint'].astype(float)
    sat_mask = cps >= onset

    # require enough distinct curve points in the saturated plateau to trust it
    if cps[sat_mask].nunique() < min_saturation_points:
        return float('inf')

    sat_areas = df['area'].loc[sat_mask]
    std_sat = np.std(sat_areas, ddof=1) if sat_areas.shape[0] > 1 else np.nan

    if np.isfinite(std_sat):
        # back off from the ceiling by std_mult standard deviations, mirroring LOD
        ULOQ = (c_high - (std_mult * std_sat) - intercept_linear) / slope_linear
    else:
        ULOQ = onset

    if not np.isfinite(ULOQ) or ULOQ <= 0:
        return float('inf')
    return ULOQ


# Module-level function so it can be referenced by bootstrap_many.
# Uses a per-replicate SeedSequence for thread-safe, reproducible resampling.
# Case resampling (rows drawn across the whole curve) is deliberate, although a replicate
# can lose a whole level. Stratified, wild and Bayesian resampling were tested against a
# simulated truth and understated the uncertainty by 10-20%; stratified also gives a CV of
# zero on a curve with one run per level. See 2026_calcurve_paper/docs/loq_note.md.
def _bootstrap_once(x, y, new_x, seed, model):
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    while True:
        rows = rng.choice(len(y), size=len(y), replace=True)  # the draw DataFrame.sample makes
        boot_x, boot_y = x[rows], y[rows]
        if (boot_y != boot_y[0]).any():
            break

    a, b, c, c_high = _fit_params_direct(boot_x, boot_y, _fit_weights(boot_x), model)

    return np.minimum(np.maximum(new_x * a + b, c), c_high)


# determine prediction interval by bootstrapping
def bootstrap_many(df, new_x, num_bootreps=100, model="bilinear"):

    if df.empty or np.isnan(new_x).any():
        boot_summary = pd.DataFrame(columns=['boot_x', 'count', 'mean', 'std', 'min',
                                             '5%', '50%', '95%', 'max', 'boot_cv'])

    else:
        # Bootstrap the data (e.g. resample the data with replacement), eval prediction (new_y) at each new_x
        x = df['curvepoint'].to_numpy(dtype=float)
        y = df['area'].to_numpy(dtype=float)
        rows = [_bootstrap_once(x, y, new_x, i, model) for i in range(num_bootreps)]

        # reshape the bootstrap results: rows=replicates, columns=x-grid points
        mat = np.vstack(rows)   # shape (num_bootreps, len(new_x))

        # calculate lower and upper 95% PI using numpy directly (avoids pandas describe overhead)
        boot_summary = pd.DataFrame({
            'boot_x': new_x,
            'count':  float(mat.shape[0]),
            'mean':   mat.mean(axis=0),
            'std':    mat.std(axis=0, ddof=1),
            'min':    mat.min(axis=0),
            '5%':     np.percentile(mat, 5,  axis=0),
            '50%':    np.percentile(mat, 50, axis=0),
            '95%':    np.percentile(mat, 95, axis=0),
            'max':    mat.max(axis=0),
        })

        # calculate the bootstrapped CV
        boot_summary['boot_cv'] = boot_summary['std']/boot_summary['mean']

    return boot_summary


# plot results
def build_plots(peptide, x, y, model_results, boot_results, num_bootreps, std_mult, cv_thresh, output_dir,
                c_high=np.inf, ULOQ=np.inf):

    SMALL_SIZE = 18
    MEDIUM_SIZE = 20
    BIGGER_SIZE = 22

    plt.rc('font', size=SMALL_SIZE)  # controls default text sizes
    plt.rc('axes', titlesize=SMALL_SIZE)  # fontsize of the axes title
    plt.rc('axes', labelsize=MEDIUM_SIZE)  # fontsize of the x and y labels
    plt.rc('xtick', labelsize=SMALL_SIZE)  # fontsize of the tick labels
    plt.rc('ytick', labelsize=SMALL_SIZE)  # fontsize of the tick labels
    plt.rc('legend', fontsize=SMALL_SIZE)  # legend fontsize
    plt.rc('figure', titlesize=BIGGER_SIZE)  # fontsize of the figure title

    plt.figure(figsize=(5, 7))
    plt.suptitle(peptide)

    slope_noise, intercept_noise, slope_linear, intercept_linear, LOD, std_noise, LOQ = model_results

    # plot a line given a slope and intercept
    def add_line_to_plot(slope, intercept, scale, setstyle='-', setcolor='k'):
        axes = plt.gca()
        xlims = np.array(axes.get_xlim())
        x_vals = np.arange(xlims[0], xlims[1], ((xlims[1] - xlims[0]) / 100))
        y_vals = intercept + slope * x_vals
        if scale == 'semilogx':
            plt.semilogx(x_vals, y_vals, linestyle=setstyle, color=setcolor)
        elif scale == 'loglog':
            plt.loglog(x_vals, y_vals, linestyle=setstyle, color=setcolor)
        else:
            plt.plot(x_vals, y_vals, linestyle=setstyle, color=setcolor)

    ###
    ### top plot: linear scale x axis
    plt.subplot(2, 1, 1)
    plt.plot(x, y, 'o')  # scatterplot of the data
    if not boot_results.empty:
        plt.fill_between(boot_results['boot_x'],
                         boot_results['mean']-boot_results['std'], boot_results['mean']+boot_results['std'],
                         color='y', alpha=0.3)
    add_line_to_plot(slope_noise, intercept_noise, 'linear', '-', 'g')  # add noise segment line
    add_line_to_plot(slope_noise, (intercept_noise + (std_mult*std_noise)), 'linear', '--', setcolor='0.5')
    if slope_linear > 0:  # add linear segment line
        add_line_to_plot(slope_linear, intercept_linear, 'linear', '-', 'g')

    # add the saturation ceiling (trilinear fits only; c_high is finite)
    if np.isfinite(c_high):
        plt.axhline(y=c_high, color='g', linestyle='-')

    plt.axvline(x=LOD,
                color='m',
                label=('LOD = %.3e' % LOD))

    plt.axvline(x=LOQ,
                color='c',
                label=('LOQ = %.3e' % LOQ))

    if np.isfinite(ULOQ):
        plt.axvline(x=ULOQ,
                    color='orange',
                    label=('ULOQ = %.3e' % ULOQ))

    plt.ylabel('signal')

    # force axis ticks to be scientific notation so the plot is prettier
    plt.ticklabel_format(style='sci', axis='both', scilimits=(0, 0))

    plt.xlim(xmin=min(x)-max(x)*0.01)  # anchor x and y to 0-ish
    plt.ylim(ymin=min(y)-max(y)*0.01, ymax=(max(y))*1.05)


    ###
    ### bottom plot: bootstrapped CVs for discretized points
    plt.subplot(2, 1, 2)
    plt.plot(boot_results['boot_x'], boot_results['boot_cv'], marker=None, color='k', label='_nolegend_')

    # plot actual CVs at each curve point
    df = pd.DataFrame({"curvepoint": x, "area": y})

    # Instead of direct CV, match prediction boostrap and take CV of resampled _means_
    # Collect per-rep means into a list, then concat once (avoids O(n²) concat-in-loop)
    # Seeded per call (not from the global RNG) so the plotted CVs are reproducible and
    # do not depend on which peptides were plotted before this one.
    rng = np.random.default_rng(np.random.SeedSequence(0))
    boot_means_list = []
    for i in range(num_bootreps):
        resampled_df = df.sample(n=len(df), replace=True, random_state=rng)
        boot_means_list.append(resampled_df.groupby("curvepoint")["area"].mean())

    # Compute the average/std across boostrapped means for each point
    means = pd.concat(boot_means_list, axis=1).T
    cv = means.std(axis=0) / means.mean(axis=0)

    plt.scatter(cv.index, cv, marker="o", color="tab:blue", label="_nolegend_")

    plt.axvline(x=LOD,
                color='m',
                label=('LOD = %.3e' % LOD))

    plt.axvline(x=LOQ,
                color='c',
                label=('LOQ = %.3e' % LOQ))

    # re-draw the ULOQ here too: plt.legend() below only collects handles from this
    # (bottom) subplot, so a ULOQ drawn only in the top panel never got a legend entry
    if np.isfinite(ULOQ):
        plt.axvline(x=ULOQ,
                    color='orange',
                    label=('ULOQ = %.3e' % ULOQ))

    # add 20%CV reference line
    plt.axhline(y=cv_thresh, color='r', linestyle='dashed')

    #plt.title(peptide, y=1.08)
    plt.xlabel('quantity')
    plt.ylabel('CV')

    # force axis ticks to be scientific notation so the plot is prettier
    plt.ticklabel_format(style='sci', axis='x', scilimits=(0, 0))

    plt.xlim(xmin=min(x)-max(x)*0.01)  # anchor x and y to 0-ish.
    if len(boot_results['boot_cv']) > 0:
        plt.ylim(ymin=-0.01,
                 ymax=(max(boot_results['boot_cv'].max(), cv.max())*1.05))

    # save the figure
    # add legend with LOD, LOQ and (when finite) ULOQ values
    legend = plt.legend(loc=8, bbox_to_anchor=(0, -.75, 1., .102), ncol=3)
    plt.savefig(os.path.join(output_dir, peptide + '.png'),
                bbox_extra_artists=(legend,),
                bbox_inches='tight', pad_inches=0.75)
    #plt.show()
    plt.close()


# 'n_curvepoints' is the number of distinct concentration levels the peptide was
# actually fit over. It separates the two reasons a ULOQ can come back non-finite:
# the curve had plenty of levels and simply never bent over (no saturation), or it
# had too few levels for the 'auto' model to justify a saturation segment at all.
FOM_COLUMNS = ['peptide', 'LOD', 'LOQ', 'ULOQ', 'slope_linear', 'intercept_linear',
               'intercept_noise', 'stndev_noise', 'n_curvepoints', 'notes']


class NoUsablePointsError(ValueError):
    """The peptide has no finite curve point, so there is nothing to fit."""


# Fit failures written to the 'notes' column as short, stable codes (issue #24), so
# the column can be filtered on without depending on scipy/lmfit message wording.
# Each rule is (exception type, regex on the message or None, code); first match wins.
_FAILURE_CODES = [
    (NoUsablePointsError, None, 'no_usable_points'),
    # scipy.optimize.leastsq: fewer residuals than free parameters
    (TypeError, r'^Improper input: func input vector length', 'fit_underdetermined'),
    # any linear-algebra failure inside the least-squares solve, e.g. "SVD did not converge"
    (np.linalg.LinAlgError, None, 'fit_singular'),
]
# An unmapped failure is written as 'fit_error: <ExceptionType>: <message>', truncated
# to this many characters. The code is always the text before the first colon.
NOTE_MAX_CHARS = 300


def failure_note(exc):
    """Return the 'notes' value for a peptide whose fit raised exc."""
    message = str(exc)
    for exc_type, pattern, code in _FAILURE_CODES:
        if isinstance(exc, exc_type) and (pattern is None or re.search(pattern, message)):
            return code
    detail = '%s: %s' % (type(exc).__name__, message)
    # keep the CSV field one line, with no commas
    detail = detail.replace('\r', ' ').replace('\n', ' ').replace(',', ';')
    return ('fit_error: ' + detail)[:NOTE_MAX_CHARS]


def process_peptide(*args):
    """Wrapper around the per-peptide fit that never drops a peptide: if the fit or
    bootstrap raises, the peptide still gets an output row with non-finite figures of
    merit and a failure code in the 'notes' column (see failure_note), instead of being
    silently skipped. peptide is the 4th positional argument (see _process_peptide_core)."""
    peptide = args[3]
    try:
        return _process_peptide_core(*args)
    except Exception as exc:
        note = failure_note(exc)
        # the full, untruncated message goes to stderr; the CSV gets the code
        sys.stderr.write('WARNING: peptide %s failed to fit (%s): %s: %s\n'
                         % (peptide, note.split(':')[0], type(exc).__name__, exc))
        # the level count describes the input, not the fit, so it is most useful
        # precisely on the rows where the fit failed; args[9] is subset
        try:
            n_curvepoints = int(args[9]['curvepoint'].nunique())
        except Exception:
            n_curvepoints = np.nan
        row = [peptide, np.inf, np.inf, np.inf, np.nan, np.nan, np.nan, np.nan,
               n_curvepoints, note]
        return pd.DataFrame([row], columns=FOM_COLUMNS)


def _process_peptide_core(bootreps, cv_thresh, output_dir, peptide, plot_or_not, std_mult, min_noise_points, min_linear_points, min_saturation_points, subset, verbose, model_choice, min_detections=DEFAULT_MIN_DETECTIONS):
    # A peptide with no usable curve points cannot be fit at all. The common cause is
    # --multiplier_file carrying no multiplier for it, which sends its curve points to
    # NaN (see associate_multiplier). Say that in the notes column rather than letting
    # lmfit fail later with an opaque LinAlgError.
    if not np.isfinite(np.asarray(subset['curvepoint'], dtype=float)).any():
        raise NoUsablePointsError('no usable curve points (all NaN); if --multiplier_file '
                                  'was used this peptide had no multiplier')

    # sort the dataframe with x values in strictly ascending order. Sort on the same
    # canonical keys read_input used: this is the order the bootstrap resamples by
    # position, so a plain curvepoint sort (non-stable, ties on replicates) would
    # re-permute the rows and put the LOQ back at the mercy of reader row order.
    subset = subset.sort_values(by=SORT_KEYS, ascending=True, kind='mergesort')

    # create the x and y arrays
    x = np.array(subset['curvepoint'], dtype=float)
    y = np.array(subset['area'], dtype=float)

    # set up the model and the parameters
    result, minner = fit_by_lmfit_yang(x, y, model_choice, min_saturation_points=min_saturation_points)
    slope_noise = 0.0  # noise segment is flat
    slope_linear = result.params['a'].value
    intercept_linear = result.params['b'].value
    intercept_noise = result.params['c'].value
    c_high = result.params['c_high'].value if 'c_high' in result.params else np.inf

    # record which concrete model was chosen so the bootstrap keeps the same shape
    # (re-running 'auto' selection on every replicate could flip models and add noise)
    if np.isfinite(c_high):
        boot_model = 'trilinear'
    elif model_choice == 'piecewise':
        boot_model = 'piecewise'
    else:
        boot_model = 'bilinear'

    model_parameters = np.asarray([slope_noise, intercept_noise, slope_linear, intercept_linear])

    lod_vals = calculate_lod(model_parameters, subset, std_mult, min_noise_points, min_linear_points, x, model_choice)
    LOD, std_noise = lod_vals

    model_parameters = np.append(model_parameters, lod_vals)

    # upper limit of quantitation from the saturation plateau (inf when bilinear)
    ULOQ = calculate_uloq(slope_linear, intercept_linear, c_high, subset, std_mult, min_saturation_points)
    # a valid quantifiable range requires ULOQ above LOD; otherwise the ceiling fit
    # is degenerate and there is effectively no usable upper limit
    if np.isfinite(ULOQ) and np.isfinite(LOD) and ULOQ <= LOD:
        ULOQ = float('inf')

    # detection gate: refuse a finite LOD/LOQ/ULOQ when the peptide was reported at fewer
    # than min_detections real dilution levels (before the missing-cell zero-fill). Guards
    # against limits fabricated from backfilled zeros on sparse inputs (e.g. DIA-NN). The
    # count rides on the subset as 'n_detected'; fall back to distinct nonzero levels if it
    # is unavailable (e.g. --multiplier_file dropped the column).
    if 'n_detected' in subset.columns:
        n_detected = int(subset['n_detected'].iloc[0])
    else:
        n_detected = int(np.unique(x[x > 0]).size)
    gated = bool(min_detections) and n_detected < min_detections

    loq_note = ''
    if gated:
        LOD = np.inf
        LOQ = np.inf
        ULOQ = np.inf
        loq_note = 'below_min_detections'
        bootstrap_df = bootstrap_many(subset, [np.nan], num_bootreps=0)  # empty DF; no bootstrap
    elif not np.isfinite(LOD):
        # no LOD, so there is no range to read an LOQ from; say so in 'notes' so that
        # every non-finite LOQ carries a reason (issue #38)
        LOQ = np.inf
        loq_note = 'no_lod'
        bootstrap_df = bootstrap_many(subset, [np.nan], num_bootreps=0)  # shortcut to get empty DF
    else:
        # calculate coefficients of variation for discrete bins over the quantifiable
        # linear range: from the LOD up to the ULOQ (or the top curve point when no
        # saturation plateau was detected). Evaluating CVs inside the saturated region
        # would be meaningless because the modeled response is flat there.
        upper = min(ULOQ, max(x)) if np.isfinite(ULOQ) else max(x)
        if upper <= LOD:
            upper = max(x)
        # match the readout grid to the empirical dilution spacing: a log-spaced design
        # gets a geometric grid (fine resolution down where the LOQ sits), a linear one a
        # uniform grid. The LOQ crossing is interpolated in the same space (calculate_loq).
        use_log = (detect_spacing(x) == 'log' and LOD > 0)
        if use_log:
            x_i = np.geomspace(LOD, upper, num=100, dtype=float)
        else:
            x_i = np.linspace(LOD, upper, num=100, dtype=float)

        bootstrap_df = bootstrap_many(subset, new_x=x_i, num_bootreps=bootreps, model=boot_model)

        if verbose == 'y':
            bootstrap_df.to_csv(path_or_buf=os.path.join(output_dir,
                                                        'bootstrapsummary_' + peptide + '.csv'),
                               index=True)

        LOQ, loq_note = calculate_loq(model_parameters, bootstrap_df, cv_thresh,
                                      'log' if use_log else 'linear')

    model_parameters = np.append(model_parameters, LOQ)

    if plot_or_not == 'y':
        # make a plot of the curve points and the fit, in both linear and log space
        # build_plots(x, y, model_parameters, bootstrap_df, std_mult)
        try:
            build_plots(peptide, x, y, model_parameters, bootstrap_df, bootreps, std_mult, cv_thresh, output_dir,
                        c_high=c_high, ULOQ=ULOQ)
            # continue
        except ValueError:
            sys.stderr.write('ERROR! Issue with peptide %s. \n' % peptide)

    # make a dataframe row with the peptide and its figures of merit. The note is set by
    # exactly one branch above, in this order: gate, then LOD, then LOQ readout. '' means
    # finite LOD and LOQ.
    new_row = [peptide, LOD, LOQ, ULOQ, slope_linear, intercept_linear, intercept_noise, std_noise,
               len(np.unique(x)), loq_note]
    new_df_row = pd.DataFrame([new_row], columns=FOM_COLUMNS)

    return new_df_row


def main():
    _default_threads = max(1, (os.cpu_count() or 1) - 2)
    # usage statement and input descriptions
    parser = argparse.ArgumentParser(
        description='A  model for fitting calibration curve data. Takes calibration curve measurements as input, and \
                    returns the Limit of Detection (LOD) and Limit of Quantitation (LOQ) for each peptide measured in \
                    the calibration curve.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    parser.add_argument('curve_data', type=str,
                        help='peptide quantities across the curve points; the filetype is detected from the header \
                                (EncyclopeDIA *.elib.peptides.txt, Skyline export, DIA-NN diann_report.tsv, \
                                report.parquet or *.pr_matrix.tsv, or Spectronaut output)')
    parser.add_argument('filename_concentration_map', type=str,
                        help='a comma-delimited file containing maps between filenames and the concentration point \
                                they represent (two columns named "filename" and "concentration")')
    parser.add_argument('--std_mult', default=2, type=float,
                        help='specify a multiplier of the standard deviation of the noise for determining limit of \
                        detection (LOD)')
    parser.add_argument('--cv_thresh', default=0.2, type=float,
                        help='specify a coefficient of variation threshold for determining limit of quantitation (LOQ) \
                                (Note: this should be a decimal, not a percentage, e.g. 20%% CV threshold should be input as \
                                0.2)')
    parser.add_argument('--bootreps', default=100, type=int,
                        help='specify a number of times to bootstrap the data (Note: this must be an integer, e.g. to \
                                resample the data 100 times, the parameter value should be input as 100')
    parser.add_argument('--min_noise_points', default=DEFAULT_MIN_NOISE_POINTS, type=int,
                        help="specify the minimum required curve points required below the LOD")
    parser.add_argument('--min_linear_points', default=DEFAULT_MIN_LINEAR_POINTS, type=int,
                        help="specify the minimum required curve points required above the LOD")
    parser.add_argument('--min_saturation_points', default=DEFAULT_MIN_SATURATION_POINTS, type=int,
                        help="minimum curve points in the high-signal saturation plateau required for the "
                             "'auto' model to adopt a trilinear (noise + linear + saturation) fit and report a "
                             "ULOQ; raise to be more conservative about calling saturation")
    parser.add_argument('--min_detections', default=DEFAULT_MIN_DETECTIONS, type=int,
                        help="minimum number of dilution levels a peptide must be actually reported at "
                             "(a real, non-null value, counted before missing cells are zero-filled) for a "
                             "finite LOD/LOQ to be returned; peptides below this are marked "
                             "'below_min_detections' with non-finite figures of merit. Guards against limits "
                             "fabricated from backfilled zeros on sparse inputs (e.g. DIA-NN). Set to 0 to "
                             "disable. Dense inputs (EncyclopeDIA) report every level, so the gate is a no-op.")
    parser.add_argument('--multiplier_file', type=str,
                        help='use a single-point multiplier associated with the curve data peptides')
    parser.add_argument('--output_path', default=os.getcwd(), type=str,
                        help='specify an output path for figures of merit and plots')
    parser.add_argument('--plot', default='y', type=str,
                        help='yes/no (y/n) to create individual calibration curve plots for each peptide')
    parser.add_argument('--verbose', default='n', type=str,
                        help='output a detailed summary of the bootstrapping step')
    parser.add_argument('--model', default='auto', choices=['auto', 'piecewise', 'bilinear', 'trilinear'],
                        help='Which curve model to fit: "auto" picks bilinear (noise + linear) vs trilinear \
                                (noise + linear + saturation) per peptide by AIC, adding a saturation ceiling / ULOQ \
                                only when the top of the curve bends over; "piecewise" is the original legacy-init \
                                bilinear fit; "bilinear" forces the improved-init noise+linear fit; "trilinear" forces \
                                the noise+linear+saturation fit. Default is auto.')
    parser.add_argument('--n_threads', default=_default_threads, type=int,
                        help='number of worker processes for parallel peptide processing '
                             f'(default: cpu_count - 2 = {_default_threads}; set to -1 to use all CPUs; '
                             'set to 1 to run serially in-process, which is the recommended way to '
                             'debug a worker crash / BrokenProcessPool)')


    # parse arguments from command line
    args = parser.parse_args()
    raw_file = args.curve_data
    col_conc_map_file = args.filename_concentration_map
    cv_thresh = args.cv_thresh
    std_mult = args.std_mult
    bootreps = args.bootreps
    min_noise_points = args.min_noise_points
    min_linear_points = args.min_linear_points
    min_saturation_points = args.min_saturation_points
    min_detections = args.min_detections
    multiplier_file = args.multiplier_file
    output_dir = args.output_path
    plot_or_not = args.plot
    verbose = args.verbose
    model_type = args.model
    n_threads = args.n_threads if args.n_threads != -1 else None  # None → ProcessPoolExecutor uses all CPUs

    # read in the data
    quant_df_melted = read_input(raw_file, col_conc_map_file)

    # associate multiplier with the curvepoint ratio (if there is a multiplier provided)
    if multiplier_file:
        quant_df_melted = associate_multiplier(quant_df_melted, multiplier_file)

    # build the list of per-peptide jobs (skip empty/nan peptide groups)
    jobs = [(peptide, subset)
            for peptide, subset in quant_df_melted.groupby('peptide')
            if not subset.empty]

    headers = FOM_COLUMNS
    output_file = os.path.join(output_dir, 'figuresofmerit.csv')

    def job_args(peptide, subset):
        return (bootreps, cv_thresh, output_dir, peptide, plot_or_not, std_mult,
                min_noise_points, min_linear_points, min_saturation_points, subset, verbose, model_type,
                min_detections)

    def note_row(peptide, exc):
        # never drop a peptide: emit a row with non-finite FOMs and the failure note
        note = failure_note(exc)
        # n_curvepoints is left blank here: this path handles a worker that died
        # without returning, so the peptide's data is not in hand to count levels
        return pd.DataFrame([[peptide, np.inf, np.inf, np.inf, np.nan, np.nan, np.nan, np.nan,
                              np.nan, note]],
                            columns=FOM_COLUMNS)

    def init_output():
        # (re)create the output file with just the header row
        with open(output_file, 'w') as f:
            f.write(','.join(headers) + '\n')
            f.flush()
            os.fsync(f.fileno())

    def append_row(result_df):
        with open(output_file, 'a') as f:
            result_df.to_csv(f, header=False, index=False)
            f.flush()
            os.fsync(f.fileno())

    def run_serial():
        # Process peptides one at a time in-process. Because each bootstrap
        # replicate is seeded by its own SeedSequence, this yields output
        # identical to the parallel path -- and any error surfaces here with a
        # full traceback instead of an opaque BrokenProcessPool.
        for peptide, subset in tqdm(jobs):
            try:
                result_df = process_peptide(*job_args(peptide, subset))
            except Exception as exc:
                sys.stderr.write('ERROR processing peptide %s (recorded as note):\n' % peptide)
                traceback.print_exc()
                result_df = note_row(peptide, exc)
            append_row(result_df)

    def run_parallel():
        # Raises BrokenProcessPool (propagated to the caller) if a worker dies
        # abruptly, so the caller can fall back to serial processing.
        with ProcessPoolExecutor(max_workers=n_threads) as pool:
            future_to_peptide = {
                pool.submit(process_peptide, *job_args(peptide, subset)): peptide
                for peptide, subset in jobs
            }
            for future in tqdm(as_completed(future_to_peptide), total=len(future_to_peptide)):
                peptide = future_to_peptide[future]
                try:
                    result_df = future.result()
                except BrokenProcessPool:
                    raise  # a worker crashed; bail out so we can retry serially
                except Exception as exc:
                    sys.stderr.write('ERROR processing peptide %s (recorded as note):\n' % peptide)
                    traceback.print_exc()
                    result_df = note_row(peptide, exc)
                append_row(result_df)

    # and awwaayyyyy we go~
    init_output()
    if n_threads == 1:
        # explicit serial mode (also the recommended way to debug worker crashes)
        run_serial()
    else:
        try:
            run_parallel()
        except BrokenProcessPool:
            sys.stderr.write(
                '\nWARNING: a worker process was terminated abruptly (BrokenProcessPool).\n'
                'This usually means an out-of-memory condition or a native-library crash\n'
                '(numpy/scipy/lmfit/matplotlib) in a worker. Falling back to serial\n'
                'processing so the run can complete and the underlying error is shown.\n'
                'To skip the process pool entirely, rerun with --n_threads 1.\n\n'
            )
            init_output()  # reset so partially-written parallel rows are not duplicated
            run_serial()


if __name__ == "__main__":
    main()