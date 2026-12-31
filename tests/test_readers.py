"""Round-trip tests for the input readers that have no other test.

Each test re-expresses data/one_protein.csv (EncyclopeDIA, wide) in one search engine's
output format, reads it back with read_input, and checks that the result is the frame
the EncyclopeDIA file gives, with the peptide names that format produces. A reader that
detects the wrong format, drops or renames a run, or mangles a peptide name fails here.

The DIA-NN diann_report.tsv reader is covered by the issue #15 and #19 tests in
test_issues.py.
"""

import importlib
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "bin"))

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
CURVE_DATA = os.path.join(REPO, "data", "one_protein.csv")
CONC_MAP = os.path.join(REPO, "data", "filename2samplegroup_map.csv")

COLS = ["peptide", "curvepoint", "area", "n_detected"]
CHARGE = 2


@pytest.fixture
def calc():
    return importlib.import_module("calculate-loq")


def _wide():
    """one_protein.csv as peptide x run, without the EncyclopeDIA-only columns."""
    return pd.read_csv(CURVE_DATA).drop(columns=["Protein", "numFragments"])


def _expected(calc, rename):
    """The frame the EncyclopeDIA file gives, with peptides renamed the way the
    format under test names them, in canonical order."""
    df = calc.read_input(CURVE_DATA, CONC_MAP)[COLS]
    df["peptide"] = df["peptide"].map(rename)
    return (df.sort_values(["peptide"] + calc.SORT_KEYS, kind="mergesort")
              .reset_index(drop=True))


def _read(calc, path, capsys):
    df = calc.read_input(str(path), CONC_MAP)[COLS]
    return df, capsys.readouterr().out


def test_skyline_export_reads_back_to_the_wide_frame(calc, tmp_path, capsys):
    """Skyline export: long format, comma-separated, one row per peptide per run."""
    long = _wide().melt(id_vars="Peptide", var_name="File Name",
                        value_name="Total Area Fragment")
    long = long.rename(columns={"Peptide": "Peptide Sequence"})
    long.insert(0, "Protein Name", "PMA1_YEAST")  # an extra column the reader must ignore
    path = tmp_path / "skyline_export.csv"
    long.to_csv(path, index=False)

    df, out = _read(calc, path, capsys)

    assert "Skyline" in out
    pd.testing.assert_frame_equal(df, _expected(calc, lambda p: p), check_exact=True)


def test_diann_pr_matrix_reads_back_to_the_wide_frame(calc, tmp_path, capsys):
    """DIA-NN *.pr_matrix.tsv: wide, tab-separated. The peptide is
    Modified.Sequence + "_" + charge, with the colons of UniMod tags removed."""
    wide = _wide()
    peptides = list(wide["Peptide"])
    # give one peptide a UniMod tag, to check that its colon is removed
    tagged = peptides[0]
    modseq = {p: (p + "(UniMod:35)" if p == tagged else p) for p in peptides}

    meta = pd.DataFrame({
        "Protein.Group": "P05030",
        "Protein.Ids": "P05030",
        "Protein.Names": "PMA1_YEAST",
        "Genes": "PMA1",
        "First.Protein.Description": "Plasma membrane ATPase 1",
        "Proteotypic": 1,
        "Stripped.Sequence": peptides,
        "Modified.Sequence": [modseq[p] for p in peptides],
        "Precursor.Charge": CHARGE,
        "Precursor.Id": ["%s%d" % (modseq[p], CHARGE) for p in peptides],
    })
    matrix = pd.concat([meta, wide.drop(columns="Peptide")], axis=1)
    path = tmp_path / "report.pr_matrix.tsv"
    matrix.to_csv(path, sep="\t", index=False)

    df, out = _read(calc, path, capsys)

    assert "pr_matrix" in out
    expected = _expected(calc, lambda p: "%s_%d" % (modseq[p].replace(":", ""), CHARGE))
    assert "%s(UniMod35)_%d" % (tagged, CHARGE) in set(df["peptide"])
    pd.testing.assert_frame_equal(df, expected, check_exact=True)


def test_example_diann_report_reads_with_every_level(calc, capsys):
    """The example that llms.txt walks through, cut from a real DIA-NN 1.8.1 report."""
    data = os.path.join(REPO, "data")
    df = calc.read_input(os.path.join(data, "example_diann_report.tsv"),
                         os.path.join(data, "example_diann_map.csv"))

    assert "diann_report.tsv" in capsys.readouterr().out
    assert df["peptide"].nunique() == 212
    assert (df.groupby("peptide")["curvepoint"].nunique() == 14).all()
    assert (df.groupby("peptide").size() == 42).all()  # 14 x 3; the 6 blanks are not mapped


def _diann_2_report(path):
    """one_protein.csv as a DIA-NN 2.x report.parquet: long, runs named without an
    extension, 32-bit quantities, no row for a zero or missing cell."""
    long = _wide().melt(id_vars="Peptide", var_name="Run", value_name="Precursor.Quantity")
    long = long[long["Precursor.Quantity"].notna() & (long["Precursor.Quantity"] != 0)]
    long["Run"] = long["Run"].map(lambda f: os.path.splitext(f)[0])
    long["Precursor.Quantity"] = long["Precursor.Quantity"].astype("float32")
    long["Precursor.Id"] = "(UniMod:1)" + long["Peptide"] + str(CHARGE)
    long["Q.Value"] = 0.04  # must not be filtered
    long.drop(columns="Peptide").to_parquet(path, index=False)


def test_diann_parquet_reads_back_to_the_wide_frame(calc, tmp_path, capsys):
    """DIA-NN 2.x report.parquet: long, binary, runs in "Run" rather than "File.Name"."""
    path = tmp_path / "report.parquet"
    _diann_2_report(path)
    conc_map = pd.read_csv(CONC_MAP)
    conc_map["filename"] = conc_map["filename"].map(lambda f: os.path.splitext(f)[0])
    map_path = tmp_path / "map.csv"
    conc_map.to_csv(map_path, index=False)

    df = calc.read_input(str(path), str(map_path))[COLS]

    captured = capsys.readouterr()
    assert "report.parquet" in captured.out
    assert "Q.Value above 0.01" in captured.err
    assert df["area"].dtype == "float64"
    expected = _expected(calc, lambda p: "(UniMod1)%s%d" % (p, CHARGE))
    # n_detected counts reported rows, so it is lower here than in the wide file
    cols = ["peptide", "curvepoint", "area"]
    pd.testing.assert_frame_equal(df[cols], expected[cols], rtol=1e-6)
    assert (df["n_detected"] <= expected["n_detected"]).all()


def test_diann_parquet_with_extensions_in_the_map_stops_with_a_reason(calc, tmp_path):
    """A map made for report.tsv lists file extensions; none of its runs would match."""
    path = tmp_path / "report.parquet"
    _diann_2_report(path)
    with pytest.raises(ValueError, match="without a path or file extension"):
        calc.read_input(str(path), CONC_MAP)


@pytest.mark.parametrize("q, warns", [(0.01, False), (0.011, True), (None, False)])
def test_diann_tsv_above_one_percent_fdr_warns_and_keeps_the_rows(calc, tmp_path, capsys, q, warns):
    long = _wide().melt(id_vars="Peptide", var_name="File.Name", value_name="Precursor.Quantity")
    long["Stripped.Sequence"] = long["Peptide"]
    long = long.rename(columns={"Peptide": "Precursor.Id"})
    if q is not None:
        long["Q.Value"] = q
    path = tmp_path / "report.tsv"
    long.to_csv(path, sep="\t", index=False)

    df = calc.read_input(str(path), CONC_MAP)[COLS]

    assert ("Q.Value above" in capsys.readouterr().err) is warns
    pd.testing.assert_frame_equal(df, _expected(calc, lambda p: p), check_exact=True)


def test_other_parquet_is_not_recognized(calc, tmp_path):
    path = tmp_path / "other.parquet"
    pd.DataFrame({"a": [1]}).to_parquet(path)
    with pytest.raises(ValueError, match="not recognized"):
        calc.read_input(str(path), CONC_MAP)


@pytest.mark.parametrize("cam_tag", ["[Carbamidomethyl (C)]", "[+57.0214635]"],
                         ids=["named_mod", "mass_mod"])
def test_spectronaut_output_reads_back_to_the_wide_frame(calc, tmp_path, capsys, cam_tag):
    """Spectronaut: wide, tab-separated. The peptide comes from EG.PrecursorId
    ("_SEQUENCE_.charge") as SEQUENCE_charge.

    Spectronaut normally writes modifications by name (C[Carbamidomethyl (C)]). The
    mass form C[+57.0214635] has a dot of its own, which the reader once split on."""
    wide = _wide()
    peptides = list(wide["Peptide"])
    modseq = {p: p.replace("[+57.0214635]", cam_tag) for p in peptides}
    assert any("[" in modseq[p] for p in peptides), "no modified peptide; the test checks less"
    meta = pd.DataFrame({
        "PG.ProteinGroups": "P05030",
        "PG.Organisms": "Saccharomyces cerevisiae",
        "PG.ProteinNames": "PMA1_YEAST",
        "PEP.StrippedSequence": [p.replace("[+57.0214635]", "") for p in peptides],
        "PEP.PeptidePosition": 1,
        "EG.PrecursorId": ["_%s_.%d" % (modseq[p], CHARGE) for p in peptides],
        "EG.ModifiedSequence": ["_%s_" % modseq[p] for p in peptides],
    })
    table = pd.concat([meta, wide.drop(columns="Peptide")], axis=1)
    path = tmp_path / "spectronaut_report.tsv"
    table.to_csv(path, sep="\t", index=False)

    df, out = _read(calc, path, capsys)

    assert "Spectronaut" in out
    pd.testing.assert_frame_equal(df, _expected(calc, lambda p: "%s_%d" % (modseq[p], CHARGE)),
                                  check_exact=True)
