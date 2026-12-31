"""Tests for the bundled survival datasets."""

from __future__ import annotations

from typing import Any

import pytest

from greenwood import data


def test_available_datasets() -> None:
    assert set(data.available_datasets()) == {
        "lung",
        "veteran",
        "ovarian",
        "pbc",
        "pbcseq",
        "colon",
        "mgus2",
        "bladder",
        "bladder2",
        "e1684",
        "us_mortality",
    }


def test_load_lung() -> None:
    df = data.load_dataset("lung")
    assert df.shape == (228, 10)
    assert "time" in df.columns
    assert "status" in df.columns


def test_load_veteran() -> None:
    assert data.load_dataset("veteran").shape == (137, 8)


def test_load_pbcseq() -> None:
    df = data.load_dataset("pbcseq")
    assert df.shape == (1945, 19)
    # key columns for TVC usage
    for col in ("id", "day", "bili", "albumin", "futime", "status"):
        assert col in df.columns


def test_load_bladder() -> None:
    # The marginal layout has four rows per patient, and the counting-process one a row per
    # interval between recurrences.
    marginal = data.load_dataset("bladder", backend="polars")
    assert marginal.shape == (340, 7)
    assert marginal["enum"].unique().sort().to_list() == [1, 2, 3, 4]
    assert marginal["id"].n_unique() == 85
    counting = data.load_dataset("bladder2", backend="polars")
    assert counting.shape == (178, 8)
    assert counting["id"].n_unique() == 85
    assert (counting["start"] < counting["stop"]).all()


def test_load_us_mortality() -> None:
    # A complete grid of annual rates by calendar year, sex, and single year of age.
    rates = data.load_dataset("us_mortality", backend="polars")
    assert rates.columns == ["year", "sex", "age", "rate"]
    assert rates.shape == (81 * 2 * 110, 4)
    assert rates["sex"].unique().sort().to_list() == ["female", "male"]
    assert (rates["rate"] > 0).all()


def test_load_polars_backend() -> None:
    df = data.load_dataset("lung", backend="polars")
    assert df.shape == (228, 10)


def test_load_pandas_backend() -> None:
    pd = pytest.importorskip("pandas")
    df = data.load_dataset("lung", backend="pandas")
    assert isinstance(df, pd.DataFrame)
    assert df.shape == (228, 10)


def test_load_pyarrow_backend() -> None:
    pa = pytest.importorskip("pyarrow")
    table = data.load_dataset("lung", backend="pyarrow")
    assert isinstance(table, pa.Table)
    assert table.shape == (228, 10)


def test_default_backend_prefers_polars() -> None:
    # With both installed (as in dev), the agnostic default resolves to Polars.
    pl = pytest.importorskip("polars")
    assert isinstance(data.load_dataset("lung"), pl.DataFrame)


FACTORS = {
    ("veteran", "celltype"): ["squamous", "smallcell", "adeno", "large"],
    ("colon", "rx"): ["Obs", "Lev", "Lev+5FU"],
    ("pbc", "sex"): ["m", "f"],
    ("pbcseq", "sex"): ["m", "f"],
    ("mgus2", "sex"): ["F", "M"],
}

# Text columns that aren't factors in R.
TEXT = {("us_mortality", "sex")}


@pytest.mark.parametrize(("name", "column"), list(FACTORS))
def test_factor_columns_load_with_r_levels(name: str, column: str) -> None:
    pd = pytest.importorskip("pandas")
    pl = pytest.importorskip("polars")
    levels = FACTORS[(name, column)]
    polars_df = data.load_dataset(name, backend="polars")
    assert polars_df.schema[column] == pl.Enum(levels)
    pandas_df = data.load_dataset(name, backend="pandas")
    assert isinstance(pandas_df[column].dtype, pd.CategoricalDtype)
    assert list(pandas_df[column].cat.categories) == levels
    assert not pandas_df[column].cat.ordered
    assert pandas_df[column].astype(str).tolist() == polars_df[column].cast(pl.String).to_list()


@pytest.mark.parametrize(("name", "column"), list(FACTORS))
def test_factor_columns_are_arrow_dictionaries_with_r_levels(name: str, column: str) -> None:
    pa = pytest.importorskip("pyarrow")
    pl = pytest.importorskip("polars")
    levels = FACTORS[(name, column)]
    values = data.load_dataset(name, backend="pyarrow").column(column).combine_chunks()
    assert pa.types.is_dictionary(values.type)
    assert not values.type.ordered
    assert values.dictionary.to_pylist() == levels
    polars_df = data.load_dataset(name, backend="polars")
    assert values.cast(pa.string()).to_pylist() == polars_df[column].cast(pl.String).to_list()


@pytest.mark.parametrize("name", sorted(data.available_datasets()))
def test_pyarrow_backend_matches_polars(name: str) -> None:
    pytest.importorskip("pyarrow")
    pl = pytest.importorskip("polars")
    factors = [column for dataset, column in FACTORS if dataset == name]
    polars_df = data.load_dataset(name, backend="polars")
    from_arrow: Any = pl.from_arrow(data.load_dataset(name, backend="pyarrow"))
    as_text = pl.col(factors).cast(pl.String)
    assert from_arrow.with_columns(as_text).equals(polars_df.with_columns(as_text))


@pytest.mark.parametrize("name", sorted(data.available_datasets()))
def test_other_columns_are_numeric_in_both_backends(name: str) -> None:
    pd = pytest.importorskip("pandas")
    pl = pytest.importorskip("polars")
    factors = {column for dataset, column in FACTORS if dataset == name}
    text = {column for dataset, column in TEXT if dataset == name}
    polars_df = data.load_dataset(name, backend="polars")
    pandas_df = data.load_dataset(name, backend="pandas")
    for column in set(polars_df.columns) - factors - text:
        assert polars_df.schema[column].is_numeric(), f"{name}${column}"
        assert pd.api.types.is_numeric_dtype(pandas_df[column]), f"{name}${column}"
        # Missing values are missing in both, not text.
        assert polars_df[column].null_count() == int(pandas_df[column].isna().sum())
    pd.testing.assert_frame_equal(
        polars_df.with_columns(pl.col(c).cast(pl.String) for c in factors).to_pandas(),
        pandas_df.astype(dict.fromkeys(factors, object)),
        check_dtype=False,
    )


def test_unknown_dataset_raises() -> None:
    with pytest.raises(ValueError, match="Unknown dataset"):
        data.load_dataset("nope")


def test_unknown_backend_raises() -> None:
    with pytest.raises(ValueError, match="Unknown backend"):
        data.load_dataset("lung", backend="numpy")
