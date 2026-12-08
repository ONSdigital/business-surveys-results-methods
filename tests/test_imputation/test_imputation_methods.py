
import pytest
from pandas.testing import assert_frame_equal
from bsrm.utils.helpers import create_test_dataframe

import pandas as pd

from bsrm.imputation.imputation_methods import (
    calc_growth_rate,
    impute_missing_value,
)


@pytest.fixture
def input_prev_df():
    """Create dataframe with data from previous year to be imputed."""
    return create_test_dataframe(
        [
            ("ruref", "imp_class", "question", "value", "prev_value",),
            (    "1",           1,       "Q1",     123,           83,),
            (    "1",           1,       "Q2",     456,          356,),
            (    "1",           1,       "Q3",     789,          689,),

            (    "2",           1,       "Q1",    None,          887,),
            (    "2",           1,       "Q2",     654,          554,),
            (    "2",           1,       "Q3",     321,          121,),

            (    "3",           1,       "Q1",     147,           47,),
            (    "3",           1,       "Q2",    None,          158,),
            (    "3",           1,       "Q3",     369,          269,),

            (    "4",           1,       "Q1",     147,           47,),
            (    "4",           1,       "Q2",     753,          653,),
            (    "4",           1,       "Q3",    None,          169,),


            (    "5",           2,       "Q1",     789,          689,),
            (    "5",           2,       "Q2",     951,          851,),
            (    "5",           2,       "Q3",     123,           23,),

            (    "6",           2,       "Q1",    None,          641,),
            (    "6",           2,       "Q2",     852,          752,),
            (    "6",           2,       "Q3",     963,          863,),

            (    "7",           2,       "Q1",     321,          121,),
            (    "7",           2,       "Q2",    None,          554,),
            (    "7",           2,       "Q3",     987,          887,),

            (    "8",           2,       "Q1",     789,          689,),
            (    "8",           2,       "Q2",     456,          356,),
            (    "8",           2,       "Q3",    None,           23,),

            # This group does not have enough members with both periods for valid imputation so
            # imputed_value should be None
            (    "9",           3,       "Q1",     123,          321,),
            (   "10",           3,       "Q1",     456,          654,),
            (   "11",           3,       "Q1",    None,          987,),
        ]
    )


@pytest.fixture
def expected_prev_df():
    """Create dataframe with data imputed from previous year values."""
    return create_test_dataframe(
        [
            ("ruref", "imp_class", "question", "value", "prev_value", "imputed_value",),
            (    "1",           1,       "Q1",     123,           83,            None,),
            (    "1",           1,       "Q2",     456,          356,            None,),
            (    "1",           1,       "Q3",     789,          689,            None,),

            (    "2",           1,       "Q1",    None,          887,     2774.234043,),
            (    "2",           1,       "Q2",     654,          554,            None,),
            (    "2",           1,       "Q3",     321,          121,            None,),

            (    "3",           1,       "Q1",     147,           47,            None,),
            (    "3",           1,       "Q2",    None,          158,     186.5198556,),
            (    "3",           1,       "Q3",     369,          269,            None,),

            (    "4",           1,       "Q1",     147,           47,            None,),
            (    "4",           1,       "Q2",     753,          653,            None,),
            (    "4",           1,       "Q3",    None,          169,     231.8252788,),


            (    "5",           2,       "Q1",     789,          689,            None,),
            (    "5",           2,       "Q2",     951,          851,            None,),
            (    "5",           2,       "Q3",     123,           23,            None,),

            (    "6",           2,       "Q1",    None,          641,     734.0333817,),
            (    "6",           2,       "Q2",     852,          752,            None,),
            (    "6",           2,       "Q3",     963,          863,            None,),

            (    "7",           2,       "Q1",     321,          121,            None,),
            (    "7",           2,       "Q2",    None,          554,     627.6702128,),
            (    "7",           2,       "Q3",     987,          887,            None,),

            (    "8",           2,       "Q1",     789,          689,            None,),
            (    "8",           2,       "Q2",     456,          356,            None,),
            (    "8",           2,       "Q3",    None,           23,     25.66512167,),

            (    "9",           3,       "Q1",     123,          321,            None,),
            (   "10",           3,       "Q1",     456,          654,            None,),
            (   "11",           3,       "Q1",    None,          987,            None,),
        ]
    )

def test_impute_prev(
    input_prev_df: pd.DataFrame,
    expected_prev_df: pd.DataFrame,
):
    """Test the previous year imputation function."""

    result_df = impute_missing_value(
        df=input_prev_df.copy(),
        current_value="value",
        prev_value="prev_value",
        adjusted = False,
        keep_qa_cols = False,
    )

    assert_frame_equal(result_df, expected_prev_df)


@pytest.fixture
def input_div_by_zero_df():
    """Create dataframe with data that includes a division by zero."""
    return create_test_dataframe(
        [
            ("col_a",  "col_b",),
            (   1.0,      1,),
            (  10.0,      None,),
            ( 100.0,      None,),
            (1000.0,      0,),
        ]
    )


@pytest.fixture
def expected_div_by_zero_df():
    """Create dataframe with data that includes a divide by zero handled correctly."""
    return create_test_dataframe(
        [
            ("col_a",  "col_b", "growth_rate"),
            (   1.0,         1,            1,),
            (  10.0,         2,            5,),
            ( 100.0,         3,    33.333333,),
            (1000.0,         0,         None,),
        ]
    )


def test_calc_growth_rate(
    input_div_by_zero_df: pd.DataFrame,
    expected_div_by_zero_df: pd.DataFrame,
):
    """Test that growth rates are calculated handling division by zero correctly."""
    result_df = calc_growth_rate(input_div_by_zero_df, "col_a", "col_b")
    print(result_df)
    assert_frame_equal(result_df, expected_div_by_zero_df )
