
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
            ("ruref", "question", "value", "prev_value", "to_impute", "sic_4dig", "sic_3dig", "sic_2dig", "growth_rate", "final_imp_class",   "imp_type", "num_valid"),
            (    "1",       "Q1",     123,           83,       False,      1234,         123,         12,   1.481927711,              1234,  "prev_year",           3),
            (    "1",       "Q2",     456,          356,       False,      1234,         123,         12,   1.280898876,              1234,  "prev_year",           3),
            (    "1",       "Q3",     789,          689,       False,      1234,         123,         12,   1.145137881,              1234,  "prev_year",           3),

            (    "2",       "Q1",    None,          887,        True,      1234,         123,         12,          None,              1234,  "prev_year",           3),
            (    "2",       "Q2",     654,          554,       False,      1234,         123,         12,   1.180505415,              1234,  "prev_year",           3),
            (    "2",       "Q3",     321,          121,       False,      1234,         123,         12,   2.652892562,              1234,  "prev_year",           3),

            (    "3",       "Q1",     147,           47,       False,      1234,         123,         12,   3.127659574,              1234,  "prev_year",           3),
            (    "3",       "Q2",    None,          158,        True,      1234,         123,         12,          None,              1234,  "prev_year",           3),
            (    "3",       "Q3",     369,          269,       False,      1234,         123,         12,   1.371747212,              1234,  "prev_year",           3),

            (    "4",       "Q1",     147,           47,       False,      1234,         123,         12,   3.127659574,              1234,  "prev_year",           3),
            (    "4",       "Q2",     753,          653,       False,      1234,         123,         12,   1.153139357,              1234,  "prev_year",           3),
            (    "4",       "Q3",    None,          169,        True,      1234,         123,         12,          None,              1234,  "prev_year",           3),


            (    "5",       "Q1",     789,          689,       False,      5678,         567,         56,   1.145137881,              5678,  "prev_year",           3),
            (    "5",       "Q2",     951,          851,       False,      5678,         567,         56,   1.117508813,              5678,  "prev_year",           3),
            (    "5",       "Q3",     123,           23,       False,      5678,         567,         56,   5.347826087,              5678,  "prev_year",           3),

            (    "6",       "Q1",    None,          641,        True,      5678,         567,         56,          None,              5678,  "prev_year",           3),
            (    "6",       "Q2",     852,          752,       False,      5678,         567,         56,   1.132978723,              5678,  "prev_year",           3),
            (    "6",       "Q3",     963,          863,       False,      5678,         567,         56,   1.115874855,              5678,  "prev_year",           3),

            (    "7",       "Q1",     321,          121,       False,      5678,         567,         56,   2.652892562,              5678,  "prev_year",           3),
            (    "7",       "Q2",    None,          554,        True,      5678,         567,         56,          None,              5678,  "prev_year",           3),
            (    "7",       "Q3",     987,          887,       False,      5678,         567,         56,   1.112739572,              5678,  "prev_year",           3),

            (    "8",       "Q1",     789,          689,       False,      5678,         567,         56,   1.145137881,              5678,  "prev_year",           3),
            (    "8",       "Q2",     456,          356,       False,      5678,         567,         56,   1.280898876,              5678,  "prev_year",           3),
            (    "8",       "Q3",    None,           23,        True,      5678,         567,         56,          None,              5678,  "prev_year",           3),

            # This group does not have enough members with both periods for valid imputation so
            # imputed_value should be None
            (    "9",       "Q1",     123,          321,       False,      9999,         999,         99,   0.383177570,              9999,  "prev_year",           2),
            (   "10",       "Q1",     456,          654,       False,      9999,         999,         99,   0.697247706,              9999,  "prev_year",           2),
            (   "11",       "Q1",    None,          987,        True,      9999,         999,         99,          None,              9999,  "prev_year",           2),
        ]
    )


@pytest.fixture
def expected_prev_df():
    """Create dataframe with data imputed from previous year values."""
    return create_test_dataframe(
        [
            ("ruref", "question", "value", "prev_value", "to_impute", "sic_4dig", "sic_3dig", "sic_2dig", "growth_rate", "final_imp_class",   "imp_type", "num_valid", "imputed_value"),
            (    "1",       "Q1",     123,           83,       False,      1234,         123,         12,   1.481927711,              1234,  "prev_year",           3,           None,),
            (    "1",       "Q2",     456,          356,       False,      1234,         123,         12,   1.280898876,              1234,  "prev_year",           3,           None,),
            (    "1",       "Q3",     789,          689,       False,      1234,         123,         12,   1.145137881,              1234,  "prev_year",           3,           None,),

            (    "2",       "Q1",    None,          887,        True,      1234,         123,         12,          None,              1234,  "prev_year",           3,    2774.234043,),
            (    "2",       "Q2",     654,          554,       False,      1234,         123,         12,   1.180505415,              1234,  "prev_year",           3,           None,),
            (    "2",       "Q3",     321,          121,       False,      1234,         123,         12,   2.652892562,              1234,  "prev_year",           3,           None,),

            (    "3",       "Q1",     147,           47,       False,      1234,         123,         12,   3.127659574,              1234,  "prev_year",           3,           None,),
            (    "3",       "Q2",    None,          158,        True,      1234,         123,         12,          None,              1234,  "prev_year",           3,    186.5198556,),
            (    "3",       "Q3",     369,          269,       False,      1234,         123,         12,   1.371747212,              1234,  "prev_year",           3,           None,),

            (    "4",       "Q1",     147,           47,       False,      1234,         123,         12,   3.127659574,              1234,  "prev_year",           3,           None,),
            (    "4",       "Q2",     753,          653,       False,      1234,         123,         12,   1.153139357,              1234,  "prev_year",           3,           None,),
            (    "4",       "Q3",    None,          169,        True,      1234,         123,         12,          None,              1234,  "prev_year",           3,    231.8252788,),


            (    "5",       "Q1",     789,          689,       False,      5678,         567,         56,   1.145137881,              5678,  "prev_year",           3,           None,),
            (    "5",       "Q2",     951,          851,       False,      5678,         567,         56,   1.117508813,              5678,  "prev_year",           3,           None,),
            (    "5",       "Q3",     123,           23,       False,      5678,         567,         56,   5.347826087,              5678,  "prev_year",           3,           None,),

            (    "6",       "Q1",    None,          641,        True,      5678,         567,         56,          None,              5678,  "prev_year",           3,    734.0333817,),
            (    "6",       "Q2",     852,          752,       False,      5678,         567,         56,   1.132978723,              5678,  "prev_year",           3,           None,),
            (    "6",       "Q3",     963,          863,       False,      5678,         567,         56,   1.115874855,              5678,  "prev_year",           3,           None,),

            (    "7",       "Q1",     321,          121,       False,      5678,         567,         56,   2.652892562,              5678,  "prev_year",           3,           None,),
            (    "7",       "Q2",    None,          554,        True,      5678,         567,         56,          None,              5678,  "prev_year",           3,    627.6702128,),
            (    "7",       "Q3",     987,          887,       False,      5678,         567,         56,   1.112739572,              5678,  "prev_year",           3,           None,),

            (    "8",       "Q1",     789,          689,       False,      5678,         567,         56,   1.145137881,              5678,  "prev_year",           3,           None,),
            (    "8",       "Q2",     456,          356,       False,      5678,         567,         56,   1.280898876,              5678,  "prev_year",           3,           None,),
            (    "8",       "Q3",    None,           23,        True,      5678,         567,         56,          None,              5678,  "prev_year",           3,    25.66512167,),

            # This group does not have enough members with both periods for valid imputation so
            # imputed_value should be None
            (    "9",       "Q1",     123,          321,       False,      9999,         999,         99,   0.383177570,              9999,  "prev_year",           2,           None,),
            (   "10",       "Q1",     456,          654,       False,      9999,         999,         99,   0.697247706,              9999,  "prev_year",           2,           None,),
            (   "11",       "Q1",    None,          987,        True,      9999,         999,         99,          None,              9999,  "prev_year",           2,           None,),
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
    print(result_df)
    assert_frame_equal(result_df, expected_prev_df)


@pytest.fixture
def input_div_by_zero_df():
    """Create dataframe with data that includes a division by zero."""
    return create_test_dataframe(
        [
            ("col_a",  "col_b",),
            (   1.0,      1,),
            (  10.0,      2,),
            ( 100.0,      3,),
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
    assert_frame_equal(result_df, expected_div_by_zero_df )
