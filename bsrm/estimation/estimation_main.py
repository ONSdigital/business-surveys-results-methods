"""Main file for the estimation module.

In general pipeline use, individual functions from this module could be imported and used
separately with appropriate filtering and preprocessing steps.

This script acts as a runner for the estimation functions to be run in sequence.

NOTE: This code now expects the question values are in a single column with a corresponding
column for the question number. The same holds for the auxiliary variables.

EXAMPLE INPUT:

"reference" | "question" | "value" | "aux_var" | "aux_var_type" |
"RU1"       | "Q1"       | 10      | 100       | "employment" |
"RU1"       | "Q2"       | 200     | 2000      | "turnover" |
"RU2"       | "Q1"       | 33      | 300       | "employment" |
"RU2"       | "Q2"       | 5000    | 9000      | "turnover" |

See the component tests in the tests/test_estimation_main.py script for fuller examples.

To use this script and run it directly, provide the appropriate input and output file paths
and variable names in the section under `if __name__ == "__main__":`.
"""

import logging
from pathlib import Path
import pandas as pd

from bsrm.estimation.calculate_weights import (
    calculate_a_weights,
    calculate_g_weights,
    create_weights_qa_df,
)
from bsrm.estimation.apply_weights import apply_weights  # noqa
from bsrm.utils.io_mods import safeload_yaml
from bsrm.utils.validate_user_input import (
    validate_estimation_config_dict,
    validate_run_estimation_input,
)

EstMainLogger = logging.getLogger(__name__)


def run_estimation(
    df: pd.DataFrame,
    a_wgt_band_col: str,
    g_wgt_band_col: str | None,
    ru_col: str,
    univ_count_col: str,
    aux_col: str | None = None,
    univ_aux_col: str | None = None,
    incl_g_wts: bool = True,
    g_wgt_type_col: str | None = None,
    no_g_wgt_indicator: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run the estimation module.

    Parameters
    ----------
    df: pd.DataFrame
        The survey data where estimation will be applied.
    a_wgt_band_col: str
        The name of the column representing the a weight band (strata).
    g_wgt_band_col: str | None
        The name of the column representing the g weight band (if applicable).
    ru_col: str
        The name of the column representing the reference unit.
    univ_count_col: str
        The name of the column representing the universe count.
    aux_col: str | None
        The name of the column representing the auxiliary variable.
    univ_aux_col: str | None
        The name of the column representing the universe auxiliary variable.
    incl_g_wts: bool
        Whether to include g weights in the calculation.
    g_wgt_type_col: str | None
        The name of the column specifying the type of g weight for each reference unit.
    no_g_wgt_indicator: str | None
        The column value indicating no g weights should be applied for a reference unit.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        The first element is the main dataset after the application of estimation.
        The second element is the QA dataframe.
    """
    EstMainLogger.info("Starting estimation weights calculation...")

    validate_run_estimation_input(
        df,
        a_wgt_band_col,
        ru_col,
        univ_count_col,
        g_wgt_band_col,
        aux_col,
        univ_aux_col,
        incl_g_wts,
        g_wgt_type_col,
    )
    # de-duplicate the dataframe - needed as we have repeats of the rows for each question
    wanted_cols = [ru_col, a_wgt_band_col, univ_count_col]
    if incl_g_wts:
        extra_cols = [g_wgt_band_col, aux_col, univ_aux_col, g_wgt_type_col]
        wanted_cols += [col for col in extra_cols if col is not None]

    prepared_df = df.copy()[wanted_cols]
    prepared_df = prepared_df.drop_duplicates()

    # calculate the weights
    weighted_df = calculate_a_weights(prepared_df, a_wgt_band_col, ru_col, univ_count_col)

    if incl_g_wts and (
        g_wgt_band_col is not None
        and aux_col is not None
        and univ_aux_col is not None
        and g_wgt_type_col is not None
    ):
        condition = weighted_df[g_wgt_type_col] != no_g_wgt_indicator
        weighted_df["g_weight"] = 1.0

        df_calc_g_wgt = calculate_g_weights(
            weighted_df.loc[condition], g_wgt_band_col, aux_col, univ_aux_col, g_wgt_type_col
        )

        weighted_df.loc[condition, "g_weight"] = df_calc_g_wgt["g_weight"]
        weighted_df.loc[condition, f"{aux_col}_sum"] = df_calc_g_wgt[f"{aux_col}_sum"]

    else:
        df_calc_g_wgt = weighted_df.copy()

    # Create a QA dataframe
    qa_frame = create_weights_qa_df(
        df_calc_g_wgt,
        univ_count_col,
        a_wgt_band_col,
        g_wgt_band_col,
        incl_g_wts,
        g_wgt_type_col,
    )

    # finally join the extra columns from the weighted dataframe to the original
    extra_cols_to_join = [col for col in weighted_df.columns if col not in df.columns]
    weighted_df = df.merge(
        weighted_df[extra_cols_to_join + [ru_col, g_wgt_type_col]],
        on=[ru_col, g_wgt_type_col],
        how="left",
    )

    # fill nulls in a_weight and g_weight with 1.0
    weighted_df["a_weight"] = weighted_df["a_weight"].fillna(1.0)
    weighted_df["g_weight"] = weighted_df["g_weight"].fillna(1.0)

    return weighted_df, qa_frame


# example usage
if __name__ == "__main__":
    config_path = "example_estimation_config.yaml"

    root_path = "Q:/IABS project/Test data/estimation_tests/"
    input_path = root_path + "estimation_component_test_input.csv"
    qa_output_path = root_path + "estimation_component_test_qa_output.csv"
    data_with_weights_output_path = root_path + "estimation_component_test_output.csv"
    data_with_weights_applied_output_path = root_path + "estimation_component_test_final_output.csv"

    df = pd.read_csv(input_path)

    config_path = Path(config_path)
    if not config_path.is_absolute():
        config_path = Path(__file__).with_name(config_path.name)

    config_dict = safeload_yaml(str(config_path))
    config = validate_estimation_config_dict(config_dict)

    # ensure value column is of type float
    df[config["value_col"]] = df[config["value_col"]].astype(float)

    # call the method to return the dataframe with new weights columns, and qa dataframe
    weighted_df, qa_df = run_estimation(
        df=df,
        a_wgt_band_col=config["a_wgt_band_col"],
        g_wgt_band_col=config["g_wgt_band_col"],
        ru_col=config["ru_col"],
        univ_count_col=config["univ_count_col"],
        aux_col=config["aux_col"],
        univ_aux_col=config["univ_aux_col"],
        incl_g_wts=config["incl_g_wts"],
        g_wgt_type_col=config["g_wgt_type_col"],
        no_g_wgt_indicator=config["no_g_wgt_indicator"],
    )

    # call the method to return the dataframe with the new weights applied
    # to the specified columns, and qa dataframe
    final_weighted_df = apply_weights(
        weighted_df.copy(),
        a_weight_columns=config["a_weight_columns"],
        g_weight_columns=config["g_weight_columns"],
        question_col=config["question_col"],
        value_col=config["value_col"],
        calc_g_weight=config["incl_g_wts"],
        round_val=config["round_val"],
    )

    # save the intermediate and final outputs
    weighted_df.to_csv(data_with_weights_output_path, index=False)
    qa_df.to_csv(qa_output_path, index=False)
    final_weighted_df.to_csv(data_with_weights_applied_output_path, index=False)
