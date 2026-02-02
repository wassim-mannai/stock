import numpy as np
import pandas as pd
import pytest

import pipeline


def test_clean_column_name():
    assert pipeline.clean_column_name(" BTC price ") == "BTC_price"
    assert pipeline.clean_column_name("CLEAN% index") == "CLEAN_index"


def test_robust_numeric_conversion_handles_commas_and_text():
    series = pd.Series(["1,23", "4.56", "abc", ""])
    converted = pipeline.robust_numeric_conversion(series)
    assert np.isclose(converted.iloc[0], 1.23)
    assert np.isclose(converted.iloc[1], 4.56)
    assert np.isnan(converted.iloc[2])
    assert np.isnan(converted.iloc[3])


def test_safe_log_transform_non_positive():
    series = pd.Series([1.0, 0.0, -1.0, 10.0])
    logged = pipeline.safe_log_transform(series)
    assert np.isfinite(logged.iloc[0])
    assert np.isnan(logged.iloc[1])
    assert np.isnan(logged.iloc[2])
    assert np.isclose(logged.iloc[3], np.log(10.0))


def test_validate_cusum_alpha_nearest():
    assert pipeline.validate_cusum_alpha(0.96) == 0.95
    assert pipeline.validate_cusum_alpha(0.99) == 0.99


def test_arima_sigma2_fallback():
    class Dummy:
        resid = [1.0, -1.0, 2.0]

    sigma2 = pipeline.arima_sigma2(Dummy())
    assert sigma2 > 0


@pytest.mark.parametrize("value", [None, "", " "])
def test_clean_column_name_always_str(value):
    assert isinstance(pipeline.clean_column_name(value), str)
