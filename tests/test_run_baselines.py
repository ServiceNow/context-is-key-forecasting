"""Regression tests for selecting baselines without unrelated API credentials."""

import runpy
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from nixtla import NixtlaClient


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "run_baselines.py"


@pytest.fixture
def isolated_launcher(monkeypatch, tmp_path):
    # Isolate unrelated GPU/model dependencies and dataset discovery. The
    # launcher, configuration, naive/statistical and TimeGEN implementations
    # are loaded from their real files; only task evaluation is substituted.
    monkeypatch.delenv("CIK_NIXTLA_API_KEY", raising=False)
    monkeypatch.delenv("NIXTLA_API_KEY", raising=False)
    monkeypatch.delenv("CIK_NIXTLA_BASE_URL", raising=False)
    monkeypatch.delenv("NIXTLA_BASE_URL", raising=False)
    monkeypatch.setenv("CIK_MODEL_STORE", str(tmp_path / "models"))
    monkeypatch.setenv("CIK_DATA_STORE", str(tmp_path / "data"))

    def module(name, **attributes):
        result = ModuleType(name)
        result.__dict__.update(attributes)
        return result

    def benchmark_module(name):
        return name == "cik_benchmark" or name.startswith("cik_benchmark.")

    modules = {
        name: value
        for name, value in sys.modules.copy().items()
        if benchmark_module(name)
    }
    for name in modules:
        del sys.modules[name]

    evaluation = Mock()
    sys.modules["cik_benchmark"] = module(
        "cik_benchmark", __path__=[str(ROOT / "cik_benchmark")]
    )
    sys.modules["cik_benchmark.base"] = module("cik_benchmark.base", BaseTask=object)
    sys.modules["cik_benchmark.evaluation"] = module(
        "cik_benchmark.evaluation", evaluate_all_tasks=evaluation
    )
    for name, symbols in {
        "direct_prompt": ["DirectPrompt"],
        "lag_llama": ["lag_llama"],
        "chronos": ["ChronosForecaster"],
        "moirai": ["MoiraiForecaster"],
        "llm_processes": ["LLMPForecaster"],
        "timellm": ["TimeLLMForecaster"],
        "unitime": ["UniTimeForecaster"],
        "r_forecast": ["R_ETS", "R_Arima"],
    }.items():
        fullname = f"cik_benchmark.baselines.{name}"
        sys.modules[fullname] = module(
            fullname, **{symbol: Mock() for symbol in symbols}
        )

    validation = Mock(return_value=False)
    monkeypatch.setattr(NixtlaClient, "validate_api_key", validation)
    try:
        with pd.option_context(
            "display.max_columns", pd.get_option("display.max_columns"),
            "display.max_rows", pd.get_option("display.max_rows"),
        ):
            yield evaluation, validation
    finally:
        # Restore any package modules that the rest of the suite had imported.
        for name in list(sys.modules):
            if benchmark_module(name):
                del sys.modules[name]
        sys.modules.update(modules)


def test_list_experiments_without_nixtla_credentials(
    isolated_launcher, monkeypatch, capsys
):
    _, validation = isolated_launcher
    monkeypatch.setattr(sys, "argv", [str(LAUNCHER), "--list-exps"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(LAUNCHER), run_name="__main__")
    assert exc.value.code is None
    output = capsys.readouterr().out
    assert "experiment_naive(" in output
    assert "experiment_statsmodels(" in output
    assert "experiment_timegen1(" in output
    assert "cik_benchmark.baselines.timegen" not in sys.modules
    validation.assert_not_called()


def test_non_timegen_baselines_run_without_nixtla_credentials(
    isolated_launcher, tmp_path
):
    evaluation, validation = isolated_launcher
    task = SimpleNamespace(
        past_time=pd.DataFrame(
            {"value": [1.0, 2.0, 4.0, 4.0, 5.0, 7.0, 7.0, 9.0]},
            index=pd.date_range("2026-01-01", periods=8, freq="D"),
        ),
        future_time=pd.DataFrame(
            {"value": [10.0, 11.0]},
            index=pd.date_range("2026-01-09", periods=2, freq="D"),
        ),
        seasonal_period=0,
    )

    def evaluate(forecaster, *, n_samples, **kwargs):
        output = forecaster(task, n_samples)
        samples = output[0] if isinstance(output, tuple) else output
        assert samples.shape == (n_samples, len(task.future_time), 1)
        assert np.isfinite(samples).all()
        return samples

    evaluation.side_effect = evaluate
    runner = runpy.run_path(str(LAUNCHER))
    runner["experiment_naive"](n_samples=3, output_folder=tmp_path)
    runner["experiment_statsmodels"](n_samples=3, output_folder=tmp_path)
    assert evaluation.call_count == 3  # random, oracle, and exponential smoothing
    assert "cik_benchmark.baselines.timegen" not in sys.modules
    validation.assert_not_called()


def test_timegen_still_validates_credentials_when_selected(
    isolated_launcher, monkeypatch, tmp_path
):
    evaluation, validation = isolated_launcher
    monkeypatch.setenv("CIK_NIXTLA_API_KEY", "test-not-a-real-key")
    monkeypatch.setenv("CIK_NIXTLA_BASE_URL", "https://example.invalid")
    runner = runpy.run_path(str(LAUNCHER))
    validation.assert_not_called()

    with pytest.raises(AssertionError, match="Invalid API key or base URL"):
        runner["experiment_timegen1"](n_samples=3, output_folder=tmp_path)
    validation.assert_called_once_with()
    evaluation.assert_not_called()


def test_timegen_dispatches_the_original_forecaster(
    isolated_launcher, monkeypatch, tmp_path
):
    evaluation, validation = isolated_launcher
    monkeypatch.setenv("CIK_NIXTLA_API_KEY", "test-not-a-real-key")
    monkeypatch.setenv("CIK_NIXTLA_BASE_URL", "https://example.invalid")
    validation.return_value = True
    runner = runpy.run_path(str(LAUNCHER))
    validation.assert_not_called()

    expected = {"result": "test"}
    evaluation.return_value = expected
    result, extra = runner["experiment_timegen1"](
        n_samples=3, output_folder=tmp_path, max_parallel=2, skip_cache_miss=True
    )
    from cik_benchmark.baselines.timegen import timegen1

    validation.assert_called_once_with()
    evaluation.assert_called_once_with(
        timegen1,
        n_samples=3,
        output_folder=f"{tmp_path}/timegen1/",
        max_parallel=2,
        skip_cache_miss=True,
    )
    assert result is expected and extra == {}
