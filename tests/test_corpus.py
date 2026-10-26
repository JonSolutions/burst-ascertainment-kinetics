"""Deterministic regression cases from the bundled stochastic-recovery corpora."""
import json
from pathlib import Path

import pytest

from independent import expected
from test_inference import run_artifact, assert_answer

ROOT = Path(__file__).parent / 'corpus'
FROZEN = json.loads((ROOT / 'stochastic_recovery_corpus.json').read_text())
INPUTS = json.loads((ROOT / 'input_regression_cases.json').read_text())
FROZEN_INDICES = [2, 20, 38, 56]
DYNAMIC_INDICES = [31, 159]


@pytest.mark.parametrize('index', FROZEN_INDICES)
def test_frozen_oracle_corpus(index):
    row = FROZEN[index]
    case = row['case']
    response = run_artifact(case)
    assert_answer(response, row['expected'], case)


@pytest.mark.parametrize('index', DYNAMIC_INDICES)
def test_dynamic_regression_corpus(index):
    case = INPUTS[index]
    truth = expected(case)
    response = run_artifact(case)
    assert_answer(response, truth, case)
