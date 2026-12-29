import pytest
from src.features import build_frame, validate_payload
from tests.conftest import VALID

def test_valid_payload():
    clean = validate_payload(VALID)
    assert build_frame(clean).shape[1] == len(VALID)

def test_empty_payload_rejected():
    with pytest.raises(ValueError, match="vide"):
        validate_payload({})

def test_missing_field_rejected():
    bad = dict(VALID); del bad["Contract"]
    with pytest.raises(ValueError, match="Contract"):
        validate_payload(bad)

def test_bad_category_rejected():
    bad = dict(VALID, Contract="Hebdomadaire")
    with pytest.raises(ValueError, match="invalide"):
        validate_payload(bad)

def test_negative_amount_rejected():
    with pytest.raises(ValueError, match="négatifs"):
        validate_payload(dict(VALID, MonthlyCharges=-1))
