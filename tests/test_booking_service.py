from datetime import date

import pytest

from app.services.booking import (
    apply_updates,
    clean_date,
    clean_email,
    clean_name,
    clean_time,
    missing_fields,
    next_question,
)
from app.services.llm import parse_json_object

TODAY = date(2027, 1, 10)


def test_clean_email():
    assert clean_email("  Ram@Example.COM ") == "ram@example.com"
    for bad in ["ram", "ram@", "ram@example", "a b@c.com"]:
        with pytest.raises(ValueError):
            clean_email(bad)


def test_clean_name():
    assert clean_name("  Ram   Sharma ") == "Ram Sharma"
    with pytest.raises(ValueError):
        clean_name("R")


def test_clean_date_rejects_past_and_garbage():
    assert clean_date("2027-02-01", TODAY) == "2027-02-01"
    assert clean_date("2027-01-10", TODAY) == "2027-01-10"  # today is allowed
    with pytest.raises(ValueError):
        clean_date("2027-01-09", TODAY)
    with pytest.raises(ValueError):
        clean_date("next monday", TODAY)


def test_clean_time():
    assert clean_time("9:05") == "09:05"
    with pytest.raises(ValueError):
        clean_time("25:00")


def test_apply_updates_keeps_old_values_and_reports_errors():
    state, errors = apply_updates({"name": "Ram Sharma"}, {"email": "bad", "date": "2027-02-01"}, TODAY)
    assert state == {"name": "Ram Sharma", "date": "2027-02-01"}
    assert errors == ["That email address doesn't look valid."]


def test_apply_updates_ignores_null_like_values():
    state, errors = apply_updates({}, {"name": None, "email": "null", "date": "", "time": None}, TODAY)
    assert state == {} and errors == []


def test_questions_are_asked_one_at_a_time_in_order():
    assert missing_fields({}) == ["name", "email", "date", "time"]
    assert "name" in next_question({})
    assert "email" in next_question({"name": "Ram"})
    assert "date" in next_question({"name": "Ram", "email": "r@x.com"})
    assert "time" in next_question({"name": "Ram", "email": "r@x.com", "date": "2027-02-01"})


def test_parse_json_object_handles_fences_and_garbage():
    assert parse_json_object('```json\n{"intent": "question"}\n```') == {"intent": "question"}
    assert parse_json_object("not json") == {}
    assert parse_json_object("[1, 2]") == {}
