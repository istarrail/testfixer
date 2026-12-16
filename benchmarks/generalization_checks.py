"""Offline behavioral checks for Luigi and FastAPI repository holdouts."""
import asyncio
import json
import unittest
from decimal import Decimal


def flat_tuple_round_trip():
    from luigi import TupleParameter

    parameter = TupleParameter()
    value = (1, 2, 3)
    assert parameter.parse(parameter.serialize(value)) == value


def nested_list_can_be_serialized():
    from luigi import ListParameter

    parameter = ListParameter()
    value = [{"label": "example"}, {"count": 2}]
    assert json.loads(parameter.serialize(parameter.normalize(value))) == value


class LuigiContracts(unittest.TestCase):
    def test_integer_parameter(self):
        from luigi import IntParameter

        self.assertEqual(IntParameter().parse("42"), 42)

    def test_flat_list_round_trip(self):
        from luigi import ListParameter

        parameter = ListParameter()
        value = [1, "different"]
        self.assertEqual(parameter.parse(parameter.serialize(value)), value)

    def test_nested_tuple_round_trip(self):
        from luigi import TupleParameter

        parameter = TupleParameter()
        value = ((1, 2), (3, 4))
        self.assertEqual(parameter.parse(parameter.serialize(value)), value)


def decimal_validation_error():
    from fastapi.exception_handlers import request_validation_exception_handler
    from fastapi.exceptions import RequestValidationError
    from pydantic import BaseModel, ValidationError, condecimal

    class Payload(BaseModel):
        amount: condecimal(gt=Decimal("1.5"))

    try:
        Payload(amount=1)
    except ValidationError as error:
        exception = RequestValidationError(error.raw_errors)
    else:
        raise AssertionError("Expected validation failure")
    response = asyncio.run(request_validation_exception_handler(None, exception))
    assert response.status_code == 422
    assert json.loads(response.body)["detail"][0]["ctx"]["limit_value"] == 1.5


def preserve_alias_when_omitting_unset_fields():
    from fastapi.routing import serialize_response
    from pydantic import BaseModel, Field

    class Entry(BaseModel):
        label: str = Field(..., alias="displayLabel")
        count: int = 42

    class Response(BaseModel):
        item: Entry

    result = asyncio.run(serialize_response(
        field=Response.__fields__["item"],
        response_content=Entry(displayLabel="example"),
        exclude_unset=True,
        is_coroutine=True,
    ))
    assert result == {"displayLabel": "example"}


class FastAPIContracts(unittest.TestCase):
    def test_scalar_and_list_encoding(self):
        from fastapi.encoders import jsonable_encoder

        self.assertEqual(jsonable_encoder({"values": (1, 2, None)}), {"values": [1, 2, None]})

    def test_model_encoding(self):
        from fastapi.encoders import jsonable_encoder
        from pydantic import BaseModel

        class Payload(BaseModel):
            label: str

        self.assertEqual(jsonable_encoder(Payload(label="example")), {"label": "example"})

    def test_ordinary_validation_error(self):
        from fastapi.exception_handlers import request_validation_exception_handler
        from fastapi.exceptions import RequestValidationError
        from pydantic import BaseModel, ValidationError

        class Payload(BaseModel):
            quantity: int

        try:
            Payload(quantity="invalid")
        except ValidationError as error:
            exception = RequestValidationError(error.raw_errors)
        else:
            self.fail("Expected validation failure")
        response = asyncio.run(request_validation_exception_handler(None, exception))
        self.assertEqual(response.status_code, 422)
        self.assertEqual(json.loads(response.body)["detail"][0]["loc"], ["quantity"])


GENERALIZATION_CASES = {
    "holdout-luigi-03": (flat_tuple_round_trip, LuigiContracts),
    "holdout-luigi-06": (nested_list_can_be_serialized, LuigiContracts),
    "holdout-fastapi-03": (preserve_alias_when_omitting_unset_fields, FastAPIContracts),
    "holdout-fastapi-07": (decimal_validation_error, FastAPIContracts),
}
