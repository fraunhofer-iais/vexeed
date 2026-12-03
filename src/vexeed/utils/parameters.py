# DEPRECATED
"""
This module provides functions to register and parse typed parameters.
"""

from functools import wraps

from schema import And, Optional, Schema, Use

PARAMETER_TYPES = {}


def register_type(schema: dict):
    """Decorator that registers a new parameter type.

    Args:
        schema (dict): The schema dictionary used to validate the parameter type.

    Returns:
        Callable: A decorator that wraps the target function and registers it in
            ``PARAMETER_TYPES``.
    """

    def decorator(func):
        number_vars = func.__code__.co_argcount

        @wraps(func)
        def func_apply(val, **kwargs):
            param = get_empty_param()
            if number_vars > 2:
                func(val, param, **kwargs)
            else:
                func(val, param)
            return param["log"], param["value"]

        schema["type"] = str
        PARAMETER_TYPES[func.__name__] = {"function": func_apply, "schema": Schema(schema)}
        return func_apply

    return decorator


class ParameterSchema(Schema):
    """Schema that validates a parameter against its registered type schema."""

    def validate(self, data, _is_param: bool = True, **kwargs):
        """Validates the parameter type, then the type-specific fields."""
        super().validate(data, _is_param=False)
        if _is_param:
            typ = data["type"]
            data = PARAMETER_TYPES[typ]["schema"].validate(data)
        return data


parameterSchema = ParameterSchema(
    {"type": And(str, lambda x: x in PARAMETER_TYPES, error="Invalid parameter type")},
    ignore_extra_keys=True,
)


def get_empty_param():
    """Returns an empty parameter dictionary with ``value`` and ``log`` set to None.

    Returns:
        dict: A dictionary with keys ``"value"`` and ``"log"``, both initialised to None.
    """
    return {"value": None, "log": None}


@register_type({"value": str})
def string(val: str, param) -> None:
    """Parses a string parameter.

    Args:
        val (str): The string value to parse.
        param (dict): The parameter dictionary to populate with the parsed value.
    """
    param["value"] = param["log"] = val


@register_type({"value": Use(int)})
def integer(val: str | int, param) -> None:
    """Parses an integer parameter.

    Args:
        val (Union[str, int]): The integer value (or string representation) to parse.
        param (dict): The parameter dictionary to populate with the parsed value.
    """
    param["value"] = param["log"] = val


@register_type({"value": Use(float)})
def floatingpoint(val: float, param) -> None:
    """Parses a floating-point parameter.

    Args:
        val (float): The float value to parse.
        param (dict): The parameter dictionary to populate with the parsed value.
    """
    param["value"] = param["log"] = val


@register_type({"value": Use(bool)})
def boolean(val: bool, param) -> None:
    """Parses a boolean parameter.

    Args:
        val (bool): The boolean value to parse.
        param (dict): The parameter dictionary to populate with the parsed value.
    """
    param["value"] = param["log"] = val


@register_type({"value": [object]})
def array(val: list, param) -> None:
    """Parses an array or list parameter.

    Args:
        val (list): The list value to parse.
        param (dict): The parameter dictionary to populate with the parsed value.
    """
    param["value"] = val


# Manual definition of "sql" parameter. This is only for config parsing. The actual loading takes
# place in Experiment.__fetch_parameters__(), which is why "function" is None.
PARAMETER_TYPES["sql"] = {
    "function": None,
    "schema": Schema({"type": str, "value": str, Optional("is_column"): Use(bool)}),
}


def fetch_parameter(spec: dict):
    """Fetches the actual values from the parameter spec and returns them with log metadata.

    Args:
        spec (dict): The parameter specification dictionary. Must contain at least
            ``"type"`` and ``"value"`` keys; any additional keys are forwarded as
            keyword arguments to the registered type function.

    Returns:
        tuple: A tuple of ``(log, value)`` as returned by the registered type function.
    """
    kwargs = {k: spec[k] for k in spec if k not in ["type", "value"]}
    return PARAMETER_TYPES[spec["type"]]["function"](spec["value"], **kwargs)
