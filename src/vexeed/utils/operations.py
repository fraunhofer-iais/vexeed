# DEPRECATED
"""
This module provides functions for all the defined data operations.
"""

import re
from functools import wraps

import pandas as pd
from schema import And, Forbidden, Optional, Or, Schema, SchemaError, Use

from vexeed.utils.df_range import get_df_range

OPERATIONS = {}


def operation(schema: dict):
    """
    Decorator: register a new operation with a uniform signature

    Args:
        schema (dict): A dictionary containing the schema for the operation

    Returns:
        function: A function that applies the specified operation
    """

    def decorator(func):
        number_vars = func.__code__.co_argcount

        @wraps(func)
        def func_apply(data, rng, *args) -> pd.DataFrame:
            if number_vars > 2:
                return func(data, rng, *args)
            else:
                return func(data, rng)

        schema["type"] = str
        OPERATIONS[func.__name__] = {"function": func_apply, "schema": Schema(schema)}
        return func_apply

    return decorator


posIntSchema = And(Use(int), lambda x: x >= 0)

rowsSchema = Schema({Optional("first"): posIntSchema, Optional("last"): posIntSchema})


class ColumnsSchema(Schema):
    """Schema for column declarations that forbids conflicting selectors."""

    def validate(self, data, _is_columns: bool = True):
        """Ensures names are not combined with indices and a level only with names."""
        data = super().validate(data, _is_columns=False)
        if _is_columns:
            if "names" in data and ("first" in data or "last" in data):
                raise SchemaError("Columns declaration cannot both specify names and indices")
            if "level" in data and "names" not in data:
                raise SchemaError("Columns declaration cannot both specify indices and a level")
        return data


columnsSchema = ColumnsSchema(
    {
        Optional("names"): Schema(And([str], len)),
        Optional("level"): posIntSchema,
        Optional("first"): posIntSchema,
        Optional("last"): posIntSchema,
    }
)


class TableOpSchema(Schema):
    """Schema that validates a table operation against its registered schema."""

    def validate(self, data, _is_table_op: bool = True, **kwargs):
        """Validates the operation type, then the operation-specific fields."""
        super().validate(data, _is_table_op=False)
        if _is_table_op:
            typ = data["type"]
            data = OPERATIONS[typ]["schema"].validate(data)
        return data


tableOpSchema = TableOpSchema(
    {"type": And(str, lambda x: x in OPERATIONS, error="Invalid type of table operation")},
    ignore_extra_keys=True,
)


def set_default_rng(data, rng):
    """
    Set default values for rows and columns if not specified otherwise

    Args:
        data (pd.DataFrame): The input dataframe
        rng (dict): A dictionary containing the range of rows and columns

    Returns:
        None
    """
    if "rows" not in rng:
        rng["rows"] = data.index
    if "columns" not in rng:
        rng["columns"] = [c for c in list(data.columns) if c != "ID"]


@operation(
    {
        Optional("rows"): rowsSchema,
        Optional("columns"): columnsSchema,
    }
)
def drop(data, rng):
    """
    Drop rows and columns from dataframe 'data'.
    """
    if not rng:
        return
    if "rows" in rng and len(rng["rows"]) > 0:
        data.drop(index=rng["rows"], inplace=True)
    if "columns" in rng and len(rng["columns"]) > 0:
        if isinstance(rng["columns"][0], tuple):
            columns = [c[rng["level"]] for c in rng["columns"]]
        else:
            columns = rng["columns"]
        data.drop(columns=columns, inplace=True, level=rng["level"])
    return data


@operation(
    {
        Optional("rows"): rowsSchema,
        Optional("columns"): columnsSchema,
    }
)
def fillna(data, rng):
    """
    Fill cells of dataframe 'data' as specified by 'rng' with empty strings.
    """
    set_default_rng(data, rng)
    row, cols = rng["rows"], rng["columns"]
    data.loc[row, cols] = data.loc[row, cols].fillna("")
    return data


@operation(
    {
        Forbidden("rows"): object,
        "columns": Schema({"names": And([str], len)}),
        "contains": str,
    }
)
def filter_str(data, rng, spec):
    """
    Filter out the specified word(s) from the range 'rng' of dataframe 'data'.
    """
    assert "rows" not in rng, "filter_str - cannot apply operation to rows"
    assert "columns" in spec and "names" in spec["columns"], (
        "filter_str - columns specification is missing/invalid"
    )
    assert "contains" in spec and isinstance(spec["contains"], str), (
        'filter_str - field "contains" missing or invalid'
    )

    contains = spec["contains"]

    def filt(x):
        return contains not in x

    for col in rng["columns"]:
        data = data[data[col].apply(filt).values]
    return data


@operation(
    {
        Optional("rows"): rowsSchema,
        Optional("columns"): columnsSchema,
    }
)
def string_join(data, rng):
    """
    Join strings in the specified rows or columns of the dataframe and
    store the result in the first row or column, respectively.
    """
    assert ("rows" in rng) != ("columns" in rng), (
        "string_join - cannot apply operation to both rows and columns"
    )
    if "rows" in rng:
        rows = rng["rows"]
        data.loc[rows[0], :] = data.loc[rows, :].agg(" ".join, axis=0)
    else:
        cols = rng["columns"]
        data[cols[0]] = data[cols].agg(" ".join, axis=1)
    return data


@operation(
    {
        "pattern": str,
        "replace": str,
        Optional("strip", default=False): Use(bool),
        Optional("rows"): rowsSchema,
        Optional("columns"): columnsSchema,
        Optional("unique"): bool,
    }
)
def regex_replace(data, rng, spec):
    """
    Perform the specified regex replacement within the given range of the dataframe.
    """
    set_default_rng(data, rng)
    rgx = re.compile(spec["pattern"])
    rpl = spec["replace"]

    def repl_recursive(x):
        y = x  # rgx.sub(rpl, x)
        z = rgx.sub(rpl, y)
        while y != z:
            y = z
            z = rgx.sub(rpl, y)
        return y

    if spec["strip"]:

        def repl(x):
            return repl_recursive(x).strip()

    else:
        repl = repl_recursive

    for col in rng["columns"]:
        rows = rng["rows"]
        data.loc[rows, col] = data.loc[rows, col].astype(str).apply(repl)
    return data


@operation(
    {
        "words": Schema(And([Or(str, Schema({"operation": tableOpSchema}))], len)),
        Optional("rows"): rowsSchema,
        Optional("columns"): columnsSchema,
    }
)
def remove_words(data, rng, spec):
    """
    From the given range of the dataframe 'data', remove the words that appear
    in the specified list spec['words'].
    """
    set_default_rng(data, rng)
    names = []
    for idx, item in enumerate(spec["words"]):
        if isinstance(item, str):
            names.append(item)
        elif isinstance(item, dict) and "operation" in item:
            names += list(apply(item["operation"], return_result=True)(data))
        else:
            raise AssertionError(f"remove_words - invalid value item (index {idx})")

    def remv(t):
        return " ".join([w for w in t.split() if w not in names])

    rows = rng["rows"]
    for col in rng["columns"]:
        data.loc[rows, col] = data.loc[rows, col].apply(remv).values
    return data


@operation(
    {"columns": Schema({"names": Schema({str: str}), Optional("level", default=0): Use(int)})}
)
def rename(data, rng, spec):
    """
    Rename columns of the dataframe 'data' as specified by the dictionary
    spec['columns']['names'].
    """
    columns = spec["columns"]
    level = columns["level"]
    data.rename(columns=columns["names"], inplace=True, level=level)
    return data


@operation({Optional("columns"): columnsSchema})
def remove_empty_rows(data, rng, spec):
    """
    Rename columns of the dataframe 'data' as specified by the dictionary
    spec['columns']['names'].
    """

    def __row_not_empty__(row):
        """
        Return 'True' if a given row of strings is not empty
        """
        return any(row.apply(lambda x: x not in ("", "nan")))

    def __non_empty_rows__(df: pd.DataFrame):
        """
        Empty docstring
        """
        return df.astype(str).apply(__row_not_empty__, axis=1).values

    set_default_rng(data, rng)
    data = data[__non_empty_rows__(data[rng["columns"]])]
    return data


@operation(
    {
        "name": And(str, len),
        Optional("position"): And(Use(int), lambda x: x >= 0),
        Optional("reset_index"): Use(bool),
    }
)
def column_from_index(data, rng, spec):
    """
    Create a named column from the index. Optionally reset the index first.
    """
    if spec.get("reset_index", False):
        data.reset_index(drop=True, inplace=True)
    name = spec["name"]
    if "position" in spec:
        data.insert(spec["position"], name, data.index)
    else:
        data[name] = data.index
    return data


def apply(spec, return_result=False):
    """
    Return a function that applies the specified operation on the data frame.
    """
    typ = spec["type"]

    def execute_operation(data, rng):
        pd.options.mode.chained_assignment = None
        try:
            ret = OPERATIONS[typ]["function"](data, rng, spec)
            pd.options.mode.chained_assignment = "warn"
            return ret
        except AssertionError as e:
            print(e.args[0])
            pd.options.mode.chained_assignment = "warn"

    def inplace(data) -> pd.DataFrame:
        rng = get_df_range(data, spec)
        return execute_operation(data, rng)

    def result(data) -> pd.DataFrame:
        rng = get_df_range(data, spec)
        if "columns" not in rng:
            return None
        ret = data[rng["columns"]].copy()
        ret = execute_operation(ret, rng)
        if len(rng["columns"]) != 1:
            return ret
        if spec.get("unique"):
            ret = ret.loc[rng["rows"], rng["columns"][0]].unique()
        else:
            ret = ret.values
        return ret

    return result if return_result else inplace
