# DEPRECATED
"""
This module provides functions to extract row- and column ranges from an operation specification.
"""

from vexeed.utils.helper import find_matching


def get_all_columns(columns, headers):
    """
    This function returns the list of all columns to keep based on the provided columns and headers.

    Args:
        columns (tuple): A tuple of column names
        headers (list): A list of header dictionaries containing information about selected and renamed columns
    Returns:
        tuple: A tuple of lists containing the names of the columns to keep at each level
    """
    names = ()
    for lvl, header in enumerate(headers):
        lvl_names = list(set(c[lvl] for c in columns))
        mtc_names = []
        if "selected_columns" in header.keys():
            mtc_names += find_matching(lvl_names, header["selected_columns"])
        if "renamed_columns" in header.keys():
            mtc_names += find_matching(lvl_names, header["renamed_columns"].keys())
        names += (sorted(mtc_names),)
    return names


def get_range(items, first, last):
    """
    This function returns the range of items as specified by the first and last indices.

    Args:
        items (list): The list of items to select from
        first (int): The starting index of the range (inclusive)
        last (int): The ending index of the range (inclusive)
    Returns:
        list: The list of items in the specified range
    """
    if not (first is None or last is None):
        if first <= last:
            ret = items[first : last + 1]
        else:
            ret = items[last : first + 1]
    elif first is not None:
        ret = items[first:]
    elif last is not None:
        ret = items[: last + 1]
    return ret


def get_df_rows(index, rows):
    """
    This function returns the specified rows to select from the data frame.

    Args:
        index (Index): The index of the data frame
        rows (dict): A dictionary containing information about the rows to select
    Returns:
        list: The list of row indices to select
    """
    keys = rows.keys()
    if "first" in keys:
        first = max(0, min(rows["first"], len(index)))
    if "last" in keys:
        last = max(0, min(rows["last"], len(index)))
    return get_range(index, first, last)


def get_df_column(all_names, column):
    """
    This function returns the index of the specified column in the list of all column names.

    Args:
        all_names (list): The list of all column names
        column (int or str): The index or name of the column to select
    Returns:
        int: The index of the column in the list of all column names, or None if not found
    """
    if isinstance(column, int):
        return max(0, min(column, len(all_names)))
    if isinstance(column, str) and column in all_names:
        return all_names.index(column)
    return None


def get_df_columns(all_names, columns):
    """
    This function returns the specified columns to select from the data frame.

    Args:
        all_names (list): The list of all column names
        columns (dict): A dictionary containing information about the columns to select
    Returns:
        tuple: A tuple containing the list of column names to select and the level of the columns
    """
    if len(all_names) == 0:
        return None, 0
    if "names" in columns:
        level = columns["level"] if "level" in columns else 0
        return find_matching(all_names, columns["names"], level=level), level
    if "first" in columns:
        first = get_df_column(all_names, columns["first"])
    if "last" in columns:
        last = get_df_column(all_names, columns["last"])
    return get_range(all_names, first, last), 0


def get_df_range(data, operation):
    """
    This function returns the specified range of the data frame.

    Args:
        data (DataFrame): The data frame to select from
        operation (dict): A dictionary containing information about the rows and columns to select
    Returns:
        dict: A dictionary containing the selected rows and columns
    """
    rng = {}
    if "rows" in operation:
        rng["rows"] = get_df_rows(data.index, operation["rows"])
    if "columns" in operation:
        rng["columns"], rng["level"] = get_df_columns(data.columns, operation["columns"])
    return rng


def set_default_rng(data, rng):
    """
    This function sets default values for rows and columns if not specified otherwise.

    Args:
        data (DataFrame): The data frame to select from
        rng (dict): A dictionary containing information about the rows and columns to select
    Returns:
        dict: The updated dictionary with default values for rows and columns
    """
    if "rows" not in rng:
        rng["rows"] = data.index
    if "columns" not in rng:
        rng["columns"] = data.columns
