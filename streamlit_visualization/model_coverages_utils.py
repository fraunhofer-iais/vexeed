"""Plotly figure builders for the Model Coverages page."""

from ast import literal_eval

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def create_total_coverage_fig(
    coverage_df: pd.DataFrame, coverage_name: str, show_title: bool = True
) -> go.Figure:
    """
    Creates a figure showing the total coverage development over iterations.

    Args:
        coverage_df (pd.DataFrame): A DataFrame containing all coverage values.
        coverage_name (str): The name of the coverage to be displayed.
        show_title (bool): An optional boolean indicating whether to show the title or not. Defaults to True.

    Returns:
        go.Figure: A Plotly figure displaying the total coverage development over iterations.
    """
    # Return the figure of the filtered plot
    data = coverage_df[coverage_df["CoverageName"] == coverage_name].copy()
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=data["IterationNr"], y=data["CoverageValue"], mode="lines", name=coverage_name)
    )

    # Update layout with title if needed
    if show_title:
        fig.update_layout(title=f"Development of total {coverage_name} coverage")

    # Update y-axis range
    fig.update_yaxes(autorange=True)
    return fig


def create_new_coverage_fig(
    coverage_df: pd.DataFrame, coverage_name: str, show_title: bool = True
) -> go.Figure:
    """
    Creates a figure showing the new coverage development over iterations.

    Args:
        coverage_df (pd.DataFrame): A DataFrame containing all coverage values.
        coverage_name (str): The name of the coverage to be displayed.
        show_title (bool): An optional boolean indicating whether to show the title or not. Defaults to True.

    Returns:
        go.Figure: A Plotly figure displaying the new coverage development over iterations.
    """
    # filter df by coverage type
    data = coverage_df[coverage_df["CoverageName"] == coverage_name].copy()
    # Convert the value column to a list using ast.literal_eval
    data["CoverageValue"] = data["CoverageValue"].apply(convert_to_list)
    # Get the length of the list
    number_batches = len(data["CoverageValue"].iloc[0])
    # Name the columns
    cols = [f"Batch_{i}" for i in range(number_batches)]
    data[cols] = pd.DataFrame(data["CoverageValue"].tolist(), index=data.index)

    fig = go.Figure()

    for col in cols:
        fig.add_trace(go.Bar(x=data["IterationNr"], y=data[col], name=col))
    # Update the layout for the stacked bar chart
    fig.update_layout(
        barmode="group",
        xaxis=dict(title="Iteration"),
        yaxis=dict(title="New Coverage"),
    )
    if show_title:
        fig.update_layout(title=f"Development of new {coverage_name} coverage")
    return fig


def create_batch_coverage_fig(
    coverage_df: pd.DataFrame, coverage_name: str, show_title: bool = True
) -> go.Figure:
    """
    Creates a figure showing the batch coverage development over iterations.

    Args:
        coverage_df (pd.DataFrame): A DataFrame containing all coverage values.
        coverage_name (str): The name of the coverage to be displayed.
        show_title (bool): An optional boolean indicating whether to show the title or not. Defaults to True.

    Returns:
        go.Figure: A Plotly figure displaying the batch coverage development over iterations.
    """
    # filter df by coverage type
    data = coverage_df[coverage_df["CoverageName"] == coverage_name].copy()
    # Convert the value column to a list using ast.literal_eval
    data["CoverageValue"] = data["CoverageValue"].apply(convert_to_list)
    # Get the length of the list
    number_batches = len(data["CoverageValue"].iloc[0])
    # Name the columns
    cols = [f"Batch_{i}" for i in range(number_batches)]
    data[cols] = pd.DataFrame(data["CoverageValue"].tolist(), index=data.index)

    fig = go.Figure()

    for col in cols:
        fig.add_trace(go.Bar(x=data["IterationNr"], y=data[col], name=col))
    # Update the layout for the stacked bar chart
    fig.update_layout(
        barmode="stack",
        xaxis=dict(title="Iteration"),
        yaxis=dict(title="Batch Coverage"),
    )
    if show_title:
        fig.update_layout(title=f"Development of batch {coverage_name} coverage")
    return fig


def create_input_space_coverage_fig(
    input_space_coverage_df: pd.DataFrame, show_title: bool = True
) -> go.Figure:
    """
    Creates a figure showing the input space coverage development over iterations.

    Args:
        input_space_coverage_df (pd.DataFrame): A DataFrame containing all input space coverage values.
        show_title (bool): An optional boolean indicating whether to show the title or not. Defaults to True.

    Returns:
        go.Figure: A Plotly figure displaying the input space coverage development over iterations.
    """
    fig = px.line(
        input_space_coverage_df,
        x="NrSeedsSent",
        y="Coverage",
        color="Method",
        labels={"NrSeedsSent": "Number of Seeds Sent", "Coverage": "Coverage"},
        markers=True,
    )
    if show_title:
        fig.update_layout(title="Development of batch {coverage_name} coverage")
    return fig


def convert_to_list(inp: str) -> list:
    """
    Converts a string representation of a list into an actual list.

    Args:
        inp (str): A string representation of a list.

    Returns:
        list: The actual list represented by the input string.
    """
    formatted_string = inp.replace(" ", ", ")
    return literal_eval(formatted_string)
