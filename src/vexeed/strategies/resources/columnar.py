"""Columnar resource type."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from vexeed.interfaces.resource import OffspringCounter, Resource


@dataclass(frozen=True)
class ColumnarResource(Resource):
    """A resource encapsulating columnar data: numbers, strings, images, or combinations.

    ``value`` may be:
        - a single scalar (``str``, ``int``, ``float``, image ``bytes``, a
          ``PIL.Image.Image``, a ``numpy.ndarray``, ...),
        - a list of such scalars (e.g. a list of texts or a list of images), or
        - a ``dict`` mapping field name -> any of the above, for genuinely
          multi-column / multi-modal rows (e.g. ``{"image": ..., "caption": ...}``).

    Attributes:
        value (Any): The underlying value(s) used as input for the system under test.
        original_resource (bool): True if the resource wraps an unmodified input.
        _offspring_counter (Optional[OffspringCounter]): Internal counter for offspring
            created from an original resource.
    """

    value: Any
    original_resource: bool
    _offspring_counter: OffspringCounter | None = field(default=None, init=False, repr=False)

    def to_model_input(self) -> dict[str, Any]:
        """Converts ``self.value`` into a wire-safe row for the model container.

        - If ``self.value`` is a ``dict`` (multiple named fields / a genuinely
          multi-modal row), every entry is individually encoded and the dict is
          returned as-is.
        - Otherwise (a single scalar or a list of scalars - text, image bytes, a list
          of images, ...), the encoded value is wrapped under the conventional single
          ``"value"`` key, matching ``tasks/predict.py::_rows_from_table``.

        Returns:
            Dict[str, Any]: The encoded row.
        """
        if isinstance(self.value, dict):
            return {k: self.encode_for_transport(v) for k, v in self.value.items()}
        return {"value": self.encode_for_transport(self.value)}
