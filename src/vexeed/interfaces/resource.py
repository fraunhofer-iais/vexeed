"""Resource interface wrapping SUT inputs, plus an offspring counter."""

from __future__ import annotations

import io
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Resource(ABC):
    """A resource wraps an input that can be passed to the SUT.

    A resource should not be modified. It can be flagged as an original resource. In this
    case it maintains an internal offspring counter that tracks how many resources are based
    on this resource (i.e. have been created through one or more modifications of this
    resource).

    Every concrete subclass MUST implement :meth:`to_model_input`, which is the single
    contract deciding how this resource is transported to the model container for
    **prediction** (see ``ContainerWrapper.predict`` / ``tasks/predict.py``). This keeps
    ``container.py`` completely modality-agnostic: it never needs to know whether a
    resource holds text, an image, a list of images, or a combination of named fields.

    Attributes:
        value (object): The underlying value (e.g., str for text resources, bytes/PIL
            image/numpy array for image resources, a list of these, or a dict of named
            fields for multi-modal resources).
        original_resource (bool): True if the resource wraps an unmodified input.
        _offspring_counter (Optional[OffspringCounter]): Internal counter for offspring
            created from an original resource.
    """

    value: object
    original_resource: bool
    _offspring_counter: OffspringCounter | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        """Initialises the offspring counter for original resources only."""
        if self.original_resource:
            object.__setattr__(self, "_offspring_counter", OffspringCounter())

    def increase_offspring_count(self) -> None:
        """Increases the offspring count for an original resource.

        Can be used for original resources to track how many offspring have been
        created from this resource.

        Raises:
            ValueError: If called on a non-original resource.
        """
        if not self.original_resource or self._offspring_counter is None:
            raise ValueError("Cannot increase offspring count for non-original resources")
        self._offspring_counter.increment()

    @property
    def offspring_count(self) -> int:
        """The total number of offspring created from this original resource.

        Raises:
            AttributeError: If accessed on a non-original resource.
        """
        if not self.original_resource or self._offspring_counter is None:
            raise AttributeError("No offspring count available for non-original resource")
        return self._offspring_counter.count

    # ------------------------------------------------------------------
    # Model-container transport contract
    # ------------------------------------------------------------------

    @abstractmethod
    def to_model_input(self) -> dict[str, Any]:
        """Returns this resource's value as a wire-safe row for the model container.

        Mandatory hook every concrete ``Resource`` subclass MUST implement. It is the
        single place that decides how a fuzzing seed's value - regardless of modality
        (plain text, a single image, a list of texts/images, or a combination of named
        fields) - is shaped and encoded before being sent to the model container for
        prediction (``ContainerWrapper.predict``). Neither ``ContainerWrapper`` nor
        ``tasks/predict.py`` need any modality-specific knowledge; they only ever deal
        with the row dict returned here.

        Conventions:
            - A resource holding a single field (e.g. one text or one image, or a list
              of texts/images) should return ``{"value": <encoded>}`` - matching the
              single-column convention used by ``tasks/predict.py::_rows_from_table``.
            - A resource combining multiple named fields (e.g.
              ``{"image": <bytes>, "caption": <str>}``) should return one entry per
              field.
            - Leaf values that are not already Arrow/pickle safe (e.g.
              ``PIL.Image.Image``, ``numpy.ndarray``) MUST be encoded - typically via
              :meth:`encode_for_transport` - before being placed into the returned dict.

        Returns:
            Dict[str, Any]: A single row ready to be embedded into the Arrow table
            exchanged with the model container.
        """
        raise NotImplementedError

    @classmethod
    def encode_for_transport(cls, value: Any) -> Any:
        """Encodes a single raw value into an Arrow/pickle-safe primitive.

        Shared, modality-agnostic helper used by concrete ``to_model_input()``
        implementations (prediction path, per fuzzing seed) AND directly by
        ``ContainerWrapper.register()`` (registration path, per raw dataset column) so
        both ``container.py`` endpoints apply identical encoding rules without needing
        any modality-specific knowledge themselves.

        Recognised inputs:
            - ``None``, ``str``, ``bytes``, ``int``, ``float``, ``bool``: returned
              unchanged.
            - ``PIL.Image.Image``: encoded (PNG, or the image's own format if set) and
              returned as ``bytes``.
            - ``numpy.ndarray``: serialised via ``numpy.save`` into an in-memory buffer
              and returned as ``bytes`` (shape/dtype round-trips).
            - ``list`` / ``tuple``: every element encoded recursively, returned as a
              ``list`` (covers "list of texts", "list of images", ...).
            - ``dict``: every value encoded recursively, returned as a ``dict`` with the
              same keys (covers combined/multi-modal fields).

        Subclasses handling a modality not covered above (e.g. audio, video) should
        override this method, delegating to ``super().encode_for_transport()`` for
        anything they don't handle themselves.

        Args:
            value (Any): The raw value to encode.

        Returns:
            Any: An Arrow/pickle serialisable representation of ``value``.

        Raises:
            TypeError: If ``value`` is of an unsupported type.
        """
        if value is None or isinstance(value, (str, bytes, int, float, bool)):
            return value

        if isinstance(value, (list, tuple)):
            return [cls.encode_for_transport(v) for v in value]

        if isinstance(value, dict):
            return {k: cls.encode_for_transport(v) for k, v in value.items()}

        try:
            from PIL import Image as PILImage

            if isinstance(value, PILImage.Image):
                buf = io.BytesIO()
                value.save(buf, format=value.format or "PNG")
                return buf.getvalue()
        except ImportError:
            pass

        try:
            import numpy as np

            if isinstance(value, np.ndarray):
                buf = io.BytesIO()
                np.save(buf, value, allow_pickle=False)
                return buf.getvalue()
        except ImportError:
            pass

        raise TypeError(
            f"Cannot encode value of type {type(value)!r} for transport to the model "
            "container. Supported types: None, str, bytes, int, float, bool, list, "
            "tuple, dict, PIL.Image.Image, numpy.ndarray. Override 'encode_for_transport' "
            "in your Resource subclass to add support for this type."
        )


class OffspringCounter:
    """Counts how many offspring resources were created from an original resource."""

    def __init__(self) -> None:
        """Initialises the offspring counter with a count of zero."""
        self._count = 0

    def increment(self) -> None:
        """Increments the offspring counter by one."""
        self._count += 1

    @property
    def count(self) -> int:
        """The current offspring count."""
        return self._count
