"""FuzzingSeed: the core mutable unit the fuzzing/Best-of-N loops operate on.

Wraps a single lineage of a resource (e.g. a text input) as it is mutated
over time, tracking bounded histories of resources/mutations, prediction
results, and bookkeeping needed by the seed pool, defect corpus, and
Streamlit-facing logging (display IDs, lineage numbers, pool location).
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

import numpy as np

from vexeed.core.mutation import IdentityBackupMutation
from vexeed.utils.custom_exceptions import MutationException

if TYPE_CHECKING:
    from vexeed.interfaces.mutation import Mutation
    from vexeed.interfaces.resource import Resource


class FuzzingSeed:
    """A FuzzingSeed is the core object that the fuzzing loop operates on.

    It wraps a resource and provides methods to create offspring through mutation of
    the current resource. In addition it tracks the history of applied mutations, the
    history of resources and additional metadata.

    Attributes:
        label (str): The original label corresponding to the original resource. As only
            metamorphic mutations are allowed this is also the label for the current
            resource in this FuzzingSeed.
        org_pred_prob (float | None): The prediction probability of the SUT corresponding
            to the original resource.
        cur_prediction (str | None): The prediction of the SUT for the current resource.
        cur_pred_prob (float | None): The prediction probability of the SUT for the
            current resource.
        previous_prediction (str | None): The prediction of the SUT for the previous
            resource.
        previous_pred_prob (float | None): The prediction probability of the SUT for the
            previous resource.
        current_resource (Resource): The most recent resource in the history.
        previous_resource (Resource | None): The resource prior to the last applied
            mutation.
        original_resource (Resource): The original, unmodified resource.
        last_applied_mutation (Any | None): The most recently applied mutation (i.e. the
            one that created the current_resource out of the previous resource).
    """

    # ------------------------------------------------------------------
    # Class-level state
    # ------------------------------------------------------------------

    # Class variable to keep track of the total number of reversed mutations across all seeds.
    mutation_of_seeds_reversed = 0

    # Backup mutations registered in cases of failures
    _failed_mutation_backup = IdentityBackupMutation(reason="direct_failure")
    _reversed_mutation_backup = IdentityBackupMutation(reason="reversed")

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(
        self,
        history_depth: int,
        initial_resource: Resource,
        label: str,
        org_pred_prob: float | None = None,
    ) -> None:
        """Initialises a FuzzingSeed.

        Note:
            This constructor is only used to initially create FuzzingSeeds (i.e. in the
            InitialSeedSelector). After this the creation of new offspring is handled
            entirely through the mutation function.

        Args:
            history_depth (int): Length of mutation history to retain. The value history
                capacity is ``history_depth + 1`` because it always includes the current
                value at index 0.
            initial_resource (Resource): The initial/original resource.
            label (str): The original label corresponding to the original resource.
            org_pred_prob (float | None): The prediction probability of the SUT
                corresponding to the original resource (if known).
        """
        # Core metadata
        self._label: str | None = label
        self._org_pred_prob: float | None = org_pred_prob

        # Prediction tracking
        self._cur_prediction: str | None = None
        self._cur_pred_prob: float | None = None
        self._previous_prediction: str | None = None
        self._previous_pred_prob: float | None = None

        # Histories (dtype=object to store Resources/Mutations or None)
        self._resource_history: np.ndarray = np.empty(history_depth + 1, dtype=object)
        self._resource_history[:] = None
        self._resource_history[0] = initial_resource

        self._mutation_history: np.ndarray = np.empty(history_depth, dtype=object)
        self._mutation_history[:] = None

        # Counters and bookkeeping
        self._mutation_count: int = 0  # how often THIS seed was chosen to produce a child
        self._mutation_type_count: dict[str, int] = {}
        # Reference to the origin Resource (original, unmutated lineage root)
        self._origin_resource: Resource = initial_resource

        # --- Identity (pool-relative) -----------------------------------
        self._parent_display_id: str | None = None
        self._creation_location: tuple[int, int, int] | None = None  # (iter, slot, pos)
        self._origin_number: int | None = None

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def parent_display_id(self) -> str | None:
        """The display ID of the parent seed, or None if this is an initial seed."""
        return self._parent_display_id

    @property
    def creation_location(self) -> tuple[int, int, int] | None:
        """The pool insertion location as ``(iteration, slot, position)``."""
        return self._creation_location

    @property
    def origin_number(self) -> int | None:
        """The lineage root number inherited from the original seed."""
        return self._origin_number

    @property
    def display_id(self) -> str | None:
        """Canonical identifier: ``'origin_number@iter-slot-pos'``.

        ``None`` until the seed is actually inserted into the pool
        (e.g. a freshly mutated child that was discarded).
        """
        if self._creation_location is None or self._origin_number is None:
            return None
        it, slot, pos = self._creation_location
        return f"{self._origin_number}@{it}-{slot}-{pos}"

    @property
    def label(self) -> str | None:
        """The label associated with the current resource in this fuzzing seed."""
        return self._label

    @property
    def org_pred_prob(self) -> float | None:
        """The prediction probability of the SUT associated with the original resource."""
        return self._org_pred_prob

    @property
    def cur_prediction(self) -> str | None:
        """The prediction of the SUT for the current resource."""
        return self._cur_prediction

    @property
    def cur_pred_prob(self) -> float | None:
        """The prediction probability of the SUT for the current resource."""
        return self._cur_pred_prob

    @property
    def previous_prediction(self) -> str | None:
        """The prediction of the SUT for the previous resource."""
        return self._previous_prediction

    @property
    def previous_pred_prob(self) -> float | None:
        """The prediction probability of the SUT for the previous resource."""
        return self._previous_pred_prob

    @property
    def current_resource(self) -> Resource:
        """The current resource (``resource_history[0]``)."""
        return self._resource_history[0]

    @property
    def previous_resource(self) -> Resource | None:
        """The resource prior to the last mutation (``resource_history[1]``)."""
        return self._resource_history[1]

    @property
    def origin_resource(self) -> Resource:
        """The original resource that the FuzzingSeed is based on."""
        return self._origin_resource

    @property
    def last_applied_mutation(self) -> Any | None:
        """The last applied mutation (``mutation_history[0]``)."""
        return self._mutation_history[0]

    # ------------------------------------------------------------------
    # History access
    # ------------------------------------------------------------------

    def get_resource_from_history(self, index: int) -> None | Resource:
        """Returns the resource at the specified history index.

        Args:
            index (int): History index (0 is current, higher is older).

        Returns:
            Resource | None: The resource at that index, or None if empty.

        Raises:
            IndexError: If ``index`` is out of bounds.
        """
        if not (0 <= index < len(self._resource_history)):
            raise IndexError(f"Resource history index {index} out of range")
        return self._resource_history[index]

    def get_mutation_from_history(self, index: int) -> None | Mutation:
        """Returns the mutation at the specified history index.

        Args:
            index (int): History index (0 is current, higher is older).

        Returns:
            Mutation | None: The mutation at that index, or None if empty.

        Raises:
            IndexError: If ``index`` is out of bounds.
        """
        if not (0 <= index < len(self._mutation_history)):
            raise IndexError(f"Mutation history index {index} out of range")
        return self._mutation_history[index]

    # ------------------------------------------------------------------
    # Prediction tracking
    # ------------------------------------------------------------------

    def update_prediction(self, prediction: str, probability: float) -> None:
        """Updates the current prediction and probability, shifting the last values to previous.

        Args:
            prediction (str): The new prediction.
            probability (float): The corresponding probability.
        """
        self._previous_prediction = self._cur_prediction
        self._cur_prediction = prediction

        self._previous_pred_prob = self.cur_pred_prob
        self._cur_pred_prob = probability

    # ------------------------------------------------------------------
    # Mutation
    # ------------------------------------------------------------------

    def mutate(self, mutation_type: Mutation, random_seed: int) -> FuzzingSeed:
        """Applies a mutation to this seed and returns the mutated child seed.

        The parent (``self``) gets its ``mutation_count`` increased by 1. The child starts
        with ``mutation_count`` 0. On success, all metadata in the child is updated
        including the updated resource and applied mutation. On failure, a copy of the
        current fuzzing seed is returned.

        Args:
            mutation_type (Mutation): The mutation to apply.
            random_seed (int): The random seed to pass to the mutation.

        Returns:
            FuzzingSeed: A new FuzzingSeed with the mutation applied if successful;
                otherwise an unchanged copy.
        """
        # First create a copy of the fuzzing seed
        child = self._copy_seed()
        # As we have created offspring we will need to increase the counters.
        # We will also increase the mutation counts -> these will also include failed mutations.
        child._origin_resource.increase_offspring_count()
        self._mutation_count += 1
        child._mutation_count = 0
        try:
            mutated_resource = mutation_type.mutate(
                child.current_resource, org_label=child.label, random_seed=random_seed
            )
            child._add_to_history(resource_to_add=mutated_resource, mutation_to_add=mutation_type)
            # Update the count for both FuzzingSeeds
            child._register_to_mutation_type_counts(mutation_type)
        except MutationException:
            # In this case we apply the backup mutation, i.e. leave the child's
            # resource unchanged but still record that a mutation attempt happened.
            mutated_resource = self._failed_mutation_backup.mutate(
                child.current_resource, org_label=child.label, random_seed=random_seed
            )
            # Return the unmodified seed -> we still updated the count
            child._add_to_history(
                resource_to_add=child.current_resource,
                mutation_to_add=self._failed_mutation_backup,
            )
            child._register_to_mutation_type_counts(self._failed_mutation_backup)
        return child

    def mutate_indirectly(
        self,
        mutation_type: Mutation,
        mutated_resource: Resource | None,
    ) -> FuzzingSeed:
        """Same as ``mutate`` but the mutated resource must be provided in advance.

        Used by the parallel mutation path, where mutations are computed
        externally (e.g. in a thread pool) and only the result is passed in.

        Args:
            mutation_type (Mutation): The logical mutation that was applied.
            mutated_resource (Resource | None): The resulting resource, or None if the
                mutation failed or was skipped.

        Returns:
            FuzzingSeed: A new FuzzingSeed with the applied mutation if
                ``mutated_resource`` is not None; otherwise an unchanged copy.
        """
        child = self._copy_seed()
        self._mutation_count += 1
        child._mutation_count = 0
        child._origin_resource.increase_offspring_count()
        if mutated_resource is None:
            # In this case the mutation failed and we apply the backup mutation
            mutated_resource = self._failed_mutation_backup.mutate(
                child.current_resource, org_label=child.label, random_seed=42
            )
            child._add_to_history(
                resource_to_add=child.current_resource,
                mutation_to_add=self._failed_mutation_backup,
            )
            child._register_to_mutation_type_counts(self._failed_mutation_backup)
        else:
            child._add_to_history(resource_to_add=mutated_resource, mutation_to_add=mutation_type)
            child._register_to_mutation_type_counts(mutation_type)
        return child

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _copy_seed(self) -> FuzzingSeed:
        """Creates a copy of the FuzzingSeed.

        As a result a new seed with the same information is created. The mutation history
        and resource history are new ``np.ndarray`` objects pointing to the same
        underlying objects. Similarly ``mutation_type_counts`` is a new dict with the
        same key-value pairs. The original value is a reference to the same object as
        before.

        Returns:
            FuzzingSeed: A copy of the FuzzingSeed object.
        """
        # First create a shallow copy
        new_seed = copy.copy(self)

        # All fields are correct except:
        # resource_history -> new np array but with references to same objects
        new_seed._resource_history = copy.copy(self._resource_history)
        # mutation_history -> new np array but with references to same objects
        new_seed._mutation_history = copy.copy(self._mutation_history)
        # mutation_type_count -> new dict but with same values
        new_seed._mutation_type_count = copy.copy(self._mutation_type_count)
        # Parent's display_id is already assigned because parent came from the pool
        new_seed._parent_display_id = self.display_id
        # Child's own location is set once it gets inserted into the pool
        new_seed._creation_location = None
        # _origin_number is inherited via copy.copy — lineage root never moves
        return new_seed

    def _register_to_mutation_type_counts(self, mutation_obj: Mutation | str) -> None:
        """Registers the given mutation object to the mutation type counts.

        Args:
            mutation_obj (Mutation | str): The mutation object to register.
        """
        if str(mutation_obj) in self._mutation_type_count:
            self._mutation_type_count[str(mutation_obj)] += 1
        else:
            self._mutation_type_count[str(mutation_obj)] = 1

    def _add_to_history(
        self,
        resource_to_add: Resource,
        mutation_to_add: Mutation,
    ) -> None:
        """Adds a new resource and mutation to the seed's history.

        Updates the seed's resource and mutation histories by shifting existing entries
        one position forward (via ``np.roll``) and inserting the new resource and
        mutation at index 0, discarding the oldest entry once the bounded history is full.

        Args:
            resource_to_add (Resource): The new resource to add to the resource history.
            mutation_to_add (Mutation): The mutation to add to the mutation history.
        """
        self._resource_history = np.roll(self._resource_history, 1)
        self._resource_history[0] = resource_to_add
        self._mutation_history = np.roll(self._mutation_history, 1)
        self._mutation_history[0] = mutation_to_add
