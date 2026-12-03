"""Rule-based text mutation strategy backed by ``nlpaug``."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import nlpaug.augmenter.char as nac
import nlpaug.augmenter.word as naw
from pydantic import Field

from vexeed.interfaces.mutation import TextMutation
from vexeed.registry import mutation
from vexeed.strategies.resources.columnar import ColumnarResource
from vexeed.utils.custom_exceptions import MutationException
from vexeed.utils.helper import STOP_TAG_REGEX, custom_reverse_tokenizer, custom_tokenizer
from vexeed.utils.strict_model import StrictSpec


@mutation.register("rule")
class RuleBasedTextMutation(TextMutation):
    """Rule-based text mutation backed by ``nlpaug`` augmenters.

    Formerly known as ``BuiltInTextMutation``. Implements a small family of
    deterministic, non-LLM text perturbations (character-level and word-level).
    """

    MUTATION_WORK_TYPE = "thread"

    class Spec(StrictSpec):
        """Specification for rule-based text mutations."""

        type: Literal["rule"] = Field(
            description="Discriminator that selects rule-based text mutation."
        )
        style: str = Field(
            description=(
                "The concrete augmentation style to apply. "
                "One of: change_char, swap_char, spelling_mistake, swap_word, delete_word."
            )
        )
        weight: float = Field(
            default=1.0,
            description="Sampling weight used by the probability-based mutation strategy.",
        )

    def __init__(self, spec: Spec, **kwargs) -> None:
        """Initialises the RuleBasedTextMutation with the specified mutation style.

        Args:
            spec (Spec): The specification of the mutation to be applied, including
                the ``type`` discriminator and the ``style`` identifier.
            **kwargs: Extra keyword arguments accepted but ignored, allowing
                uniform creation via the registry alongside LLM mutations. May
                contain ``mlflow_logger``, used so failure details can be
                persisted immediately when a mutation fails.
        """
        implemented_mutations: dict[str, Callable[[str], str]] = {
            "change_char": RuleBasedTextMutation._change_char,
            "swap_char": RuleBasedTextMutation._swap_char,
            "spelling_mistake": RuleBasedTextMutation._spelling_mistake,
            "swap_word": RuleBasedTextMutation._swap_word,
            "delete_word": RuleBasedTextMutation._delete_word,
        }

        # Keep the ``type`` field alongside the style so that labels used
        # for logging/CSV storage match the config semantics.
        self._mutation_type = spec.type
        self._mutation_style = spec.style
        self._mutation_func = implemented_mutations[spec.style]
        super().__init__(spec, mlflow_logger=kwargs.get("mlflow_logger"))

    def __str__(self) -> str:
        """Returns a concise identifier for this mutation.

        The returned label includes both the ``type`` field from the config
        (e.g. ``rule``) and the concrete ``style``.

        Returns:
            str: A string of the form ``RuleBasedTextMutation-{type}-{style}``.
        """
        return f"RuleBasedTextMutation-{self._mutation_type}-{self._mutation_style}"

    def mutate(
        self, inp: ColumnarResource, random_seed: int, org_label: str | None = None
    ) -> ColumnarResource:
        """Applies the specified rule-based mutation.

        Args:
            inp (TextResource): The text resource to be mutated.
            random_seed (int): Seed to control randomness for the specific mutation.
            org_label (Optional[str]): Original label (unused by this mutation).
                Defaults to None.

        Returns:
            TextResource: The mutated text resource.

        Raises:
            MutationException: If the underlying augmentation fails.
        """
        try:
            return ColumnarResource(self._mutation_func(inp.value), original_resource=False)
        except Exception as e:
            # Record the full original text and the concrete reason so the
            # failure can be traced back exactly - not just an anonymous count.
            #
            # "error_type" is a short, stable category used for grouping in the
            # UI: either set explicitly at the raise site (e.g.
            # "spelling_unchanged") or the exception's class name as a
            # reasonable fallback for underlying nlpaug failures. "reason"
            # stays the full message, unchanged.
            error_type = getattr(e, "error_type", None) or type(e).__name__
            self.register_failed_mutation(
                details={
                    "error_type": error_type,
                    "reason": str(e),
                    "random_seed": random_seed,
                    "original_text": inp.value,
                }
            )
            raise MutationException(f"{self.__class__.__name__} failed. Error: {e}")

    @staticmethod
    def _change_char(data: str) -> str:
        """Substitutes a single character based on keyboard proximity.

        One character in one word is replaced to simulate a realistic
        typographical error.

        Args:
            data (str): The text to be altered.

        Returns:
            str: The text after a single character substitution.

        Raises:
            Exception: If the augmentation library encounters an error.
        """
        aug = nac.KeyboardAug(
            aug_char_min=1,
            aug_char_max=1,
            aug_word_max=1,
            aug_word_min=1,
            tokenizer=custom_tokenizer,
            reverse_tokenizer=custom_reverse_tokenizer,
            stopwords_regex=STOP_TAG_REGEX,
        )
        return str(aug.augment(data)[0])

    @staticmethod
    def _swap_char(data: str) -> str:
        """Swaps two characters randomly within a word.

        Produces a minor character-level perturbation that simulates a common
        typing mistake.

        Args:
            data (str): The input text to modify.

        Returns:
            str: The text after a single character swap.

        Raises:
            Exception: If the augmentation library encounters an error.
        """
        aug = nac.RandomCharAug(
            action="swap",
            aug_char_min=1,
            aug_char_max=1,
            aug_word_max=1,
            aug_word_min=1,
            tokenizer=custom_tokenizer,
            reverse_tokenizer=custom_reverse_tokenizer,
            stopwords_regex=STOP_TAG_REGEX,
        )
        return str(aug.augment(data)[0])

    @staticmethod
    def _spelling_mistake(data: str) -> str:
        """Introduces a spelling mistake by substituting a word variant.

        Uses a spelling mistake dictionary to replace one word. If the augmenter
        returns the original text unchanged, a MutationException is raised.

        Args:
            data (str): The input text to modify.

        Returns:
            str: The text with one introduced spelling error.

        Raises:
            MutationException: If no change could be produced.
            Exception: If the augmentation library encounters an error.
        """
        aug = naw.SpellingAug(
            aug_min=1,
            aug_max=1,
            tokenizer=custom_tokenizer,
            reverse_tokenizer=custom_reverse_tokenizer,
            stopwords_regex=STOP_TAG_REGEX,
        )
        augmented_text = str(aug.augment(data)[0])
        if augmented_text == data:
            raise MutationException(
                "SpellingAug returned the original text unchanged; "
                "no word matched the spelling-error dictionary.",
                error_type="spelling_unchanged",
            )
        return augmented_text

    @staticmethod
    def _swap_word(data: str) -> str:
        """Randomly swaps the order of two words.

        Args:
            data (str): The input text to modify.

        Returns:
            str: The text with two words swapped.

        Raises:
            Exception: If the augmentation library encounters an error.
        """
        aug = naw.RandomWordAug(
            action="swap",
            aug_min=1,
            aug_max=1,
            tokenizer=custom_tokenizer,
            reverse_tokenizer=custom_reverse_tokenizer,
            stopwords_regex=STOP_TAG_REGEX,
        )
        return str(aug.augment(data)[0])

    @staticmethod
    def _delete_word(data: str) -> str:
        """Randomly deletes a single word from the text.

        Args:
            data (str): The input text to modify.

        Returns:
            str: The text after removing one word.

        Raises:
            Exception: If the augmentation library encounters an error.
        """
        aug = naw.RandomWordAug(
            aug_min=1,
            aug_max=1,
            tokenizer=custom_tokenizer,
            reverse_tokenizer=custom_reverse_tokenizer,
            stopwords_regex=STOP_TAG_REGEX,
        )
        return str(aug.augment(data)[0])
