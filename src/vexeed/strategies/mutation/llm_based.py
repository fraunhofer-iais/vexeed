"""LLM-based text mutation strategy."""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any, Literal

from openai.types.chat import ChatCompletionMessageParam, ChatCompletionUserMessageParam
from pydantic import Field

from vexeed.infrastructure.genai_client import GenAIClient
from vexeed.interfaces.mutation import TextMutation
from vexeed.registry import mutation
from vexeed.strategies.resources.columnar import ColumnarResource
from vexeed.utils.custom_exceptions import MutationException
from vexeed.utils.mlflow_logger import MLFlowLogger
from vexeed.utils.strict_model import StrictSpec

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

#: Default prompt used whenever an LLM text mutation is configured without an
#: explicit ``prompt`` field.
DEFAULT_LLM_PARAPHRASE_PROMPT = (
    "Given the following text <context>{full_text}</context>, choose one "
    "complete, meaningful sentence from the text and produce one paraphrase "
    "for it. Ensure that replacing the sentence with the paraphrase maintains "
    "the semantic meaning, syntax, and grammar of the original text. "
    "Do NOT choose fragments, ellipses, or purely punctuation sequences."
)

_TAG_RESPONSE_TEMPLATE = (
    "\n\n"
    "Return ONLY the original sentence you chose and your mutated version, "
    "wrapped exactly like this:\n"
    "<original_sentence>the exact original sentence you chose</original_sentence>\n"
    "<mutated_sentence>your mutated sentence here</mutated_sentence>\n"
    "The mutated sentence MUST be different from the original sentence. "
    "Never copy the original into the mutated tag. "
    "Always close each tag exactly with </original_sentence> and </mutated_sentence>. "
    "Do not include any other text, comments, or explanations."
)


@mutation.register("LLM")
class LLMTextMutation(TextMutation):
    """LLM-based text mutation with robust substring matching.

    No sentence splitting is performed. The LLM chooses and echoes a sentence,
    and reconstruction locates it directly in the full text using a cascade of
    substring-matching strategies.
    """

    MUTATION_WORK_TYPE = "thread"

    _ORIGINAL_TAG_RE = re.compile(
        r"<original_sentence>(.*?)(?:</\s*original_sentence\s*>|<mutated_sentence>|$)",
        re.DOTALL,
    )
    _MUTATED_TAG_RE = re.compile(
        r"<mutated_sentence>(.*?)(?:</\s*mutated_sentence\s*>|$)",
        re.DOTALL,
    )

    # Minimum similarity for the fuzzy sliding-window match
    _MIN_SIMILARITY_THRESHOLD = 0.6

    # Minimum bag-of-words overlap (Jaccard) for the order-independent fallback match
    _MIN_WORD_OVERLAP_THRESHOLD = 0.5

    # Tokenizer used only for the word-overlap fallback strategy
    _WORD_RE = re.compile(r"[A-Za-z0-9']+")

    class Spec(StrictSpec):
        """Specification for LLM-based text mutations."""

        type: Literal["LLM"] = Field(
            description="Discriminator that selects LLM-based text mutation."
        )
        style: str = Field(description="The concrete LLM mutation style (e.g. 'paraphrase').")
        weight: float = Field(
            description="Sampling weight used by the probability-based mutation strategy.",
            gt=0,
        )
        model: str = Field(description="The GenAI model identifier to use for this mutation.")
        temperature: float = Field(
            default=1.0,
            description="Sampling temperature forwarded to the LLM API.",
        )
        prompt: str | None = Field(
            default=None,
            description=(
                "Custom prompt template. Use ``{full_text}`` as placeholder. "
                "Falls back to the built-in paraphrase prompt when omitted."
            ),
        )

    def __init__(
        self,
        spec: Spec,
        mlflow_logger: MLFlowLogger,
        genai_client: GenAIClient,
        **kwargs,
    ) -> None:
        """Initialises the LLMTextMutation.

        Args:
            spec (Spec): The mutation specification including model, temperature,
                optional prompt, and style.
            mlflow_logger (MLFlowLogger): Logger instance used to persist full
                failure details (settings, texts, LLM responses) immediately when
                a mutation fails.
            genai_client (GenAIClient): The GenAI client used to call the LLM API.
            **kwargs: Extra keyword arguments accepted but ignored for uniform
                registry-based creation.
        """
        self.mlflow_logger = mlflow_logger
        self.genai_model = spec.model
        self.genai_client = genai_client
        self.chosen_mutation_type = spec.style
        self.temperature = spec.temperature
        self._spec_type = spec.type  # e.g. "LLM" - used for labelling

        # Fall back to the built-in paraphrase prompt when the user did not
        # provide a custom one in the config.
        self._prompt_template = (
            spec.prompt if spec.prompt is not None else DEFAULT_LLM_PARAPHRASE_PROMPT
        )
        super().__init__(spec, mlflow_logger=mlflow_logger)

    def mutate(
        self, inp: ColumnarResource, random_seed: int, org_label: str | None = None
    ) -> ColumnarResource:
        """Performs LLM-based mutation with robust sentence location.

        Args:
            inp (TextResource): The text resource to mutate.
            random_seed (int): Seed forwarded to the LLM API for reproducibility.
            org_label (Optional[str]): Original label (unused). Defaults to None.

        Returns:
            TextResource: The mutated text resource.

        Raises:
            MutationException: If the LLM returns an empty or unchanged sentence,
                or if the original sentence cannot be located in the text.
        """
        full_text = inp.value
        prompt: str | None = None
        llm_response: str | None = None
        original_sent: str | None = None
        mutated_sent: str | None = None

        try:
            prompt = self._build_llm_prompt(full_text=full_text)
            messages = self._assemble_chat_messages(prompt)
            llm_response = self._call_llm(messages, random_seed=random_seed)

            original_sent = self._extract_tagged_content(
                llm_response, self._ORIGINAL_TAG_RE, "original_sentence"
            )
            mutated_sent = self._extract_tagged_content(
                llm_response, self._MUTATED_TAG_RE, "mutated_sentence"
            )

            if not mutated_sent:
                exc = MutationException("LLM returned an empty mutated sentence.")
                exc.error_type = "empty_mutated_sentence"
                raise exc
            if original_sent == mutated_sent:
                exc = MutationException("LLM returned the same sentence unchanged.")
                exc.error_type = "unchanged_sentence"
                raise exc

            reconstructed = self._reconstruct_text(full_text, original_sent, mutated_sent)
            return ColumnarResource(reconstructed, original_resource=False)

        except Exception as e:
            # Capture everything available at the point of failure: the complete
            # text BEFORE reconstruction, the prompt sent, the raw LLM response,
            # and - crucial for the "all reconstruction strategies failed" case -
            # the exact original/mutated sentences the LLM echoed back. Whichever
            # of these were successfully obtained before the failure are included;
            # the rest stay None, which already tells us how far the mutation got.
            #
            # "error_type" is a short, stable category used for grouping in the
            # UI: either set explicitly at the raise site above (e.g.
            # "reconstruction_failed") or derived below for failures raised
            # outside this method's direct control (e.g. inside "_call_llm").
            # "reason" stays the full message, unchanged, and may embed
            # per-record dynamic content (echoed sentences, raw responses, ...).
            error_type = getattr(e, "error_type", None) or self._default_error_type(e)
            self.register_failed_mutation(
                details={
                    "error_type": error_type,
                    "reason": str(e),
                    "random_seed": random_seed,
                    "text": full_text,
                    "llm_raw_response": llm_response,
                    "llm_original_sentence": original_sent,
                    "llm_mutated_sentence": mutated_sent,
                }
            )
            raise MutationException(f"{self!s} failed: {e}") from e

    @staticmethod
    def _default_error_type(exc: Exception) -> str:
        """Best-effort stable error-type label for exceptions not tagged at their raise site.

        Used as a fallback for failures raised outside this class's direct control
        (e.g. the GenAI client's API call inside ``_call_llm``), which can't set
        ``exc.error_type`` explicitly. Timeouts get their own bucket since they're
        common and worth distinguishing; everything else falls back to the
        exception's class name, which is still stable across seeds/records.

        Args:
            exc (Exception): The exception to classify.

        Returns:
            str: A short, stable error-type label.
        """
        if "timeout" in type(exc).__name__.lower() or "timeout" in str(exc).lower():
            return "timeout"
        return type(exc).__name__

    # ------------------------------------------------------------------
    # Reconstruction: 4-strategy cascade
    # ------------------------------------------------------------------

    def _reconstruct_text(self, full_text: str, original_sent: str, mutated_sent: str) -> str:
        """Locates the original sentence in the text and replaces it.

        Strategy cascade:
        1. Exact substring match
        2. Whitespace-normalized regex match (handles <br/>, \\n, multi-space)
        3. Fuzzy sliding-window match (handles LLM minor rephrasing)
        4. Word-overlap match (handles the LLM reordering words/clauses while
           "echoing" the original sentence, which defeats the order-sensitive
           matching of strategies 2 and 3)

        Args:
            full_text: The original full text.
            original_sent: The sentence the LLM claims it chose.
            mutated_sent: The mutated sentence to insert.

        Returns:
            The reconstructed text with the sentence replaced.

        Raises:
            MutationException: If no strategy can locate the sentence. Only this
                exception is raised on failure - callers must not also log a
                warning for the same failure, since ``mutate()`` already records
                a full-detail error via ``register_failed_mutation``.
        """
        # --- Strategy 1: Exact substring ---
        idx = full_text.find(original_sent)
        if idx != -1:
            start, end = idx, idx + len(original_sent)
            start, end = self._trim_non_text_boundaries(full_text, start, end)
            return full_text[:start] + mutated_sent + full_text[end:]

        # --- Strategy 2: Normalized match ---
        result = self._normalized_search(full_text, original_sent)
        if result:
            start, end = result
            start, end = self._trim_non_text_boundaries(full_text, start, end)
            return full_text[:start] + mutated_sent + full_text[end:]

        # --- Strategy 3: Fuzzy sliding-window ---
        result = self._fuzzy_search(full_text, original_sent)
        if result:
            start, end, score = result
            start, end = self._trim_non_text_boundaries(full_text, start, end)
            return full_text[:start] + mutated_sent + full_text[end:]

        # --- Strategy 4: Word-overlap (order-independent) ---
        result = self._word_overlap_search(full_text, original_sent)
        if result:
            start, end, score = result
            start, end = self._trim_non_text_boundaries(full_text, start, end)
            return full_text[:start] + mutated_sent + full_text[end:]

        # --- All failed ---
        raise MutationException(
            f"Could not locate original sentence in text. "
            f"Original (from LLM): '{original_sent[:100]}...'",
            error_type="reconstruction_failed",
        )

    def _normalized_search(self, full_text: str, original_sent: str) -> tuple[int, int] | None:
        """Finds the sentence with flexible whitespace and HTML-break handling.

        Treats <br>, <br/>, <br />, newlines, and multiple spaces as equivalent
        whitespace when matching.

        Args:
            full_text: The text to search in.
            original_sent: The sentence to find.

        Returns:
            (start, end) offsets if found, None otherwise.
        """
        # Normalize the target: strip HTML breaks and collapse whitespace
        normalized = re.sub(r"<br\s*/?\s*>", " ", original_sent, flags=re.IGNORECASE)
        normalized = " ".join(normalized.split())

        if not normalized:
            return None

        # Build regex: each "word boundary" can match any combo of
        # whitespace, HTML breaks, punctuation-space sequences
        tokens = normalized.split()
        # Escape each token for regex safety
        escaped_tokens = [re.escape(t) for t in tokens]
        # Between tokens, allow flexible separators (whitespace, <br/>, etc.)
        separator_pattern = r"(?:\s|<br\s*/?\s*>)+"
        pattern = separator_pattern.join(escaped_tokens)

        match = re.search(pattern, full_text, flags=re.IGNORECASE)
        if match:
            return (match.start(), match.end())
        return None

    def _fuzzy_search(self, full_text: str, original_sent: str) -> tuple[int, int, float] | None:
        """Locates a sentence using a fuzzy sliding-window similarity search.

        Performs a coarse search over multiple window sizes and positions,
        followed by a local refinement pass to maximise the match score.

        Args:
            full_text: The text to search in.
            original_sent: The sentence to locate approximately.

        Returns:
            (start, end, score) if a match above the minimum threshold is found,
            None otherwise.
        """
        target = original_sent.strip()
        target_len = len(target)

        if target_len < 5:
            return None

        min_window = max(5, int(target_len * 0.7))
        max_window = min(len(full_text), int(target_len * 1.5))

        best_score = -1.0
        best_start = -1
        best_end = -1

        step = max(1, target_len // 10)

        # --- Coarse search ---
        for window_size in range(
            min_window, max_window + 1, max(1, (max_window - min_window) // 3)
        ):
            for start in range(0, len(full_text) - window_size + 1, step):
                end = start + window_size
                candidate = full_text[start:end]
                score = SequenceMatcher(None, target, candidate).ratio()

                if score > best_score:
                    best_score = score
                    best_start = start
                    best_end = end

        if best_score < self._MIN_SIMILARITY_THRESHOLD:
            return None

        # --- Local refinement with step=1 ---
        refined_start = best_start
        refined_end = best_end
        refined_score = best_score

        search_radius = step + 2
        for window_size in range(
            max(5, best_end - best_start - search_radius),
            min(len(full_text), best_end - best_start + search_radius) + 1,
        ):
            local_from = max(0, best_start - search_radius)
            local_to = min(len(full_text) - window_size + 1, best_start + search_radius + 1)
            for start in range(local_from, local_to):
                end = start + window_size
                candidate = full_text[start:end]
                score = SequenceMatcher(None, target, candidate).ratio()

                if score > refined_score:
                    refined_score = score
                    refined_start = start
                    refined_end = end

        # --- Guard: reject spans much larger than the target ---
        span_len = refined_end - refined_start
        if span_len > target_len * 1.6:
            # Span is suspiciously wide — likely ate adjacent sentences.
            # Trim to target length, anchored at refined_start.
            refined_end = min(len(full_text), refined_start + int(target_len * 1.1))
            refined_score = SequenceMatcher(
                None, target, full_text[refined_start:refined_end]
            ).ratio()
            if refined_score < self._MIN_SIMILARITY_THRESHOLD:
                return None

        start, end = self._snap_to_boundaries(full_text, refined_start, refined_end, target)
        return (start, end, refined_score)

    def _tokenize_words(self, text: str) -> list[str]:
        """Splits text into lowercase word tokens for order-independent comparison.

        Args:
            text: The text to tokenize.

        Returns:
            A list of lowercase word tokens (apostrophes kept, punctuation dropped).
        """
        return [w.lower() for w in self._WORD_RE.findall(text)]

    def _word_overlap_search(
        self, full_text: str, original_sent: str
    ) -> tuple[int, int, float] | None:
        """Locates a sentence-like span using order-independent bag-of-words overlap.

        Last-resort fallback for when the LLM's echoed "original" sentence is not
        a verbatim quote from the source text - e.g. it reordered words/clauses
        while "echoing" it - which defeats ``_normalized_search`` and
        ``_fuzzy_search``, both of which are order-sensitive (a whitespace-only
        regex match, and a character-level ``SequenceMatcher`` ratio respectively).
        This instead splits the text into sentence-like spans and scores each by
        the Jaccard overlap of its word set against the target's word set, so a
        candidate whose words are simply rearranged still scores highly.

        Args:
            full_text: The text to search in.
            original_sent: The sentence to locate (order-independent).

        Returns:
            (start, end, score) for the best-matching span if its overlap score
            meets the minimum threshold, otherwise None.
        """
        target_words = set(self._tokenize_words(original_sent))
        if not target_words:
            return None

        # Split into sentence-like spans on typical sentence terminators
        # (followed by whitespace) and <br> tags, tracking each span's
        # (start, end) offsets within full_text.
        boundary_re = re.compile(r"<br\s*/?\s*>|(?<=[.!?])\s+")
        spans: list[tuple[int, int]] = []
        last = 0
        for m in boundary_re.finditer(full_text):
            if m.start() > last:
                spans.append((last, m.start()))
            last = m.end()
        if last < len(full_text):
            spans.append((last, len(full_text)))

        best_score = -1.0
        best_span: tuple[int, int] | None = None
        for start, end in spans:
            candidate_words = set(self._tokenize_words(full_text[start:end]))
            if not candidate_words:
                continue
            union = target_words | candidate_words
            if not union:
                continue
            score = len(target_words & candidate_words) / len(union)
            if score > best_score:
                best_score = score
                best_span = (start, end)

        if best_span is None or best_score < self._MIN_WORD_OVERLAP_THRESHOLD:
            return None

        start, end = best_span
        return (start, end, best_score)

    def _snap_to_boundaries(
        self, full_text: str, start: int, end: int, target: str
    ) -> tuple[int, int]:
        """Adjusts span boundaries to align with natural sentence or word edges.

        Args:
            full_text: The source text.
            start: Current span start offset.
            end: Current span end offset.
            target: The target sentence (used to verify the snapped span).

        Returns:
            Adjusted (start, end) offsets.
        """
        original_start, original_end = start, end

        # Snap start backward — STOP at punctuation that ends a prior sentence
        while start > 0 and full_text[start - 1] not in " \n\t>.!?;" and full_text[start] != "<":
            start -= 1

        # If we landed right after sentence-ending punctuation, stay there
        # (the period belongs to the previous sentence, not our span)

        # Snap end forward to natural sentence boundary
        while (
            end < len(full_text)
            and full_text[end - 1] not in ".!?;\"' \n\t"
            and full_text[end] not in " \n\t<.!?;"
        ):
            end += 1

        # Verify snapping improved the match
        expanded = full_text[start:end]
        score = SequenceMatcher(None, target, expanded).ratio()

        if score < self._MIN_SIMILARITY_THRESHOLD:
            start, end = original_start, original_end

        return (start, end)

    _BR_TAG_RE = re.compile(r"<br\s*/?\s*>", re.IGNORECASE)

    def _trim_non_text_boundaries(self, full_text: str, start: int, end: int) -> tuple[int, int]:
        """Shrinks span inward so boundaries land on actual text, not HTML tags or whitespace.

        Args:
            full_text: The source text.
            start: Current span start offset.
            end: Current span end offset.

        Returns:
            Adjusted (start, end) offsets after trimming whitespace and <br> tags.
        """
        # Move start forward past whitespace and <br> tags
        while start < end:
            if full_text[start] in " \n\t":
                start += 1
            else:
                m = self._BR_TAG_RE.match(full_text, start)
                if m:
                    start = m.end()
                else:
                    break

        # Move end backward past whitespace and <br> tags
        while end > start:
            if full_text[end - 1] in " \n\t":
                end -= 1
            else:
                # Check if a <br> tag ends right at 'end'
                # Search backward in a small window
                search_from = max(start, end - 12)  # <br /> is at most ~10 chars
                m = self._BR_TAG_RE.search(full_text, search_from, end)
                if m and m.end() == end:
                    end = m.start()
                else:
                    break

        return (start, end)

    # ------------------------------------------------------------------
    # LLM interaction helpers
    # ------------------------------------------------------------------

    def _extract_tagged_content(self, text: str, pattern: re.Pattern, tag_name: str) -> str:
        """Extracts content from a named XML-like tag.

        Args:
            text: The raw LLM response string.
            pattern: Compiled regex pattern for the tag.
            tag_name: Tag name used in the error message.

        Returns:
            Stripped content inside the tag.

        Raises:
            MutationException: If the tag is not found in the response. The raw
                response is included in the exception message so it can be
                captured by the caller's failure record.
        """
        m = pattern.search(text)
        content = m.group(1).strip() if m else ""
        if not content:
            exc = MutationException(
                f"Failed to extract <{tag_name}> from LLM response. Received: {text}"
            )
            exc.error_type = "tag_extraction_failed"
            raise exc

        # Strip a partial closing tag such as "</mutated_sentence" or "</"
        content = re.sub(r"\s*</\s*(?:\w*)\s*$", "", content)
        # Strip a stray unbalanced trailing ">" (keeps legit endings like "<br />")
        while content.endswith(">") and content.count("<") < content.count(">"):
            content = content[:-1].rstrip()

        return content

    def _build_llm_prompt(self, full_text: str) -> str:
        """Constructs the final LLM prompt from the configured template.

        Args:
            full_text: The full input text to embed in the prompt.

        Returns:
            The formatted prompt string with the response-format instruction appended.

        Raises:
            MutationException: If the template references an unknown placeholder.
        """
        try:
            instruction = self._prompt_template.format(full_text=full_text)
        except KeyError as e:
            exc = MutationException(
                f"Prompt template references an unknown placeholder: {e}. "
                "Allowed placeholder is {{full_text}}."
            )
            exc.error_type = "invalid_prompt_placeholder"
            raise exc from e
        return instruction + _TAG_RESPONSE_TEMPLATE

    def _assemble_chat_messages(self, prompt_text: str) -> list[ChatCompletionMessageParam]:
        """Wraps the prompt text in the OpenAI chat message format.

        Args:
            prompt_text: The formatted prompt string.

        Returns:
            A list containing a single user message.
        """
        messages: list[ChatCompletionMessageParam] = []
        messages.append(ChatCompletionUserMessageParam(role="user", content=prompt_text))
        return messages

    def _call_llm(self, messages: list[ChatCompletionMessageParam], random_seed: int) -> str:
        """Sends the chat messages to the LLM and returns the response content.

        Args:
            messages: The assembled chat messages.
            random_seed: Seed forwarded to the API for reproducibility.

        Returns:
            The raw text content of the LLM response.

        Raises:
            AttributeError: If the configured genai_client has no
                ``mutation_timeout`` attribute set.
            Exception: If the API call fails. The caller (``mutate``) captures
                the full context (settings, original text, prompt) in the
                resulting failure record.
        """
        # Deliberately not using getattr(..., default) here: if mutation_timeout
        # is missing, this must fail loudly rather than silently falling back
        # to an unbounded (None) timeout.
        mutation_timeout = self.genai_client.mutation_timeout

        payload: dict[str, Any] = {
            "model": self.genai_model,
            "messages": messages,
            "temperature": self.temperature,
            "seed": int(random_seed),
            "stream": False,
            "timeout": mutation_timeout,
        }
        content = self.genai_client.chat_completion(**payload)["choices"][0]["message"]["content"]
        return content

    def __str__(self) -> str:
        """Returns a concise identifier for this mutation.

        Used to save errors in the CSV file for display in Streamlit. The
        returned label includes the ``type`` field from the config (e.g.
        ``LLM``), the target model name, and the concrete ``style``.

        Returns:
            str: A string of the form
                ``LLMTextMutation-{type}-{model}-{style}``.
        """
        return f"LLMTextMutation-{self._spec_type}-{self.genai_model}-{self.chosen_mutation_type}"
