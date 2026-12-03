"""Custom exceptions used across vexeed."""


class MutationException(Exception):
    """Exception that is raised when there is a problem in applying a mutation to an input."""

    def __init__(self, message: str, error_type: str | None = None) -> None:
        """Initialises the MutationException.

        Args:
            message (str): Human-readable description of the mutation failure.
            error_type (str | None): Short, stable category label for this failure
                (e.g. "reconstruction_failed", "timeout", "spelling_unchanged"),
                used to group failures that share the same underlying cause even
                though ``message`` may embed per-record dynamic content (echoed
                sentences, full original text, ...). Defaults to None and can
                also be set after construction (e.g. ``exc.error_type = "..."``).
        """
        super().__init__(message)
        self.error_type = error_type


class ApiException(Exception):
    """Exception raised if there is a problem with the API"""


class ConnectionError(Exception):
    """Exception raised if there is a problem with the API"""


class ConfigurationError(Exception):
    """Error that is raised when there is a wrong configuration in the config.yml file"""

    def __init__(self, message):
        """Initialises the ConfigurationError.

        Args:
            message (str): Description of the configuration problem.
        """
        super().__init__(message)
