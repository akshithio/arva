"""Public exception hierarchy."""


class ArvaError(Exception):
    """Base class for public ARVA errors."""


class ContractError(ArvaError, ValueError):
    """A benchmark, representation, split, or result violates its contract."""


class ArtifactError(ArvaError):
    """An artifact is missing, inconsistent, or unsafe to reuse."""


class EvaluationError(ArvaError):
    """An evaluation cannot be completed under the declared configuration."""


class MissingOptionalDependencyError(ArvaError, ImportError):
    """An explicitly requested optional integration is not installed."""


class RegistrationError(ArvaError, ValueError):
    """A component registry operation is ambiguous or invalid."""
