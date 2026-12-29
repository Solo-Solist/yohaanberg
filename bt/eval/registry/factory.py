"""The registry a research process uses, from settings."""

from __future__ import annotations

from bt.common.errors import ConfigError
from bt.common.settings import Settings, get_settings
from bt.eval.registry.core import TrialRegistry, set_registry
from bt.eval.registry.mlflow_store import MlflowRegistry


def registry_from_settings(settings: Settings | None = None) -> TrialRegistry:
    """The MLflow registry named by ``BT_MLFLOW_TRACKING_URI``, logging as
    ``BT_RESEARCHER``. Both must be set: there is no default place to log to and no
    anonymous researcher."""
    current = settings or get_settings()
    if not current.mlflow_tracking_uri:
        raise ConfigError("BT_MLFLOW_TRACKING_URI is not set: backtests have nowhere to log")
    if not (current.researcher or "").strip():
        raise ConfigError("BT_RESEARCHER is not set: every trial records who ran it")
    return MlflowRegistry(current.mlflow_tracking_uri, researcher=str(current.researcher))


def activate_registry(settings: Settings | None = None) -> TrialRegistry:
    """Build the registry from settings and make it the one the engines log to."""
    registry = registry_from_settings(settings)
    set_registry(registry)
    return registry
