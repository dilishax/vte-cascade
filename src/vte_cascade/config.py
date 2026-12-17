"""Shared schema of the configuration files.

``configs/<study>/settings.json`` documents the registered settings of one study (the code holds the same values
as constants; ``tests/test_configs.py`` checks that they agree). Every settings file has the same top-level keys
(``SETTINGS_KEYS``) and the same statistics block (``STATISTICS_KEYS``); study-specific keys follow them.
``configs/<study>/api.json`` is the API configuration of a study with API stages (``API_KEYS``); it is copied into
the run folder at the first API stage and only that copy is used afterwards.
"""

from __future__ import annotations

import json

SETTINGS_KEYS = {"study": str, "name": str, "note": str, "statistics": dict, "models": dict, "splits": dict}
STATISTICS_KEYS = {"delta", "epsilons", "primary_epsilon", "ltt_grid", "resplit", "bootstrap"}
API_KEYS = {"provider", "api_base", "prices_verified_on", "RENT_USD_PER_HOUR", "MAX_USD", "models", "prices"}


def load_settings(path: str) -> dict:
    """Read a study settings file; ValueError if a shared key is missing or has the wrong type."""
    settings = json.load(open(path))
    for key, kind in SETTINGS_KEYS.items():
        if not isinstance(settings.get(key), kind):
            raise ValueError(f"{path}: '{key}' missing or not {kind.__name__}")
    missing = STATISTICS_KEYS - set(settings["statistics"])
    if missing:
        raise ValueError(f"{path}: statistics keys missing: {sorted(missing)}")
    return settings


def load_api_config(path: str) -> dict:
    """Read an API configuration; ValueError if a key is missing or a model of ``models`` has no price."""
    config = json.load(open(path))
    missing = API_KEYS - set(config)
    if missing:
        raise ValueError(f"{path}: keys missing: {sorted(missing)}")
    unpriced = [m["id"] for m in config["models"].values() if m["id"] not in config["prices"]]
    if unpriced:
        raise ValueError(f"{path}: no price for {unpriced}")
    return config
