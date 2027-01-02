from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from bt.common.settings import COMPOSE_ONLY_VARS, Settings
from tests.conftest import REPO

ENV_EXAMPLE = REPO / ".env.example"
COMPOSE = REPO / "docker-compose.yml"


def _example_keys(*, include_commented: bool) -> set[str]:
    pattern = r"^#?\s*(BT_[A-Z0-9_]+)=" if include_commented else r"^(BT_[A-Z0-9_]+)="
    return set(re.findall(pattern, ENV_EXAMPLE.read_text(), flags=re.MULTILINE))


def _field_vars() -> set[str]:
    return {f"BT_{name.upper()}" for name in Settings.model_fields}


def test_env_example_copied_to_dotenv_loads(tmp_path: Path) -> None:
    """`cp .env.example .env` must give a working configuration."""
    env = tmp_path / ".env"
    env.write_text(ENV_EXAMPLE.read_text())
    settings = Settings(_env_file=env)  # type: ignore[call-arg]
    assert settings.env == "dev"
    assert settings.log_level == "INFO"
    assert settings.telegram_dry_run is True
    assert settings.api_port == 8000


def test_the_api_answers_to_this_machine_unless_told_otherwise() -> None:
    settings = Settings(_env_file=None, _secrets_dir=None)  # type: ignore[call-arg]
    assert settings.api_host == "127.0.0.1"
    assert settings.login_key is None


def test_the_copy_of_the_night_is_looked_for_where_docker_publishes_it() -> None:
    """At the port of the database itself the check would always be content."""
    settings = Settings(_env_file=None, _secrets_dir=None)  # type: ignore[call-arg]
    host, _, port = settings.backup_host.rpartition(":")
    assert host == "127.0.0.1"
    assert f"${{BT_RESTORED_PORT:-{port}}}:5432" in COMPOSE.read_text()


def test_docker_and_the_programs_outside_of_it_use_the_same_folder() -> None:
    settings = Settings(_env_file=None, _secrets_dir=None, data_dir="/srv/bt")  # type: ignore[call-arg, arg-type]
    folders = {
        "lake": settings.lake_root,
        "raw": settings.raw_root,
        "anchors": settings.anchor_root,
    }
    assert folders == {name: Path("/srv/bt") / name for name in folders}
    compose = yaml.safe_load(COMPOSE.read_text())
    mounts = {
        mount.removesuffix(":ro")
        for service in compose["services"].values()
        for mount in service.get("volumes", ())
        if ":/data/" in mount
    }
    assert mounts == {f"{name}:/data/{name}" for name in folders}
    devices = {name: compose["volumes"][name]["driver_opts"]["device"] for name in folders}
    assert devices == {name: f"${{BT_DATA_DIR:+$BT_DATA_DIR/{name}}}" for name in folders}


def test_an_empty_folder_is_given_to_whom_the_programs_run_as() -> None:
    """Docker gives it the owner that the image has at its place (ADR 0089)."""
    app = yaml.safe_load(COMPOSE.read_text())["x-app"]
    assert app["user"] == app["build"]["args"]["OWNER"] == "${BT_USER:-10001:10001}"
    made = 'RUN mkdir -p /data/lake /data/raw /data/anchors && chown "$OWNER" /data/*\n'
    assert f"ARG OWNER=10001:10001\n{made}" in (REPO / "docker" / "Dockerfile").read_text()


def test_a_service_can_be_named_by_itself() -> None:
    """``docker compose restart schedule`` turns on the profiles of that service only."""
    services = yaml.safe_load(COMPOSE.read_text())["services"]
    for name, service in services.items():
        for needed in service.get("depends_on", ()):
            assert {*service["profiles"]} <= {*services[needed]["profiles"]}, (name, needed)


def test_the_database_is_not_the_first_process_of_its_container() -> None:
    """It would be given what is left of a health check that came too late, and end all
    connections (ADR 0095)."""
    services = yaml.safe_load(COMPOSE.read_text())["services"]
    servers = [one for one in services.values() if "pgvector" in one.get("image", "")]
    assert len(servers) == 4
    assert all(one["init"] for one in servers)


def test_the_folder_of_the_copies_is_a_volume_too() -> None:
    """When its disk is not there, nothing may start. Docker would make a folder that a service
    names, empty (ADR 0089)."""
    compose = yaml.safe_load(COMPOSE.read_text())
    mounts = [mount for one in compose["services"].values() for mount in one.get("volumes", ())]
    assert [mount for mount in mounts if mount.endswith(":/backup")] == ["backup:/backup"] * 3
    assert compose["volumes"]["backup"]["driver_opts"]["device"] == "${BT_BACKUP_DIR:-}"


def test_the_address_of_the_sign_of_life() -> None:
    def read(address: str) -> Settings:
        return Settings(_env_file=None, _secrets_dir=None, alive_url=address)  # type: ignore[call-arg]

    assert not Settings(_env_file=None, _secrets_dir=None).alive_url  # type: ignore[call-arg]
    assert not read("").alive_url  # as docker compose sets it when it is missing in .env
    known = read("https://hc-ping.com/secret")
    assert known.alive_url
    assert "secret" not in repr(known)
    with pytest.raises(ValidationError, match="https://") as error:
        read("http://hc-ping.com/secret")
    assert "secret" not in str(error.value)


def test_every_env_example_key_is_a_setting_or_a_compose_variable() -> None:
    unknown = _example_keys(include_commented=True) - _field_vars() - COMPOSE_ONLY_VARS
    assert unknown == set()
    assert COMPOSE_ONLY_VARS.isdisjoint(_field_vars())


def test_compose_variables_are_all_listed_in_env_example_and_allow_list() -> None:
    compose = set(re.findall(r"\$\{(BT_[A-Z0-9_]+)", COMPOSE.read_text()))
    assert compose - _field_vars() <= COMPOSE_ONLY_VARS
    assert compose <= _example_keys(include_commented=True)


def test_unknown_bt_key_in_dotenv_still_fails(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text("BT_ENV=dev\nBT_LOG_LEVL=DEBUG\n")
    with pytest.raises(ValidationError, match="bt_log_levl"):
        Settings(_env_file=env)  # type: ignore[call-arg]


def test_environment_overrides_dotenv_and_secrets_stay_hidden(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = tmp_path / ".env"
    lines = "BT_ENV=dev", "BT_TELEGRAM_BOT_TOKEN=from-dotenv", "BT_SECRETS_DIR=/x"
    env.write_text("\n".join([*lines, "COMPOSE_PROFILES=core"]))
    monkeypatch.setenv("BT_ENV", "paper")
    settings = Settings(_env_file=env)  # type: ignore[call-arg]
    assert settings.env == "paper"
    assert settings.telegram_bot_token is not None
    assert settings.telegram_bot_token.get_secret_value() == "from-dotenv"
    assert "from-dotenv" not in repr(settings)


def test_an_error_does_not_show_the_value(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text("BT_TELEGRAM_BOT_TOKN=1234:secret\n")
    with pytest.raises(ValidationError, match="bt_telegram_bot_tokn") as caught:
        Settings(_env_file=env)  # type: ignore[call-arg]
    assert "secret" not in str(caught.value)
