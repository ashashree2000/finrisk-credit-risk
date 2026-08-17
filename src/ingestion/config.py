"""Configuration loading for the FinRisk ingestion pipeline.

Keeps all paths and expected-file definitions in config/config.yaml so
nothing is hard-coded into the pipeline scripts (project Rule 29).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


@dataclass
class FinRiskConfig:
    raw_config: dict[str, Any]
    project_root: Path = PROJECT_ROOT

    @property
    def data_raw(self) -> Path:
        return self.project_root / self.raw_config["paths"]["data_raw"]

    @property
    def data_interim(self) -> Path:
        return self.project_root / self.raw_config["paths"]["data_interim"]

    @property
    def data_processed(self) -> Path:
        return self.project_root / self.raw_config["paths"]["data_processed"]

    @property
    def logs_dir(self) -> Path:
        return self.project_root / self.raw_config["paths"]["logs"]

    @property
    def reports_dir(self) -> Path:
        return self.project_root / self.raw_config["paths"]["reports"]

    @property
    def expected_files(self) -> dict[str, dict[str, Any]]:
        return self.raw_config["expected_files"]

    @property
    def target_column(self) -> str:
        return self.raw_config["target"]["column"]

    @property
    def random_seed(self) -> int:
        return self.raw_config["project"]["random_seed"]

    def db_env(self) -> dict[str, str | None]:
        db_cfg = self.raw_config["database"]
        return {
            "host": os.environ.get(db_cfg["host_env"]),
            "port": os.environ.get(db_cfg["port_env"]),
            "dbname": os.environ.get(db_cfg["db_env"]),
            "user": os.environ.get(db_cfg["user_env"]),
            "password": os.environ.get(db_cfg["password_env"]),
        }


def load_config(path: Path = CONFIG_PATH) -> FinRiskConfig:
    with open(path, "r") as f:
        raw = yaml.safe_load(f)
    return FinRiskConfig(raw_config=raw)
