from dataclasses import dataclass
from pathlib import Path
import yaml

from o30_dexterity.paths import config_root


@dataclass(frozen=True)
class TaskConfig:
    name: str
    raw: dict

    @property
    def object(self) -> dict:
        return self.raw["object"]

    @property
    def fixture(self) -> dict:
        return self.raw["fixture"]

    @property
    def task(self) -> dict:
        return self.raw["task"]


def load_task_config(name: str, config_dir: Path | None = None) -> TaskConfig:
    if name not in {"cube", "pen", "plate"}:
        raise ValueError(f"unknown task {name!r}; choose cube, pen or plate")
    path = (config_dir or config_root() / "tasks") / f"{name}.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw.get("name") != name:
        raise ValueError(f"task config name mismatch in {path}")
    for key in ("object", "fixture", "task"):
        if not isinstance(raw.get(key), dict):
            raise ValueError(f"task config {path} requires mapping '{key}'")
    return TaskConfig(name=name, raw=raw)
