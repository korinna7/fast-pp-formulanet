"""Load PP-FormulaNet model spec YAML configs without importing Paddle."""
from __future__ import annotations

from pathlib import Path

import yaml

from common.paths import FORMULA_ROOT, WEIGHTS_DIR


def resolve_config_path(path: Path | str) -> Path:
    """Resolve a config path relative to CWD or the repository root."""
    p = Path(path)
    if p.is_file():
        return p.resolve()
    rel = FORMULA_ROOT / p
    if rel.is_file():
        return rel.resolve()
    raise FileNotFoundError(f"config not found: {path}")


def load_model_config(path: Path | str) -> tuple[dict, Path]:
    """Load a model spec YAML and resolve its overlay and default weights paths."""
    cfg_path = resolve_config_path(path)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["_config_path"] = cfg_path
    cfg["_overlay_path"] = (cfg_path.parent / cfg["overlay"]).resolve()
    cfg["_weights_path"] = (WEIGHTS_DIR / cfg["weights"]).resolve()
    return cfg, cfg_path


def parse_parts(parts_arg: str, supported: list[str]) -> list[str]:
    """Parse a comma-separated parts argument and validate against supported parts."""
    parts = [p.strip() for p in parts_arg.split(",") if p.strip()]
    if not parts:
        raise ValueError("no parts specified")
    unknown = [p for p in parts if p not in supported]
    if unknown:
        raise ValueError(f"unsupported part(s) {unknown}; supported: {supported}")
    return parts
