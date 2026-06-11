from __future__ import annotations

import json
import math
import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np

CONDITION_KEYS: tuple[str, ...] = (
    "omega",
    "E",
    "nu",
    "rho",
    "sigma_allow",
    "u_allow",
)

DEFAULT_CONDITION: dict[str, float] = {
    "rpm": 11292.0,
    "omega": 2.0 * math.pi * 11292.0 / 60.0,
    "E": 158_000.0e6,
    "nu": 0.29,
    "rho": 8190.0,
    "sigma_allow": 1030.0e6,
    "u_allow": 2.0e-3,
}


@dataclass(frozen=True)
class ConditionTable:
    """Sample-id keyed condition table in SI units."""

    by_sample_id: dict[str, dict[str, float]] = field(default_factory=dict)
    defaults: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_CONDITION))

    def get(self, sample_id: str, override: Mapping[str, Any] | None = None) -> dict[str, float]:
        merged: dict[str, Any] = dict(self.defaults)
        if sample_id in self.by_sample_id:
            merged.update(self.by_sample_id[sample_id])
        if override:
            merged.update(override)
        return canonicalize_condition(merged, defaults=self.defaults)


def rpm_to_omega(rpm: float) -> float:
    return 2.0 * math.pi * float(rpm) / 60.0


def _first_present(row: Mapping[str, Any], keys: tuple[str, ...]) -> Any | None:
    for key in keys:
        if key in row and row[key] not in (None, ""):
            return row[key]
    return None


def _as_float(value: Any, field_name: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Condition field {field_name!r} must be numeric, got {value!r}") from exc


def canonicalize_condition(
    condition: Mapping[str, Any],
    defaults: Mapping[str, Any] | None = None,
) -> dict[str, float]:
    """Return a condition dict in SI units.

    Supported legacy aliases include the GE90 condition JSONL fields
    ``speed_rpm``, ``omega_rad_s``, ``density_kg_per_mm3`` and
    ``stress_limit_mpa``.
    """

    default_data: dict[str, Any] = dict(defaults or {})
    explicit_data: dict[str, Any] = dict(condition)

    def pick_group(primary_keys: tuple[str, ...], fallback_keys: tuple[str, ...] = ()) -> tuple[Any | None, bool]:
        primary = _first_present(explicit_data, primary_keys)
        if primary is not None:
            return primary, False
        fallback = _first_present(explicit_data, fallback_keys)
        if fallback is not None:
            return fallback, True
        primary = _first_present(default_data, primary_keys)
        if primary is not None:
            return primary, False
        fallback = _first_present(default_data, fallback_keys)
        if fallback is not None:
            return fallback, True
        return None, False

    rpm_value, _ = pick_group(("rpm", "speed_rpm"))
    omega_value, _ = pick_group(("omega", "omega_rad_s"))
    if omega_value is None and rpm_value is not None:
        omega = rpm_to_omega(_as_float(rpm_value, "rpm"))
    elif omega_value is not None:
        omega = _as_float(omega_value, "omega")
    else:
        raise ValueError("Condition must include omega, omega_rad_s, rpm, or speed_rpm")

    e_value, e_is_mpa = pick_group(("E", "E_Pa"), ("E_MPa", "elastic_modulus_mpa"))
    if e_value is None:
        raise ValueError("Condition must include E in Pa or E_MPa")
    if e_is_mpa:
        E = _as_float(e_value, "E_MPa") * 1.0e6
    else:
        E = _as_float(e_value, "E")

    nu_value, _ = pick_group(("nu", "poisson_ratio"))
    nu = _as_float(nu_value, "nu")

    rho_value, rho_is_kg_mm3 = pick_group(("rho", "rho_kg_m3", "density_kg_m3"), ("density_kg_per_mm3", "rho_kg_mm3"))
    if rho_value is None:
        raise ValueError("Condition must include rho in kg/m^3 or density_kg_per_mm3")
    if rho_is_kg_mm3:
        rho = _as_float(rho_value, "density_kg_per_mm3") * 1.0e9
    else:
        rho = _as_float(rho_value, "rho")

    sigma_value, sigma_is_mpa = pick_group(
        ("sigma_allow", "sigma_allow_pa"),
        ("stress_limit_mpa", "sigma_allow_mpa", "yield_MPa"),
    )
    if sigma_value is None:
        raise ValueError("Condition must include sigma_allow in Pa or stress_limit_mpa")
    if sigma_is_mpa:
        sigma_allow = _as_float(sigma_value, "stress_limit_mpa") * 1.0e6
    else:
        sigma_allow = _as_float(sigma_value, "sigma_allow")

    u_value, u_is_mm = pick_group(("u_allow", "u_allow_m"), ("u_allow_mm", "displacement_limit_mm"))
    if u_value is None:
        raise ValueError("Condition must include u_allow in m or u_allow_mm")
    if u_is_mm:
        u_allow = _as_float(u_value, "u_allow_mm") * 1.0e-3
    else:
        u_allow = _as_float(u_value, "u_allow")

    if omega <= 0.0:
        raise ValueError("omega must be positive")
    if E <= 0.0:
        raise ValueError("E must be positive")
    if not (0.0 < nu < 0.5):
        raise ValueError("nu must be in (0, 0.5)")
    if rho <= 0.0:
        raise ValueError("rho must be positive")
    if sigma_allow <= 0.0:
        raise ValueError("sigma_allow must be positive")
    if u_allow <= 0.0:
        raise ValueError("u_allow must be positive")

    result = {
        "omega": float(omega),
        "E": float(E),
        "nu": float(nu),
        "rho": float(rho),
        "sigma_allow": float(sigma_allow),
        "u_allow": float(u_allow),
    }
    if rpm_value is not None:
        result["rpm"] = _as_float(rpm_value, "rpm")
    return result


def condition_vector(condition: Mapping[str, Any]) -> np.ndarray:
    canonical = canonicalize_condition(condition)
    return np.asarray([canonical[key] for key in CONDITION_KEYS], dtype=np.float32)


def load_condition_table(
    path: str | Path | None,
    defaults: Mapping[str, Any] | None = None,
) -> ConditionTable:
    default_values = canonicalize_condition(defaults or DEFAULT_CONDITION, defaults=DEFAULT_CONDITION)
    if path is None:
        return ConditionTable(defaults=default_values)

    condition_path = Path(path)
    if not condition_path.exists():
        raise FileNotFoundError(f"Condition specs file not found: {condition_path}")

    by_sample_id: dict[str, dict[str, float]] = {}
    if condition_path.suffix.lower() == ".csv":
        with condition_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if "sample_id" not in (reader.fieldnames or []):
                raise ValueError(f"{condition_path}: missing required sample_id column")
            for row_no, row in enumerate(reader, start=2):
                sample_id = row.get("sample_id")
                if not sample_id:
                    raise ValueError(f"Missing sample_id at {condition_path}:{row_no}")
                by_sample_id[str(sample_id)] = canonicalize_condition(row, defaults=default_values)
        return ConditionTable(by_sample_id=by_sample_id, defaults=default_values)

    with condition_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {condition_path}:{line_no}") from exc
            sample_id = row.get("sample_id")
            if not sample_id:
                raise ValueError(f"Missing sample_id at {condition_path}:{line_no}")
            by_sample_id[str(sample_id)] = canonicalize_condition(row, defaults=default_values)
    return ConditionTable(by_sample_id=by_sample_id, defaults=default_values)
