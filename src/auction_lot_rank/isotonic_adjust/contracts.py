"""Contracts for PAVA isotonic probability calibration and OOD rejection tagging."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


# ---------------------------------------------------------------------------
# School-aware calibration routing vocabulary (stable codes persisted into proofs)
# ---------------------------------------------------------------------------

CURVE_STATUS_SCHOOL_FITTED = "SCHOOL_CURVE_FITTED"
CURVE_STATUS_GLOBAL_FALLBACK = "GLOBAL_CURVE_FALLBACK"
CURVE_STATUS_IDENTITY_FALLBACK = "IDENTITY_FALLBACK"

CURVE_BASIS_SCHOOL = "SCHOOL_PAVA"
CURVE_BASIS_GLOBAL = "GLOBAL_POOLED_PAVA"
CURVE_BASIS_IDENTITY = "IDENTITY_CLAMP"

FALLBACK_REASON_INSUFFICIENT_SAMPLES = "INSUFFICIENT_SCHOOL_SAMPLES"
FALLBACK_REASON_NO_PIT_SAMPLES = "NO_PIT_VALID_CALIBRATION_SAMPLES"

#: Canonical key for lots/observations that carry no explicit school label.
UNLABELED_SCHOOL_KEY = "UNLABELED"

EVIDENCE_SCHEMA_VERSION = "school_calibration_evidence/v1"


def school_key(school: str | None) -> str:
    """Normalize a school/genre label for grouping (deterministic, whitespace-safe)."""
    label = str(school or "").strip()
    return label or UNLABELED_SCHOOL_KEY


@dataclass(frozen=True)
class CalibrationConfig:
    ece_bins: int = 5
    min_calibrated_confidence: float = 0.06
    ood_mad_threshold: float = 4.2
    ood_estimate_ratio_cap: float = 6.5
    min_appraisal_confidence: float = 0.25
    #: Minimum Point-in-Time valid observations of one school required to fit its own PAVA curve.
    min_school_samples: int = 5
    #: Log-ratio MAD scale floor (prevents zero-scale z-scores on tight school groups).
    school_mad_floor: float = 0.18
    #: Minimum same-school candidate count before the MAD dispersion rule may fire;
    #: smaller groups rely only on the school-anchored estimate-ratio cap (no hard dispersion fit).
    min_dispersion_candidates: int = 4

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "CalibrationConfig":
        if not raw:
            return cls()

        def first_present(*keys: str, default: float | int) -> Any:
            for key in keys:
                if key in raw and raw[key] is not None:
                    return raw[key]
            return default

        return cls(
            ece_bins=max(2, int(raw.get("ece_bins", 5))),
            min_calibrated_confidence=float(raw.get("min_calibrated_confidence", 0.06)),
            ood_mad_threshold=float(raw.get("ood_mad_threshold", 4.2)),
            ood_estimate_ratio_cap=float(raw.get("ood_estimate_ratio_cap", 6.5)),
            min_appraisal_confidence=float(raw.get("min_appraisal_confidence", 0.25)),
            min_school_samples=max(
                1,
                int(
                    first_present(
                        "min_school_samples",
                        "min_school_sample_count",
                        "min_samples_per_school",
                        "school_min_samples",
                        "min_school_observations",
                        default=5,
                    )
                ),
            ),
            school_mad_floor=max(
                0.0,
                float(first_present("school_mad_floor", "school_mad_min_scale", "mad_scale_floor", default=0.18)),
            ),
            min_dispersion_candidates=max(
                1,
                int(
                    first_present(
                        "min_dispersion_candidates",
                        "min_school_candidates_for_mad",
                        "min_dispersion_groups",
                        default=4,
                    )
                ),
            ),
        )


@dataclass(frozen=True)
class CalibrationObservation:
    raw_score: float
    outcome: int
    weight: float = 1.0
    #: School/genre (流派) the historical sample belongs to; empty means pooled/legacy sample.
    school: str = ""
    #: Observation/result epoch seconds used for strict Point-in-Time filtering.
    #: ``None`` denotes an undated legacy sample that is always admitted.
    obs_ts: int | None = None

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "CalibrationObservation":
        ts_raw = raw.get(
            "obs_ts",
            raw.get("sample_ts", raw.get("calibration_ts", raw.get("event_ts"))),
        )
        school_raw = raw.get("school", raw.get("genre", raw.get("school_name", "")))
        return cls(
            raw_score=float(raw["raw_score"]),
            outcome=1 if int(raw["outcome"]) > 0 else 0,
            weight=max(1e-6, float(raw.get("weight", 1.0))),
            school=str(school_raw or "").strip(),
            obs_ts=None if ts_raw is None else int(ts_raw),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_score": self.raw_score,
            "outcome": self.outcome,
            "weight": self.weight,
            "school": self.school,
            "obs_ts": self.obs_ts,
        }


@dataclass(frozen=True)
class PavaStep:
    min_x: float
    max_x: float
    calibrated_value: float
    sample_weight: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_x": round(self.min_x, 6),
            "max_x": round(self.max_x, 6),
            "calibrated_value": round(self.calibrated_value, 6),
            "sample_weight": round(self.sample_weight, 4),
        }


@dataclass(frozen=True)
class SchoolCurveEvidence:
    """Auditable routing record for one school's calibration curve (persisted into proof receipts)."""

    school: str
    status: str
    basis: str
    fallback_reason: str
    sample_count: int
    min_required_samples: int
    pit_excluded_count: int = 0
    candidate_count: int = 0
    ece_before: float = 0.0
    ece_after: float = 0.0
    median_log_ratio: float | None = None
    mad_scale: float | None = None
    zscore_scope: str = "SCHOOL_ONLY"
    mad_rule_active: bool = True
    steps: tuple[PavaStep, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        is_fitted = self.status == CURVE_STATUS_SCHOOL_FITTED
        is_fallback = self.status != CURVE_STATUS_SCHOOL_FITTED
        return {
            "school": self.school,
            "status": self.status,
            "curve_status": self.status,
            "basis": self.basis,
            "curve_basis": self.basis,
            "fallback_reason": self.fallback_reason,
            "fitted": is_fitted,
            "curve_fitted": is_fitted,
            "is_fallback": is_fallback,
            "fallback": is_fallback,
            "sample_count": self.sample_count,
            "min_required_samples": self.min_required_samples,
            "pit_excluded_count": self.pit_excluded_count,
            "candidate_count": self.candidate_count,
            "ece_before": round(self.ece_before, 6),
            "ece_after": round(self.ece_after, 6),
            "ece_reduction": round(self.ece_before - self.ece_after, 6),
            "median_log_ratio": None if self.median_log_ratio is None else round(self.median_log_ratio, 6),
            "mad_scale": None if self.mad_scale is None else round(self.mad_scale, 6),
            "zscore_scope": self.zscore_scope,
            "mad_rule_active": self.mad_rule_active,
            "step_count": len(self.steps),
            "steps": [step.to_dict() for step in self.steps],
        }


@dataclass(frozen=True)
class CalibratedLotCandidate:
    lot_id: str
    session_id: str
    title: str
    school: str
    gallery: str
    reserve_price_cny: float
    estimate_mid_cny: float
    appraisal_confidence: float
    remaining_seconds: int
    urgency_band: str
    urgency_score: float
    raw_bid_prob: float
    calibrated_win_prob: float
    propensity_score: float
    adjusted_propensity_score: float
    estimate_to_median_ratio: float
    ood_mad_zscore: float
    is_ood_rejected: bool
    ood_reasons: tuple[str, ...] = ()
    has_session_conflict: bool = False
    # School-aware calibration routing (appended to preserve positional constructor compatibility).
    curve_school: str = ""
    curve_basis: str = ""
    curve_status: str = ""
    school_median_estimate_cny: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "lot_id": self.lot_id,
            "session_id": self.session_id,
            "title": self.title,
            "school": self.school,
            "gallery": self.gallery,
            "reserve_price_cny": self.reserve_price_cny,
            "estimate_mid_cny": self.estimate_mid_cny,
            "school_median_estimate_cny": round(self.school_median_estimate_cny, 2),
            "appraisal_confidence": round(self.appraisal_confidence, 4),
            "remaining_seconds": self.remaining_seconds,
            "urgency_band": self.urgency_band,
            "urgency_score": round(self.urgency_score, 6),
            "raw_bid_prob": round(self.raw_bid_prob, 6),
            "calibrated_win_prob": round(self.calibrated_win_prob, 6),
            "propensity_score": round(self.propensity_score, 6),
            "adjusted_propensity_score": round(self.adjusted_propensity_score, 6),
            "estimate_to_median_ratio": round(self.estimate_to_median_ratio, 4),
            "ood_mad_zscore": round(self.ood_mad_zscore, 4),
            "is_ood_rejected": self.is_ood_rejected,
            "ood_reasons": list(self.ood_reasons),
            "has_session_conflict": self.has_session_conflict,
            "curve_school": self.curve_school,
            "curve_basis": self.curve_basis,
            "curve_status": self.curve_status,
        }


@dataclass(frozen=True)
class CalibrationBatchResult:
    collector_id: str
    request_ts: int
    state_digest: str
    ece_before: float
    ece_after: float
    pava_steps: list[PavaStep]
    accepted_candidates: list[CalibratedLotCandidate] = field(default_factory=list)
    ood_rejected_candidates: list[CalibratedLotCandidate] = field(default_factory=list)
    #: One auditable evidence record per candidate school (curve fitted vs fallback basis).
    curve_evidence: list[SchoolCurveEvidence] = field(default_factory=list)
    #: Point-in-Time filtering accounting for calibration samples.
    pit_summary: dict[str, Any] = field(default_factory=dict)
    #: Per-school valuation dispersion statistics used by the school-scoped OOD rule.
    dispersion_summary: dict[str, Any] = field(default_factory=dict)
    #: Resolved calibration config snapshot (signed together with the evidence).
    config_snapshot: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "collector_id": self.collector_id,
            "request_ts": self.request_ts,
            "state_digest": self.state_digest,
            "ece_before": round(self.ece_before, 6),
            "ece_after": round(self.ece_after, 6),
            "ece_reduction": round(self.ece_before - self.ece_after, 6),
            "pava_step_count": len(self.pava_steps),
            "accepted_count": len(self.accepted_candidates),
            "ood_rejected_count": len(self.ood_rejected_candidates),
            "curve_evidence": [item.to_dict() for item in self.curve_evidence],
            "pit_summary": dict(self.pit_summary),
            "dispersion_summary": dict(self.dispersion_summary),
            "config_snapshot": dict(self.config_snapshot),
            "accepted_candidates": [c.to_dict() for c in self.accepted_candidates],
            "ood_rejected_candidates": [c.to_dict() for c in self.ood_rejected_candidates],
        }

    def evidence_payload(self) -> dict[str, Any]:
        """Build the tamper-evident calibration section embedded and signed in the proof receipt."""
        return {
            "evidence_kind": "SCHOOL_AWARE_PAVA_CALIBRATION",
            "schema_version": EVIDENCE_SCHEMA_VERSION,
            "collector_id": self.collector_id,
            "request_ts": self.request_ts,
            "pit": dict(self.pit_summary),
            "calibration_config": dict(self.config_snapshot),
            "global_pooled_curve": {
                "basis": CURVE_BASIS_GLOBAL,
                "sample_count": int(self.pit_summary.get("pit_valid_sample_count", 0)),
                "ece_before": round(self.ece_before, 6),
                "ece_after": round(self.ece_after, 6),
                "step_count": len(self.pava_steps),
                "steps": [step.to_dict() for step in self.pava_steps],
            },
            "school_curves": [item.to_dict() for item in self.curve_evidence],
            "valuation_dispersion": dict(self.dispersion_summary),
            "interceptions": [
                {
                    "lot_id": item.lot_id,
                    "session_id": item.session_id,
                    "school": item.school,
                    "closing_tier": item.urgency_band,
                    "title": item.title,
                    "estimate_mid_cny": round(item.estimate_mid_cny, 2),
                    "school_median_estimate_cny": round(item.school_median_estimate_cny, 2),
                    "estimate_to_median_ratio": round(item.estimate_to_median_ratio, 4),
                    "ood_mad_zscore": round(item.ood_mad_zscore, 4),
                    "appraisal_confidence": round(item.appraisal_confidence, 4),
                    "curve_school": item.curve_school,
                    "curve_basis": item.curve_basis,
                    "curve_status": item.curve_status,
                    "intercepted": True,
                    "reasons": list(item.ood_reasons),
                }
                for item in self.ood_rejected_candidates
            ],
            "accepted_lot_routing": [
                {
                    "lot_id": item.lot_id,
                    "school": item.school,
                    "closing_tier": item.urgency_band,
                    "curve_school": item.curve_school,
                    "curve_basis": item.curve_basis,
                    "curve_status": item.curve_status,
                    "calibrated_win_prob": round(item.calibrated_win_prob, 6),
                }
                for item in self.accepted_candidates
            ],
        }
