"""Public data contracts for heterogeneous score calibration and terrain diversity reranking."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ChannelScaleStats:
    """Distribution statistics captured before per-channel scale calibration."""

    channel_name: str
    raw_min: float
    raw_max: float
    raw_mean: float
    raw_std: float
    weight: float
    # Shrinkage-aware calibration diagnostics. `sample_size` counts only the deliverable
    # (non-capped, non-blocked, non-abstained) sites that actually calibrate the channel;
    # capped sites are excluded and never move the mean/variance.
    sample_size: int = 0
    shrinkage_strength: float = 0.0
    neutralized: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CalibrationSampleAudit:
    """Audit trail of which deliverable sites calibrated the channels and which were excluded."""

    impression_cap: int
    calibration_sample_ids: tuple[str, ...]
    calibration_sample_size: int
    cap_excluded_ids: tuple[str, ...]
    # Per-channel empirical Bayes shrinkage strength actually applied (n / (n + k)).
    channel_shrinkage: dict[str, float]
    # Adaptive near-tie band on the fused score; ordering inside the band defers to raw
    # booking probability so close booking rates cannot be reversed by noise on tiny samples.
    near_tie_band: float
    small_sample_guard_active: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RankedCampsiteCandidate:
    """Single campsite positioned by calibrated multi-channel fusion and terrain diversity."""

    rank: int
    site_id: str
    name: str
    terrain: str
    state_edition: int
    vacant_pitches: int
    weekend_impressions: int
    fused_base_score: float
    diversity_adjusted_score: float
    terrain_novelty_bonus: float
    calibrated_channels: dict[str, float]
    booking_probability: float
    net_weather_vacancy_score: float
    alert_level: str
    # Whether this site was part of the calibration sample that anchored channel mean/variance.
    in_calibration_sample: bool = True
    # Sites excluded from calibration because they already touched the exposure cap. They are
    # still carried through reranking so M6 can authoritatively drop them into exposure_capped_ids.
    cap_excluded_from_calibration: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DiversityRerankReport:
    """Output of M4 multi-channel fusion and sliding-window terrain diversity optimization."""

    request_id: str
    state_edition: int
    ranked_candidates: tuple[RankedCampsiteCandidate, ...]
    blocked_excluded_ids: tuple[str, ...]
    abstained_excluded_ids: tuple[str, ...]
    channel_stats: tuple[ChannelScaleStats, ...]
    window_size: int
    min_distinct_per_window: int
    max_consecutive_same_terrain: int
    observed_max_consecutive: int
    observed_min_window_distinct: int
    window_diversity_satisfied: bool
    calibration_audit: CalibrationSampleAudit | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "state_edition": self.state_edition,
            "eligible_ranked_count": len(self.ranked_candidates),
            "blocked_excluded_ids": list(self.blocked_excluded_ids),
            "abstained_excluded_ids": list(self.abstained_excluded_ids),
            "window_size": self.window_size,
            "min_distinct_per_window": self.min_distinct_per_window,
            "max_consecutive_same_terrain": self.max_consecutive_same_terrain,
            "observed_max_consecutive": self.observed_max_consecutive,
            "observed_min_window_distinct": self.observed_min_window_distinct,
            "window_diversity_satisfied": self.window_diversity_satisfied,
            "channel_stats": [stat.to_dict() for stat in self.channel_stats],
            "calibration_audit": (
                self.calibration_audit.to_dict() if self.calibration_audit is not None else None
            ),
            "ranked_candidates": [cand.to_dict() for cand in self.ranked_candidates],
        }
