"""M4: Multi-channel heterogeneous score calibration and sliding-window terrain diversity reranker."""

from __future__ import annotations

from camp_site_rank.terrain_diversity_opt.contracts import (
    CalibrationSampleAudit,
    ChannelScaleStats,
    DiversityRerankReport,
    RankedCampsiteCandidate,
)
from camp_site_rank.terrain_diversity_opt.diversity_solver import (
    calibration_shrinkage,
    calibrate_heterogeneous_channels,
)
from camp_site_rank.terrain_diversity_opt.service import TerrainDiversityOptService

__all__ = [
    "CalibrationSampleAudit",
    "ChannelScaleStats",
    "DiversityRerankReport",
    "RankedCampsiteCandidate",
    "TerrainDiversityOptService",
    "calibration_shrinkage",
    "calibrate_heterogeneous_channels",
]
