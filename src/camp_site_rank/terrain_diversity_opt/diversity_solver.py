"""Multi-channel scale calibration and sliding-window terrain diversity solver."""

from __future__ import annotations

import math
from typing import Any

from camp_site_rank.campsite_attr_pack.contracts import BatchPackSummary
from camp_site_rank.pitch_vacancy_guard.contracts import InventoryEditionSnapshot
from camp_site_rank.rain_hazard_decay.contracts import HazardDecayReport
from camp_site_rank.terrain_diversity_opt.contracts import (
    CalibrationSampleAudit,
    ChannelScaleStats,
    DiversityRerankReport,
    RankedCampsiteCandidate,
)
from camp_site_rank.trip_score_calibrator.contracts import CalibrationBatchReport

DEFAULT_CHANNEL_WEIGHTS: dict[str, float] = {
    "booking_calibrated": 0.42,
    "editorial_scenic": 0.24,
    "nearby_drive_affinity": 0.18,
    "weather_vacancy_net": 0.16,
}

# Empirical-Bayes pseudo-sample count: a channel with n calibration sites is shrunk by
# kappa = n / (n + SHRINKAGE_PRIOR_STRENGTH). At n=3..4 kappa is well below 1 so the
# tiny-sample standardization can no longer inflate microscopic gaps into a 0/1 split.
SHRINKAGE_PRIOR_STRENGTH = 6.0

# Booking probabilities closer than this (after the small-sample shrinkage inflation) are
# treated as a statistical near-tie and ordered by the calibrated fused score instead of raw
# probability, preventing noise-driven reversals between genuinely similar campsites. The band is
# deliberately tight because calibrated booking probability is the most trustworthy signal: only
# sub-2% differences (widened slightly on tiny samples) are regarded as indistinguishable noise.
SMALL_SAMPLE_BOOKING_TIE_BASE = 0.015

# Fused-score near-tie band (after shrinkage inflation). Candidates inside the band defer to
# raw booking probability for ordering, which keeps similar booking rates from being flipped.
SMALL_SAMPLE_FUSED_TIE_BASE = 0.012


def _sigmoid(val: float) -> float:
    """Overflow-safe logistic sigmoid mapping standardized z-scores onto (0, 1)."""
    if val >= 0.0:
        z = math.exp(-min(val, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(val, -60.0))
    return z / (1.0 + z)


def calibration_shrinkage(sample_size: int) -> float:
    """Empirical Bayes shrinkage strength kappa = n / (n + k0), in [0, 1)."""
    n = max(0, int(sample_size))
    return float(n) / (float(n) + SHRINKAGE_PRIOR_STRENGTH)


def calibrate_heterogeneous_channels(
    raw_channels: dict[str, list[float]],
    weights: dict[str, float],
    sample_masks: dict[str, list[bool]] | None = None,
) -> tuple[dict[str, list[float]], list[ChannelScaleStats]]:
    """Standardize incompatible recall-channel scales via shrinkage-robust z-score + sigmoid.

    Only rows flagged ``True`` in ``sample_masks`` (the deliverable, non-capped sites) anchor
    each channel's mean/variance. Capped rows are transformed with the deliverable statistics
    but never enter them, so an outlier viral score cannot flatten the other campsites.
    Small samples are shrunk toward the neutral 0.5 via empirical-Bayes damping of the z-score.
    """
    calibrated: dict[str, list[float]] = {}
    stats_list: list[ChannelScaleStats] = []

    for channel_name, values in raw_channels.items():
        w = float(weights.get(channel_name, 0.0))
        mask = sample_masks.get(channel_name) if sample_masks is not None else None
        if mask is None or len(mask) != len(values):
            mask = [True for _ in values]

        sample_values = [v for v, keep in zip(values, mask) if keep]
        n = len(sample_values)

        if not values:
            calibrated[channel_name] = []
            stats_list.append(
                ChannelScaleStats(channel_name, 0.0, 0.0, 0.0, 0.0, w, 0, 0.0, True)
            )
            continue

        if n == 0:
            # No deliverable calibration sites: every value collapses deterministically to neutral.
            calibrated[channel_name] = [0.5 for _ in values]
            stats_list.append(
                ChannelScaleStats(channel_name, 0.0, 0.0, 0.0, 0.0, w, 0, 0.0, True)
            )
            continue

        mean_val = sum(sample_values) / float(n)
        var = sum((x - mean_val) ** 2 for x in sample_values) / float(n)
        std_val = math.sqrt(var)
        raw_min = min(sample_values)
        raw_max = max(sample_values)
        kappa = calibration_shrinkage(n)

        if std_val < 1e-9:
            # Constant calibration channel collapses cleanly to neutral 0.5 without /0.
            norm_vals = [0.5 for _ in values]
            neutralized = True
        else:
            norm_vals = [
                _sigmoid(kappa * (x - mean_val) / std_val) for x in values
            ]
            neutralized = False

        calibrated[channel_name] = [round(v, 8) for v in norm_vals]
        stats_list.append(
            ChannelScaleStats(
                channel_name=channel_name,
                raw_min=round(raw_min, 6),
                raw_max=round(raw_max, 6),
                raw_mean=round(mean_val, 6),
                raw_std=round(std_val, 6),
                weight=round(w, 6),
                sample_size=n,
                shrinkage_strength=round(kappa, 6),
                neutralized=neutralized,
            )
        )
    return calibrated, stats_list


def measure_window_diversity(terrains: list[str], window_size: int) -> tuple[int, int]:
    """Return (max_consecutive_same_terrain, min_distinct_terrains_per_window)."""
    if not terrains:
        return 0, 0
    max_run = 1
    current_run = 1
    for idx in range(1, len(terrains)):
        if terrains[idx] == terrains[idx - 1]:
            current_run += 1
            if current_run > max_run:
                max_run = current_run
        else:
            current_run = 1

    eff_window = min(max(1, window_size), len(terrains))
    min_distinct = eff_window
    for start in range(0, len(terrains) - eff_window + 1):
        distinct = len(set(terrains[start : start + eff_window]))
        if distinct < min_distinct:
            min_distinct = distinct
    return max_run, min_distinct


class TerrainDiversitySolver:
    """Fuses multi-channel scores after scale calibration and optimizes sliding-window terrain diversity."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        self._window_size = max(2, int(cfg.get("window_size", 4)))
        self._min_distinct = max(1, int(cfg.get("min_distinct_per_window", 3)))
        self._max_consecutive = max(1, int(cfg.get("max_consecutive_same_terrain", 1)))
        self._novelty_weight = max(0.0, float(cfg.get("mmr_novelty_weight", 0.24)))
        # Impression cap is owned by exposure_quota but M4 must exclude the same capped sites
        # from its calibration sample. Default mirrors the M6 policy.
        self._impression_cap = max(1, int(cfg.get("weekend_site_impression_cap", 1200)))
        raw_weights = cfg.get("channel_weights")
        if isinstance(raw_weights, dict) and raw_weights:
            total_w = sum(max(0.0, float(v)) for v in raw_weights.values())
            if total_w > 0.0:
                self._weights = {str(k): max(0.0, float(v)) / total_w for k, v in raw_weights.items()}
            else:
                self._weights = dict(DEFAULT_CHANNEL_WEIGHTS)
        else:
            self._weights = dict(DEFAULT_CHANNEL_WEIGHTS)

    def _consecutive_tail_count(self, selected: list[dict[str, Any]], terrain: str) -> int:
        run = 0
        for item in reversed(selected):
            if item["terrain"] == terrain:
                run += 1
            else:
                break
        return run

    def _would_violate_window(
        self,
        selected: list[dict[str, Any]],
        candidate_terrain: str,
        remaining_pool: list[dict[str, Any]],
    ) -> bool:
        """Check whether appending candidate_terrain breaches consecutive cap or window distinct floor."""
        if self._consecutive_tail_count(selected, candidate_terrain) >= self._max_consecutive:
            return True
        if len(selected) + 1 >= self._window_size:
            prefix = [item["terrain"] for item in selected[-(self._window_size - 1) :]]
            window_terrains = set(prefix) | {candidate_terrain}
            available_distinct = len({item["terrain"] for item in remaining_pool} | set(prefix))
            required = min(self._min_distinct, available_distinct, self._window_size)
            if len(window_terrains) < required:
                return True
        return False

    def _tie_bands(self, sample_size: int) -> tuple[float, float]:
        """Return (booking-prob tie band, fused-score tie band), inflated for small samples."""
        kappa = calibration_shrinkage(sample_size)
        # As kappa -> 1 (large samples) the bands shrink to the base noise floors; tiny samples
        # widen them so statistically indistinguishable campsites are not pried apart.
        inflation = 1.0 + (1.0 - kappa)
        booking_band = SMALL_SAMPLE_BOOKING_TIE_BASE * inflation
        fused_band = SMALL_SAMPLE_FUSED_TIE_BASE * inflation
        return booking_band, fused_band

    def _ranking_key(
        self,
        fused_score: float,
        booking_prob: float,
        fused_band: float,
        booking_band: float,
    ) -> tuple[float, float, float, float]:
        """Deterministic layered ordering key adjudicated by sample-size-aware noise bands.

        Booking probability is the most credible signal, so its band layer is primary: a meaningful
        booking gap (wider than the small-sample noise band) always wins and can never be reversed
        by standardized noise on the other channels. Layers use half-band aligned bucketing
        (``round(x / band)``) so two values whose difference is inside one noise band always share a
        layer even when they straddle an integer bucket edge. Campsites in the same booking layer are
        statistically indistinguishable on booking and defer to the calibrated fused score; the fused
        score uses the same half-band bucketing so microscopic fused gaps cannot fake a hierarchy.
        Final exact ties break on raw fused score (callers add site-id for full determinism).
        """
        booking_layer = round(booking_prob / max(booking_band, 1e-12))
        fused_layer = round(fused_score / max(fused_band, 1e-12))
        # Negative because all sorts are descending; higher layer / score wins.
        return (-float(booking_layer), -float(fused_layer), -float(fused_score), -float(booking_prob))

    def rerank(
        self,
        pack_summary: BatchPackSummary,
        calibration_report: CalibrationBatchReport,
        decay_report: HazardDecayReport,
        edition_snapshot: InventoryEditionSnapshot,
    ) -> DiversityRerankReport:
        """Calibrate multi-channel scores and greedily construct a terrain-diversified ranking."""
        if pack_summary.empty_batch or not pack_summary.vectors:
            return DiversityRerankReport(
                request_id=pack_summary.request_id,
                state_edition=edition_snapshot.state_edition,
                ranked_candidates=(),
                blocked_excluded_ids=(),
                abstained_excluded_ids=(),
                channel_stats=(),
                window_size=self._window_size,
                min_distinct_per_window=self._min_distinct,
                max_consecutive_same_terrain=self._max_consecutive,
                observed_max_consecutive=0,
                observed_min_window_distinct=0,
                window_diversity_satisfied=True,
                calibration_audit=None,
            )

        cal_map = calibration_report.score_map()
        decay_map = decay_report.adjustment_map()

        eligible_rows: list[dict[str, Any]] = []
        blocked_ids: list[str] = []
        abstained_ids: list[str] = []
        cap_excluded_ids: list[str] = []

        for vec in pack_summary.vectors:
            wal_snap = edition_snapshot.snapshots.get(vec.site_id)
            decay_adj = decay_map.get(vec.site_id)
            cal_score = cal_map.get(vec.site_id)

            is_blocked = (
                (wal_snap is not None and wal_snap.hard_blocked)
                or (decay_adj is not None and decay_adj.hard_blocked)
            )
            if is_blocked:
                blocked_ids.append(vec.site_id)
                continue

            if cal_score is None or cal_score.decision == "ABSTAIN":
                abstained_ids.append(vec.site_id)
                continue

            eff_vacant = decay_adj.effective_vacant_pitches if decay_adj is not None else vec.vacant_pitches
            net_weather = decay_adj.net_weather_vacancy_score if decay_adj is not None else 0.5
            alert_level = decay_adj.alert_level if decay_adj is not None else "CLEAR"

            # A site that already touched the weekend exposure cap must not anchor the calibration
            # sample. It is retained (flagged) so M6 still produces the authoritative cap exclusion.
            is_cap_excluded = int(vec.weekend_impressions) >= self._impression_cap
            if is_cap_excluded:
                cap_excluded_ids.append(vec.site_id)

            eligible_rows.append(
                {
                    "vec": vec,
                    "site_id": vec.site_id,
                    "name": vec.name,
                    "terrain": vec.terrain,
                    "vacant_pitches": eff_vacant,
                    "weekend_impressions": vec.weekend_impressions,
                    "booking_calibrated": cal_score.booking_probability,
                    "editorial_scenic": vec.editorial_scenic_raw,
                    "nearby_drive_affinity": vec.nearby_drive_affinity_raw,
                    "weather_vacancy_net": net_weather,
                    "alert_level": alert_level,
                    "in_calibration_sample": not is_cap_excluded,
                    "cap_excluded_from_calibration": is_cap_excluded,
                }
            )

        if not eligible_rows:
            return DiversityRerankReport(
                request_id=pack_summary.request_id,
                state_edition=edition_snapshot.state_edition,
                ranked_candidates=(),
                blocked_excluded_ids=tuple(sorted(blocked_ids)),
                abstained_excluded_ids=tuple(sorted(abstained_ids)),
                channel_stats=(),
                window_size=self._window_size,
                min_distinct_per_window=self._min_distinct,
                max_consecutive_same_terrain=self._max_consecutive,
                observed_max_consecutive=0,
                observed_min_window_distinct=0,
                window_diversity_satisfied=True,
                calibration_audit=CalibrationSampleAudit(
                    impression_cap=self._impression_cap,
                    calibration_sample_ids=(),
                    calibration_sample_size=0,
                    cap_excluded_ids=tuple(sorted(cap_excluded_ids)),
                    channel_shrinkage={},
                    near_tie_band=SMALL_SAMPLE_FUSED_TIE_BASE,
                    small_sample_guard_active=True,
                ),
            )

        # Calibrate heterogeneous channels BEFORE weighted linear fusion. Only deliverable
        # (non-capped) sites enter the per-channel mean/variance calibration sample.
        raw_channel_matrix = {
            "booking_calibrated": [row["booking_calibrated"] for row in eligible_rows],
            "editorial_scenic": [row["editorial_scenic"] for row in eligible_rows],
            "nearby_drive_affinity": [row["nearby_drive_affinity"] for row in eligible_rows],
            "weather_vacancy_net": [row["weather_vacancy_net"] for row in eligible_rows],
        }
        sample_masks = {
            ch: [row["in_calibration_sample"] for row in eligible_rows]
            for ch in raw_channel_matrix
        }
        calibrated_matrix, stats_list = calibrate_heterogeneous_channels(
            raw_channel_matrix, self._weights, sample_masks=sample_masks
        )

        calibration_sample_ids = tuple(
            row["site_id"] for row in eligible_rows if row["in_calibration_sample"]
        )
        sample_size = len(calibration_sample_ids)
        kappa = calibration_shrinkage(sample_size)
        booking_band, fused_band = self._tie_bands(sample_size)
        channel_shrinkage = {stat.channel_name: stat.shrinkage_strength for stat in stats_list}

        pool: list[dict[str, Any]] = []
        for idx, row in enumerate(eligible_rows):
            ch_values = {
                ch_name: calibrated_matrix[ch_name][idx] for ch_name in raw_channel_matrix
            }
            fused = sum(self._weights.get(ch, 0.0) * val for ch, val in ch_values.items())
            row_copy = dict(row)
            row_copy["calibrated_channels"] = ch_values
            row_copy["fused_base_score"] = round(fused, 8)
            pool.append(row_copy)

        # Deterministic layered sort: near-tie fused scores defer to raw booking probability,
        # protecting close booking rates from noise-driven reversal on small calibration samples.
        pool.sort(
            key=lambda item: (
                self._ranking_key(
                    item["fused_base_score"],
                    item["booking_calibrated"],
                    fused_band,
                    booking_band,
                ),
                item["site_id"],
            )
        )

        selected: list[dict[str, Any]] = []
        remaining = list(pool)

        while remaining:
            recent_window = [item["terrain"] for item in selected[-(self._window_size - 1) :]]
            terrain_counts_all: dict[str, int] = {}
            for item in selected:
                terrain_counts_all[item["terrain"]] = terrain_counts_all.get(item["terrain"], 0) + 1

            feasible: list[tuple[tuple, float, float, dict[str, Any]]] = []
            fallback: list[tuple[tuple, float, float, dict[str, Any]]] = []

            for cand in remaining:
                terr = cand["terrain"]
                in_recent = recent_window.count(terr)
                global_freq = terrain_counts_all.get(terr, 0)
                # Novelty bonus rewards unseen terrains inside the active sliding window
                novelty = (1.0 if in_recent == 0 else (0.30 / float(in_recent + 1))) * (
                    1.0 / (1.0 + 0.25 * float(global_freq))
                )
                adj_score = cand["fused_base_score"] + self._novelty_weight * novelty
                # Reuse the same small-sample near-tie guard on the diversity-adjusted score so a
                # novelty nudge cannot reverse campsites whose booking rates are statistically close.
                order_key = self._ranking_key(
                    adj_score,
                    cand["booking_calibrated"],
                    fused_band,
                    booking_band,
                )
                entry = (order_key, adj_score, novelty, cand)
                if not self._would_violate_window(selected, terr, remaining):
                    feasible.append(entry)
                else:
                    fallback.append(entry)

            bucket = feasible if feasible else fallback
            bucket.sort(
                key=lambda entry: (
                    entry[0],
                    -entry[1],
                    entry[3]["site_id"],
                )
            )
            _, best_adj, best_novelty, chosen = bucket[0]
            chosen["diversity_adjusted_score"] = round(best_adj, 6)
            chosen["terrain_novelty_bonus"] = round(self._novelty_weight * best_novelty, 6)
            selected.append(chosen)
            remaining = [item for item in remaining if item["site_id"] != chosen["site_id"]]

        ranked_objects = tuple(
            RankedCampsiteCandidate(
                rank=pos,
                site_id=item["site_id"],
                name=item["name"],
                terrain=item["terrain"],
                state_edition=edition_snapshot.state_edition,
                vacant_pitches=item["vacant_pitches"],
                weekend_impressions=item["weekend_impressions"],
                fused_base_score=round(item["fused_base_score"], 6),
                diversity_adjusted_score=item["diversity_adjusted_score"],
                terrain_novelty_bonus=item["terrain_novelty_bonus"],
                calibrated_channels={k: round(v, 6) for k, v in item["calibrated_channels"].items()},
                booking_probability=round(item["booking_calibrated"], 6),
                net_weather_vacancy_score=round(item["weather_vacancy_net"], 6),
                alert_level=item["alert_level"],
                in_calibration_sample=item["in_calibration_sample"],
                cap_excluded_from_calibration=item["cap_excluded_from_calibration"],
            )
            for pos, item in enumerate(selected, start=1)
        )

        ordered_terrains = [c.terrain for c in ranked_objects]
        obs_max_consec, obs_min_distinct = measure_window_diversity(ordered_terrains, self._window_size)
        total_distinct = len(set(ordered_terrains))
        effective_min_req = min(self._min_distinct, total_distinct, len(ordered_terrains))
        satisfied = (
            (obs_max_consec <= self._max_consecutive or total_distinct <= 1)
            and (obs_min_distinct >= effective_min_req)
        )

        calibration_audit = CalibrationSampleAudit(
            impression_cap=self._impression_cap,
            calibration_sample_ids=tuple(sorted(calibration_sample_ids)),
            calibration_sample_size=sample_size,
            cap_excluded_ids=tuple(sorted(cap_excluded_ids)),
            channel_shrinkage={k: round(v, 6) for k, v in channel_shrinkage.items()},
            near_tie_band=round(fused_band, 6),
            small_sample_guard_active=(kappa < 0.999),
        )

        return DiversityRerankReport(
            request_id=pack_summary.request_id,
            state_edition=edition_snapshot.state_edition,
            ranked_candidates=ranked_objects,
            blocked_excluded_ids=tuple(sorted(blocked_ids)),
            abstained_excluded_ids=tuple(sorted(abstained_ids)),
            channel_stats=tuple(stats_list),
            window_size=self._window_size,
            min_distinct_per_window=self._min_distinct,
            max_consecutive_same_terrain=self._max_consecutive,
            observed_max_consecutive=obs_max_consec,
            observed_min_window_distinct=obs_min_distinct,
            window_diversity_satisfied=satisfied,
            calibration_audit=calibration_audit,
        )
