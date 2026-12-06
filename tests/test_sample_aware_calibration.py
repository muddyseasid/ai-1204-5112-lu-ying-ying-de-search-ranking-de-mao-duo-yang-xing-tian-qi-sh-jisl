"""Regression tests for sample-aware channel calibration.

Covers the operational rules:
  * impression-capped ("触顶") viral campsites never enter the M4 calibration sample,
  * small candidate batches shrink the standardization toward the neutral 0.5 instead of
    magnifying microscopic gaps into a 0/1 split,
  * close booking probabilities on small samples cannot be reversed by noisy other channels,
  * the calibration sample is reconciled with the final ranking by the M7 journal invariants,
  * repeated runs on identical input are byte-for-byte deterministic.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from camp_site_rank.campsite_attr_pack import CampsiteAttrPackService
from camp_site_rank.core.camp_wal_store import CampWalStore, load_policy_config
from camp_site_rank.pitch_vacancy_guard import PitchVacancyGuardService
from camp_site_rank.rain_hazard_decay import RainHazardDecayService
from camp_site_rank.terrain_diversity_opt import (
    TerrainDiversityOptService,
    calibration_shrinkage,
    calibrate_heterogeneous_channels,
)
from camp_site_rank.trip_score_calibrator import TripScoreCalibratorService
from camp_site_rank.weekend_exposure_cap import WeekendExposureCapService


class TestSampleAwareCalibration(unittest.TestCase):
    """Sample-size shrinkage, cap exclusion, and near-tie ordering guarantees."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="camp_sample_")
        self.policy = load_policy_config()
        self.store = CampWalStore(Path(self._tmp.name) / "state.db")
        self.packer = CampsiteAttrPackService(self.policy)
        self.guard = PitchVacancyGuardService(self.store, self.policy)
        self.calibrator = TripScoreCalibratorService(self.policy)
        self.decay = RainHazardDecayService(self.policy)
        self.diversity = TerrainDiversityOptService(self.policy)
        self.exposure = WeekendExposureCapService(self.policy)
        self.cap = int(self.policy["exposure_quota"]["weekend_site_impression_cap"])

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _site(self, site_id: str, terrain: str, editorial: float, drive: float,
              booking_rate: float, impressions: int = 300, vacant: int = 4) -> dict:
        return {
            "site_id": site_id,
            "name": f"营地-{site_id}",
            "terrain": terrain,
            "altitude_m": 880.0,
            "has_potable_water": True,
            "has_power_hookup": True,
            "total_pitches": 20,
            "vacant_pitches": vacant,
            "hours_to_checkin": 18.0,
            "historic_booking_rate": booking_rate,
            "review_score": 4.80,
            "review_count": 260,
            "weekend_impressions": impressions,
            "editorial_scenic_raw": editorial,
            "nearby_drive_affinity_raw": drive,
            "amenity_tags": ["power_hookup", "potable_water", "hot_shower"],
            "hourly_rain_mm": [0.0, 0.1, 0.0],
            "hourly_wind_mps": [2.5, 2.7, 2.3],
            "hazard_signals": [],
        }

    def _run_m4(self, candidates: list[dict]):
        pack = self.packer.pack_batch("req-sample-aware", candidates)
        snap = self.guard.sync_candidates(pack.vectors)
        cal = self.calibrator.score_and_calibrate(pack)
        dec = self.decay.compute_decay_adjustments(pack, snap)
        rep = self.diversity.optimize_terrain_ranking(pack, cal, dec, snap)
        return pack, snap, cal, dec, rep

    # --- shrinkage math -------------------------------------------------
    def test_shrinkage_strength_monotonic_and_below_one_for_tiny_samples(self) -> None:
        """n=3..4 must be strongly damped; strength rises monotonically toward (never reaching) 1."""
        strengths = [calibration_shrinkage(n) for n in (1, 2, 3, 4, 6, 12, 60)]
        self.assertEqual(strengths, sorted(strengths))
        self.assertLess(calibration_shrinkage(3), 0.5)
        self.assertLess(calibration_shrinkage(4), 0.6)
        self.assertAlmostEqual(calibration_shrinkage(3), 3.0 / (3.0 + 6.0), places=9)
        self.assertLess(calibration_shrinkage(60), 1.0)

    def test_small_sample_standardization_does_not_saturate_to_poles(self) -> None:
        """A microscopic raw gap across 4 candidates must not be blown out to near 0/1 sigmoids."""
        weights = {"c": 1.0}
        values = {"c": [0.50, 0.51, 0.52, 0.53]}
        calibrated, stats = calibrate_heterogeneous_channels(values, weights)
        spread = max(calibrated["c"]) - min(calibrated["c"])
        # Without shrinkage the same z-scores would spread ~0.586; the damped spread stays compact.
        self.assertLess(spread, 0.35)
        self.assertEqual(stats[0].sample_size, 4)
        self.assertAlmostEqual(stats[0].shrinkage_strength, calibration_shrinkage(4), places=6)
        # Every standardized value remains in the neutral mid-band rather than at the sigmoid poles.
        for value in calibrated["c"]:
            self.assertGreater(value, 0.25)
            self.assertLess(value, 0.75)

    def test_constant_channel_still_collapses_to_neutral(self) -> None:
        """A zero-variance calibration channel keeps the deterministic neutral 0.5 guard."""
        calibrated, stats = calibrate_heterogeneous_channels(
            {"c": [80.0, 80.0, 80.0]}, {"c": 1.0}
        )
        self.assertEqual(calibrated["c"], [0.5, 0.5, 0.5])
        self.assertTrue(stats[0].neutralized)

    # --- capped-site exclusion ------------------------------------------
    def test_capped_viral_site_excluded_from_calibration_sample(self) -> None:
        """A 触顶 campsite must not anchor channel mean/variance and is flagged on the audit."""
        candidates = [
            self._site("viral", "lakeside", 99.0, 10.0, 0.95, impressions=self.cap + 250),
            self._site("ok-1", "valley", 80.0, 5.0, 0.70),
            self._site("ok-2", "grassland", 76.0, 4.0, 0.65),
            self._site("ok-3", "woodland", 72.0, 3.0, 0.60),
        ]
        _, _, _, _, rep = self._run_m4(candidates)
        audit = rep.calibration_audit
        self.assertIsNotNone(audit)
        self.assertEqual(audit.calibration_sample_size, 3)
        self.assertNotIn("viral", audit.calibration_sample_ids)
        self.assertIn("viral", audit.cap_excluded_ids)
        for stat in rep.channel_stats:
            self.assertEqual(stat.sample_size, 3)

        ranked = {c.site_id: c for c in rep.ranked_candidates}
        self.assertTrue(ranked["viral"].cap_excluded_from_calibration)
        self.assertFalse(ranked["viral"].in_calibration_sample)
        for normal_id in ("ok-1", "ok-2", "ok-3"):
            self.assertTrue(ranked[normal_id].in_calibration_sample)

        # M6 still authoritatively drops the capped site, and the reconciliation trail matches.
        plan = self.exposure.allocate_weekend_slots(rep, self.guard.get_edition_snapshot(), target_slots=3)
        self.assertIn("viral", plan.exposure_capped_ids)
        self.assertEqual(list(plan.cap_excluded_calibration_ids), ["viral"])
        self.assertNotIn("viral", plan.calibration_sample_ids)

    def test_capped_outlier_does_not_flatten_deliverable_campsites(self) -> None:
        """Excluding the capped outlier keeps normal campsites' calibrated spread informative."""
        weights = {"c": 1.0}
        raw = {"c": [0.50, 0.52, 0.54, 99.9]}
        masks = {"c": [True, True, True, False]}
        calibrated, stats = calibrate_heterogeneous_channels(raw, weights, sample_masks=masks)
        # Statistics are computed over the three normal rows only.
        self.assertEqual(stats[0].sample_size, 3)
        self.assertLess(stats[0].raw_max, 1.0)
        # Normal rows keep a usable ordered spread around neutral instead of collapsing together.
        normal = calibrated["c"][:3]
        self.assertEqual(normal, sorted(normal))
        self.assertGreater(normal[-1] - normal[0], 0.1)
        # The capped row is transformed with the deliverable stats but did not influence them.
        self.assertEqual(calibrated["c"][3], 1.0)

    # --- near-tie booking-rate protection -------------------------------
    def test_close_booking_rates_not_reversed_by_noisy_channels(self) -> None:
        """Two same-terrain campsites with near-identical booking rates keep a stable, non-polarized order."""
        candidates = [
            # A and B booking rates differ by ~0.5%, but editorial/drive noise strongly favors A.
            self._site("tie-A", "valley", 99.0, 10.0, 0.800),
            self._site("tie-B", "valley", 60.0, 0.0, 0.795),
            # A clearly lower-booking valley site anchors a distinct booking layer below the near-tie pair.
            self._site("lower-valley", "valley", 70.0, 3.0, 0.55),
            self._site("other-terrain", "woodland", 72.0, 4.0, 0.70),
        ]
        _, _, cal, _, rep = self._run_m4(candidates)
        probs = {s.site_id: s.booking_probability for s in cal.scores}
        # Confirm the two are genuinely inside one small-sample booking noise band.
        band = rep.calibration_audit.near_tie_band
        self.assertLess(abs(probs["tie-A"] - probs["tie-B"]), band)

        order = [c.site_id for c in rep.ranked_candidates]
        # Both near-tie valley sites must outrank the clearly lower-booking valley site; noise on the
        # other channels cannot pry the statistically indistinguishable pair apart across that gap.
        self.assertLess(order.index("tie-A"), order.index("lower-valley"))
        self.assertLess(order.index("tie-B"), order.index("lower-valley"))
        # The near-tie pair shares one booking noise band, so their fused scores stay inside a compact,
        # non-polarized range instead of being forced toward opposite sigmoid poles.
        ranked = {c.site_id: c for c in rep.ranked_candidates}
        self.assertLess(
            abs(ranked["tie-A"].fused_base_score - ranked["tie-B"].fused_base_score),
            0.25,
        )

    def test_clear_booking_gap_is_never_reversed(self) -> None:
        """A booking gap wider than the noise band always dominates noisy editorial advantage."""
        candidates = [
            self._site("strong-book-weak-editorial", "valley", 55.0, -2.0, 0.90),
            self._site("weak-book-strong-editorial", "lakeside", 99.0, 10.0, 0.50),
            self._site("mid", "grassland", 75.0, 4.0, 0.70),
        ]
        _, _, _, _, rep = self._run_m4(candidates)
        order = [c.site_id for c in rep.ranked_candidates]
        self.assertEqual(order[0], "strong-book-weak-editorial")
        self.assertEqual(order[-1], "weak-book-strong-editorial")

    # --- determinism ----------------------------------------------------
    def test_identical_input_reranks_identically(self) -> None:
        """Re-running the same small batch produces the exact same ordering and calibrated channels."""
        candidates = [
            self._site("a", "valley", 88.0, 6.0, 0.82),
            self._site("b", "valley", 87.0, 5.8, 0.81),
            self._site("c", "lakeside", 80.0, 5.0, 0.70),
            self._site("d", "woodland", 70.0, 3.0, 0.60),
        ]
        _, _, _, _, rep1 = self._run_m4(candidates)
        _, _, _, _, rep2 = self._run_m4(candidates)
        ids1 = [c.site_id for c in rep1.ranked_candidates]
        ids2 = [c.site_id for c in rep2.ranked_candidates]
        self.assertEqual(ids1, ids2)
        ch1 = [c.calibrated_channels for c in rep1.ranked_candidates]
        ch2 = [c.calibrated_channels for c in rep2.ranked_candidates]
        self.assertEqual(ch1, ch2)


if __name__ == "__main__":
    unittest.main()
