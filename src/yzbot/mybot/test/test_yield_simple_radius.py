"""Front-stop/side-pass sectors, including multiple movers and shared edges."""
import math
import pathlib
import sys
import unittest

SCRIPTS = pathlib.Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
import obstacle_yield


def observation(angle, distance=1.0, *, scan_age=0.0):
    angle = math.radians(angle)
    return obstacle_yield.YieldObservation(
        box_x=distance * math.cos(angle), box_y=distance * math.sin(angle),
        box_vx=0.0, box_vy=0.0, box_world_speed_mps=0.0,
        scan_age_sec=scan_age,
    )


def point(angle, distance=1.0):
    obs = observation(angle, distance)
    return obs.box_x, obs.box_y


class SectorTests(unittest.TestCase):
    def setUp(self):
        self.cfg = obstacle_yield.YieldConfig(
            simple_radius_m=1.6, simple_radius_fov_deg=60.0,
            simple_side_angle_deg=120.0)

    def test_front_stops_at_every_distance_including_below_one_metre(self):
        for angle in (-30, -29.999, 0, 29.999, 30):
            for distance in (0.1, 0.99, 1.0, 1.01, 1.6):
                with self.subTest(angle=angle, distance=distance):
                    decision = obstacle_yield.decide(observation(angle, distance), self.cfg)
                    self.assertTrue(decision.holds)
                    self.assertEqual(decision.reason, obstacle_yield.REASON_WAIT)

    def test_both_side_sectors_permit_cruise_even_inside_one_metre(self):
        for angle in (-120, -90, -30.001, 30.001, 90, 120):
            for distance in (0.2, 0.99, 1.0, 1.6):
                with self.subTest(angle=angle, distance=distance):
                    decision = obstacle_yield.decide(observation(angle, distance), self.cfg)
                    self.assertEqual(decision.action, obstacle_yield.ACTION_GO)
                    self.assertEqual(decision.reason, obstacle_yield.REASON_SIDE_PASS)

    def test_beyond_side_sectors_is_clear(self):
        for angle in (-180, -120.001, 120.001, 180):
            with self.subTest(angle=angle):
                decision = obstacle_yield.decide(observation(angle, 0.2), self.cfg)
                self.assertEqual(decision.action, obstacle_yield.ACTION_GO)
                self.assertEqual(decision.reason, obstacle_yield.REASON_CLEAR)

    def test_outside_radius_is_clear_in_every_sector(self):
        for angle in (-120, -30, 0, 30, 120):
            with self.subTest(angle=angle):
                decision = obstacle_yield.decide(observation(angle, 1.6001), self.cfg)
                self.assertEqual(decision.reason, obstacle_yield.REASON_CLEAR)
                self.assertFalse(decision.holds)

    def test_front_obstacle_wins_over_nearer_side_obstacles(self):
        front = point(0, 1.5)
        side = point(90, 0.2)
        for points in ([side, front], [front, side]):
            with self.subTest(points=points):
                self.assertEqual(obstacle_yield.sector_box(points, self.cfg), front)

    def test_footprint_crossing_stop_edge_still_stops(self):
        footprint = [point(29.9), point(30.1), point(31)]
        selected = obstacle_yield.sector_box(footprint, self.cfg)
        self.assertEqual(selected, footprint[0])
        self.assertEqual(obstacle_yield.simple_sector(*selected, self.cfg), 'front')

    def test_side_selection_includes_points_behind_front_half(self):
        selected = obstacle_yield.sector_box([point(110)], self.cfg)
        self.assertIsNotNone(selected)
        self.assertEqual(obstacle_yield.simple_sector(*selected, self.cfg), 'side')

    def test_empty_invalid_and_out_of_range_points_do_not_create_an_obstacle(self):
        for points in ([], [(math.nan, 0)], [(0, math.inf)],
                       [point(0, 2)], [point(150)]):
            with self.subTest(points=points):
                self.assertIsNone(obstacle_yield.sector_box(points, self.cfg))

    def test_full_circle_stop_remains_an_explicit_option(self):
        cfg = self.cfg.with_overrides(simple_radius_front_only=False)
        self.assertTrue(obstacle_yield.decide(observation(170), cfg).holds)

    def test_disabled_policy_and_stale_scan_do_not_create_new_stops(self):
        disabled = self.cfg.with_overrides(enabled=False)
        self.assertFalse(obstacle_yield.decide(observation(0), disabled).holds)
        self.assertFalse(obstacle_yield.decide(
            observation(0, scan_age=self.cfg.track_timeout_sec + 1), self.cfg).holds)

    def test_zero_radius_still_uses_reference_policy(self):
        cfg = self.cfg.with_overrides(simple_radius_m=0.0)
        decision = obstacle_yield.decide(observation(0), cfg)
        self.assertNotIn('sector', decision.detail)


if __name__ == '__main__':
    unittest.main()
