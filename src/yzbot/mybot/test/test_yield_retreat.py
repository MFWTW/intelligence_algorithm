"""Offline tests for close-mover estimation, perpendicular plans and command ownership."""
import ast
import math
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
import obstacle_yield
import yield_retreat as retreat


def square(x, y):
    return [(x+dx, y+dy) for dx in (-0.1, -0.05, 0, 0.05, 0.1)
            for dy in (-0.1, -0.05, 0, 0.05, 0.1)]


class MotionTests(unittest.TestCase):
    def test_clusters_boxes_and_rejects_speckle(self):
        groups = retreat.footprint_clusters(square(1, 0)+square(2, 1)+[(4, 4)])
        self.assertEqual(sorted(map(len, groups)), [25, 25])

    def test_three_frames_fit_velocity_and_ignore_duplicate_ticks(self):
        tracker = retreat.MotionTracker()
        for t in (0.0, 0.1):
            tracker.update(square(0.4, 0.2*t), (0, 0, 0), t)
        for _ in range(5):
            tracker.update(square(0.4, 0.02), (0, 0, 0), 0.1)
        self.assertIsNone(tracker.motion_at((0.4, 0), 0.1))
        tracker.update(square(0.4, 0.04), (0, 0, 0), 0.2)
        motion = tracker.motion_at((0.3, 0.04), 0.2)
        self.assertIsNotNone(motion)
        self.assertAlmostEqual(motion.vx, 0)
        self.assertAlmostEqual(motion.vy, 0.2)
        self.assertIsNone(tracker.by_id(motion.identity, 1.0))

    def test_ego_translation_and_rotation_do_not_become_mover_velocity(self):
        tracker = retreat.MotionTracker()
        for t in (0.0, 0.1, 0.2, 0.3):
            pose = (0.3*t, -0.1*t, 0.5*t)
            c, s = math.cos(pose[2]), math.sin(pose[2])
            local = [(c*(x-pose[0])+s*(y-pose[1]),
                      -s*(x-pose[0])+c*(y-pose[1])) for x, y in square(1, 0.2*t)]
            tracker.update(local, pose, t)
        motion = tracker.motion_at((1, 0.06), 0.3)
        self.assertAlmostEqual(motion.vx, 0, places=6)
        self.assertAlmostEqual(motion.vy, 0.2, places=6)

    def test_static_mover_and_sensor_loss_do_not_supply_a_direction(self):
        tracker = retreat.MotionTracker()
        for t in (0.0, 0.1, 0.2):
            tracker.update(square(0.4, 0), (0, 0, 0), t)
        self.assertIsNone(tracker.motion_at((0.3, 0), 0.2))
        tracker.update(square(0.4, 0.1), (0, 0, 0), 1.0)
        self.assertIsNone(tracker.motion_at((0.3, 0.1), 1.0))

    def test_nearest_unconfirmed_track_does_not_borrow_another_box_velocity(self):
        tracker = retreat.MotionTracker()
        for t in (0.0, 0.1, 0.2):
            tracker.update(square(1, 0.2*t), (0, 0, 0), t)
        tracker.update(square(1, 0.06)+square(0.5, 0), (0, 0, 0), 0.3)
        self.assertIsNone(tracker.motion_at((0.5, 0), 0.3))


class PlanTests(unittest.TestCase):
    def motion(self, vx=0, vy=0.2):
        return retreat.Motion(1, 0.4, 0, vx, vy, 10)

    def test_both_candidates_are_exactly_perpendicular_and_reverse_aligned(self):
        motion = self.motion(0.12, 0.16)
        for plan in retreat.candidates((0, 0, 0), motion):
            self.assertAlmostEqual(plan.ux*motion.vx+plan.uy*motion.vy, 0)
            self.assertAlmostEqual(math.hypot(plan.ux, plan.uy)*plan.distance, 0.4)
            self.assertAlmostEqual(math.cos(plan.heading), -plan.ux)
            self.assertAlmostEqual(math.sin(plan.heading), -plan.uy)

    def test_crossing_box_can_be_escaped_by_reversing_without_a_turn(self):
        plan = retreat.candidates((0, 0, 0), self.motion())[0]
        self.assertAlmostEqual(plan.ux, -1)
        self.assertAlmostEqual(plan.heading, 0)
        self.assertTrue(retreat.dynamic_clear(retreat.samples((0, 0, 0), plan),
                                             square(0.4, 0), self.motion()))

    def test_head_on_box_can_make_both_turns_infeasible(self):
        motion = self.motion(-0.2, 0)
        for plan in retreat.candidates((0, 0, 0), motion):
            self.assertFalse(retreat.dynamic_clear(retreat.samples((0, 0, 0), plan),
                                                  square(0.4, 0), motion))

    def test_unknown_second_mover_blocks_a_candidate(self):
        plan = retreat.candidates((0, 0, 0), self.motion())[0]
        self.assertFalse(retreat.dynamic_clear(retreat.samples((0, 0, 0), plan),
                                              square(0.4, 0)+square(-0.5, 0), self.motion()))

    def test_stationary_or_nonfinite_velocity_has_no_candidate(self):
        self.assertEqual(retreat.candidates((0, 0, 0), self.motion(0, 0)), [])
        self.assertEqual(retreat.candidates((0, 0, 0), self.motion(math.nan, 0)), [])


tree = ast.parse((SCRIPTS/'fixed_joint_pick_place.py').read_text())
cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'FixedJointPickPlace')
methods = [n for n in cls.body if isinstance(n, ast.FunctionDef)
           and n.name in {'_try_close_retreat', '_close_retreat_clear', '_hold_until_clear',
                          '_grid_sweep_clear'}]


class Twist:
    def __init__(self):
        self.linear = SimpleNamespace(x=0.0)
        self.angular = SimpleNamespace(z=0.0)


clock = SimpleNamespace(value=10.0)
fake_time = SimpleNamespace(monotonic=lambda: clock.value)
ros = SimpleNamespace(ok=lambda: True, spin_once=lambda *a, **k: None)
namespace = {'math': math, 'time': fake_time, 'rclpy': ros, 'Twist': Twist,
             'obstacle_yield': obstacle_yield, 'yield_retreat': retreat}
fragment = ast.Module(body=[ast.ClassDef(name='Node', bases=[], keywords=[],
    body=methods, decorator_list=[])], type_ignores=[])
exec(compile(ast.fix_missing_locations(fragment), '<retreat production>', 'exec'), namespace)
Node = namespace['Node']


class ExecutionTests(unittest.TestCase):
    def node(self, point=(0.29, 0.0)):
        clock.value = 10.0
        node = Node()
        node._yield_pause_active = True
        node._yield_config = obstacle_yield.YieldConfig(simple_radius_m=1.6)
        node._close_retreat_used = set()
        node.pose = (0.0, 0.0, 0.0)
        node._odom = SimpleNamespace(twist=SimpleNamespace(twist=Twist()))
        node._close_retreat_cloud = lambda: (
            (clock.value, SimpleNamespace(sec=10, nanosec=0), [point]), (0, 0, 0), clock.value)
        motion = retreat.Motion(1, 0.4, 0, 0, 0.2, clock.value)
        node._close_retreat_tracker = SimpleNamespace(
            motion_at=lambda *a: motion, by_id=lambda *a: motion)
        node._clock_seconds = lambda: clock.value
        node._recovery_pose = lambda frame: node.pose
        params = {'yield_close_retreat_trigger_m': 0.3,
                  'yield_close_retreat_distance_m': 0.4,
                  'yield_close_retreat_speed_mps': 0.12,
                  'yield_close_retreat_timeout_sec': 8.0}
        node.get_parameter = lambda name: SimpleNamespace(value=params[name])
        node._close_retreat_clear = Mock(return_value=True)
        node.commands = []
        def publish(cmd):
            node.commands.append(cmd)
            x, y, yaw = node.pose
            node.pose = (x+cmd.linear.x*.05*math.cos(yaw),
                         y+cmd.linear.x*.05*math.sin(yaw), yaw+cmd.angular.z*.05)
        node._fine_cmd_pub = SimpleNamespace(publish=publish)
        node._stop_base = Mock()
        node.get_logger = lambda: SimpleNamespace(warning=lambda *a, **kw: None, info=lambda *a: None)
        return node

    def test_front_trigger_is_inclusive_at_thirty_degrees_and_point_three_metres(self):
        for angle, distance, triggers in [(0, .3, True), (30, .3, True), (-30, .3, True),
                                          (30.01, .3, False), (0, .3001, False)]:
            with self.subTest(angle=angle, distance=distance):
                a = math.radians(angle)
                node = self.node((distance*math.cos(a), distance*math.sin(a)))
                node._close_retreat_clear.return_value = False
                node._try_close_retreat('test', 30)
                self.assertEqual(bool(node._close_retreat_used), triggers)
                self.assertFalse(node.commands)

    def test_measured_reverse_reaches_point_four_and_stops_once_per_box(self):
        node = self.node()
        def spin(*args, **kwargs):
            clock.value += .05
        with patch.object(ros, 'spin_once', side_effect=spin):
            self.assertTrue(node._try_close_retreat('test', 30))
        self.assertGreaterEqual(-node.pose[0], .395)
        self.assertLessEqual(-node.pose[0], .41)
        self.assertTrue(all(cmd.linear.x < 0 for cmd in node.commands))
        node._stop_base.assert_called_once()
        count = len(node.commands)
        self.assertFalse(node._try_close_retreat('test', 30))
        self.assertEqual(len(node.commands), count)

    def test_active_goal_fault_or_moving_base_cannot_start_manual_retreat(self):
        for attr, value in [('_yield_pause_active', False), ('_retain_nav_goal_on_yield', True),
                            ('_cancel_requested', True), ('_navigation_control_fault', True),
                            ('_geometry_fault', True)]:
            with self.subTest(attr=attr):
                node = self.node()
                setattr(node, attr, value)
                self.assertFalse(node._try_close_retreat('test', 30))
                self.assertFalse(node.commands)
        node = self.node()
        node._odom.twist.twist.linear.x = .1
        self.assertFalse(node._try_close_retreat('test', 30))

    def test_verified_turn_finishes_before_reverse_and_reaches_perpendicular_target(self):
        node = self.node()
        motion = retreat.Motion(1, .4, 0, -.2, 0, 10)
        node._close_retreat_tracker.motion_at = lambda *a: motion
        node._close_retreat_tracker.by_id = lambda *a: motion
        with patch.object(ros, 'spin_once', side_effect=lambda *a, **kw:
                          setattr(clock, 'value', clock.value+.05)):
            self.assertTrue(node._try_close_retreat('test', 30))
        first_reverse = next(i for i, cmd in enumerate(node.commands) if cmd.linear.x < 0)
        self.assertTrue(all(cmd.linear.x == 0 for cmd in node.commands[:first_reverse]))
        self.assertTrue(any(cmd.angular.z != 0 for cmd in node.commands[:first_reverse]))
        self.assertGreaterEqual(abs(node.pose[1]), .395)
        self.assertLess(abs(node.pose[0]), .04)
        node._stop_base.assert_called_once()

    def test_lost_velocity_or_new_obstacle_stops_a_running_retreat(self):
        for loss in ('velocity', 'path', 'cancel'):
            with self.subTest(loss=loss):
                node = self.node()
                def spin(*args, **kwargs):
                    clock.value += .05
                    if loss == 'velocity':
                        node._close_retreat_tracker.by_id = lambda *a: None
                    elif loss == 'path':
                        node._close_retreat_clear.return_value = False
                    else:
                        node._cancel_requested = True
                with patch.object(ros, 'spin_once', side_effect=spin):
                    self.assertTrue(node._try_close_retreat('test', 30))
                self.assertLess(-node.pose[0], .4)
                node._stop_base.assert_called_once()


class ClearanceTests(unittest.TestCase):
    def node(self):
        node = Node()
        info = SimpleNamespace(resolution=.05, width=80, height=80,
                               origin=SimpleNamespace(position=SimpleNamespace(x=-2., y=-2.)))
        node.grids = {side: SimpleNamespace(info=info, data=[0]*6400,
                                           header=SimpleNamespace(frame_id='odom'))
                      for side in ('global', 'local')}
        cloud = square(.4, 0)
        node._close_retreat_cloud = lambda: ((10., None, cloud), (0, 0, 0), 10.)
        node._clock_seconds = lambda: 10.
        node._recovery_envelope_radius = lambda: .43
        node._fresh_recovery_grid = lambda side: node.grids[side]
        node._recovery_pose = lambda frame: (0, 0, 0)
        node._yield_scan_points = lambda yaw: (0., [])
        return node

    def mark(self, node, side, x, y, value=100):
        grid = node.grids[side]
        index = math.floor((y+2)/.05)*80+math.floor((x+2)/.05)
        grid.data[index] = value
        return index

    def check(self, node):
        motion = retreat.Motion(1, .4, 0, 0, .2, 10)
        plan = retreat.candidates((0, 0, 0), motion)[0]
        return node._close_retreat_clear((0, 0, 0), plan, motion, .12)

    def test_mover_cells_are_predicted_without_mutating_the_live_map(self):
        node = self.node()
        index = self.mark(node, 'local', .3, 0)
        self.assertTrue(self.check(node))
        self.assertEqual(node.grids['local'].data[index], 100)

    def test_static_or_unknown_cells_in_either_map_block_the_whole_path(self):
        for side in ('global', 'local'):
            for value in (100, -1):
                with self.subTest(side=side, value=value):
                    node = self.node()
                    self.mark(node, side, -.5, 0, value)
                    self.assertFalse(self.check(node))

    def test_fresh_scan_obstacle_or_missing_sensor_data_blocks_the_retreat(self):
        node = self.node()
        node._yield_scan_points = lambda yaw: (0., [(-.5, 0, .5)])
        self.assertFalse(self.check(node))
        node._yield_scan_points = lambda yaw: (.5, [])
        self.assertFalse(self.check(node))
        node._yield_scan_points = lambda yaw: (0., [])
        node._close_retreat_cloud = lambda: None
        self.assertFalse(self.check(node))


if __name__ == '__main__':
    unittest.main()
