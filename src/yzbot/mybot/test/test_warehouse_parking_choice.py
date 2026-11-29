"""Choose the nearest of each warehouse's two parking points."""
import ast
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

import yaml


BOT = Path(__file__).resolve().parents[1]
SCRIPT = BOT / 'scripts' / 'fixed_joint_pick_place.py'
PROFILES = (
    BOT / 'config' / 'fixed_joint_pick_place.yaml',
    BOT / 'config' / 'profiles' / 'executor_fast.yaml',
)

tree = ast.parse(SCRIPT.read_text(encoding='utf-8'))
executor = next(
    node for node in tree.body
    if isinstance(node, ast.ClassDef) and node.name == 'FixedJointPickPlace'
)
methods = [
    node for node in executor.body
    if isinstance(node, ast.FunctionDef)
    and node.name in {
        '_warehouse_goal',
        '_warehouse_parking_points',
        '_select_warehouse_parking_point',
        '_double_list',
    }
]
fragment = ast.Module(
    body=[ast.ClassDef(
        name='ParkingSubject',
        bases=[],
        keywords=[],
        body=methods,
        decorator_list=[],
    )],
    type_ignores=[],
)
namespace = {'math': math, 'float': float}
exec(compile(ast.fix_missing_locations(fragment), str(SCRIPT), 'exec'), namespace)
ParkingSubject = namespace['ParkingSubject']


class WarehouseParkingChoiceTests(unittest.TestCase):
    def node(self, route_lengths):
        values = {
            'warehouse': 'A',
            'warehouse_a_pose': [7.244, -2.483, -3.141593],
            'warehouse_a_parking_pose_2': [6.528, -2.483, 0.0],
            'zone_slot_offsets': [0.0, 0.0, 0.0, 0.12],
        }
        node = ParkingSubject()
        node._zone_deliveries = {}
        node._route_lengths = route_lengths
        node._planned_route_length = lambda point, waypoints=(): (
            node._route_lengths[tuple(point[:2])]
        )
        node.has_parameter = lambda name: name in values
        node.get_parameter = lambda name: SimpleNamespace(value=values[name])
        node.get_logger = lambda: SimpleNamespace(
            info=lambda *args, **kwargs: None,
            error=lambda *args, **kwargs: None,
        )
        return node

    def test_selection_uses_planned_route_length_not_straight_distance(self):
        node = self.node({
            (7.244, -2.483): 12.0,
            (6.528, -2.483): 4.0,
        })
        self.assertTrue(node._select_warehouse_parking_point('A'))
        self.assertEqual(node._warehouse_goal()[1][:2], [6.528, -2.483])

    def test_choice_and_placement_offset_are_locked_for_the_delivery(self):
        node = self.node({
            (7.244, -2.483): 4.0,
            (6.528, -2.483): 2.0,
        })
        node._zone_deliveries = {'A': 1}
        self.assertTrue(node._select_warehouse_parking_point('A'))
        first = node._warehouse_goal()[1]
        node._route_lengths = {
            (7.244, -2.483): 1.0,
            (6.528, -2.483): 9.0,
        }
        second = node._warehouse_goal()[1]
        self.assertEqual(first, second)
        self.assertEqual(second[:2], [6.528, -2.363])

    def test_one_unreachable_parking_point_falls_back_to_the_reachable_one(self):
        node = self.node({
            (7.244, -2.483): None,
            (6.528, -2.483): 7.0,
        })
        self.assertTrue(node._select_warehouse_parking_point('A'))
        self.assertEqual(node._warehouse_goal()[1][:2], [6.528, -2.483])

    def test_two_unreachable_parking_points_fail_closed(self):
        node = self.node({
            (7.244, -2.483): None,
            (6.528, -2.483): None,
        })
        self.assertFalse(node._select_warehouse_parking_point('A'))

    def test_both_loaded_configs_define_two_parking_points(self):
        for path in PROFILES:
            params = yaml.safe_load(path.read_text(encoding='utf-8'))[
                'fixed_joint_pick_place']['ros__parameters']
            for zone in 'ABC':
                first = params[f'warehouse_{zone.lower()}_pose']
                second = params[f'warehouse_{zone.lower()}_parking_pose_2']
                self.assertEqual(len(first), 3, path)
                self.assertEqual(len(second), 3, path)
                self.assertTrue(
                    0.70 <= math.dist(first[:2], second[:2]) <= 0.72,
                    f'{path}: warehouse {zone} parking points are not paired',
                )

    def test_the_delivery_reselects_after_pickup(self):
        source = SCRIPT.read_text(encoding='utf-8')
        start = source.index('def _navigate_to_warehouse')
        end = source.index('def _detour_waypoints', start)
        body = source[start:end]
        self.assertLess(
            body.index('self._warehouse_parking_choice = None'),
            body.index('self._select_warehouse_parking_point('),
        )
        self.assertLess(
            body.index('self._select_warehouse_parking_point('),
            body.index('warehouse, values = self._warehouse_goal()'),
        )
        self.assertNotIn('primary', body.lower())
        self.assertNotIn('alternate', body.lower())


if __name__ == '__main__':
    unittest.main()
