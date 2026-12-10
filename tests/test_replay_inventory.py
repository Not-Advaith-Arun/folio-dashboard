import unittest

from research.replay_inventory import validate_flat_inventory


class ReplayInventoryTests(unittest.TestCase):
    def test_partial_sale_to_flat_inventory(self):
        orders = [
            {"date": "2026-01-02", "symbol": "A.NS", "side": "buy", "units": 6},
            {"date": "2026-01-05", "symbol": "A.NS", "side": "sell", "units": 2},
            {"date": "2026-01-06", "symbol": "A.NS", "side": "sell", "units": 4},
        ]
        lots = {"A.NS": 2}
        validate_flat_inventory(orders, lots, quantity_actions_absent=True)
        with self.assertRaisesRegex(ValueError, "Oversell"):
            validate_flat_inventory(orders[1:], lots, quantity_actions_absent=True)
        with self.assertRaisesRegex(ValueError, "open inventory"):
            validate_flat_inventory(orders[:-1], lots, quantity_actions_absent=True)
        with self.assertRaisesRegex(ValueError, "chronological"):
            validate_flat_inventory([orders[0], orders[2], orders[1]], lots, quantity_actions_absent=True)
        with self.assertRaisesRegex(ValueError, "whole lots"):
            validate_flat_inventory([dict(orders[0], units=5)], lots, quantity_actions_absent=True)
        with self.assertRaisesRegex(ValueError, "quantity-changing"):
            validate_flat_inventory(orders, lots, quantity_actions_absent=False)
