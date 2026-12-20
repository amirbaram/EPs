"""Regression tests for manual industry overrides in labels.py."""
from __future__ import annotations

import unittest

import labels


class TestIndustryOverrides(unittest.TestCase):
    def test_sn_in_household_and_personal_products(self):
        labels.load()
        self.assertEqual(labels.sector("SN"), "Household & Personal Products")
        self.assertIn("SN", labels.tickers_in_sector("Household & Personal Products"))
        self.assertNotIn("SN", labels.tickers_in_sector("Furnishings, Fixtures & Appliances"))


if __name__ == "__main__":
    unittest.main()
