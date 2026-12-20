"""Unit tests voor bitvavo_fees.py (Bitvavo fee tiers & Post-Only helpers)."""
import unittest
import bitvavo_fees as bf


class TestBitvavoFees(unittest.TestCase):
    def test_category_a_eur_default_tier(self):
        fb = bf.compute_roundtrip_friction("BTC-EUR", volume_30d_eur=0.0, entry_role="taker", exit_role="taker", est_spread_slippage_pct=0.10)
        self.assertEqual(fb.category, "A")
        self.assertAlmostEqual(fb.entry_fee_pct, 0.25)
        self.assertAlmostEqual(fb.exit_fee_pct, 0.25)
        self.assertAlmostEqual(fb.total_roundtrip_pct, 0.60)
        self.assertTrue(fb.counts_toward_30d_volume)

    def test_category_a_maker_advantage(self):
        fb = bf.compute_roundtrip_friction("ETH-EUR", volume_30d_eur=0.0, entry_role="maker", exit_role="maker", est_spread_slippage_pct=0.05)
        self.assertAlmostEqual(fb.total_roundtrip_pct, 0.35)
        self.assertAlmostEqual(fb.maker_advantage_pct, 0.20)

    def test_category_b_usdc_and_stablecoin_rules(self):
        fb = bf.compute_roundtrip_friction("BTC-USDC", volume_30d_eur=0.0, entry_role="maker", exit_role="taker", est_spread_slippage_pct=0.05)
        self.assertEqual(fb.category, "B")
        self.assertAlmostEqual(fb.total_roundtrip_pct, 0.15)
        self.assertFalse(bf.counts_toward_volume_tier("USDC-EUR"))
        self.assertEqual(bf.classify_market("EURC-EUR"), "D")

    def test_margin_cost_and_guard(self):
        fb = bf.compute_roundtrip_friction("SOL-EUR", volume_30d_eur=0.0, entry_role="taker", exit_role="taker", est_spread_slippage_pct=0.0, is_margin=True, expected_hold_hours=24.0)
        self.assertAlmostEqual(fb.margin_borrow_pct, 24.0 * 0.0023, places=4)
        ok, reason = bf.check_bitvavo_order_guard("SOL-EUR", 20.0, 100.0, 100.1, is_margin=True)
        self.assertFalse(ok)
        self.assertIn("Margin", reason)

    def test_post_only_order_params(self):
        order = bf.build_post_only_order_params("BTC-EUR", "buy", 0.001, 50000.0, 50050.0, tick_size=1.0)
        self.assertTrue(order["postOnly"])
        self.assertEqual(order["orderType"], "limit")
        self.assertEqual(order["selfTradePrevention"], "decrementAndCancel")


if __name__ == "__main__":
    unittest.main()
