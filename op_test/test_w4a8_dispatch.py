# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""W4A8 dispatch checks. Requires the built extension but no device allocation."""

import unittest
from unittest.mock import patch

from deepgemm.mega import mega_moe as mega


V41 = (5120, 2304, 6)
V41_TOP3 = (5120, 2304, 3)
V42 = (6144, 2048, 8)


class W4A8DispatchTests(unittest.TestCase):
    @patch.object(mega, "w4a8_mls_build_enabled", return_value=True)
    def test_mls_limits_match_weight_packing(self, _):
        for shape in (V41, V41_TOP3, V42):
            for ep, local, capacity, expected in (
                (8, 16, 512, True), (16, 64, 131072, True), (32, 32, 512, True),
                (16, 65, 512, False), (32, 33, 512, False), (33, 8, 512, False),
                (8, 129, 512, False), (8, 16, 131073, False),
            ):
                h, ih, k = shape
                with self.subTest(shape=shape, ep=ep, local=local, capacity=capacity):
                    self.assertEqual(mega.w4a8_mls_enabled_for_config(
                        ep * local, capacity, k, h, ih, ep), expected)
                    self.assertEqual(mega._w4a8_mls_layout_supported(
                        h, ih, k, local, ep, capacity), expected)
        self.assertFalse(mega.w4a8_mls_enabled_for_config(128, 512, 4, 6144, 2048, 8))
        self.assertFalse(mega.w4a8_mls_enabled_for_config(129, 512, 8, 6144, 2048, 8))

    def test_regular_specializations_accept_runtime_ep(self):
        for h, ih, k in (V41, V41_TOP3, V42):
            for ep, local in ((4, 96), (8, 16), (16, 65), (32, 33)):
                with self.subTest(h=h, ih=ih, k=k, ep=ep, local=local):
                    self.assertFalse(mega._C.w4a8_uses_generic(
                        ep, ep * local, 512, k, h, ih, False))

    def test_hang_fix_specializations_have_priority(self):
        for ep, local in ((4, 48), (8, 48), (8, 52), (8, 56), (16, 24)):
            self.assertFalse(mega._C.w4a8_uses_generic(
                ep, ep * local, 512, 6, 5120, 2304, True))
        for local in (16, 17):
            self.assertFalse(mega._C.w4a8_uses_generic(
                16, 16 * local, 512, 8, 6144, 2048, True))

    def test_generic_only_for_supported_fallbacks(self):
        for ep, local in ((8, 16), (16, 18), (16, 65)):
            self.assertTrue(mega._C.w4a8_uses_generic(
                ep, ep * local, 512, 8, 6144, 2048, True))
        for fix in (False, True):
            for h, ih, k in ((6144, 2048, 4), (4096, 1536, 8), (1536, 1536, 16)):
                self.assertTrue(mega._C.w4a8_uses_generic(8, 128, 512, k, h, ih, fix))
        # IH=2304 is not a multiple of 512. Unsupported hang-fix topologies
        # must fail instead of silently dropping the requested mode.
        with self.assertRaisesRegex(RuntimeError, "multiples of 512"):
            mega._C.w4a8_uses_generic(4, 384, 512, 6, 5120, 2304, True)
        with self.assertRaisesRegex(RuntimeError, "up to 16"):
            mega._C.w4a8_uses_generic(32, 1024, 512, 8, 6144, 2048, True)
        with self.assertRaisesRegex(RuntimeError, "multiple of 4"):
            mega._C.w4a8_uses_generic(8, 128, 513, 8, 6144, 2048, True)


if __name__ == "__main__":
    unittest.main()
