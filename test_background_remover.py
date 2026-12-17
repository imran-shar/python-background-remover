"""Tests for background_remover.py - run: python -m unittest -v"""

import struct
import tempfile
import unittest
import zlib
from pathlib import Path

from background_remover import (
    border_pixels,
    colour_distance,
    estimate_background,
    flood_background,
    make_demo_scene,
    median_colour,
    read_ppm,
    remove_background,
    write_png_rgba,
    write_ppm,
)

WHITE = (255, 255, 255)
RED = (200, 40, 40)


def scene(rows):
    palette = {".": WHITE, "R": RED, "B": (30, 80, 200)}
    return [[palette[ch] for ch in row] for row in rows]


class TestColourHelpers(unittest.TestCase):
    def test_distance_same_colour_is_zero(self):
        self.assertEqual(colour_distance(RED, RED), 0.0)

    def test_distance_black_white(self):
        self.assertAlmostEqual(colour_distance((0, 0, 0), WHITE), 441.67, places=1)

    def test_distance_is_symmetric(self):
        self.assertEqual(colour_distance(RED, WHITE), colour_distance(WHITE, RED))

    def test_median_ignores_outlier(self):
        self.assertEqual(median_colour([WHITE, WHITE, RED]), WHITE)

    def test_median_empty_raises(self):
        with self.assertRaises(ValueError):
            median_colour([])

    def test_border_pixels_count(self):
        pixels = scene(["....", ".RR.", ".RR.", "...."])
        self.assertEqual(len(border_pixels(pixels)), 12)

    def test_estimate_background_from_border(self):
        pixels = scene(["....", ".RR.", ".RR.", "...."])
        self.assertEqual(estimate_background(pixels), WHITE)


class TestFloodFill(unittest.TestCase):
    def test_reaches_edge_background(self):
        reached = flood_background(scene(["...", ".R.", "..."]), WHITE, 40)
        self.assertTrue(reached[0][0])
        self.assertFalse(reached[1][1])

    def test_interior_hole_not_reached(self):
        # White hole fully surrounded by red must NOT count as background.
        pixels = scene([".....", ".RRR.", ".R.R.", ".RRR.", "....."])
        reached = flood_background(pixels, WHITE, 40)
        self.assertFalse(reached[2][2])

    def test_gap_in_subject_lets_flood_in(self):
        pixels = scene([".....", ".RRR.", ".R.R.", ".R.R.", "....."])
        reached = flood_background(pixels, WHITE, 40)
        self.assertTrue(reached[2][2])  # connected to edge via the gap

    def test_tolerance_controls_reach(self):
        grey = (230, 230, 230)  # distance ~43 from white
        pixels = [[WHITE, grey, RED]]
        self.assertFalse(flood_background(pixels, WHITE, 10)[0][1])
        self.assertTrue(flood_background(pixels, WHITE, 60)[0][1])


class TestRemoveBackground(unittest.TestCase):
    def test_background_becomes_transparent(self):
        rgba, _ = remove_background(scene(["...", ".R.", "..."]), feather=0)
        self.assertEqual(rgba[0][0][3], 0)

    def test_subject_stays_opaque(self):
        rgba, _ = remove_background(scene(["...", ".R.", "..."]), feather=0)
        self.assertEqual(rgba[1][1], (*RED, 255))

    def test_interior_hole_survives(self):
        pixels = scene([".....", ".RRR.", ".R.R.", ".RRR.", "....."])
        rgba, _ = remove_background(pixels, feather=0)
        self.assertEqual(rgba[2][2][3], 255)

    def test_all_background_image(self):
        rgba, stats = remove_background(scene(["..", ".."]), feather=0)
        self.assertEqual(stats["removed_percent"], 100.0)
        self.assertTrue(all(px[3] == 0 for row in rgba for px in row))

    def test_no_background_image(self):
        rgba, stats = remove_background(scene(["RR", "RR"]), feather=0,
                                        background=WHITE)
        self.assertEqual(stats["kept_pixels"], 4)

    def test_feather_gives_partial_alpha(self):
        # Edge pixel at distance ~43: tolerance 30 + feather 40 -> partial.
        pixels = [[WHITE, (230, 230, 230), RED]]
        rgba, stats = remove_background(pixels, tolerance=30, feather=40,
                                        background=WHITE)
        self.assertTrue(0 < rgba[0][1][3] < 255)
        self.assertEqual(stats["partial_pixels"], 1)

    def test_hard_edge_when_feather_zero(self):
        pixels = [[WHITE, (230, 230, 230), RED]]
        rgba, stats = remove_background(pixels, tolerance=50, feather=0,
                                        background=WHITE)
        self.assertEqual(rgba[0][1][3], 0)
        self.assertEqual(stats["partial_pixels"], 0)

    def test_stats_add_up(self):
        _, stats = remove_background(make_demo_scene(60))
        total = stats["removed_pixels"] + stats["partial_pixels"] + stats["kept_pixels"]
        self.assertEqual(total, 60 * 60)

    def test_empty_image_raises(self):
        with self.assertRaises(ValueError):
            remove_background([])

    def test_negative_tolerance_raises(self):
        with self.assertRaises(ValueError):
            remove_background(scene(["."]), tolerance=-1)


class TestDemoScene(unittest.TestCase):
    def test_demo_hole_survives_and_backdrop_removed(self):
        pixels = make_demo_scene(200)
        rgba, stats = remove_background(pixels)
        self.assertEqual(rgba[100][100][3], 255)   # backdrop-coloured hole
        self.assertEqual(rgba[0][0][3], 0)         # corner backdrop
        self.assertEqual(rgba[100][130][3], 255)   # red disc
        self.assertGreater(stats["removed_percent"], 40)
        self.assertLess(stats["removed_percent"], 80)


class TestImageIO(unittest.TestCase):
    def test_ppm_round_trip(self):
        pixels = scene([".R", "B."])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.ppm"
            write_ppm(pixels, path)
            self.assertEqual(read_ppm(path), pixels)

    def test_p3_ascii_ppm(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.ppm"
            path.write_text("P3\n# comment\n2 1\n255\n255 0 0  0 0 255\n")
            self.assertEqual(read_ppm(path), [[(255, 0, 0), (0, 0, 255)]])

    def test_truncated_ppm_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.ppm"
            path.write_bytes(b"P6\n4 4\n255\n\x00\x01")
            with self.assertRaises(ValueError):
                read_ppm(path)

    def test_png_signature_and_ihdr(self):
        rgba = [[(255, 0, 0, 255), (0, 0, 0, 0)]]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.png"
            write_png_rgba(rgba, path)
            data = path.read_bytes()
        self.assertTrue(data.startswith(b"\x89PNG\r\n\x1a\n"))
        width, height = struct.unpack(">II", data[16:24])
        self.assertEqual((width, height), (2, 1))
        self.assertEqual(data[24], 8)   # bit depth
        self.assertEqual(data[25], 6)   # colour type RGBA

    def test_png_pixel_data_round_trips(self):
        rgba = [[(10, 20, 30, 255), (40, 50, 60, 0)], [(1, 2, 3, 128), (4, 5, 6, 255)]]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.png"
            write_png_rgba(rgba, path)
            data = path.read_bytes()
        idat_start = data.index(b"IDAT") + 4
        idat_len = struct.unpack(">I", data[idat_start - 8:idat_start - 4])[0]
        raw = zlib.decompress(data[idat_start:idat_start + idat_len])
        self.assertEqual(raw, b"\x00" + bytes([10, 20, 30, 255, 40, 50, 60, 0])
                         + b"\x00" + bytes([1, 2, 3, 128, 4, 5, 6, 255]))


if __name__ == "__main__":
    unittest.main()
