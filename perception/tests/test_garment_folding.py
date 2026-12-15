import unittest
from types import SimpleNamespace
from plugins.garment_folding import Preview


def frame(i):
    contour = [[60, 20], [140, 20]]
    if i == 0:
        contour += [[180, 40], [180, 70], [140, 70]]
    bottom = 180 if i < 3 else 104
    contour += [[140, bottom], [60, bottom]]
    if i < 2:
        contour += [[60, 70], [20, 70], [20, 40]]
    return dict(image_size=[200, 200], outline_px=contour,
                objects=[dict(category="short_sleeved_shirt", confidence=.9)],
                status="review_candidates" if not i else "uncertain_geometry",
                candidates_px={"right_sleeve_tip": [180, 55]} if not i else {})


class TestFolding(unittest.TestCase):
    def setUp(self):
        self.current = (1, frame(0))
        self.card = Preview()

    def call(self, action):
        return self.card.evaluate(action, self.current)

    def test_sequence(self):
        for i, step in enumerate(("fold_right_sleeve", "fold_left_sleeve", "fold_hem", "inspect")):
            self.current = (i+1, frame(i))
            result = self.call("check_next" if i else "preview")
            self.assertEqual(result["step"], step)
            self.assertFalse(result["executable"])
            self.assertIsNone(result["robot_command"])
            if i == 2:
                self.assertEqual(len(result["preview"]["moves"]), 2)
        self.assertEqual(result["next_check"], "manual_review")
        self.assertEqual(self.call("reset")["next_check"], "video_flat")

    def test_blocked(self):
        self.call("preview")
        wrong = frame(1)
        wrong["outline_px"] = [[200-x, y] for x,y in wrong["outline_px"]]
        for self.current in (None, (1, frame(1)), (2, frame(0)), (3, wrong)):
            with self.assertRaises(ValueError):
                self.call("check_next")
            self.assertEqual(self.call("info")["next_check"], "right_in")

    def test_unfolded_hem(self):
        for i in range(3):
            self.current = (i+1, frame(i))
            self.call("check_next" if i else "preview")
        self.current = (4, frame(2))
        with self.assertRaises(ValueError):
            self.call("check_next")

    def test_reject_commands(self):
        for cmd in ("execute", "check_next", "move"):
            with self.assertRaises(ValueError):
                self.call(cmd)


    def test_projection(self):
        import tempfile
        from pathlib import Path
        from plugins.garment_folding import project_moves
        moves = self.call("preview")["preview"]["moves"]
        self.assertFalse(project_moves(moves, None, "base")["available"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "table.json")
            path.write_text('{"T_pixel_to_base":[[2,0,1],[0,2,2],[0,0,1]],"table_z_mm":3}')
            pair = project_moves(moves, path, "base")["moves"][0]
            self.assertEqual(pair["pick"], [361,112,3])
            self.assertEqual(pair["place"], [201,112,3])
            path.write_text("{}")
            self.assertFalse(project_moves(moves, path, "base")["available"])

    def test_right_only(self):
        data = frame(0)
        data.update(status="ambiguous_shape", candidates_px={})
        data["outline_px"] = data["outline_px"][:7]
        self.current = (1, data)
        result = self.call("preview_right")
        self.assertEqual(result["next_check"], "video_flat")
        self.assertFalse(result["preview"]["complete"])
        self.assertEqual(result["preview"]["moves"][0]["from_px"], [180, 55])
        self.current = (2, frame(1))
        with self.assertRaises(ValueError):
            self.call("preview_right")
