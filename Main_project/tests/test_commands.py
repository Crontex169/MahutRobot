"""Aşama 2: komut katmanı (şema, talimatlar, slotlar, dengeli kuyruk, held-out, kaynaklar)."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from mahut_kol.commands import (
    BalancedCommandQueue,
    Command,
    QueueCommandSource,
    TextCommandSource,
    VoiceCommandSource,
    all_instructions,
    all_valid_commands,
    command_from_parsed,
    coverage_tables,
    from_slots,
    load_heldout,
    load_heldout_levels,
    select_heldout,
    to_english_instruction,
    to_slots,
)
from mahut_kol.envs.multi_shape_task import RELATIONS
from mahut_kol.speech.command_parser import CommandParser


class TestSchema(unittest.TestCase):
    def test_from_parser_json(self):
        parsed = CommandParser().parse("Mavi küpü al kırmızı silindirin sağına koy")
        cmd = Command.from_parser_json(parsed)
        self.assertEqual(cmd, Command("blue_cube", "red_cylinder", "RIGHT"))
        opts = cmd.to_reset_options()
        self.assertEqual(opts["manipulated_object"], "blue_cube")
        self.assertEqual(opts["relation"], "RIGHT")
        self.assertEqual(opts["num_distractors"], 2)

    def test_invalid_parser_json_rejected(self):
        p = CommandParser()
        for text in ("merhaba", "kırmızı küpü al", "mavi küpü al yeşil prizmanın üstüne koy"):
            with self.assertRaises(ValueError, msg=text):
                Command.from_parser_json(p.parse(text))

    def test_instruction_templates(self):
        cmd = Command("blue_cube", "red_cylinder", "RIGHT")
        insts = all_instructions(cmd)
        self.assertEqual(insts[0], "pick the blue cube and place it to the right of the red cylinder")
        self.assertIn("put the blue cube on the right side of the red cylinder", insts)
        self.assertEqual(to_english_instruction(cmd), insts[0])
        top = Command("green_triangular_prism", "red_cube", "TOP")
        self.assertIn("put the green triangular prism on top of the red cube", all_instructions(top))
        # Seed'li ve deterministik
        a = [to_english_instruction(cmd, seed=s) for s in range(20)]
        b = [to_english_instruction(cmd, seed=s) for s in range(20)]
        self.assertEqual(a, b)
        self.assertGreater(len(set(a)), 3)
        for s in a:
            self.assertTrue(s.isascii())

    def test_slots_roundtrip(self):
        for cmd in all_valid_commands():
            s = to_slots(cmd)
            self.assertEqual(s.shape, (5,))
            self.assertEqual(from_slots(s), cmd)
        np.testing.assert_array_equal(to_slots(Command("blue_cube", "red_cylinder", "RIGHT")), [2, 0, 0, 1, 3])


class TestHeldout(unittest.TestCase):
    """Kademeler: H1 yeni üçlü, H2 yeni nesne çifti, H3 hiç taşınmamış nesne."""

    def setUp(self):
        self.levels = load_heldout_levels()
        held = {c.key for c in load_heldout()}
        self.train = [c for c in all_valid_commands() if c.key not in held]

    def test_file_matches_selection_and_levels_do_not_overlap(self):
        self.assertEqual(self.levels, select_heldout())
        self.assertEqual(list(self.levels), ["H1", "H2", "H3"])
        keys = [c.key for commands in self.levels.values() for c in commands]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(keys, [c.key for c in load_heldout()])

    def test_each_level_holds_out_what_it_claims(self):
        pairs = {(c.manipulated_object, c.reference_object) for c in self.train}
        moved = {c.manipulated_object for c in self.train}
        for c in self.levels["H1"]:  # çift eğitimde başka yönle var
            self.assertIn((c.manipulated_object, c.reference_object), pairs)
        for c in self.levels["H2"]:  # çift hiç yok, nesne başka referansla taşınıyor
            self.assertNotIn((c.manipulated_object, c.reference_object), pairs)
            self.assertIn(c.manipulated_object, moved)
        (unseen,) = {c.manipulated_object for c in self.levels["H3"]}
        self.assertNotIn(unseen, moved)
        self.assertIn(unseen, {c.reference_object for c in self.train})  # referans olarak görülüyor

    def test_training_still_covers_every_colour_shape_and_relation(self):
        self.assertGreaterEqual(len(self.train), 220)
        (unseen,) = {c.manipulated_object for c in self.levels["H3"]}
        all_m, all_r = coverage_tables(all_valid_commands())
        cm, cr = coverage_tables(self.train)
        self.assertEqual(set(cm), {cell for cell in all_m if cell[0] != unseen})
        self.assertEqual(set(cr), set(all_r))
        self.assertGreaterEqual(min(cm.values()), 3)
        self.assertGreaterEqual(min(cr.values()), 3)
        for level in ("H1", "H2", "H3"):
            self.assertEqual({c.relation for c in self.levels[level]}, set(RELATIONS))


class TestBalancedQueue(unittest.TestCase):
    def test_coverage_balanced_and_excludes_heldout(self):
        q = BalancedCommandQueue(seed=3)
        cmds = q.take(900)
        held = {c.key for c in load_heldout()}
        self.assertFalse(any(c.key in held for c in cmds))
        cm, cr = coverage_tables(cmds)
        self.assertEqual(len(cm), 40)   # 8 nesne x 5 yön (biri H3: eğitimde hiç taşınmaz)
        self.assertEqual(len(cr), 42)   # prizma referans x TOP yok: 45 - 3
        # Her yön içinde hücreler dengeli. TOP'ta 9 manipüle hücresine karşı 6 referans hücresi
        # olduğu için (prizma referans olamaz) iki aile aynı anda eşitlenemez; TOP hücreleri
        # yapısal olarak farklı düzeyde dengelenir (bkz. queue.py modül açıklaması).
        for fam in (cm, cr):
            for rel in RELATIONS:
                vals = [n for (o, r), n in fam.items() if r == rel]
                self.assertLessEqual(max(vals) - min(vals), 1, (rel, vals))
        planar = [n for (o, r), n in cm.items() if r != "TOP"]
        self.assertLessEqual(max(planar) - min(planar), 1)
        # sıra karışık: ardışık iki komut aynı olmamalı
        self.assertTrue(all(a != b for a, b in zip(cmds, cmds[1:])))

    def test_seed_determinism_and_shuffle(self):
        a = [c.key for c in BalancedCommandQueue(seed=1).take(50)]
        b = [c.key for c in BalancedCommandQueue(seed=1).take(50)]
        c = [c.key for c in BalancedCommandQueue(seed=2).take(50)]
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)

    def test_resume_from_state_file(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "queue_state.json"
            full = [c.key for c in BalancedCommandQueue(seed=5).take(60)]
            q1 = BalancedCommandQueue(path, seed=5)
            first = [c.key for c in q1.take(25)]
            q2 = BalancedCommandQueue(path, seed=5)  # yeniden aç ve devam et
            rest = [c.key for c in q2.take(35)]
            self.assertEqual(first + rest, full)
            self.assertEqual(json.loads(path.read_text())["n_committed"], 60)
            with self.assertRaises(ValueError):
                BalancedCommandQueue(path, seed=6)

    def test_peek_stable_until_commit(self):
        q = BalancedCommandQueue(seed=0)
        c = q.peek()
        self.assertEqual(q.peek(), c)
        q.report_failure(c)
        q.commit(q.peek())
        self.assertEqual(q.n_committed, 1)

    def test_peek_looks_past_commands_still_being_recorded(self):
        """Paralel üretimde birkaç komut aynı anda sürer; sıradaki komut onlar kaydedilmiş gibi seçilir."""
        ahead, one_by_one = BalancedCommandQueue(seed=5), BalancedCommandQueue(seed=5)
        pending = []
        for _ in range(8):
            pending.append(ahead.peek(pending))
        self.assertEqual(pending, one_by_one.take(8))
        self.assertEqual(ahead.n_committed, 0)

    def test_include_heldout(self):
        q = BalancedCommandQueue(seed=0, include_heldout=True)
        self.assertEqual(len(q.commands), 336)
        q2 = BalancedCommandQueue(seed=0)
        self.assertEqual(len(q2.commands), 336 - len(load_heldout()))
        with self.assertRaises(ValueError):
            q2.commit(load_heldout()[0])


class TestSources(unittest.TestCase):
    def test_queue_source(self):
        src = QueueCommandSource(BalancedCommandQueue(seed=0))
        cmd, info = src.next_command()
        self.assertIsInstance(cmd, Command)
        src.on_saved(cmd)
        self.assertEqual(src.queue.n_committed, 1)

    def test_text_source_valid_and_invalid(self):
        texts = iter(["Mavi küpü al kırmızı silindirin sağına koy", "kırmızı küpü al", "bla"])
        src = TextCommandSource(input_fn=lambda _p: next(texts))
        cmd, info = src.next_command()
        self.assertEqual(cmd.key, "blue_cube|red_cylinder|RIGHT")
        cmd, info = src.next_command()
        self.assertIsNone(cmd)
        self.assertIn("error", info)
        cmd, info = src.next_command()
        self.assertIsNone(cmd)

    def test_text_source_heldout_blocked(self):
        h = load_heldout()[0]
        parsed = {"valid": True, "action": "pick_and_place", **h.to_dict()}
        cmd, info = command_from_parsed(parsed, {h.key})
        self.assertIsNone(cmd)
        cmd, info = command_from_parsed(parsed, {h.key}, include_heldout=True)
        self.assertEqual(cmd, h)

    def test_voice_source_with_fake_commander(self):
        class FakeCommander:
            def __init__(self):
                self.parser = CommandParser()

            def listen_and_parse(self, mode="push_to_talk"):
                t = "Yeşil üçgen prizmayı al mavi küpün üstüne koy"
                return t, self.parser.parse(t)

        src = VoiceCommandSource(commander=FakeCommander())
        cmd, info = src.next_command()
        self.assertEqual(cmd.key, "green_triangular_prism|blue_cube|TOP")
        self.assertEqual(info["source"], "voice")


if __name__ == "__main__":
    unittest.main()
