"""Context/session regression checks; no model download needed."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from chat_hf import ChatManager, ChatSession, ContextError


class FakeBackend:
    model_id = "test-model"
    device = "cpu"
    context_limit = 4096

    def __init__(self):
        self.calls = []
        self.fail = False

    def encode(self, text):
        return list(text)

    def decode(self, ids):
        return "".join(ids)

    def count(self, messages):
        # A deliberately simple tokenizer with role and assistant-prefix overhead.
        return 7 + sum(len(m["content"]) + len(m["role"]) + 3 for m in messages)

    def generate(self, messages, max_new_tokens, temperature=0, stream=False):
        self.calls.append(copy.deepcopy(messages))
        if self.fail:
            raise RuntimeError("generation failed")
        return "A short reply."


class ChatTests(unittest.TestCase):
    def setUp(self):
        self.backend = FakeBackend()

    def session(self, **kwargs):
        return ChatSession(self.backend, system_prompt="Be helpful.", **kwargs)

    def test_keeps_system_and_conversation(self):
        session = self.session()
        session.chat("My name is Saugat.")
        session.chat("What is my name?")
        self.assertEqual(self.backend.calls[-1][0]["role"], "system")
        self.assertEqual(self.backend.calls[-1][1]["content"], "My name is Saugat.")
        self.assertEqual([m["role"] for m in session.messages],
                         ["system", "user", "assistant", "user", "assistant"])
        self.assertEqual(session.context()["tokens"], self.backend.count(session.messages))

    def test_compaction_reduces_and_preserves_recent_turn_and_transcript(self):
        session = self.session()
        for i in range(7):
            session.chat(f"Note {i}: " + "I prefer short explanations. " * 4)
        before = session.context_size()
        full_transcript = copy.deepcopy(session.transcript)
        latest = copy.deepcopy(session.messages[-2:])
        result = session.compact()
        self.assertTrue(result["changed"])
        self.assertLessEqual(session.context_size(), before // 2)
        self.assertEqual(result["after"], session.context_size())
        self.assertEqual(result["saved"], before - session.context_size())
        self.assertEqual(session.messages[0]["content"], "Be helpful.")
        self.assertEqual(session.messages[-2:], latest)
        self.assertEqual(session.transcript, full_transcript)

    def test_new_chat_compaction_is_noop(self):
        session = self.session()
        before = copy.deepcopy(session.messages)
        self.assertFalse(session.compact()["changed"])
        self.assertEqual(session.messages, before)

    def test_overlong_input_is_rejected_without_mutation(self):
        session = self.session(max_context=400, max_new_tokens=50)
        before = copy.deepcopy(session.messages)
        with self.assertRaises(ContextError):
            session.chat("x" * 500)
        self.assertEqual(session.messages, before)
        self.assertEqual(session.transcript, [])
        self.assertEqual(self.backend.calls, [])

    def test_compaction_never_clears_all_history(self):
        session = self.session()
        session.chat("Hi")
        before = copy.deepcopy(session.messages)
        result = session.compact(target_tokens=self.backend.count(session.messages[:1]) + 1)
        self.assertFalse(result["changed"])
        self.assertEqual(session.messages, before)

    def test_auto_compaction_reserves_reply_space(self):
        session = self.session(max_context=500, max_new_tokens=50)
        for _ in range(8):
            session.chat("I am studying Python. " * 3)
        self.assertIsNotNone(session.last_compaction)
        for messages in self.backend.calls:
            self.assertLessEqual(self.backend.count(messages) + 50, 500)
        self.assertEqual(len(session.transcript), 16)

    def test_failure_rolls_back_automatic_compaction(self):
        session = self.session(max_context=500, max_new_tokens=50)
        for _ in range(3):
            session.chat("I am studying Python. " * 3)
        before = copy.deepcopy(session.messages)
        transcript = copy.deepcopy(session.transcript)
        self.backend.fail = True
        with self.assertRaisesRegex(RuntimeError, "generation failed"):
            session.chat("I am studying Python. " * 3)
        self.assertEqual(session.messages, before)
        self.assertEqual(session.transcript, transcript)
        self.assertIsNone(session.last_compaction)

    def test_reset_restores_only_system(self):
        session = self.session()
        session.chat("Hello")
        session.reset()
        self.assertEqual(session.messages, [{"role": "system", "content": "Be helpful."}])
        self.assertEqual(session.transcript, [])

    def test_invalid_settings_are_rejected(self):
        for kwargs in [{"max_context": -1}, {"max_new_tokens": 0},
                       {"max_context": 100, "max_new_tokens": 100},
                       {"temperature": float("nan")}, {"temperature": -1}]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.session(**kwargs)

    def test_model_limit_is_enforced(self):
        session = self.session(max_context=20000)
        self.assertEqual(session.max_context, 4096)


class PersistenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "chats.json"
        self.backend = FakeBackend()

    def tearDown(self):
        self.temp.cleanup()

    def manager(self, **settings):
        return ChatManager(self.backend, self.path, **settings)

    def test_isolated_sessions_survive_reload(self):
        manager = self.manager()
        first = manager.active.id
        manager.active.chat("My favorite color is green.")
        manager.new("Second chat")
        second = manager.active.id
        manager.active.chat("My favorite color is blue.")
        self.assertNotIn("green", json.dumps(manager.active.messages))
        manager.switch(first[:6])
        manager.save()
        loaded = self.manager()
        self.assertEqual(loaded.active.id, first)
        self.assertIn("green", json.dumps(loaded.active.messages))
        self.assertNotIn("blue", json.dumps(loaded.active.messages))
        loaded.switch(second)
        self.assertIn("blue", json.dumps(loaded.active.messages))

    def test_saved_system_does_not_override_current_configuration(self):
        manager = self.manager(system_prompt="Original prompt.")
        manager.active.chat("Hello")
        manager.save()
        loaded = self.manager(system_prompt="Current prompt.")
        self.assertEqual(loaded.active.messages[0]["content"], "Current prompt.")

    def test_corrupted_file_is_not_overwritten(self):
        self.path.write_text('{"not valid"', encoding="utf-8")
        with self.assertRaises(ValueError):
            self.manager()
        self.assertEqual(self.path.read_text(), '{"not valid"')

    def test_invalid_role_order_is_rejected(self):
        manager = self.manager()
        manager.active.chat("Hello")
        manager.save()
        data = json.loads(self.path.read_text())
        data["sessions"][0]["messages"][1]["role"] = "system"
        self.path.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "role order"):
            self.manager()

    def test_different_model_requires_a_separate_file(self):
        manager = self.manager()
        manager.save()
        self.backend.model_id = "different-model"
        with self.assertRaisesRegex(ValueError, "model differs"):
            self.manager()


if __name__ == "__main__":
    unittest.main(verbosity=2)
