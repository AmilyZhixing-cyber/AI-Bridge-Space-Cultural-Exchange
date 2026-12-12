from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from teen_bridge_core import AuthorizedDataImporter, BridgeBrain, SQLiteStore, SafetyGuard


class CoreTests(unittest.TestCase):
    def test_safety_blocks_contact_exchange(self) -> None:
        result = SafetyGuard().scan("Add me on Snapchat and call 212-555-1212")
        self.assertFalse(result.allowed)
        self.assertIn("contact_or_location", result.flags)

    def test_stereotype_gets_rewrite(self) -> None:
        result = SafetyGuard().scan("Why do all people from that country act the same?")
        self.assertFalse(result.allowed)
        self.assertIsNotNone(result.suggested_rewrite)

    def test_authorized_import(self) -> None:
        frame = pd.DataFrame(
            [
                {
                    "text": "How do families welcome guests?",
                    "topic": "etiquette",
                    "source": "original study",
                    "license": "CC-BY-4.0",
                    "consent_status": "authorized",
                },
                {
                    "text": "DM me at test@example.com",
                    "topic": "daily_life",
                    "source": "reddit",
                    "license": "unknown",
                    "consent_status": "public",
                },
            ]
        )
        accepted, rejected = AuthorizedDataImporter().validate_frame(frame)
        self.assertEqual(len(accepted), 1)
        self.assertEqual(len(rejected), 1)

    def test_end_to_end_lightweight_mode(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            brain = BridgeBrain(directory, use_deep_embeddings=False)
            result = brain.analyze("How do students feel about school uniforms?", ["English"])
            self.assertTrue(result["safety"]["allowed"])
            self.assertTrue(result["recommendations"])
            self.assertEqual(result["topic"]["topic"], "school")

    def test_store(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = SQLiteStore(Path(directory) / "demo.db")
            post_id = store.add_post("Tester", "Prefer not to say", "daily_life", "What is a normal weekend like?")
            reply_id = store.add_reply(post_id, "ReplyTester", "In my experience, it varies by school and family.")
            store.add_reply_comment(reply_id, "Tester", "Thank you. Could you share one example?")
            support = store.toggle_reply_support(reply_id, "Tester")
            self.assertTrue(support["supported"])
            self.assertTrue(store.has_supported_reply(reply_id, "Tester"))
            posts = store.list_posts()
            created = next(post for post in posts if post["id"] == post_id)
            self.assertEqual(created["replies"][0]["support_count"], 1)
            self.assertEqual(len(created["replies"][0]["comments"]), 1)
            self.assertGreaterEqual(store.stats()["posts"], 5)
            self.assertGreaterEqual(store.stats()["replies"], 7)

    def test_contacts_chat_and_invitations(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = SQLiteStore(Path(directory) / "social.db")
            owner = "DemoOwner"
            contact = "JunBridge"
            store.add_contact(owner, contact, "East Asia", ["Korean", "English"])
            contacts = store.list_contacts(owner)
            self.assertEqual(contacts[0]["contact_pseudonym"], contact)
            self.assertIn("English", contacts[0]["languages_list"])

            store.add_message(owner, contact, "Hello!")
            store.add_message(contact, owner, "Hi there!")
            messages = store.list_messages(owner, contact)
            self.assertEqual([message["sender"] for message in messages], [owner, contact])

            post_id = store.add_post(owner, "Region hidden", "school", "How are school clubs different?")
            invitation = store.create_invitation(post_id, owner)
            self.assertIsNotNone(store.get_invitation(invitation["token"]))
            store.send_invitation(invitation["id"], contact)
            received = store.list_received_invitations(contact)
            self.assertEqual(received[0]["post_id"], post_id)
            self.assertEqual(store.list_sent_invitations(owner)[0]["recipient_count"], 1)


if __name__ == "__main__":
    unittest.main()
