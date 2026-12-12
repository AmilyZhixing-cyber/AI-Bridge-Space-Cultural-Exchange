# Data card — BridgeSpace synthetic seed data

## Dataset

`SEED_QUESTIONS`, `FICTIONAL_PROFILES`, and `SEED_POSTS` are embedded in `teen_bridge_core.py`.

## Source

All examples were written specifically for this project. They are synthetic and are included under the project's MIT License. No Reddit, X, Instagram, Facebook, or real minor data was collected.

## Contents

- 60 multilingual or English cross-cultural question examples across ten broad topics.
- 12 fictional responder profiles with pseudonyms, broad regions, language lists, voluntary expertise tags, and fictional reliability priors.
- Four fictional starter threads with fictional perspectives.
- One fictional support marker and one fictional nested reply on the first perspective of each starter thread.
- Fictional starter chat messages are generated only after the current demo user selects **Say Hello!**.

## Purpose

Demonstrate retrieval, neural topic classification, semantic matching, explainability, feedback learning, moderation, nested conversation structure, support interactions, contacts, chat, invitations, and a Streamlit interface.

## Limitations

The examples are small, manually designed, and not statistically representative of teenagers, countries, religions, cultures, languages, social relationships, or platform behavior. They must not be used to make population claims or benchmark production accuracy.

## Adding data

Use the `AuthorizedDataImporter` CSV schema. Every row must include source, license, and consent status. Maintain documentation outside the code for any real dataset, including removal and retraining obligations. Do not treat user chats, nested replies, or support events as training data without a separate lawful, transparent, opt-in process.
