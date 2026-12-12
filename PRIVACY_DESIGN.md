# Privacy and child-safety design notes

## Data minimization in this MVP

The Streamlit demo stores the following information in a local SQLite file:

- Prompt and perspective text.
- Nested replies to perspectives.
- Pseudonyms and optional broad regions.
- Topic labels and timestamps.
- One-per-user support markers.
- Pseudonymous friend/contact relationships.
- In-app chat messages.
- Prompt invitation tokens and in-app recipients.
- User reports for the local moderation queue.

The age-screen choice, language preference, followed topics, and saved prompts are session values and are not written to the content database. All starter profiles, starter threads, starter support markers, nested comments, and starter chat exchanges are fictional.

## Data deliberately excluded

- Real name and date of birth.
- Email, phone number, social handle, school, exact address, precise coordinates, or routine location.
- External contact discovery or address-book upload.
- Private images, face embeddings, voiceprints, or biometric age estimation.
- Advertising identifiers and cross-site tracking.
- Inferred religion, race, ethnicity, sexuality, health, political views, or socioeconomic status.

## One-to-one chat boundary

The requested prototype includes a separated one-to-one chat screen. It is not secure private messaging in the production sense. Messages are stored in local SQLite, are safety-scanned, and can be reported. The guard attempts to block contact details and off-platform migration, but deterministic rules are not sufficient protection for real minors.

A production chat system would require authenticated identities, encryption, authorization, block and mute controls, contact permissions, retention and deletion rules, rate limiting, spam and grooming detection, trained human review, appeals, evidence preservation, and jurisdiction-specific safeguarding procedures.

## Production requirements

Before processing real user data, document the lawful basis, age and consent flow, privacy notice, data map, data-protection impact assessment, retention schedule, deletion process, access/export process, processor contracts, international transfers, breach response, and special rules for every launch country.

The default should be high privacy. Public discoverability, recommendation personalization, invitations, notifications, and any profiling should be limited and explainable. Do not target advertising to minors. Do not use sensitive characteristics for ranking or engagement optimization.

## Machine-learning data

The recommender should learn only from minimal, opt-in helpfulness events. Raw teen posts, replies, nested comments, and chat messages should not automatically become training data. Maintain a reviewed dataset registry with source, license, consent, purpose, retention, removal obligations, version, and curator. Honor deletion requests in both source data and derived artifacts where required.
