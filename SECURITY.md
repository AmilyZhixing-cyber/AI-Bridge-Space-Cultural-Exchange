# Security and safeguarding policy

## Status

BridgeSpace is a portfolio MVP and must not be treated as a production service for minors. The public Colab tunnel is a development preview only. The local SQLite store and pseudonymous session controls are demonstration mechanisms, not production authentication or access control.

## Do not submit real minor data

Do not open issues, upload CSVs, commit databases, or test chat and invitation functions with a minor's real name, contact details, school, exact location, private images, account handles, health information, or conversation history. Use fictional or properly de-identified test data.

## Social-function boundary

This release includes nested replies, support markers, a friend/contact list, prompt invitation links, and one-to-one in-app chat. These functions are intentionally bounded for demonstration:

- Pseudonyms only.
- Local SQLite storage.
- First-pass safety scanning.
- Reporting controls for posts, perspectives, and messages.
- Blocking attempts for contact exchange, exact location, school information, and off-platform migration.
- Fictional starter profiles and starter messages.

These controls are not sufficient for real users, especially minors.

## Production blockers

A real teen pilot requires, at minimum:

- Professional threat modeling and independent penetration testing.
- Authenticated accounts, secure session management, MFA for staff, least-privilege access, audit logs, secret management, encryption in transit and at rest, and abuse-rate limiting.
- A managed database with backup, retention, deletion, export, and legal-hold procedures.
- Age-assurance and consent design reviewed in every launch jurisdiction.
- Trained trust-and-safety staff, coverage expectations, escalation paths, appeals, evidence preservation, and quality audits.
- Specialist grooming, child sexual exploitation, self-harm, violent-threat, and harassment procedures, including applicable reporting obligations.
- Direct-message permissions, block and mute controls, contact-request controls, spam detection, conversation retention, and guardian/age-policy review.
- Secure invitation tokens with expiration, revocation, abuse prevention, and access logging.
- Moderation-model red-team testing across supported languages and deliberate evasion attempts.
- Vendor due diligence, data-processing agreements, incident notification plans, and dependency vulnerability scanning.
- A clear emergency boundary: the platform is not emergency support.

## Vulnerability reports

For a real repository, replace this section with a monitored private security contact. Do not disclose an exploitable vulnerability in a public issue before it is remediated.
