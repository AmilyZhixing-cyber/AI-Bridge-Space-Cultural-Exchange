# BridgeSpace — AI-assisted teen culture exchange app

**Author:** Amily Zhao  
**Mentor:** Dr. Qingyang Xiao

## Project links

- **Live Streamlit app:** https://bridgespace-ai-assisted-teen-culture-exchange-app.streamlit.app/
- **GitHub repository:** https://github.com/qxiao2ub/BridgeSpace-AI-assisted-teen-culture-exchange-App

BridgeSpace is an educational and portfolio prototype for respectful cross-cultural conversations among teenagers. Its interface adapts the supplied Lovable **Quiet** design into native Streamlit components, with a warm neutral visual system, story-focused prompt cards, topic discovery, explainable AI assistance, and newly added social-conversation functions.

> **Important:** This repository is not a production-ready social network for minors. Do not recruit real teenagers, collect their personal data, or expose the demo as an unsupervised public service without qualified legal, privacy, safeguarding, security, and trust-and-safety review.

## Newly integrated conversation functions

The app now implements the workflows shown in the supplied wireframes:

### Reply to perspectives

- Every posted perspective has a **Reply** control.
- A reply is displayed directly underneath the original perspective as a nested comment.
- Nested replies pass through the same first-pass safety scan used elsewhere in the app.
- The original conversation remains connected to its prompt rather than becoming an unrelated post.

### Support a perspective

- Every perspective has a **Support** control and visible support count.
- Each pseudonym can support a perspective once.
- Clicking the control again removes that support marker.
- Support is a lightweight positive signal; it is not a popularity or authority score.

### “Say Hello!” and friend/contact list

- A **Say Hello!** button appears under perspectives and suggested-responder cards.
- Clicking it adds the fictional demo profile to the current user’s friend/contact list.
- It opens a separate one-to-one chat screen and creates a small fictional starter exchange.
- The Friends page lets the user reopen a chat or invite a contact to answer one of the user’s prompts.
- The Discover tab presents fictional responder profiles that can be added through the same flow.

### Separate in-app chat screen

- Chats use pseudonyms and remain inside the local demo application.
- Messages are safety-scanned before being saved.
- Posts, perspectives, and chat messages all expose reporting controls.
- Contact details, school names, exact locations, social handles, phone numbers, email addresses, and requests to move off-platform remain blocked by the prototype guard.
- All starter people and starter messages are fictional demonstration data.

### Invite responders

- The author of a prompt receives an **Invite responders** workspace.
- The app creates a reusable share link for that prompt.
- The share link can be copied, previewed, or sent to one or more people in the app friend list.
- Opening a valid invitation link displays the invited prompt and provides **View conversation** and **Respond now** actions.
- Received in-app invitations also appear on the Friends page.
- A friend can be invited directly from the friend list or from the separate chat screen.

Invitation links use this form:

```text
https://bridgespace-ai-assisted-teen-culture-exchange-app.streamlit.app/?invite=<token>
```

The default public base URL can be changed with the `BRIDGESPACE_PUBLIC_URL` environment variable.

## Existing app functions

- Quiet-inspired onboarding and responsive Streamlit UI.
- Home feed with a featured prompt and followed-topic feed.
- Topic follow/unfollow controls.
- Prompt creation and perspective posting.
- AI-assisted question completion from approved synthetic examples.
- Respectful rewrite suggestions when a prompt is framed as a stereotype.
- Neural-network topic routing.
- Explainable responder recommendations based on voluntary experience tags and language preferences.
- Bounded helpfulness learning that can affect only 10% of ranking.
- Saved prompts, reporting controls, AI Lab, and Safety pages.
- CSV validation for licensed, authorized, public-domain, synthetic, or opt-in data.

## AI components

| Component | Technique | Boundary |
|---|---|---|
| Question completion | Character n-gram TF-IDF retrieval | Suggests only from approved examples |
| Topic routing | PyTorch multilayer perceptron | Routing hint; never an identity or safety decision |
| Responder matching | Character TF-IDF by default; optional multilingual transformer | Uses voluntary expertise tags, broad region, and language only |
| Feedback learning | Topic-aware Bernoulli bandit | Capped at 10% of ranking and cannot change safety controls |
| Moderation | Deterministic first-pass rules | Must be supplemented by trained human moderation before real use |

## Repository structure

```text
.
├── streamlit_app.py              # Streamlit entrypoint and integrated UI
├── teen_bridge_core.py           # AI, safeguards, social data, invitation, chat, and SQLite store
├── assets/
│   ├── bridgespace.css           # Quiet-inspired design plus social/chat styling
│   └── favicon.ico
├── marketing/                    # Flyer and QR-code assets
├── tests/test_core.py            # AI, safety, store, reply, support, chat, and invitation tests
├── notebooks/BridgeSpace_Colab_MVP.ipynb
├── requirements.txt
├── requirements-deep.txt
├── .streamlit/config.toml
├── DESIGN_INTEGRATION.md
├── SECURITY.md
├── PRIVACY_DESIGN.md
└── BUILD_VALIDATION.txt
```

## Run locally

Python 3.12 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```

The default deployment uses lightweight character TF-IDF semantic matching and therefore does not need to download a transformer model during startup.

To enable multilingual sentence-transformer matching in a capable environment:

```bash
python -m pip install -r requirements-deep.txt
BRIDGESPACE_DEEP_EMBEDDINGS=1 streamlit run streamlit_app.py
```

On Windows PowerShell:

```powershell
$env:BRIDGESPACE_DEEP_EMBEDDINGS="1"
streamlit run streamlit_app.py
```

## Deploy to Streamlit Community Cloud

1. Extract the ZIP file.
2. Upload the **contents** of the extracted folder to the root of a GitHub repository.
3. Confirm that `streamlit_app.py`, `teen_bridge_core.py`, `requirements.txt`, `assets/`, and `.streamlit/` are at the repository root.
4. In Streamlit Community Cloud, create a new app from that repository.
5. Set the entrypoint to:

```text
streamlit_app.py
```

6. Select Python 3.12 in Advanced settings.
7. Deploy. No Node, npm, Bun, React, or Vite build command is required.

For a different public app URL, add an environment value or Streamlit secret named:

```text
BRIDGESPACE_PUBLIC_URL
```

The value should be the app’s base address without a trailing slash.

## Data stored by the local prototype

The SQLite demonstration store contains:

- Prompts and top-level perspectives.
- Nested replies to individual perspectives.
- One-per-user support markers.
- Pseudonymous friend/contact records.
- In-app chat messages.
- Prompt invitations and in-app invitation recipients.
- Reports for moderation review.

Local SQLite is appropriate only for a prototype. Streamlit Community Cloud can restart or replace the local filesystem, so this storage is not a durable production database.

## Safety choices in this MVP

- Neutral 13+ demo entry screen; age is not written to the content database.
- Pseudonyms and optional broad regions only.
- One-to-one chats remain in-app and are safety-scanned and reportable.
- No external contact exchange, exact location, school name, private-image exchange, targeted ads, follower counts, or engagement streaks.
- No inference of religion, ethnicity, sexuality, health, or other sensitive identity.
- Crisis and serious-threat language is blocked and redirected toward local emergency help and a trusted adult.
- Prompts and replies are framed as personal experience rather than cultural authority.
- All social starter content and responder profiles are fictional.

## Required before real deployment to minors

A real service would still require, at minimum:

- Jurisdiction-specific age assurance, parental consent where applicable, privacy notices, deletion, retention, and data-rights workflows.
- Strong authentication, authorization, encryption, secrets management, and managed databases.
- Trained human moderation, safeguarding escalation, appeals, audit logs, and incident response.
- Specialist grooming and child sexual exploitation detection and reporting procedures.
- Block, mute, contact-permission, rate-limit, spam, abuse, and conversation-retention controls.
- Independent security, accessibility, cultural, language, and youth-participation evaluation.
- A professionally reviewed approach to misinformation, correction, crisis, and emergency boundaries.

## Outside-data policy

Do not scrape Reddit, X, Instagram, or Facebook for this project. The CSV validator accepts only rows containing:

```text
text,topic,source,license,consent_status
```

`consent_status` must be one of `synthetic`, `authorized`, `licensed`, `public_domain`, or `opt_in`. Platform content must have documented authorization or a license that covers the intended use.

## Validation

Run:

```bash
python -m py_compile teen_bridge_core.py streamlit_app.py
python -m unittest discover -s tests -v
```

The included tests cover:

- Contact-detail blocking and respectful stereotype rewrites.
- Authorized-data validation.
- End-to-end lightweight AI analysis.
- Prompt and perspective persistence.
- Nested replies and support toggling.
- Friend/contact creation.
- Chat message ordering.
- Invitation creation, resolution, delivery, and sent-invitation counts.

See `BUILD_VALIDATION.txt` for the build record.

## Promotional assets

The `marketing/` directory contains:

- `BridgeSpace_App_Flyer.png`
- `BridgeSpace_GitHub_QR.png`
- `BridgeSpace_Streamlit_QR.png`

## Project credits

- **Author:** Amily Zhao
- **Mentor:** Dr. Qingyang Xiao

## License

Project code and original synthetic examples are released under the MIT License. Third-party packages and downloaded models retain their own licenses and terms.
