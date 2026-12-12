# BridgeSpace Quiet UI and social workflow integration

## Source design mapping

The supplied Lovable Quiet interface was translated into native Streamlit and CSS rather than requiring a separate React build. The app keeps the warm beige canvas, sage/rose accents, serif story typography, organic mascot, rounded cards, calm topic tiles, and low-pressure interaction language.

The two supplied social-workflow wireframes were implemented as follows.

## Reply and support workflow

| Wireframe element | Streamlit implementation |
|---|---|
| Perspective card | `render_perspective_card()` |
| Support button and count | `reply_supports` SQLite table plus `toggle_reply_support()` |
| Reply button | Popover form attached to each perspective |
| Nested comment below perspective | `reply_comments` table and `.nested-comment` CSS |
| Say Hello button | Adds contact, seeds a fictional greeting, and routes to Chat |
| Report action | Existing report queue extended to replies and messages |

## Friend/contact and chat workflow

| Wireframe element | Streamlit implementation |
|---|---|
| Friend/contact list | New Friends navigation page |
| Invite response button | Per-contact prompt selector and invitation delivery |
| Chat button | Routes to a separate Chat page |
| Individual conversation | SQLite `messages` table and pseudonymous conversation key |
| Suggested contacts | Discover people tab using fictional responder profiles |

## Invite responders workflow

| Wireframe element | Streamlit implementation |
|---|---|
| Invite responders button | Available on prompts authored by the current handle or anonymous alias |
| Share link created | Reusable invitation token stored in `invitations` |
| Copy link | Browser clipboard component plus Streamlit code copy control |
| Share with friend list | Multiselect and `invitation_recipients` table |
| External response link | `?invite=<token>` query parameter |
| Invited-user landing card | Invitation banner with View conversation and Respond now actions |
| In-app invitation inbox | Friends → Invitations tab |

## Added visual components

`assets/bridgespace.css` now includes styling for:

- Invitation banners and invitation workspaces.
- Perspective profile headers and avatar initials.
- Nested replies.
- Friend/contact rows.
- Chat headers and left/right message bubbles.
- Streamlit tabs for Friends, Invitations, and Discover people.

## Safety adaptation

The original MVP deliberately excluded direct messaging. The requested wireframe adds one-to-one chat, so the implementation keeps the function bounded:

- Chats use pseudonyms and remain inside the app.
- Messages pass through the existing safety guard.
- Chat messages can be reported.
- Contact details, exact locations, school names, social handles, phone numbers, email addresses, and off-platform invitations remain blocked.
- Starter profiles and starter replies are fictional.
- The Safety page and README explicitly state that this is not sufficient for a real service involving minors.

## Deployment boundary

The UI remains pure Streamlit plus CSS. Streamlit Community Cloud only needs `streamlit_app.py` as the entrypoint; no Node, npm, React, Vite, or Lovable build process is required.
