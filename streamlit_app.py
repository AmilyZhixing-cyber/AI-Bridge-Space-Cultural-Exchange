from __future__ import annotations

import html
import json
import os
import random
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from teen_bridge_core import APP_NAME, FICTIONAL_PROFILES, TOPIC_LABELS, BridgeBrain, SQLiteStore

BASE_DIR = Path(__file__).resolve().parent
STATE_DIR = BASE_DIR / "runtime_data"
STATE_DIR.mkdir(parents=True, exist_ok=True)
CSS_PATH = BASE_DIR / "assets" / "bridgespace.css"

AUTHOR_NAME = "Amily Zhao"
MENTOR_NAME = "Dr. Qingyang Xiao"
PUBLIC_APP_URL = os.getenv(
    "BRIDGESPACE_PUBLIC_URL",
    "https://bridgespace-ai-assisted-teen-culture-exchange-app.streamlit.app",
).rstrip("/")
PROFILE_DIRECTORY = {profile["pseudonym"]: profile for profile in FICTIONAL_PROFILES}

st.set_page_config(
    page_title=f"{APP_NAME} | Quiet cross-cultural conversations",
    page_icon="🌿",
    layout="centered",
    initial_sidebar_state="collapsed",
)

if CSS_PATH.exists():
    st.markdown(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


REGIONS = [
    "Prefer not to say",
    "Africa",
    "East Asia",
    "South Asia",
    "Southeast Asia",
    "Middle East",
    "Europe",
    "North America",
    "South America",
    "Caribbean",
    "Oceania",
    "Multiregional / diaspora",
]
LANGUAGES = [
    "Any",
    "English",
    "Arabic",
    "French",
    "Spanish",
    "Hindi",
    "Korean",
    "Hebrew",
    "Twi",
    "Italian",
    "French Creole",
    "Croatian",
    "Vietnamese",
    "Swahili",
]
NAV_OPTIONS = ["Home", "Topics", "Write", "Threads", "Friends", "Chat", "AI Lab", "Safety"]
NAV_LABELS = {
    "Home": "● Home",
    "Topics": "⌘ Topics",
    "Write": "+ Write",
    "Threads": "◐ Threads",
    "Friends": "♡ Friends",
    "Chat": "✦ Chat",
    "AI Lab": "◇ AI Lab",
    "Safety": "○ Safety",
}
TOPIC_DESCRIPTIONS = {
    "festivals": "Celebrations, holidays, family traditions, and the many ways they vary.",
    "religion_belief": "Respectful questions about faith, belief, practice, and personal experience.",
    "food": "Meals, cooking, hospitality, dietary choices, and family food traditions.",
    "school": "Classes, uniforms, clubs, exams, schedules, and student life.",
    "family": "Home routines, relatives, expectations, and different family structures.",
    "language": "Names, accents, translation, honorifics, and multilingual life.",
    "clothing": "Fashion, uniforms, hair, modesty, and self-expression.",
    "daily_life": "Weekends, hobbies, transport, chores, and everyday routines.",
    "etiquette": "Greetings, guests, elders, manners, and social expectations.",
    "identity_media": "Representation, stereotypes, diaspora, belonging, and youth media.",
}


def initialize_state() -> None:
    defaults: dict[str, Any] = {
        "onboarded": False,
        "profile_age": "Choose your age",
        "profile_pseudonym": f"Explorer{random.randint(100, 999)}",
        "profile_region": "Prefer not to say",
        "profile_languages": ["Any"],
        "safety_ack": False,
        "nav_page": "Home",
        "ask_question": "",
        "analysis_result": None,
        "last_analyzed_text": "",
        "compose_mode": "Ask a question",
        "active_post_id": None,
        "saved_posts": set(),
        "following_topics": {"school", "food", "language", "identity_media"},
        "post_identity": "Handle",
        "show_region_tag": False,
        "anonymous_alias": f"QuietVoice{random.randint(100, 999)}",
        "pending_nav": None,
        "pending_clear_question": False,
        "active_chat_contact": None,
        "invite_post_id": None,
        "friend_invite_contact": None,
        "incoming_invite_token": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


initialize_state()


@st.cache_resource(show_spinner=False)
def get_brain() -> BridgeBrain:
    # Lightweight semantic matching is the deployment-safe default. Set the
    # environment variable to 1 to enable the downloaded multilingual model.
    use_deep = os.getenv("BRIDGESPACE_DEEP_EMBEDDINGS", "0") not in {"0", "false", "False"}
    return BridgeBrain(STATE_DIR, use_deep_embeddings=use_deep)


@st.cache_resource(show_spinner=False)
def get_store() -> SQLiteStore:
    return SQLiteStore(STATE_DIR / "bridgespace.db")


def valid_pseudonym(value: str) -> bool:
    return 3 <= len(value) <= 24 and all(character.isalnum() or character in {"_", "-"} for character in value)


def reset_demo() -> None:
    for key in list(st.session_state.keys()):
        del st.session_state[key]


def go_to(
    page: str,
    post_id: str | None = None,
    compose_mode: str | None = None,
    contact: str | None = None,
) -> None:
    st.session_state.nav_page = page
    if post_id is not None:
        st.session_state.active_post_id = post_id
    if compose_mode is not None:
        st.session_state.compose_mode = compose_mode
    if contact is not None:
        st.session_state.active_chat_contact = contact


def toggle_saved(post_id: str) -> None:
    saved = set(st.session_state.saved_posts)
    if post_id in saved:
        saved.remove(post_id)
    else:
        saved.add(post_id)
    st.session_state.saved_posts = saved


def toggle_topic(topic: str) -> None:
    following = set(st.session_state.following_topics)
    if topic in following:
        following.remove(topic)
    else:
        following.add(topic)
    st.session_state.following_topics = following


def use_question_suggestion(text: str) -> None:
    st.session_state.ask_question = text
    st.session_state.analysis_result = None
    st.session_state.last_analyzed_text = ""


def clear_question() -> None:
    st.session_state.ask_question = ""
    st.session_state.analysis_result = None
    st.session_state.last_analyzed_text = ""


def effective_identity() -> str:
    if st.session_state.post_identity == "Anonymous":
        return st.session_state.anonymous_alias
    return st.session_state.profile_pseudonym


def effective_region() -> str:
    if st.session_state.show_region_tag:
        return st.session_state.profile_region
    return "Region hidden"


def person_details(pseudonym: str, fallback_region: str = "Region not shared") -> dict[str, Any]:
    profile = PROFILE_DIRECTORY.get(pseudonym, {})
    return {
        "pseudonym": pseudonym,
        "broad_region": profile.get("broad_region", fallback_region or "Region not shared"),
        "languages": list(profile.get("languages", [])),
        "expertise_tags": list(profile.get("expertise_tags", [])),
    }


def toggle_reply_support_action(reply_id: str) -> None:
    store.toggle_reply_support(reply_id, st.session_state.profile_pseudonym)


def toggle_invite_panel(post_id: str) -> None:
    st.session_state.invite_post_id = None if st.session_state.invite_post_id == post_id else post_id


def start_chat_with(
    contact_pseudonym: str,
    broad_region: str = "Region not shared",
    languages: tuple[str, ...] = (),
    source: str = "hello",
) -> None:
    owner = st.session_state.profile_pseudonym
    if owner.casefold() == contact_pseudonym.casefold():
        return
    store.add_contact(owner, contact_pseudonym, broad_region, languages, source)
    existing_messages = store.list_messages(owner, contact_pseudonym, limit=2)
    if not existing_messages:
        store.add_message(
            owner,
            contact_pseudonym,
            "Hello! I appreciated your perspective and would like to understand it better.",
        )
        store.add_message(
            contact_pseudonym,
            owner,
            "Hi! Thanks for saying hello. What part of the topic would you like to explore? (Fictional demo response)",
        )
    st.session_state.active_chat_contact = contact_pseudonym
    st.session_state.nav_page = "Chat"


def open_existing_chat(contact_pseudonym: str) -> None:
    st.session_state.active_chat_contact = contact_pseudonym
    st.session_state.nav_page = "Chat"


def send_contact_invitation(post_id: str, post_author: str, contact_pseudonym: str) -> None:
    invitation = store.create_invitation(post_id, post_author)
    store.send_invitation(invitation["id"], contact_pseudonym, "in_app")


def build_invitation_link(token: str) -> str:
    return f"{PUBLIC_APP_URL}/?invite={token}"


def render_copy_link_button(link: str, component_id: str) -> None:
    safe_id = "copy_" + "".join(character for character in component_id if character.isalnum())
    link_json = json.dumps(link)
    components.html(
        f"""
        <div style="font-family:Inter,-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;">
          <button id="{safe_id}" style="width:100%;min-height:40px;border:1px solid #d6cfbe;border-radius:999px;background:#fbfaf6;color:#4a5249;font-weight:650;cursor:pointer;">
            Copy invitation link
          </button>
          <div id="{safe_id}_status" style="text-align:center;margin-top:6px;color:#7d837a;font-size:11px;"></div>
        </div>
        <script>
          const button = document.getElementById('{safe_id}');
          const status = document.getElementById('{safe_id}_status');
          button.addEventListener('click', async () => {{
            try {{
              await navigator.clipboard.writeText({link_json});
              button.textContent = 'Link copied';
              status.textContent = 'Ready to paste into a message or email.';
            }} catch (error) {{
              status.textContent = 'Use the copy icon in the link box above.';
            }}
          }});
        </script>
        """,
        height=66,
        scrolling=False,
    )


def dismiss_incoming_invite() -> None:
    st.query_params.clear()
    st.session_state.incoming_invite_token = None


def render_onboarding() -> None:
    st.markdown(
        f"""
        <div class="onboarding-shell">
          <span class="mascot large"></span>
          <div class="microcopy">BridgeSpace portfolio prototype</div>
          <h1>Presence without performance.</h1>
          <p>A quieter place to ask respectful questions, share personal perspectives, and learn how culture and daily life can differ without turning people into stereotypes.</p>
          <div class="project-byline"><strong>Author</strong> {html.escape(AUTHOR_NAME)} <span>·</span> <strong>Mentor</strong> {html.escape(MENTOR_NAME)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.markdown('<div class="section-eyebrow">Enter the protected demo</div>', unsafe_allow_html=True)
        with st.form("onboarding_form"):
            age_options = ["Choose your age", "Under 13"] + [str(value) for value in range(13, 18)] + ["18 or older — educator/demo"]
            age_choice = st.selectbox(
                "Age",
                age_options,
                key="profile_age",
                help="This neutral screen is not production-grade age assurance and the age is not written to the demo database.",
            )
            pseudonym = st.text_input(
                "Pseudonym only",
                key="profile_pseudonym",
                max_chars=24,
                help="Do not enter a real full name, school name, social handle, phone number, or email.",
            )
            region = st.selectbox("Broad region (optional)", REGIONS, key="profile_region")
            languages = st.multiselect(
                "Languages for recommended perspectives",
                LANGUAGES,
                key="profile_languages",
            )
            safety_ack = st.checkbox(
                "I will not share contact details, an exact location, a school name, or private images.",
                key="safety_ack",
            )
            submitted = st.form_submit_button("Enter BridgeSpace", type="primary", use_container_width=True)

        if submitted:
            pseudonym = pseudonym.strip()
            if age_choice == "Choose your age":
                st.warning("Choose an age group to continue.")
            elif age_choice == "Under 13":
                st.error("This 13+ prototype is not available to users under 13. A real service requires jurisdiction-specific child privacy and parental-consent design.")
            elif not valid_pseudonym(pseudonym):
                st.warning("Use a 3–24 character pseudonym containing only letters, numbers, underscores, or hyphens.")
            elif not languages:
                st.warning("Choose at least one language preference, or select Any.")
            elif not safety_ack:
                st.warning("Confirm the safety rule before entering the demo.")
            else:
                st.session_state.onboarded = True
                st.rerun()

    st.markdown(
        '<div class="microcopy" style="text-align:center;margin-top:1rem;">public threads · protected demo chats · no follower counts · no targeted ads</div>',
        unsafe_allow_html=True,
    )


if not st.session_state.onboarded:
    render_onboarding()
    st.stop()

# Apply redirect and reset requests before the corresponding widgets are created.
if st.session_state.pop("pending_clear_question", False):
    st.session_state.ask_question = ""
    st.session_state.analysis_result = None
    st.session_state.last_analyzed_text = ""
pending_nav = st.session_state.pop("pending_nav", None)
if pending_nav in NAV_OPTIONS:
    st.session_state.nav_page = pending_nav

with st.spinner("Starting the bounded AI modules..."):
    brain = get_brain()
    store = get_store()

raw_invite_token = st.query_params.get("invite")
if isinstance(raw_invite_token, list):
    raw_invite_token = raw_invite_token[0] if raw_invite_token else None
if raw_invite_token:
    st.session_state.incoming_invite_token = str(raw_invite_token)

teen_mode = st.session_state.profile_age.isdigit()


def render_topbar() -> None:
    left, right = st.columns([5, 1.35], vertical_alignment="center")
    with left:
        st.markdown(
            f"""
            <div class="bridge-topbar" style="border-bottom:0;margin-bottom:0;padding-bottom:.4rem;">
              <div class="bridge-brand">
                <span class="mascot"></span>
                <div>
                  <div class="bridge-brand-name">{html.escape(APP_NAME)}</div>
                  <div class="bridge-crumb">quiet cross-cultural exchange · by {html.escape(AUTHOR_NAME)}</div>
                </div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        with st.popover(f"@{st.session_state.profile_pseudonym}", use_container_width=True):
            st.markdown('<div class="section-eyebrow">Your demo presence</div>', unsafe_allow_html=True)
            st.markdown(
                f"""
                <div style="display:flex;align-items:center;gap:.8rem;margin-bottom:1rem;">
                  <span class="mascot large"></span>
                  <div>
                    <div style="font-family:var(--serif);font-size:1.2rem;">{html.escape(st.session_state.profile_pseudonym)}</div>
                    <div class="microcopy">pseudonym · threads and protected demo chats</div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.selectbox("Broad region", REGIONS, key="profile_region")
            st.multiselect("Preferred languages", LANGUAGES, key="profile_languages")
            st.caption("Your exact location, school, contact details, and sensitive identity are not requested.")
            st.button(
                "Reset and leave demo",
                use_container_width=True,
                on_click=reset_demo,
            )
    st.divider()


def render_report_controls(content_type: str, content_id: str, key_prefix: str) -> None:
    with st.popover("Report", use_container_width=True):
        reason = st.selectbox(
            "Reason",
            [
                "Harassment",
                "Hate or stereotyping",
                "Personal information",
                "Sexual or unsafe contact",
                "Self-harm or violence",
                "Misinformation",
                "Other",
            ],
            key=f"{key_prefix}_report_reason",
        )
        if st.button("Send report", key=f"{key_prefix}_report_button", use_container_width=True):
            store.report(content_type, content_id, reason)
            st.success("Report added to the local demo review queue.")


def post_by_id(post_id: str | None, posts: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not post_id:
        return None
    return next((post for post in posts if post["id"] == post_id), None)


def is_own_post(post: dict[str, Any]) -> bool:
    return post.get("pseudonym") in {
        st.session_state.profile_pseudonym,
        st.session_state.anonymous_alias,
    }


def render_incoming_invitation_banner() -> None:
    token = st.session_state.get("incoming_invite_token")
    if not token:
        return
    invitation = store.get_invitation(str(token))
    if not invitation:
        st.warning("This invitation link is unavailable or no longer active.")
        st.button("Dismiss invitation", on_click=dismiss_incoming_invite, use_container_width=True)
        return

    topic_label = TOPIC_LABELS.get(invitation["topic"], invitation["topic"])
    st.markdown(
        f"""
        <div class="invite-banner">
          <div class="invite-banner-kicker">You were invited to share a perspective</div>
          <div class="invite-banner-title">{html.escape(invitation['post_text'])}</div>
          <div class="invite-banner-meta">Invited by {html.escape(invitation['inviter'])} · {html.escape(topic_label)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    view_col, respond_col, dismiss_col = st.columns([1, 1.2, 0.9])
    view_col.button(
        "View conversation",
        key=f"view_invite_{token}",
        on_click=go_to,
        args=("Threads", invitation["post_id"], None),
        use_container_width=True,
    )
    respond_col.button(
        "Respond now",
        key=f"respond_invite_{token}",
        type="primary",
        on_click=go_to,
        args=("Write", invitation["post_id"], "Share a perspective"),
        use_container_width=True,
    )
    dismiss_col.button(
        "Dismiss",
        key=f"dismiss_invite_{token}",
        on_click=dismiss_incoming_invite,
        use_container_width=True,
    )


def render_invitation_workspace(post: dict[str, Any], key_prefix: str) -> None:
    invitation = store.create_invitation(post["id"], post["pseudonym"])
    share_link = build_invitation_link(invitation["token"])
    st.markdown(
        f"""
        <div class="invite-card">
          <div class="section-eyebrow" style="margin-top:0;">Share link created</div>
          <div class="invite-card-prompt">{html.escape(post['text'])}</div>
          <div class="microcopy">Anyone with this link can open the prompt, enter the protected demo, and respond.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.code(share_link, language=None, wrap_lines=True)
    render_copy_link_button(share_link, f"{key_prefix}_{post['id']}")
    st.link_button("Open invitation preview", share_link, use_container_width=True)

    contacts = store.list_contacts(st.session_state.profile_pseudonym)
    st.markdown('<div class="section-eyebrow">Share with friend list</div>', unsafe_allow_html=True)
    if contacts:
        contact_names = [contact["contact_pseudonym"] for contact in contacts]
        selected = st.multiselect(
            "Choose friends",
            contact_names,
            key=f"{key_prefix}_invite_friends_{post['id']}",
            placeholder="Select one or more friends",
        )
        if st.button(
            "Send in-app invitation",
            key=f"{key_prefix}_send_invites_{post['id']}",
            type="primary",
            disabled=not selected,
            use_container_width=True,
        ):
            for recipient in selected:
                store.send_invitation(invitation["id"], recipient, "in_app")
            st.success(f"Invitation sent to {len(selected)} friend{'s' if len(selected) != 1 else ''}.")
    else:
        st.info("Your friend list is empty. Use “Say Hello!” under a perspective or responder profile to add someone, or share the link externally.")


def render_perspective_card(
    reply: dict[str, Any],
    key_prefix: str,
    fallback_region: str = "Region not shared",
) -> None:
    person = person_details(reply["pseudonym"], fallback_region)
    supported = store.has_supported_reply(reply["id"], st.session_state.profile_pseudonym)
    support_count = int(reply.get("support_count", 0))
    comments = reply.get("comments", [])
    is_self = reply["pseudonym"].casefold() == st.session_state.profile_pseudonym.casefold()

    with st.container(border=True):
        st.markdown(
            f"""
            <div class="perspective-head">
              <div class="person-avatar">{html.escape(reply['pseudonym'][:1].upper())}</div>
              <div>
                <div class="response-name">{html.escape(reply['pseudonym'])}</div>
                <div class="microcopy">{html.escape(person['broad_region'])}{' · ' + html.escape(', '.join(person['languages'])) if person['languages'] else ''}</div>
              </div>
            </div>
            <div class="perspective-body">{html.escape(reply['text'])}</div>
            <div class="response-note">one personal perspective · not authority for a whole group</div>
            """,
            unsafe_allow_html=True,
        )

        support_col, reply_col, hello_col, report_col = st.columns([1.05, 1, 1.15, 0.9])
        support_col.button(
            f"{'Supported' if supported else 'Support'} · {support_count}",
            key=f"{key_prefix}_support_{reply['id']}",
            on_click=toggle_reply_support_action,
            args=(reply["id"],),
            type="primary" if supported else "secondary",
            use_container_width=True,
        )
        with reply_col:
            with st.popover("Reply", use_container_width=True):
                st.caption(f"Your comment will appear directly under {reply['pseudonym']}’s perspective.")
                with st.form(f"{key_prefix}_comment_form_{reply['id']}", clear_on_submit=True):
                    comment_text = st.text_area(
                        "Reply to this perspective",
                        key=f"{key_prefix}_comment_text_{reply['id']}",
                        max_chars=800,
                        height=110,
                        placeholder="Thank you for sharing. Could you explain...",
                    )
                    comment_submitted = st.form_submit_button("Add reply", type="primary", use_container_width=True)
                if comment_submitted:
                    if not comment_text.strip():
                        st.warning("Write a reply before posting.")
                    else:
                        scan = brain.guard.scan(comment_text)
                        if scan.allowed:
                            store.add_reply_comment(reply["id"], st.session_state.profile_pseudonym, comment_text.strip())
                            st.success("Reply added under the perspective.")
                            st.rerun()
                        else:
                            st.warning(scan.user_message)
                            if scan.suggested_rewrite:
                                st.info(scan.suggested_rewrite)
        hello_col.button(
            "Say Hello!" if not is_self else "Your perspective",
            key=f"{key_prefix}_hello_{reply['id']}",
            disabled=is_self,
            on_click=start_chat_with,
            args=(
                reply["pseudonym"],
                person["broad_region"],
                tuple(person["languages"]),
                "perspective",
            ),
            use_container_width=True,
        )
        with report_col:
            render_report_controls("reply", reply["id"], f"{key_prefix}_reply_{reply['id']}")

        if comments:
            st.markdown('<div class="nested-thread-label">Replies to this perspective</div>', unsafe_allow_html=True)
            for comment in comments:
                st.markdown(
                    f"""
                    <div class="nested-comment">
                      <div class="nested-comment-author">{html.escape(comment['pseudonym'])}</div>
                      <div>{html.escape(comment['text'])}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


def render_prompt_card(
    post: dict[str, Any],
    key_prefix: str,
    show_reply_preview: bool = False,
    show_actions: bool = True,
) -> None:
    topic_label = TOPIC_LABELS.get(post["topic"], post["topic"])
    replies = post.get("replies", [])
    is_saved = post["id"] in st.session_state.saved_posts
    with st.container(border=True):
        st.markdown(
            f"""
            <div class="prompt-meta">
              <span>{html.escape(topic_label)}</span>
              <span>{html.escape(post['broad_region'])}</span>
            </div>
            <div class="prompt-text">{html.escape(post['text'])}</div>
            <div class="prompt-footer">
              <span>{len(replies)} perspective{'s' if len(replies) != 1 else ''} · open now</span>
              <span>asked by {html.escape(post['pseudonym'])}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if show_actions:
            if is_own_post(post):
                save_col, respond_col, invite_col, report_col = st.columns([1, 1.15, 1.15, 0.9])
            else:
                save_col, respond_col, report_col = st.columns([1, 1.25, 1])
                invite_col = None
            save_col.button(
                "Saved" if is_saved else "Save",
                key=f"{key_prefix}_save_{post['id']}",
                on_click=toggle_saved,
                args=(post["id"],),
                use_container_width=True,
            )
            respond_col.button(
                "Respond",
                key=f"{key_prefix}_respond_{post['id']}",
                type="primary",
                on_click=go_to,
                args=("Write", post["id"], "Share a perspective"),
                use_container_width=True,
            )
            if invite_col is not None:
                invite_col.button(
                    "Invite",
                    key=f"{key_prefix}_invite_{post['id']}",
                    on_click=toggle_invite_panel,
                    args=(post["id"],),
                    use_container_width=True,
                )
            with report_col:
                render_report_controls("post", post["id"], f"{key_prefix}_{post['id']}")
            if st.session_state.invite_post_id == post["id"] and is_own_post(post):
                with st.container(border=True):
                    render_invitation_workspace(post, f"{key_prefix}_workspace")
        if show_reply_preview and replies:
            with st.expander(f"Read {len(replies)} perspective{'s' if len(replies) != 1 else ''}"):
                for reply in replies:
                    render_perspective_card(
                        reply,
                        f"{key_prefix}_preview",
                        fallback_region="Region not shared",
                    )


def render_home(posts: list[dict[str, Any]]) -> None:
    st.markdown(
        """
        <div class="bridge-hero">
          <div class="microcopy">A calmer social space for curiosity</div>
          <h1>Bridge perspectives, not profiles.</h1>
          <p>Ask respectful questions about culture, belief, school, language, family, and daily life. AI helps frame the question and find relevant voluntary experience; people provide the perspective.</p>
          <div class="hero-pills">
            <span class="quiet-pill">moderated threads + nested replies</span>
            <span class="quiet-pill">protected demo chats</span>
            <span class="quiet-pill">no identity inference</span>
            <span class="quiet-pill">multilingual matching</span>
            <span class="quiet-pill">the app suggests · you decide</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    mode_label = "Teen demo mode" if teen_mode else "Educator / portfolio demo mode"
    st.caption(f"{mode_label} • All starter profiles and conversations are fictional. This is not a production social network.")

    stats = store.stats()
    stat_cols = st.columns(3)
    stat_cols[0].metric("Open prompts", stats["posts"])
    stat_cols[1].metric("Perspectives", stats["replies"])
    stat_cols[2].metric("Open reports", stats["open_reports"])

    if not posts:
        st.info("No demo prompts are available yet.")
        return

    st.markdown('<div class="section-eyebrow">Today\'s prompt</div>', unsafe_allow_html=True)
    render_prompt_card(posts[0], "featured", show_reply_preview=True)

    st.markdown('<div class="section-eyebrow">From your followed topics</div>', unsafe_allow_html=True)
    followed = set(st.session_state.following_topics)
    visible = [post for post in posts[1:] if post["topic"] in followed]
    if not visible:
        visible = posts[1:]
    for post in visible[:8]:
        render_prompt_card(post, "home", show_reply_preview=False)


def render_topics(posts: list[dict[str, Any]]) -> None:
    st.markdown('<div class="section-eyebrow">Browse topics</div>', unsafe_allow_html=True)
    st.markdown("## Follow the questions that feel worth sitting with")
    st.markdown(
        '<p class="section-intro">Topic subscriptions only shape this demo feed. They are not used to infer religion, ethnicity, nationality, or other sensitive identity.</p>',
        unsafe_allow_html=True,
    )
    filter_choice = st.radio("Topic filter", ["All", "Following"], horizontal=True, label_visibility="collapsed", key="topic_filter")
    counts = Counter(post["topic"] for post in posts)
    topics = list(TOPIC_LABELS)
    if filter_choice == "Following":
        topics = [topic for topic in topics if topic in st.session_state.following_topics]

    if not topics:
        st.info("You are not following any topics yet. Switch to All to choose some.")
        return

    for start in range(0, len(topics), 2):
        columns = st.columns(2)
        for offset, topic in enumerate(topics[start : start + 2]):
            with columns[offset]:
                following = topic in st.session_state.following_topics
                with st.container(border=True):
                    st.markdown(
                        f"""
                        <div class="topic-tile" style="border:0;padding:.15rem;background:transparent;min-height:130px;">
                          <div>
                            <h3>{html.escape(TOPIC_LABELS[topic])}</h3>
                            <p>{html.escape(TOPIC_DESCRIPTIONS[topic])}</p>
                          </div>
                          <div class="topic-count">{counts.get(topic, 0)} open prompts</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.button(
                        "Following" if following else "Follow",
                        key=f"follow_{topic}",
                        type="primary" if following else "secondary",
                        on_click=toggle_topic,
                        args=(topic,),
                        use_container_width=True,
                    )

    st.button(
        "Start a new prompt",
        type="primary",
        use_container_width=True,
        on_click=go_to,
        args=("Write", None, "Ask a question"),
    )


def render_identity_controls() -> None:
    st.markdown('<div class="section-eyebrow">Before you post</div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown("#### How you appear")
        st.radio("Post as", ["Handle", "Anonymous"], horizontal=True, key="post_identity")
        st.checkbox("Show my broad region on this post", key="show_region_tag")
        st.caption("A different anonymous alias can be used for this session. Exact location and school information are never requested.")


def render_recommendation(profile: dict[str, Any], topic: dict[str, Any], rank: int) -> None:
    with st.container(border=True):
        name_col, score_col = st.columns([4, 1])
        with name_col:
            st.markdown(f"### {rank}. {html.escape(profile['pseudonym'])}")
            st.caption(f"{profile['broad_region']} • {', '.join(profile['languages'])}")
            st.write(profile["match_reason"])
            st.write("Voluntary topics: " + ", ".join(profile["expertise_tags"]))
            st.caption(profile["perspective_note"])
        with score_col:
            st.metric("Match", f"{profile['score']:.0%}")
        st.markdown(
            f'<div class="score-track"><div class="score-fill" style="width:{max(0.0, min(1.0, profile["score"])) * 100:.1f}%"></div></div>',
            unsafe_allow_html=True,
        )
        with st.expander("Why this ranking?"):
            breakdown = pd.DataFrame(
                {
                    "Component": ["Semantic relevance", "Language fit", "Demo reliability prior", "Feedback learner"],
                    "Raw score": [
                        profile["semantic_score"],
                        profile["language_score"],
                        profile["reliability_score"],
                        profile["bandit_score"],
                    ],
                    "Maximum weight": ["70%", "10%", "10%", "10%"],
                }
            )
            st.dataframe(breakdown, hide_index=True, use_container_width=True)
            st.caption(f"Feedback observations for this topic/profile pair: {int(profile['bandit_observations'])}")
        helpful_col, not_match_col, hello_col = st.columns([1, 1, 1.05])
        if helpful_col.button("Helpful match", key=f"helpful_{profile['id']}_{topic['topic']}", use_container_width=True):
            brain.feedback(profile["id"], topic["topic"], True)
            st.toast("Feedback recorded. It can affect only 10% of future ranking.")
        if not_match_col.button("Not a match", key=f"not_match_{profile['id']}_{topic['topic']}", use_container_width=True):
            brain.feedback(profile["id"], topic["topic"], False)
            st.toast("Feedback recorded. Fixed safety rules cannot be changed by feedback.")
        hello_col.button(
            "Say Hello!",
            key=f"hello_match_{profile['id']}_{topic['topic']}",
            on_click=start_chat_with,
            args=(
                profile["pseudonym"],
                profile["broad_region"],
                tuple(profile["languages"]),
                "recommended_responder",
            ),
            use_container_width=True,
        )


def render_ask_mode() -> None:
    st.markdown('<div class="section-eyebrow">Host a conversation</div>', unsafe_allow_html=True)
    st.markdown("## Ask the kind of question you wish someone would ask")
    st.markdown(
        '<p class="section-intro">Open enough that different people can answer, specific enough to invite a real story. Autocomplete retrieves only from approved synthetic examples.</p>',
        unsafe_allow_html=True,
    )

    question = st.text_area(
        "Your prompt",
        key="ask_question",
        height=150,
        max_chars=1200,
        placeholder="Example: How do students feel about school uniforms, and why do opinions differ?",
    )

    suggestions = brain.completer.suggest(question, limit=4) if question.strip() else []
    if suggestions:
        st.markdown('<div class="section-eyebrow">Possible complete questions</div>', unsafe_allow_html=True)
        suggestion_columns = st.columns(2)
        for index, suggestion in enumerate(suggestions):
            suggestion_columns[index % 2].button(
                suggestion["text"],
                key=f"suggestion_{index}_{abs(hash(suggestion['text']))}",
                use_container_width=True,
                on_click=use_question_suggestion,
                args=(suggestion["text"],),
            )

    action_col, clear_col = st.columns(2)
    analyze_clicked = action_col.button("Review prompt and find perspectives", type="primary", use_container_width=True)
    clear_col.button("Clear", use_container_width=True, on_click=clear_question)

    if analyze_clicked:
        if not question.strip():
            st.warning("Write a question before asking the AI modules to review it.")
        else:
            st.session_state.analysis_result = brain.analyze(question, st.session_state.profile_languages or ["Any"])
            st.session_state.last_analyzed_text = question

    analysis = st.session_state.analysis_result
    if not analysis or st.session_state.last_analyzed_text != question:
        st.markdown(
            '<div class="ai-trace">AI sequence: first-pass safety → topic routing → semantic matching → explainable ranking</div>',
            unsafe_allow_html=True,
        )
        return

    safety = analysis["safety"]
    if not safety["allowed"]:
        st.markdown(
            f"""
            <div class="pause-card">
              <div class="pause-title">A word or detail in this prompt may land differently than you mean.</div>
              <div class="pause-body">{html.escape(safety['user_message'])}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        for reason in safety.get("reasons", []):
            st.caption(f"• {reason}")
        if safety.get("suggested_rewrite"):
            st.info(safety["suggested_rewrite"])
            st.button(
                "Use respectful rewrite",
                key="use_respectful_rewrite",
                on_click=use_question_suggestion,
                args=(safety["suggested_rewrite"],),
            )
        return

    topic = analysis["topic"]
    topic_col, confidence_col, backend_col = st.columns(3)
    topic_col.metric("Predicted topic", topic["label"])
    confidence_col.metric("Routing confidence", f"{topic['confidence']:.0%}")
    backend_col.metric("Matching mode", "Deep multilingual" if "transformer" in analysis["embedding_backend"] else "Lightweight")
    if topic["uncertain"]:
        st.warning("The topic classifier is uncertain. Treat this label as a routing hint, not a fact.")
    st.success("The prompt passed the prototype safety rules. Production use would still require human moderation.")

    st.markdown('<div class="section-eyebrow">Suggested responders</div>', unsafe_allow_html=True)
    st.caption("Recommendations use voluntary experience tags and language preferences. The app does not infer religion, ethnicity, or precise location.")
    for rank, profile in enumerate(analysis["recommendations"], start=1):
        render_recommendation(profile, topic, rank)

    render_identity_controls()
    publish_ack = st.checkbox(
        "I understand that replies are personal perspectives and may need correction or moderation.",
        key="publish_ack",
    )
    if st.button("Publish prompt", disabled=not publish_ack, type="primary", use_container_width=True):
        post_id = store.add_post(effective_identity(), effective_region(), topic["topic"], question.strip())
        st.session_state.active_post_id = post_id
        st.session_state.invite_post_id = post_id
        st.session_state.pending_clear_question = True
        st.session_state.pending_nav = "Threads"
        st.success("Prompt published. Its invitation workspace is ready.")
        st.rerun()

    st.markdown(
        '<div class="microcopy" style="text-align:center;margin-top:1rem;">the app suggests · you decide</div>',
        unsafe_allow_html=True,
    )


def render_response_mode(posts: list[dict[str, Any]]) -> None:
    st.markdown('<div class="section-eyebrow">Share a perspective</div>', unsafe_allow_html=True)
    st.markdown("## Tell one true-to-you story, not a rule for everyone")
    st.markdown(
        '<p class="section-intro">Use phrases such as “in my family,” “at my school,” or “in my experience,” and make room for variation.</p>',
        unsafe_allow_html=True,
    )
    if not posts:
        st.info("There are no prompts to answer yet.")
        return

    post_ids = [post["id"] for post in posts]
    if st.session_state.active_post_id not in post_ids:
        st.session_state.active_post_id = post_ids[0]
    selected_id = st.selectbox(
        "Choose a prompt",
        post_ids,
        key="active_post_id",
        format_func=lambda post_id: next(
            (post["text"][:92] + ("…" if len(post["text"]) > 92 else "") for post in posts if post["id"] == post_id),
            "Prompt",
        ),
    )
    selected = post_by_id(selected_id, posts)
    if selected:
        render_prompt_card(selected, "compose", show_reply_preview=False, show_actions=False)

    response = st.text_area(
        "Your story",
        key=f"compose_response_{selected_id}",
        height=190,
        max_chars=1200,
        placeholder="In my experience... Experiences can differ because...",
    )
    render_identity_controls()
    if st.button("Review and share story", type="primary", use_container_width=True):
        if not response.strip():
            st.warning("Write a perspective before posting.")
            return
        scan = brain.guard.scan(response)
        if scan.allowed:
            store.add_reply(selected_id, effective_identity(), response.strip())
            st.session_state.pending_nav = "Threads"
            st.success("Perspective published to the local demo thread.")
            st.rerun()
        else:
            message_class = "pause-card" if scan.severity not in {"urgent", "block"} else "pause-card"
            st.markdown(
                f"""
                <div class="{message_class}">
                  <div class="pause-title">Pause before sharing this story.</div>
                  <div class="pause-body">{html.escape(scan.user_message)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if scan.suggested_rewrite:
                st.info(scan.suggested_rewrite)


def render_write(posts: list[dict[str, Any]]) -> None:
    mode = st.radio(
        "Compose mode",
        ["Ask a question", "Share a perspective"],
        horizontal=True,
        key="compose_mode",
        label_visibility="collapsed",
    )
    if mode == "Ask a question":
        render_ask_mode()
    else:
        render_response_mode(posts)


def render_threads(posts: list[dict[str, Any]]) -> None:
    st.markdown('<div class="section-eyebrow">Connected, reportable conversations</div>', unsafe_allow_html=True)
    st.markdown("## Perspectives stay connected to the question")
    st.markdown(
        '<p class="section-intro">Support useful perspectives, reply directly underneath them, say hello to a contributor, or invite friends to answer your own prompt. Contact details and off-platform moves remain blocked.</p>',
        unsafe_allow_html=True,
    )
    filter_col, topic_col = st.columns([1, 1.4])
    thread_filter = filter_col.radio("View", ["All", "Saved"], horizontal=True, key="thread_filter")
    topic_filter = topic_col.selectbox(
        "Topic",
        ["all"] + list(TOPIC_LABELS),
        format_func=lambda value: "All topics" if value == "all" else TOPIC_LABELS[value],
        key="thread_topic_filter",
    )
    visible = [post for post in posts if topic_filter == "all" or post["topic"] == topic_filter]
    if thread_filter == "Saved":
        visible = [post for post in visible if post["id"] in st.session_state.saved_posts]
    if st.session_state.active_post_id:
        visible.sort(key=lambda item: item["id"] != st.session_state.active_post_id)
    if not visible:
        st.info("No prompts match this view yet.")
        return

    for post in visible:
        expanded = post["id"] in {st.session_state.active_post_id, st.session_state.invite_post_id}
        with st.expander(
            f"{TOPIC_LABELS.get(post['topic'], post['topic'])} · {post['text'][:92]}{'…' if len(post['text']) > 92 else ''}",
            expanded=expanded,
        ):
            st.caption(f"Asked by {post['pseudonym']} • {post['broad_region']}")
            st.markdown(f"### {html.escape(post['text'])}")

            if is_own_post(post):
                save_col, respond_col, invite_col, report_col = st.columns([1, 1.2, 1.15, 0.9])
            else:
                save_col, respond_col, report_col = st.columns([1, 1.2, 0.9])
                invite_col = None
            save_col.button(
                "Saved" if post["id"] in st.session_state.saved_posts else "Save",
                key=f"thread_save_{post['id']}",
                on_click=toggle_saved,
                args=(post["id"],),
                use_container_width=True,
            )
            respond_col.button(
                "Write a response",
                key=f"thread_respond_{post['id']}",
                type="primary",
                on_click=go_to,
                args=("Write", post["id"], "Share a perspective"),
                use_container_width=True,
            )
            if invite_col is not None:
                invite_col.button(
                    "Invite responders",
                    key=f"thread_invite_{post['id']}",
                    on_click=toggle_invite_panel,
                    args=(post["id"],),
                    use_container_width=True,
                )
            with report_col:
                render_report_controls("post", post["id"], f"thread_{post['id']}")

            if st.session_state.invite_post_id == post["id"] and is_own_post(post):
                with st.container(border=True):
                    render_invitation_workspace(post, "thread")

            st.markdown('<div class="section-eyebrow">Perspectives</div>', unsafe_allow_html=True)
            if not post.get("replies"):
                st.caption("No perspectives yet. Invite a friend or write the first response.")
            for reply in post.get("replies", []):
                render_perspective_card(
                    reply,
                    "thread",
                    fallback_region="Region not shared",
                )

            quick_reply = st.text_area(
                "Add your perspective",
                key=f"thread_reply_{post['id']}",
                max_chars=1200,
                placeholder="In my experience... Experiences can vary because...",
            )
            if st.button("Review and reply", key=f"thread_reply_button_{post['id']}", use_container_width=True):
                if not quick_reply.strip():
                    st.warning("Write a perspective before posting.")
                else:
                    scan = brain.guard.scan(quick_reply)
                    if scan.allowed:
                        store.add_reply(post["id"], st.session_state.profile_pseudonym, quick_reply.strip())
                        st.success("Perspective published to the local demo thread.")
                        st.rerun()
                    else:
                        st.warning(scan.user_message)
                        if scan.suggested_rewrite:
                            st.info(scan.suggested_rewrite)


def render_friends(posts: list[dict[str, Any]]) -> None:
    owner = st.session_state.profile_pseudonym
    contacts = store.list_contacts(owner)
    received = store.list_received_invitations(owner)
    own_posts = [post for post in posts if is_own_post(post)]

    st.markdown('<div class="section-eyebrow">Friend and contact list</div>', unsafe_allow_html=True)
    st.markdown("## Continue a thoughtful conversation")
    st.markdown(
        '<p class="section-intro">“Say Hello!” adds a fictional demo profile to this list and opens an in-app chat. Invite a friend to answer one of your prompts without sharing private contact information.</p>',
        unsafe_allow_html=True,
    )
    metric_cols = st.columns(3)
    metric_cols[0].metric("Friends", len(contacts))
    metric_cols[1].metric("Invitations", len(received))
    metric_cols[2].metric("Your prompts", len(own_posts))

    friends_tab, invitations_tab, discover_tab = st.tabs(["Friends", "Invitations", "Discover people"])

    with friends_tab:
        if not contacts:
            st.info("No friends yet. Open a perspective or Discover people, then choose “Say Hello!”")
        for contact in contacts:
            with st.container(border=True):
                st.markdown(
                    f"""
                    <div class="contact-row">
                      <div class="person-avatar">{html.escape(contact['contact_pseudonym'][:1].upper())}</div>
                      <div>
                        <div class="response-name">{html.escape(contact['contact_pseudonym'])}</div>
                        <div class="microcopy">{html.escape(contact['broad_region'])}{' · ' + html.escape(contact['languages']) if contact['languages'] else ''}</div>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                invite_col, chat_col = st.columns([1.15, 1])
                with invite_col:
                    with st.popover("Invite response", use_container_width=True):
                        if own_posts:
                            selected_post_id = st.selectbox(
                                "Choose one of your prompts",
                                [post["id"] for post in own_posts],
                                format_func=lambda post_id: next(
                                    (post["text"][:90] + ("…" if len(post["text"]) > 90 else "") for post in own_posts if post["id"] == post_id),
                                    "Prompt",
                                ),
                                key=f"friend_post_{contact['id']}",
                            )
                            selected_post = post_by_id(selected_post_id, own_posts)
                            if st.button(
                                "Send invitation",
                                key=f"friend_send_{contact['id']}",
                                type="primary",
                                use_container_width=True,
                            ):
                                assert selected_post is not None
                                send_contact_invitation(
                                    selected_post["id"],
                                    selected_post["pseudonym"],
                                    contact["contact_pseudonym"],
                                )
                                st.success("Invitation sent in the demo.")
                        else:
                            st.info("Publish a prompt before inviting a friend to respond.")
                            st.button(
                                "Write a prompt",
                                key=f"friend_write_{contact['id']}",
                                on_click=go_to,
                                args=("Write", None, "Ask a question"),
                                use_container_width=True,
                            )
                chat_col.button(
                    "Chat",
                    key=f"friend_chat_{contact['id']}",
                    type="primary",
                    on_click=open_existing_chat,
                    args=(contact["contact_pseudonym"],),
                    use_container_width=True,
                )

    with invitations_tab:
        if not received:
            st.info("No in-app invitations have been sent to your current pseudonym.")
        for invitation in received:
            with st.container(border=True):
                st.markdown(f"**{html.escape(invitation['inviter'])} invited you to respond**")
                st.write(invitation["post_text"])
                st.caption(TOPIC_LABELS.get(invitation["topic"], invitation["topic"]))
                view_col, respond_col = st.columns(2)
                view_col.button(
                    "View thread",
                    key=f"received_view_{invitation['recipient_id']}",
                    on_click=go_to,
                    args=("Threads", invitation["post_id"], None),
                    use_container_width=True,
                )
                respond_col.button(
                    "Respond now",
                    key=f"received_respond_{invitation['recipient_id']}",
                    type="primary",
                    on_click=go_to,
                    args=("Write", invitation["post_id"], "Share a perspective"),
                    use_container_width=True,
                )

    with discover_tab:
        contact_names = {contact["contact_pseudonym"] for contact in contacts}
        candidates = [
            profile
            for profile in FICTIONAL_PROFILES
            if profile["pseudonym"] not in contact_names
            and profile["pseudonym"].casefold() != owner.casefold()
        ]
        if not candidates:
            st.success("You have greeted every fictional responder in this demo.")
        for profile in candidates:
            with st.container(border=True):
                st.markdown(f"### {html.escape(profile['pseudonym'])}")
                st.caption(f"{profile['broad_region']} • {', '.join(profile['languages'])}")
                st.write("Voluntary topics: " + ", ".join(profile["expertise_tags"]))
                st.caption(profile["perspective_note"])
                st.button(
                    "Say Hello!",
                    key=f"discover_hello_{profile['id']}",
                    type="primary",
                    on_click=start_chat_with,
                    args=(
                        profile["pseudonym"],
                        profile["broad_region"],
                        tuple(profile["languages"]),
                        "discover",
                    ),
                    use_container_width=True,
                )


def render_chat(posts: list[dict[str, Any]]) -> None:
    owner = st.session_state.profile_pseudonym
    contacts = store.list_contacts(owner)
    st.markdown('<div class="section-eyebrow">Separated chat screen</div>', unsafe_allow_html=True)
    st.markdown("## One-to-one, in-app conversations")
    st.markdown(
        '<p class="section-intro">This demo chat is pseudonymous, safety-scanned, and reportable. Do not share phone numbers, emails, social handles, school names, exact locations, or requests to move off-platform.</p>',
        unsafe_allow_html=True,
    )
    if not contacts:
        st.info("Your friend list is empty. Choose “Say Hello!” under a perspective or on the Friends page first.")
        st.button("Discover people", type="primary", on_click=go_to, args=("Friends",), use_container_width=True)
        return

    contact_names = [contact["contact_pseudonym"] for contact in contacts]
    if st.session_state.active_chat_contact not in contact_names:
        st.session_state.active_chat_contact = contact_names[0]
    selected = st.selectbox(
        "Conversation",
        contact_names,
        key="active_chat_contact",
    )
    contact = next(item for item in contacts if item["contact_pseudonym"] == selected)

    st.markdown(
        f"""
        <div class="chat-header">
          <div class="person-avatar">{html.escape(selected[:1].upper())}</div>
          <div>
            <div class="chat-title">Chat with {html.escape(selected)}</div>
            <div class="microcopy">{html.escape(contact['broad_region'])}{' · ' + html.escape(contact['languages']) if contact['languages'] else ''}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    messages = store.list_messages(owner, selected)
    with st.container(border=True):
        if not messages:
            st.caption("No messages yet. Start with a respectful hello.")
        for message in messages:
            mine = message["sender"].casefold() == owner.casefold()
            bubble_class = "chat-bubble mine" if mine else "chat-bubble theirs"
            sender_label = "You" if mine else message["sender"]
            message_col, report_col = st.columns([6, 1])
            with message_col:
                st.markdown(
                    f"""
                    <div class="{bubble_class}">
                      <div class="chat-sender">{html.escape(sender_label)}</div>
                      <div>{html.escape(message['text'])}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with report_col:
                render_report_controls("message", message["id"], f"message_{message['id']}")

    with st.form(f"chat_form_{selected}", clear_on_submit=True):
        message_text = st.text_area(
            "Message",
            max_chars=800,
            height=110,
            placeholder="Ask a respectful follow-up question...",
        )
        send_message = st.form_submit_button("Send message", type="primary", use_container_width=True)
    if send_message:
        if not message_text.strip():
            st.warning("Write a message before sending.")
        else:
            scan = brain.guard.scan(message_text)
            if scan.allowed:
                store.add_message(owner, selected, message_text.strip())
                st.rerun()
            else:
                st.warning(scan.user_message)
                if scan.suggested_rewrite:
                    st.info(scan.suggested_rewrite)

    own_posts = [post for post in posts if is_own_post(post)]
    if own_posts:
        with st.expander(f"Invite {selected} to answer one of your prompts"):
            selected_post_id = st.selectbox(
                "Prompt",
                [post["id"] for post in own_posts],
                format_func=lambda post_id: next(
                    (post["text"][:95] + ("…" if len(post["text"]) > 95 else "") for post in own_posts if post["id"] == post_id),
                    "Prompt",
                ),
                key=f"chat_invite_post_{selected}",
            )
            selected_post = post_by_id(selected_post_id, own_posts)
            if st.button("Send invitation in chat", key=f"chat_invite_{selected}", use_container_width=True):
                assert selected_post is not None
                send_contact_invitation(selected_post["id"], selected_post["pseudonym"], selected)
                invitation = store.create_invitation(selected_post["id"], selected_post["pseudonym"])
                store.add_message(
                    owner,
                    selected,
                    f"I invited you to respond to my BridgeSpace prompt: {build_invitation_link(invitation['token'])}",
                )
                st.success("Invitation sent and added to this chat.")
                st.rerun()


def render_ai_lab() -> None:
    st.markdown('<div class="section-eyebrow">Inside the bounded AI brain</div>', unsafe_allow_html=True)
    st.markdown("## Several small systems, not a human-like mind")
    st.markdown(
        '<p class="section-intro">The prototype combines retrieval, a neural topic router, semantic matching, a constrained feedback learner, and deterministic first-pass safeguards.</p>',
        unsafe_allow_html=True,
    )
    architecture = pd.DataFrame(
        [
            {"Layer": "Machine learning", "Implementation": "Character n-gram TF-IDF retrieval", "Purpose": "Question completion from approved examples"},
            {"Layer": "Deep learning", "Implementation": "Optional multilingual sentence-transformer", "Purpose": "Semantic question-to-expertise matching"},
            {"Layer": "Neural network", "Implementation": "Two-hidden-layer PyTorch MLP", "Purpose": "Broad topic routing"},
            {"Layer": "Reinforcement learning", "Implementation": "Topic-aware Bernoulli bandit", "Purpose": "Learn whether suggestions were helpful"},
            {"Layer": "Safety", "Implementation": "Deterministic rules plus human-review design", "Purpose": "Pause or block unsafe sharing"},
        ]
    )
    st.dataframe(architecture, hide_index=True, use_container_width=True)

    backend_col, learner_col = st.columns(2)
    with backend_col:
        with st.container(border=True):
            st.markdown("#### Retrieval backend")
            st.code(brain.matcher.backend)
            if brain.matcher.backend_error:
                st.warning("The deep embedding model could not load, so the app used its TF-IDF fallback.")
                st.caption(brain.matcher.backend_error)
            else:
                st.caption("Set BRIDGESPACE_DEEP_EMBEDDINGS=1 in a capable environment to enable the multilingual model.")
    with learner_col:
        with st.container(border=True):
            st.markdown("#### Feedback learner")
            st.json(brain.bandit.summary())
            st.caption("The learner is capped at 10% of ranking and cannot alter moderation, privacy, or age controls.")

    with st.expander("Neural classifier training card"):
        st.json(brain.topic_classifier.training_metrics)
    if st.session_state.analysis_result:
        with st.expander("Latest question trace"):
            trace = st.session_state.analysis_result
            st.json(
                {
                    "safety": trace["safety"],
                    "topic": trace["topic"],
                    "embedding_backend": trace["embedding_backend"],
                    "recommended_profile_ids": [item["id"] for item in trace["recommendations"]],
                }
            )

    st.markdown('<div class="section-eyebrow">Licensed or consented data only</div>', unsafe_allow_html=True)
    st.write("Do not scrape Reddit, X, Instagram, or Facebook. Use official access methods, documented rights, and terms that cover the intended use.")
    template = pd.DataFrame(
        [
            {
                "text": "How do families welcome guests in different settings?",
                "topic": "etiquette",
                "source": "your authorized study or original content",
                "license": "CC-BY-4.0 or documented permission",
                "consent_status": "authorized",
            }
        ]
    )
    st.download_button(
        "Download authorized-data CSV template",
        template.to_csv(index=False).encode("utf-8"),
        file_name="authorized_questions_template.csv",
        mime="text/csv",
        use_container_width=True,
    )
    if not teen_mode:
        upload = st.file_uploader("Validate a CSV (educator demo; not persisted)", type=["csv"])
        if upload is not None:
            try:
                accepted, rejected = brain.importer.read_csv(upload)
                st.success(f"Accepted: {len(accepted)} • Rejected: {len(rejected)}")
                if not accepted.empty:
                    st.dataframe(accepted, hide_index=True, use_container_width=True)
                if not rejected.empty:
                    st.warning("Rejected rows")
                    st.dataframe(rejected, hide_index=True, use_container_width=True)
            except Exception as exc:
                st.error(f"CSV validation failed: {exc}")
    else:
        st.caption("CSV administration is hidden in teen mode. A real app must use authenticated staff tools.")


def render_safety() -> None:
    st.markdown('<div class="section-eyebrow">Safety by design</div>', unsafe_allow_html=True)
    st.markdown("## A portfolio MVP is not a teen-ready service")
    st.warning("Do not recruit real teenagers or collect their data without qualified legal, privacy, safeguarding, security, and trust-and-safety review.")
    included, required = st.columns(2)
    with included:
        with st.container(border=True):
            st.markdown("#### Included in this MVP")
            st.markdown(
                """
                - Neutral 13+ demo screen; age is not stored in the content database.
                - Pseudonyms and broad regions only.
                - Pseudonymous one-to-one demo chats that remain in-app, are safety-scanned, and can be reported.
                - No external contact exchange, exact location, school name, follower counts, or targeted ads.
                - Reporting controls for posts, perspectives, and chat messages, plus a local review queue.
                - Support markers, nested replies, friend/contact lists, and invitation links using fictional demo profiles.
                - Blocking for personal data, unsafe contact, sexual solicitation, threats, and crisis language.
                - Respectful rewrite suggestions for stereotype-shaped questions.
                - Explainable ranking and feedback learning capped at 10%.
                """
            )
    with required:
        with st.container(border=True):
            st.markdown("#### Required before production")
            st.markdown(
                """
                - Jurisdiction-specific age assurance, consent, privacy notices, deletion, retention, and data rights.
                - Trained human moderation, safeguarding escalation, appeals, audit logs, and incident response.
                - Specialist grooming and child sexual exploitation detection/reporting procedures.
                - Direct-message permissions, block/mute controls, conversation retention, guardian and age-policy review, and trained chat moderation.
                - Independent security testing, encryption, rate limits, recovery, and staff access controls.
                - Bias, language, cultural, accessibility, and youth-participation evaluations.
                - Fact-source, correction, and misinformation-handling systems.
                - Managed databases and authenticated staff tools instead of local SQLite.
                """
            )
    st.markdown('<div class="section-eyebrow">Emergency boundary</div>', unsafe_allow_html=True)
    st.info("The app must never present itself as emergency support. When immediate danger may exist, direct the person to local emergency services and a trusted adult, following a professionally reviewed escalation protocol.")
    st.success("AI may help route and frame a conversation. It should not decide what an entire culture believes, infer a teenager's sensitive identity, or learn around fixed safety controls.")
    st.markdown(
        f"""
        <div class="project-credit-card compact">
          <span class="mascot"></span>
          <div>
            <div class="credit-label">Project team</div>
            <div class="credit-primary">Author: {html.escape(AUTHOR_NAME)}</div>
            <div class="credit-secondary">Mentor: {html.escape(MENTOR_NAME)}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


render_topbar()
render_incoming_invitation_banner()
page = st.radio(
    "Main navigation",
    NAV_OPTIONS,
    format_func=lambda value: NAV_LABELS[value],
    horizontal=True,
    key="nav_page",
    label_visibility="collapsed",
)

posts = store.list_posts(limit=50)

if page == "Home":
    render_home(posts)
elif page == "Topics":
    render_topics(posts)
elif page == "Write":
    render_write(posts)
elif page == "Threads":
    render_threads(posts)
elif page == "Friends":
    render_friends(posts)
elif page == "Chat":
    render_chat(posts)
elif page == "AI Lab":
    render_ai_lab()
else:
    render_safety()

st.markdown(
    f"""
    <div class="project-credit-card">
      <span class="mascot"></span>
      <div>
        <div class="credit-label">BridgeSpace project credits</div>
        <div class="credit-primary">Author: {html.escape(AUTHOR_NAME)}</div>
        <div class="credit-secondary">Mentor: {html.escape(MENTOR_NAME)}</div>
      </div>
    </div>
    <div class="microcopy" style="text-align:center;margin-top:1rem;">BridgeSpace · fictional portfolio data · reportable threads and protected demo chats</div>
    """,
    unsafe_allow_html=True,
)
