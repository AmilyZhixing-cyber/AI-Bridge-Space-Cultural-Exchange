# Contributing

Use fictional or properly licensed test data only. Never include a real minor's personal information in code, issues, screenshots, or pull requests.

Before submitting a change:

1. Run `python -m unittest discover -s tests -v`.
2. Run `python -m py_compile teen_bridge_core.py streamlit_app.py`.
3. Test both `BRIDGESPACE_DEEP_EMBEDDINGS=0` and deep-embedding mode where resources permit.
4. Add a safety test for any moderation change.
5. Document new data sources, licenses, consent, and deletion obligations.

Changes that weaken age, privacy, crisis, contact-sharing, or moderation boundaries need explicit safeguarding review.
