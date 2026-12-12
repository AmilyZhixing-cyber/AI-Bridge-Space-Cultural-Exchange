# Model card — BridgeSpace MVP

## Intended use

Assist users in phrasing respectful cross-cultural questions, route questions to a broad topic, and recommend fictional responder profiles with relevant voluntary expertise tags. This is an educational prototype.

## Components

1. **Autocomplete:** character n-gram TF-IDF nearest-neighbor retrieval over original synthetic questions.
2. **Topic classifier:** a small PyTorch MLP with two hidden layers trained on synthetic topic labels.
3. **Semantic matcher:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` when available; character TF-IDF fallback otherwise.
4. **Feedback learner:** a topic/profile Bernoulli bandit whose contribution is capped at 10% of the ranking score.
5. **Safety guard:** deterministic patterns and rewrite prompts. It is not a comprehensive moderation model.

## Prohibited use

- Determining or inferring a user's religion, ethnicity, sexuality, health, immigration status, political views, or other sensitive identity.
- Deciding disciplinary, educational, legal, immigration, employment, credit, or healthcare outcomes.
- Treating a recommended responder as an authenticated representative of a group.
- Autonomous crisis intervention, law-enforcement referral, or child-protection decisions.
- Training on scraped platform content without rights and documented permission.

## Known limitations

- The tiny synthetic topic dataset is not representative.
- The classifier may be confidently wrong, especially for mixed-topic or unsupported languages.
- Embedding models can reproduce social and linguistic bias.
- Feedback can create popularity effects; the cap limits but does not eliminate them.
- Rule patterns are incomplete and can be evaded.
- No factuality verification or source ranking is included.

## Evaluation required before a pilot

Measure safety recall and precision, false-positive burden, cross-language quality, subgroup disparities, ranking diversity, stereotype amplification, privacy leakage, adversarial robustness, report handling, and human-moderator agreement. Include teenagers, caregivers, educators, cultural experts, disability advocates, and safeguarding specialists in participatory evaluation.
