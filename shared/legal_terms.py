from __future__ import annotations

LEGAL_CONCEPTS: dict[str, dict[str, list[str]]] = {
    "article14": {
        "triggers": [
            "article 14",
            "equality",
            "equal protection",
            "classification",
            "differentia",
            "rational nexus",
            "arbitrary",
            "arbitrariness",
        ],
        "keywords": [
            "article",
            "14",
            "equality",
            "classification",
            "differentia",
            "nexus",
            "arbitrariness",
            "nonarbitrary",
        ],
        "rewrite_terms": [
            "Article 14",
            "reasonable classification",
            "intelligible differentia",
            "rational nexus",
            "arbitrariness",
        ],
    },
    "article19_speech": {
        "triggers": [
            "article 19",
            "free speech",
            "freedom of speech",
            "expression",
            "reasonable restriction",
            "public order",
            "defamation",
            "criticism",
            "dissent",
            "censorship",
        ],
        "keywords": [
            "article",
            "19",
            "speech",
            "expression",
            "restriction",
            "public",
            "order",
            "defamation",
            "sovereignty",
            "criticism",
            "dissent",
            "censorship",
        ],
        "rewrite_terms": [
            "Article 19(1)(a)",
            "Article 19(2)",
            "reasonable restrictions",
            "public order",
            "defamation",
            "criticism of government",
        ],
    },
    "privacy": {
        "triggers": [
            "privacy",
            "surveillance",
            "data protection",
            "data privacy",
            "personal liberty",
            "informational privacy",
            "proportionality",
        ],
        "keywords": [
            "privacy",
            "liberty",
            "dignity",
            "autonomy",
            "surveillance",
            "proportionality",
            "legitimate",
            "safeguards",
        ],
        "rewrite_terms": [
            "right to privacy",
            "Article 21",
            "proportionality",
            "legitimate state aim",
            "procedural safeguards",
        ],
    },
    "bail": {
        "triggers": [
            "bail",
            "non-bailable",
            "release from custody",
            "pre trial liberty",
        ],
        "keywords": [
            "bail",
            "liberty",
            "seriousness",
            "tampering",
            "evidence",
            "absconding",
            "justice",
        ],
        "rewrite_terms": [
            "bail",
            "seriousness of accusation",
            "tampering with evidence",
            "risk of absconding",
            "interests of justice",
        ],
    },
    "anticipatory_bail": {
        "triggers": [
            "anticipatory bail",
            "pre-arrest",
            "before arrest",
            "section 438",
            "arrest protection",
        ],
        "keywords": [
            "anticipatory",
            "bail",
            "prearrest",
            "section",
            "438",
            "liberty",
            "cooperation",
            "accusation",
        ],
        "rewrite_terms": [
            "anticipatory bail",
            "pre-arrest protection",
            "Section 438 CrPC",
            "cooperation with investigation",
            "misuse of accusation",
        ],
    },
    "fir": {
        "triggers": [
            "fir",
            "first information report",
            "cognizable complaint",
            "register complaint",
            "record complaint",
            "section 154",
            "police refuse",
            "refuse to record",
        ],
        "keywords": [
            "fir",
            "first",
            "information",
            "report",
            "cognizable",
            "complaint",
            "police",
            "record",
            "refuse",
            "section",
            "154",
            "registration",
        ],
        "rewrite_terms": [
            "FIR",
            "mandatory registration",
            "cognizable offence",
            "Section 154 CrPC",
            "register information",
        ],
    },
    "arrest_safeguards": {
        "triggers": [
            "arrest memo",
            "custodial",
            "custody",
            "relative informed",
            "medical examination",
            "dk basu",
            "arrest safeguards",
        ],
        "keywords": [
            "arrest",
            "memo",
            "relative",
            "custody",
            "medical",
            "inspection",
            "transparency",
            "detainee",
        ],
        "rewrite_terms": [
            "D K Basu safeguards",
            "arrest memo",
            "inform relative",
            "medical examination",
            "custodial transparency",
        ],
    },
    "natural_justice": {
        "triggers": [
            "hear the other side",
            "audi alteram partem",
            "fair hearing",
            "opportunity of hearing",
            "notice before action",
            "blacklisting",
        ],
        "keywords": [
            "notice",
            "hearing",
            "reply",
            "representation",
            "fairness",
            "blacklisting",
            "audi",
        ],
        "rewrite_terms": [
            "audi alteram partem",
            "notice",
            "opportunity of hearing",
            "reply to allegations",
            "natural justice",
        ],
    },
    "bias": {
        "triggers": [
            "judge in own cause",
            "nemo judex",
            "bias",
            "conflict of interest",
            "recusal",
        ],
        "keywords": [
            "bias",
            "conflict",
            "interest",
            "recusal",
            "impartiality",
            "nemo",
            "judex",
        ],
        "rewrite_terms": [
            "nemo judex in causa sua",
            "bias",
            "conflict of interest",
            "impartial decision-maker",
            "recusal",
        ],
    },
    "contract_interpretation": {
        "triggers": [
            "contract interpretation",
            "contract",
            "contracts",
            "commercial language",
            "commercial purpose",
            "business efficacy",
            "intention of parties",
            "plain meaning",
            "wording",
            "disputed",
        ],
        "keywords": [
            "contract",
            "contracts",
            "commercial",
            "language",
            "wording",
            "disputed",
            "interpretation",
            "intention",
            "business",
            "efficacy",
            "plain",
            "meaning",
        ],
        "rewrite_terms": [
            "contract interpretation",
            "commercial purpose",
            "plain meaning",
            "business efficacy",
            "intention of parties",
        ],
    },
    "specific_performance": {
        "triggers": [
            "specific performance",
            "force performance",
            "ready and willing",
            "damages enough",
            "equitable relief",
        ],
        "keywords": [
            "specific",
            "performance",
            "ready",
            "willing",
            "damages",
            "equitable",
            "discretion",
        ],
        "rewrite_terms": [
            "specific performance",
            "readiness and willingness",
            "damages adequate remedy",
            "equitable discretion",
        ],
    },
    "injunction": {
        "triggers": [
            "injunction",
            "temporary restraint",
            "interim order",
            "prima facie",
            "balance of convenience",
            "irreparable harm",
        ],
        "keywords": [
            "injunction",
            "prima",
            "facie",
            "balance",
            "convenience",
            "irreparable",
            "harm",
        ],
        "rewrite_terms": [
            "interim injunction",
            "prima facie case",
            "balance of convenience",
            "irreparable harm",
        ],
    },
}


def detect_concepts(text: str) -> list[str]:
    lowered = text.lower()
    matched: list[str] = []
    for concept, payload in LEGAL_CONCEPTS.items():
        if any(trigger in lowered for trigger in payload["triggers"]):
            matched.append(concept)
    return matched


def keywords_for_concepts(concepts: list[str]) -> set[str]:
    keywords: set[str] = set()
    for concept in concepts:
        keywords.update(LEGAL_CONCEPTS.get(concept, {}).get("keywords", []))
    return keywords


def concept_alignment_adjustment(query: str, candidate_text: str) -> float:
    query_lower = query.lower()
    candidate_lower = candidate_text.lower()
    query_concepts = set(detect_concepts(query))
    candidate_concepts = set(detect_concepts(candidate_text))
    adjustment = 0.0

    if query_concepts and candidate_concepts and not (query_concepts & candidate_concepts):
        adjustment -= 0.1

    if "bail" in query_concepts and "anticipatory_bail" not in query_concepts:
        if any(term in candidate_lower for term in ["anticipatory bail", "pre-arrest", "section 438"]):
            adjustment -= 0.22
        if any(
            phrase in candidate_lower
            for phrase in [
                "seriousness of the accusation",
                "tampering with evidence",
                "risk of absconding",
                "interests of justice",
            ]
        ):
            adjustment += 0.18

    if "anticipatory_bail" in query_concepts and any(
        phrase in candidate_lower
        for phrase in [
            "gravity of the accusation",
            "applicant's conduct",
            "risk of fleeing",
            "influencing witnesses",
            "custodial interrogation",
            "cooperation with the investigation",
        ]
    ):
        adjustment += 0.16

    if "fir" in query_concepts and any(
        phrase in candidate_lower
        for phrase in [
            "section 154",
            "cognizable offence",
            "registered as an fir",
            "reduced to writing",
            "mandatory registration",
        ]
    ):
        adjustment += 0.18

    if "arrest_safeguards" in query_concepts and any(
        phrase in candidate_lower
        for phrase in [
            "arrest memo",
            "inform a friend or relative",
            "place of detention",
            "medical examination",
            "custodial abuse",
        ]
    ):
        adjustment += 0.16

    if "natural_justice" in query_concepts and any(
        phrase in candidate_lower
        for phrase in [
            "notice",
            "opportunity to respond",
            "opportunity of hearing",
            "fair opportunity",
            "blacklisting",
        ]
    ):
        adjustment += 0.16

    if "bias" in query_concepts and any(
        phrase in candidate_lower
        for phrase in [
            "judge in their own cause",
            "nemo judex",
            "conflict of interest",
            "impartial",
            "bias",
        ]
    ):
        adjustment += 0.16

    return adjustment


def rewrite_terms_for_query(text: str) -> list[str]:
    concepts = detect_concepts(text)
    seen: set[str] = set()
    terms: list[str] = []
    for concept in concepts:
        for term in LEGAL_CONCEPTS.get(concept, {}).get("rewrite_terms", []):
            lowered = term.lower()
            if lowered in seen:
                continue
            seen.add(lowered)
            terms.append(term)
    return terms
