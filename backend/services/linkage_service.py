"""Cross-complaint linkage for LinkageX (V3 schema).

Cascade: complaints sharing an attacker identifier come first (most shared values
first), then BM25 over complaint_text fills the remaining slots.
To move to MySQL later, change only load_cases().
"""
import json
import math
import os
import re
from collections import Counter, defaultdict

import pandas as pd

DATASET_PATH = os.environ.get(
    "LINKAGEX_DATASET_PATH",
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "data", "LINKAGEX_MASTER_CASES_V3.csv",
    ),
)

K1, B = 1.5, 0.75
# Extracted identifiers with role "unclear" are not used as evidence.
QUERY_ROLES = {"attacker"}

# V3 column -> (extractor key, label shown to the investigator)
IDENTIFIER_FIELDS = {
    "attacker_phone_numbers": ("phones", "Phone number"),
    "attacker_email_addresses": ("emails", "Email address"),
    "attacker_upi_ids": ("upi_ids", "UPI ID"),
    "attacker_urls": ("urls", "URL"),
    "attacker_domains": ("domains", "Domain"),
    "attacker_social_media_handles": ("social_media_ids", "Social handle"),
    "attacker_bank_accounts": ("bank_accounts", "Bank account"),
    "attacker_ifsc_codes": ("ifsc_codes", "IFSC code"),
    "attacker_ip_addresses": ("ip_addresses", "IP address"),
    "attacker_crypto_wallets": ("crypto_wallets", "Crypto wallet"),
    "other_attacker_identifiers": ("other_attacker_identifiers", "Other identifier"),
}


def load_cases():
    """Return historical cases as a DataFrame with V3 column names."""
    return pd.read_csv(DATASET_PATH, dtype=str, keep_default_na=False)


def json_list(value):
    if isinstance(value, list):
        return value
    text = str(value or "").strip()
    if text.startswith("["):
        return json.loads(text)
    return [text] if text else []


def normalize_identifier(column, value):
    text = str(value).strip().lower()
    if column == "attacker_phone_numbers":
        return re.sub(r"\D", "", text)[-10:]
    if column == "attacker_urls":
        return text.rstrip("/")
    if column == "attacker_social_media_handles":
        return text.lstrip("@")
    return text


def tokenize(text):
    return [t for t in re.findall(r"[a-z0-9]+", str(text or "").lower()) if len(t) > 2]


# ---------------- index ----------------
print("Loading LinkageX historical cases...")
CASES = {row["complaint_id"]: row for row in load_cases().to_dict("records")}

IDENTIFIER_INDEX = defaultdict(set)   # (column, value) -> case ids
POSTINGS = defaultdict(list)          # token -> [(case id, frequency)]
DOC_LENGTH = {}

for case_id, row in CASES.items():
    for column in IDENTIFIER_FIELDS:
        for value in json_list(row.get(column)):
            IDENTIFIER_INDEX[(column, normalize_identifier(column, value))].add(case_id)
    counts = Counter(tokenize(row.get("complaint_text")))
    DOC_LENGTH[case_id] = sum(counts.values())
    for token, frequency in counts.items():
        POSTINGS[token].append((case_id, frequency))

TOTAL = len(CASES)
AVERAGE_LENGTH = sum(DOC_LENGTH.values()) / max(TOTAL, 1)
IDF = {t: math.log(1 + (TOTAL - len(p) + 0.5) / (len(p) + 0.5)) for t, p in POSTINGS.items()}
print(f"Historical cases loaded: {TOTAL}")


# ---------------- query ----------------
def query_identifiers(incident):
    """Set of (V3 column, value) pairs that may be used as evidence."""
    found = set()
    for column, (key, _) in IDENTIFIER_FIELDS.items():
        # V3-style keys hold confirmed attacker values; extractor keys carry roles.
        items = [(v, True) for v in json_list(incident.get(column))]
        for item in json_list(incident.get(key)):
            if isinstance(item, dict):
                items.append((item.get("value"), str(item.get("role", "")).lower() in QUERY_ROLES))
            else:
                items.append((item, True))  # typed or corrected by a person
        for value, usable in items:
            if usable and value:
                found.add((column, normalize_identifier(column, value)))
    return found


def identifier_matches(identifiers, exclude):
    matches = defaultdict(list)
    for key in sorted(identifiers):
        for case_id in IDENTIFIER_INDEX.get(key, ()):
            if case_id != exclude:
                matches[case_id].append(key)
    return matches


def bm25_scores(text, exclude):
    scores = defaultdict(float)
    for token in sorted(set(tokenize(text))):
        for case_id, f in POSTINGS.get(token, ()):
            if case_id != exclude:
                norm = K1 * (1 - B + B * DOC_LENGTH[case_id] / AVERAGE_LENGTH)
                scores[case_id] += IDF[token] * f * (K1 + 1) / (f + norm)
    return scores


def self_score(text):
    """BM25 score the query would get against itself, used to scale scores to 0-1."""
    counts = Counter(tokenize(text))
    length = sum(counts.values())
    norm = K1 * (1 - B + B * length / AVERAGE_LENGTH) if AVERAGE_LENGTH else K1
    unseen = math.log(1 + (TOTAL + 0.5) / 0.5)
    return sum(IDF.get(t, unseen) * f * (K1 + 1) / (f + norm) for t, f in counts.items())


def rank(incident, top_k):
    exclude = str(incident.get("complaint_id") or incident.get("case_id") or "")
    matches = identifier_matches(query_identifiers(incident), exclude)
    scores = bm25_scores(incident.get("complaint_text"), exclude)
    ordered = sorted(matches, key=lambda c: (-len(matches[c]), c))[:top_k]
    for case_id in sorted(scores, key=lambda c: (-scores[c], c)):
        if len(ordered) >= top_k:
            break
        if case_id not in matches:
            ordered.append(case_id)
    return ordered, matches, scores


# ---------------- presentation ----------------
def number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def case_summary(row):
    text = row.get("complaint_text", "")
    return {
        "crime_category": row.get("crime_category") or None,
        "crime_subcategory": row.get("crime_subcategory") or None,
        "incident_date": row.get("incident_date") or None,
        "location": ", ".join(x for x in (row.get("incident_city"), row.get("incident_state")) if x) or None,
        "amount_lost": number(row.get("total_amount_lost")),
        "currency": row.get("transaction_currency") or None,
        "channel": ", ".join(json_list(row.get("communication_channel"))) or None,
        "complaint_preview": (text[:280] + ("…" if len(text) > 280 else "")) or None,
    }


def find_related_cases(incident, top_k=5):
    if not isinstance(incident, dict):
        raise ValueError("Incident must be a dictionary")
    ordered, matches, scores = rank(incident, max(1, int(top_k)))
    ceiling = self_score(incident.get("complaint_text")) or 1.0
    query_terms = set(tokenize(incident.get("complaint_text")))
    results = []

    for case_id in ordered:
        row = CASES[case_id]
        text_score = min(1.0, scores.get(case_id, 0.0) / ceiling)
        shared = [
            {"field": IDENTIFIER_FIELDS[column][1], "value": value,
             "specificity": round(1 / len(IDENTIFIER_INDEX[(column, value)]), 4)}
            for column, value in matches.get(case_id, [])
        ]
        explanations = [f"Same {s['field']}: {s['value']}" for s in shared]
        context = []
        terms = sorted(query_terms & set(tokenize(row.get("complaint_text"))),
                       key=lambda t: (-IDF.get(t, 0), t))[:5]
        if terms:
            context.append({"field": "Similar narrative (shared words)",
                            "value": ", ".join(terms), "specificity": round(text_score, 4)})
            explanations.append(f"Similar narrative: {', '.join(terms)}")

        same_sub = bool(row.get("crime_subcategory")) and incident.get("crime_subcategory") == row.get("crime_subcategory")
        same_cat = bool(row.get("crime_category")) and incident.get("crime_category") == row.get("crime_category")
        results.append({
            "case_id": case_id,
            "score": round(text_score, 4),  # narrative overlap, not a probability
            "retrieved_by": "identifier" if shared else "bm25",
            "relationship": "Shared identifier" if shared else "Similar narrative",
            "shared_signals": explanations,
            "component_scores": {"semantic": round(text_score, 4),
                                 "crime": 1.0 if same_sub else 0.5 if same_cat else 0.0},
            "contribution_breakdown": {},
            "evidence": {"has_distinctive_evidence": bool(shared), "distinctive": shared,
                         "moderate": [], "common": context},
            "case_summary": case_summary(row),
        })
    return results


def get_case_by_id(case_id):
    row = CASES.get(str(case_id).strip())
    if row is None:
        return None
    case = {k: (v or None) for k, v in row.items() if not k.startswith(("ground_truth", "synthetic_"))}
    case.update(case_summary(row), case_id=row["complaint_id"], complaint_text=row.get("complaint_text"))
    return case