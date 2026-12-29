"""Citizen awareness: aggregated V3 reports by region, age group and profession.

Only counts leave this module, never individual complaints.
"""
from collections import Counter

from services.linkage_service import CASES

MIN_GROUP = 20  # smaller groups are not shown

# Registration form value -> V3 codes. Age bands differ, so these are nearest matches.
AGES = {"18-24": "18_25", "25-34": "26_35", "35-44": "36_45", "45-54": "46_60",
        "55-64": "46_60", "65+": "ABOVE_60"}
PROFESSIONS = {
    "student": ["STUDENT"],
    "employed": ["PRIVATE_SECTOR_EMPLOYEE", "GOVERNMENT_EMPLOYEE"],
    "self-employed": ["SELF_EMPLOYED"],
    "business owner": ["BUSINESS_OWNER"],
    "homemaker": ["HOMEMAKER"],
    "retired": ["RETIRED"],
    "unemployed": ["UNEMPLOYED"],
}
CITY_ALIASES = {"bombay": "mumbai", "bangalore": "bengaluru", "calcutta": "kolkata",
                "madras": "chennai", "gurgaon": "gurugram"}


# Codes sent by the current registration form. Older labels above still work.
AGES.update({code: code for code in ("18_25", "26_35", "36_45", "46_60", "ABOVE_60")})
JOB_CODES = ("STUDENT", "PRIVATE_SECTOR_EMPLOYEE", "GOVERNMENT_EMPLOYEE", "SELF_EMPLOYED",
             "BUSINESS_OWNER", "FARMER", "DAILY_WAGE_WORKER", "HOMEMAKER", "RETIRED", "UNEMPLOYED")
PROFESSIONS.update({code.lower(): [code] for code in JOB_CODES})


def readable(code):
    return code.replace("_", " ").capitalize() if "_" in code or code.isupper() else code


def summarise(rows, limit=5):
    total = len(rows)
    result = []
    for subcategory, n in Counter(r["crime_subcategory"] for r in rows).most_common(limit):
        methods = Counter(r["deception_method"] for r in rows
                          if r["crime_subcategory"] == subcategory and r["deception_method"])
        result.append({"crime": subcategory, "share": round(100 * n / total, 1),
                       "how": methods.most_common(1)[0][0] if methods else ""})
    return {"total": total, "crimes": result}


def find_region(text):
    """Match a typed city or region against city, then district, then state."""
    parts = [p.strip().lower() for p in str(text or "").split(",") if p.strip()]
    parts = [CITY_ALIASES.get(p, p) for p in parts]
    for column in ("incident_city", "incident_district", "incident_state"):
        for part in parts:
            rows = [r for r in CASES.values() if r[column].lower() == part]
            if rows:
                return rows[0][column], rows
    return None, []


def group(title, label, rows):
    if len(rows) < MIN_GROUP:
        return {"title": title, "label": label, "enough": False}
    return {"title": title, "label": label, "enough": True, **summarise(rows)}


def get_awareness(args):
    age = str(args.get("age_group") or "")
    profession = str(args.get("profession") or "")
    region, region_rows = find_region(args.get("city_region"))
    codes = PROFESSIONS.get(profession.lower(), [])
    everyone = list(CASES.values())
    return {
        "groups": [
            group("In your region", region or args.get("city_region") or "Not provided", region_rows),
            group("In your age group", {"18_25": "18–25", "26_35": "26–35", "36_45": "36–45", "46_60": "46–60",
                                  "ABOVE_60": "Above 60", "UNDER_18": "Under 18"}.get(age, age) or "Not provided",
                  [r for r in everyone if r["victim_age_group"] == AGES.get(age)]),
            group("In your profession", readable(profession) or "Not provided",
                  [r for r in everyone if r["victim_profession"] in codes]),
        ],
        "overall": summarise(everyone),
    }