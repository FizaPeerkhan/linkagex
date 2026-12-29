"""Rows for the case repository: V3 dataset cases plus website submissions."""
from functools import lru_cache

from database.db import get_connection
from services.linkage_service import CASES, IDENTIFIER_INDEX, json_list

STATUS = {"SUBMITTED": "New", "NEW": "New", "UNDER_INVESTIGATION": "Under Review", "UNDER_REVIEW": "Under Review",
          "CLOSED": "Resolved",
          "RESOLVED": "Resolved", "FLAGGED": "Flagged"}


def nice(code):
    return str(code or "").replace("_", " ").title()


@lru_cache(maxsize=1)
def dataset_rows():
    linked = {}
    for ids in IDENTIFIER_INDEX.values():
        for case_id in ids:
            linked.setdefault(case_id, set()).update(ids - {case_id})
    return [{
        "id": cid, "category": nice(r["crime_category"]), "type": nice(r["crime_subcategory"]),
        "date": r["incident_date"], "status": "", "links": len(linked.get(cid, ())),
        "region": r["incident_city"],
        "channels": [nice(c) for c in json_list(r["communication_channel"])],
    } for cid, r in sorted(CASES.items())]


def website_rows():
    """Cases saved in MySQL. Links are not calculated for these yet."""
    conn = get_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute("SELECT * FROM cases ORDER BY created_at DESC")
            rows = cursor.fetchall()
    finally:
        conn.close()
    return [{
        "id": r["case_id"], "category": nice(r.get("crime_category")),
        "type": nice(r.get("crime_subcategory")),
        "date": str(r.get("incident_date") or r.get("created_at") or "")[:10],
        "status": STATUS.get(r.get("status"), nice(r.get("status"))), "links": None,
        "region": r.get("victim_city") or "",
        "channels": [nice(r["communication_channel"])] if r.get("communication_channel") else [],
    } for r in rows]


def get_case_list():
    try:
        saved, available = website_rows(), True
    except Exception as error:
        print("Case list database error:", error)
        saved, available = [], False
    return {"cases": saved + dataset_rows(), "database_available": available}