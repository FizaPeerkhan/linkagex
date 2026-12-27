"""Figures for the investigator dashboard. Nothing here is mock data."""
from collections import Counter
from functools import lru_cache

from database.db import get_connection
from services.cluster_service import get_clusters
from services.linkage_service import CASES, IDENTIFIER_INDEX, json_list


def top(values, limit=8):
    return Counter(v for v in values if v).most_common(limit)


@lru_cache(maxsize=1)
def dataset_stats():
    rows = list(CASES.values())
    charts = {title: top(r[column] for r in rows) for title, column in [
        ("Crime category", "crime_category"), ("Crime subcategory", "crime_subcategory"),
        ("Reported deception method", "deception_method"), ("State", "incident_state"),
        ("District", "incident_district"), ("City", "incident_city"),
        ("Victim age group", "victim_age_group"), ("Victim profession", "victim_profession")]}
    charts["Communication channel"] = top(c for r in rows for c in json_list(r["communication_channel"]))
    linked = set()
    for ids in IDENTIFIER_INDEX.values():
        if len(ids) > 1:
            linked.update(ids)
    clusters = {}
    for method in ("geo", "st"):
        result = get_clusters(method)
        found = result["clusters"]
        clusters[method] = {"count": len(found), "cases": sum(c["count"] for c in found),
                            "largest": [[c["name"], c["count"]] for c in found[:5]]}
    months = sorted(Counter(r["incident_date"][:7] for r in rows if r["incident_date"]).items())
    last_date = max((r["incident_date"] for r in rows), default="")
    return {"total": len(rows), "charts": charts, "months": months, "last_date": last_date, "identifier_linked": len(linked),
            "clusters": clusters}


def status_counts():
    """Statuses of cases saved in MySQL, or None if the database is unavailable."""
    try:
        conn = get_connection()
        try:
            with conn.cursor() as cursor:
                cursor.execute("SELECT status, COUNT(*) AS n FROM cases GROUP BY status")
                return {r["status"]: r["n"] for r in cursor.fetchall()}
        finally:
            conn.close()
    except Exception as error:
        print("Dashboard database error:", error)
        return None


def get_dashboard():
    return {**dataset_stats(), "statuses": status_counts()}