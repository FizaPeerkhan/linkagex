"""Geographical (DBSCAN) and spatiotemporal (ST-DBSCAN) clusters of V3 cases.

Same settings as the V3 evaluation: 50 km, 7 days, minimum 3 cases.
Only incident coordinates and start time are used, never ground-truth columns.
"""
import math
from collections import Counter, defaultdict, deque
from datetime import datetime
from functools import lru_cache

from services.linkage_service import CASES, json_list

EPS_KM, TIME_DAYS, MIN_SAMPLES = 50.0, 7, 3


def haversine(a, b):
    p1, p2 = math.radians(a[0]), math.radians(b[0])
    dp, dl = p2 - p1, math.radians(b[1] - a[1])
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(h))


def cluster_labels(ids, temporal):
    """Return {case id: cluster number}; -1 means noise."""
    ids = sorted(ids)
    place, when, at = {}, {}, defaultdict(list)
    for cid in ids:
        row = CASES[cid]
        try:
            point = (float(row["incident_latitude"]), float(row["incident_longitude"]))
            start = datetime.fromisoformat(row["incident_start_timestamp"])
        except (KeyError, ValueError):
            continue  # cases without a location or time cannot be clustered
        place[cid], when[cid] = point, start
        at[point].append(cid)
    near = {p: [q for q in at if haversine(p, q) <= EPS_KM] for p in at}
    limit = TIME_DAYS * 86400

    def neighbours(i):
        return [j for q in near[place[i]] for j in at[q]
                if j != i and (not temporal or abs((when[i] - when[j]).total_seconds()) <= limit)]

    adjacent = {cid: sorted(neighbours(cid)) for cid in place}
    labels, count = {}, 0
    for i in sorted(place):
        if i in labels:
            continue
        if len(adjacent[i]) + 1 < MIN_SAMPLES:
            labels[i] = -1
            continue
        count += 1
        labels[i] = count
        seeds = deque(adjacent[i])
        while seeds:
            j = seeds.popleft()
            if labels.get(j) == -1:
                labels[j] = count
            if j in labels:
                continue
            labels[j] = count
            if len(adjacent[j]) + 1 >= MIN_SAMPLES:
                seeds.extend(adjacent[j])
    return labels


def summarise(number, ids):
    rows = [CASES[i] for i in ids]
    cities = [c for c, _ in Counter(r["incident_city"] for r in rows if r["incident_city"]).most_common()]
    category = Counter(r["crime_category"] for r in rows if r["crime_category"]).most_common(1)
    dates = sorted(r["incident_start_timestamp"][:10] for r in rows)
    return {
        "id": number,
        "name": ", ".join(cities[:2]) + (f" +{len(cities) - 2}" if len(cities) > 2 else ""),
        "count": len(ids),
        "ids": ids,
        "channels": sorted({c for r in rows for c in json_list(r["communication_channel"])}),
        "regions": cities,
        "range": f"{dates[0]} to {dates[-1]}",
        "top_category": category[0][0] if category else None,
    }


FILTERS = ("crime_category", "crime_subcategory", "incident_state", "channel", "date_from", "date_to")


def matches(row, f):
    day = row["incident_start_timestamp"][:10]  # YYYY-MM-DD compares correctly as text
    return (all(not f[k] or row[k] == f[k] for k in ("crime_category", "crime_subcategory", "incident_state"))
            and (not f["channel"] or f["channel"] in json_list(row["communication_channel"]))
            and (not f["date_from"] or day >= f["date_from"])
            and (not f["date_to"] or day <= f["date_to"]))


@lru_cache(maxsize=1)
def filter_options():
    rows = CASES.values()
    values = lambda key: sorted({r[key] for r in rows if r[key]})
    return {"crime_category": values("crime_category"),
            "crime_subcategory": values("crime_subcategory"),
            "incident_state": values("incident_state"),
            "channel": sorted({c for r in rows for c in json_list(r["communication_channel"])})}


@lru_cache(maxsize=32)
def _cluster(method, *values):
    f = dict(zip(FILTERS, values))
    ids = [cid for cid, row in CASES.items() if matches(row, f)]
    labels = cluster_labels(ids, temporal=(method == "st"))
    members = defaultdict(list)
    for cid, label in sorted(labels.items()):
        members[label].append(cid)
    noise = len(members.pop(-1, []))
    clusters = sorted((summarise(n, m) for n, m in members.items()),
                      key=lambda c: (-c["count"], c["id"]))
    return {"method": method, "matching_cases": len(ids), "noise": noise, "clusters": clusters,
            "parameters": {"distance_km": EPS_KM, "min_cases": MIN_SAMPLES,
                           "days": TIME_DAYS if method == "st" else None}}


def get_clusters(method="st", filters=None):
    filters = filters or {}
    values = [str(filters.get(k) or "") for k in FILTERS]
    return {**_cluster(method, *values), "options": filter_options()}