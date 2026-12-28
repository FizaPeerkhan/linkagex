
"""Crime pattern exploration over V3 cases, with filters."""

from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from statistics import median

from services.cluster_service import FILTERS, filter_options, matches
from services.linkage_service import CASES, number


DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
SLOTS = ["00-04", "04-08", "08-12", "12-16", "16-20", "20-24"]

AGES = ["18_25", "26_35", "36_45", "46_60", "ABOVE_60"]


def safe_text(value):
    """Return a clean string for optional dataset fields."""
    if value is None:
        return ""
    return str(value).strip()


def parse_datetime(value):
    """Safely parse an ISO date/time value."""
    value = safe_text(value)

    if not value:
        return None

    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (ValueError, TypeError):
        return None


def parse_date(value):
    """Safely parse an ISO date value."""
    value = safe_text(value)

    if not value:
        return None

    try:
        return date.fromisoformat(value[:10])
    except (ValueError, TypeError):
        return None


def grid(pairs, columns=None, row_limit=8, column_limit=6):
    """
    Build a cross-tabulation.

    Each cell contains a count and a percentage of its row total.
    """
    counts = Counter(
        (safe_text(a), safe_text(b))
        for a, b in pairs
        if safe_text(a) and safe_text(b)
    )

    row_totals = Counter()
    column_totals = Counter()

    for (row_name, column_name), count in counts.items():
        row_totals[row_name] += count
        column_totals[column_name] += count

    row_names = [
        name for name, _ in row_totals.most_common(row_limit)
    ]

    if columns is None:
        columns = [
            name for name, _ in column_totals.most_common(column_limit)
        ]

    result_rows = []

    for row_name in row_names:
        total = row_totals[row_name]
        values = [counts[(row_name, col)] for col in columns]

        percentages = [
            round((value / total) * 100, 1) if total else 0
            for value in values
        ]

        result_rows.append({
            "label": row_name,
            "counts": values,
            "percentages": percentages,
            "total": total,
        })

    return {
        "columns": columns,
        "rows": result_rows,
    }


def recent_change(rows, end, days=30):
    """
    Compare subcategory counts in the latest period
    against the preceding period.
    """
    if not end:
        return []

    recent_start = end - timedelta(days=days)
    previous_start = end - timedelta(days=2 * days)

    recent = Counter()
    previous = Counter()

    for row in rows:
        incident_date = parse_date(row.get("incident_date"))
        subcategory = safe_text(row.get("crime_subcategory"))

        if not incident_date or not subcategory:
            continue

        if recent_start < incident_date <= end:
            recent[subcategory] += 1

        elif previous_start < incident_date <= recent_start:
            previous[subcategory] += 1

    changes = []

    for name in set(recent) | set(previous):
        before = previous[name]
        now = recent[name]
        difference = now - before

        if before == 0:
            percentage = None if now == 0 else None
        else:
            percentage = round((difference / before) * 100, 1)

        changes.append({
            "subcategory": name,
            "before": before,
            "recent": now,
            "difference": difference,
            "percentage_change": percentage,
        })

    # Show the largest increases first.
    return sorted(
        changes,
        key=lambda item: (
            -item["difference"],
            -item["recent"],
            item["subcategory"],
        )
    )[:10]


def build_incident_timing(rows):
    """Create investigator-friendly summaries of incident start times."""

    day_counts = Counter()
    slot_counts = Counter()
    combination_counts = Counter()
    subcategory_slots = defaultdict(Counter)

    valid_count = 0

    for row in rows:
        incident_time = parse_datetime(
            row.get("incident_start_timestamp")
        )

        if not incident_time:
            continue

        valid_count += 1

        day = DAYS[incident_time.weekday()]
        slot = SLOTS[incident_time.hour // 4]
        subcategory = safe_text(row.get("crime_subcategory"))

        day_counts[day] += 1
        slot_counts[slot] += 1
        combination_counts[(day, slot)] += 1

        if subcategory:
            subcategory_slots[subcategory][slot] += 1

    if not valid_count:
        return {
            "valid_count": 0,
            "missing_count": len(rows),
            "peak_day": None,
            "peak_slot": None,
            "peak_combination": None,
            "subcategory_peaks": [],
            "observations": [],
        }

    peak_day, peak_day_count = day_counts.most_common(1)[0]
    peak_slot, peak_slot_count = slot_counts.most_common(1)[0]
    (peak_combo_day, peak_combo_slot), peak_combo_count = (
        combination_counts.most_common(1)[0]
    )

    def percentage(count, total):
        return round(count * 100 / total, 1) if total else 0

    # Most frequent time interval for each subcategory.
    subcategory_peaks = []

    for subcategory, counts in subcategory_slots.items():
        slot, count = counts.most_common(1)[0]
        total = sum(counts.values())

        subcategory_peaks.append({
            "subcategory": subcategory,
            "peak_slot": slot,
            "case_count": count,
            "total_with_time": total,
            "percentage": percentage(count, total),
        })

    subcategory_peaks.sort(
        key=lambda item: (
            -item["case_count"],
            item["subcategory"],
        )
    )

    # Build observations from actual counts.
    observations = [
        (
            f"{peak_day} has the highest number of recorded incident "
            f"starts ({peak_day_count} of {valid_count}, "
            f"{percentage(peak_day_count, valid_count)}%)."
        ),
        (
            f"The {peak_slot} interval has the highest number of "
            f"recorded incident starts ({peak_slot_count} of "
            f"{valid_count}, {percentage(peak_slot_count, valid_count)}%)."
        ),
        (
            f"{peak_combo_day}, {peak_combo_slot} is the most frequent "
            f"day-and-time combination ({peak_combo_count} of "
            f"{valid_count}, {percentage(peak_combo_count, valid_count)}%)."
        ),
    ]

    return {
        "valid_count": valid_count,
        "missing_count": len(rows) - valid_count,

        "peak_day": {
            "label": peak_day,
            "count": peak_day_count,
            "percentage": percentage(peak_day_count, valid_count),
        },

        "peak_slot": {
            "label": peak_slot,
            "count": peak_slot_count,
            "percentage": percentage(peak_slot_count, valid_count),
        },

        "peak_combination": {
            "day": peak_combo_day,
            "slot": peak_combo_slot,
            "count": peak_combo_count,
            "percentage": percentage(peak_combo_count, valid_count),
        },

        "subcategory_peaks": subcategory_peaks[:10],
        "observations": observations,
    }


def get_patterns(args):
    """Generate filtered crime-pattern summaries."""

    filters = {
        key: safe_text(args.get(key))
        for key in FILTERS
    }

    # Main result set: all selected filters apply.
    rows = [
        row for row in CASES.values()
        if matches(row, filters)
    ]

    # Comparison set: ignore only the From date.
    # Other filters, including To date, remain active.
    comparison_filters = {
        **filters,
        "date_from": "",
    }

    comparison_rows = [
        row for row in CASES.values()
        if matches(row, comparison_filters)
    ]

    available_dates = [
        parse_date(row.get("incident_date"))
        for row in comparison_rows
    ]

    available_dates = [
        value for value in available_dates
        if value is not None
    ]

    period_end = max(available_dates) if available_dates else None

    # 1. Victim age group by crime subcategory.
    age_pairs = [
        (
            row.get("crime_subcategory"),
            row.get("victim_age_group"),
        )
        for row in rows
        if safe_text(row.get("victim_age_group")) in AGES
    ]

    # 2. Profession by crime subcategory.
    profession_pairs = [
        (
            row.get("crime_subcategory"),
            row.get("victim_profession"),
        )
        for row in rows
        if safe_text(row.get("victim_profession"))
        and safe_text(row.get("victim_profession")) != "NOT_APPLICABLE"
    ]

    # 3. City by crime subcategory.
    location_pairs = [
        (
            row.get("crime_subcategory"),
            row.get("incident_city"),
        )
        for row in rows
    ]

    # 4. Day of week by time of day.
    
    # Incident timing.
    time_pairs = []

    for row in rows:
        incident_time = parse_datetime(
            row.get("incident_start_timestamp")
        )

        if incident_time:
            time_pairs.append((
                DAYS[incident_time.weekday()],
                SLOTS[incident_time.hour // 4],
            ))

    incident_timing = build_incident_timing(rows)


    # 5. Communication channel by crime subcategory.
    channel_pairs = [
        (
            row.get("crime_subcategory"),
            row.get("primary_communication_channel"),
        )
        for row in rows
    ]

    # 6. Communication sequences.
    sequences = Counter()

    for row in rows:
        sequence = safe_text(row.get("communication_sequence"))

        if "->" in sequence:
            sequence = sequence.replace("->", " → ")
            sequences[sequence] += 1

    # 7. Financial loss by subcategory.
    losses = defaultdict(list)

    for row in rows:
        amount = number(row.get("total_amount_lost"))
        subcategory = safe_text(row.get("crime_subcategory"))

        if amount is not None and amount > 0 and subcategory:
            losses[subcategory].append(amount)

    money = []

    for subcategory, amounts in losses.items():
        money.append({
            "subcategory": subcategory,
            "case_count": len(amounts),
            "median_loss": round(median(amounts), 2),
            "total_loss": round(sum(amounts), 2),
        })

    money.sort(
        key=lambda item: item["total_loss"],
        reverse=True,
    )

    # 8. Recent change.
    changes = (
        recent_change(comparison_rows, period_end)
        if period_end else []
    )

    return {
        "total": len(rows),

        "who": grid(age_pairs, columns=AGES),
        "age_known": len(age_pairs),

        "profession": grid(
            profession_pairs,
            row_limit=8,
            column_limit=6,
        ),

        "where": grid(
            location_pairs,
            row_limit=8,
            column_limit=6,
        ),

        "when": grid(
            time_pairs,
            columns=SLOTS,
            row_limit=7,
        ),

        "timing": incident_timing,

        "channels": grid(
            channel_pairs,
            row_limit=8,
            column_limit=8,
        ),

        "sequences": [
            {"sequence": name, "count": count}
            for name, count in sequences.most_common(8)
        ],

        "money": money[:10],

        "period_end": (
            period_end.isoformat()
            if period_end else ""
        ),

        "changes": changes,

        "options": filter_options(),
    }
