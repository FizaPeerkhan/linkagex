"""Citizen complaint tracking. A signed login token identifies the citizen."""
import os
import secrets

from flask import Blueprint, jsonify, request
from itsdangerous import BadData, URLSafeTimedSerializer

from database.db import get_connection

# Without LINKAGEX_SECRET, everyone must sign in again after a server restart.
serializer = URLSafeTimedSerializer(os.environ.get("LINKAGEX_SECRET") or secrets.token_hex(32))
tracking = Blueprint("tracking", __name__)


def make_token(user_id):
    return serializer.dumps(user_id)


def current_user_id():
    token = request.headers.get("Authorization", "").removeprefix("Bearer ")
    try:
        return serializer.loads(token, max_age=8 * 3600)
    except BadData:
        return None


def run(sql, values, fetch=False):
    conn = get_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute(sql, values)
            rows = cursor.fetchall() if fetch else None
        conn.commit()
        return rows
    finally:
        conn.close()


def link_case(case_id):
    """Record which signed-in user submitted a complaint."""
    user_id = current_user_id()
    print("LINK", case_id, "user:", user_id)
    if user_id:
        run("UPDATE cases SET created_by = %s WHERE case_id = %s", (user_id, case_id))


@tracking.get("/api/my-complaints")
def my_complaints():
    user_id = current_user_id()
    if not user_id:
        return jsonify({"status": "error", "message": "Please sign in again."}), 401
    # Only fields a citizen may see: no linkage results or internal notes.
    rows = run("""SELECT case_id, status, crime_subcategory, incident_date, created_at,
                         original_complaint_text
                  FROM cases WHERE created_by = %s ORDER BY created_at DESC""", (user_id,), fetch=True)
    for row in rows:
        row["incident_date"] = str(row["incident_date"] or "")
        row["created_at"] = str(row["created_at"] or "")[:10]
    return jsonify({"status": "success", "complaints": rows})