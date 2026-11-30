import pymysql
import json

# ⚠️ UPDATE THESE WITH YOUR ACTUAL MYSQL CREDENTIALS
DB_CONFIG = {
    "host": "localhost",
    "port": 330,
    "user": "root",                 # Your MySQL username
    "password": "r00t",    # Your MySQL password
    "database": "linkagex_db",
    "cursorclass": pymysql.cursors.DictCursor
}

def get_connection():
    return pymysql.connect(**DB_CONFIG)

def save_case_to_db(case_payload):
    """
    Saves a finalized case into the 'cases' and 'case_entities' tables.
    case_payload is the JSON sent from the frontend after citizen review.
    """
    conn = get_connection()
    try:
        with conn.cursor() as cursor:
            # Extract data from the payload
            incident = case_payload.get("incident", {})
            case_id = case_payload.get("case_id")
            
            # --- 1. INSERT INTO CASES TABLE ---
            sql_case = """
                INSERT INTO cases (
                    case_id, source_type, incident_date, crime_category, crime_subcategory,
                    modus_operandi, communication_channel, victim_city, victim_state,
                    total_amount_lost, currency, transaction_reference,
                    victim_email, victim_phone, status, needs_review, confidence_level,
                    original_complaint_text, original_nlp_output, final_structured_data
                ) VALUES (
                    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
                )
            """
            
            # Safely get values, defaulting to None if missing
            cursor.execute(sql_case, (
                case_id,
                case_payload.get("source_type", "CITIZEN"),
                incident.get("incident_date"),
                incident.get("crime_category"),
                incident.get("crime_subcategory"),
                ", ".join(incident.get("modus_operandi", [])) if isinstance(incident.get("modus_operandi"), list) else incident.get("modus_operandi"),
                incident.get("channel"),
                incident.get("victim_city"),
                incident.get("victim_state"),
                incident.get("amount_lost"), # NULL if not provided (perfect for ML)
                incident.get("currency", "INR"),
                incident.get("transaction_reference"),
                incident.get("victim_email"),
                incident.get("victim_phone"),
                "SUBMITTED",
                1 if case_payload.get("needs_review", True) else 0,
                incident.get("confidence", "MEDIUM"),
                case_payload.get("complaint_text", ""),
                json.dumps(incident.get("original_nlp", {})), # If you have it
                json.dumps(incident) # The full finalized JSON
            ))

            # --- 2. INSERT INTO CASE_ENTITIES TABLE ---
            sql_entity = """
                INSERT INTO case_entities (case_id, entity_type, entity_value, role, source, verification_status)
                VALUES (%s, %s, %s, %s, %s, %s)
            """
            
            entity_mappings = [
                ("phones", "PHONE"), ("emails", "EMAIL"), ("upi_ids", "UPI"), 
                ("urls", "URL"), ("bank_accounts", "BANK_ACCOUNT"), ("ifsc_codes", "IFSC")
            ]
            
            entities_to_insert = []
            for key, db_type in entity_mappings:
                items = incident.get(key, [])
                for item in items:
                    # Handle both simple strings and dictionaries {'value': '...', 'role': '...'}
                    val = item.get("value") if isinstance(item, dict) else item
                    role = item.get("role", "UNCLEAR") if isinstance(item, dict) else "UNCLEAR"
                    
                    if val:
                        entities_to_insert.append((
                            case_id, db_type, val, role, "CITIZEN_INPUT", "UNVERIFIED"
                        ))

            if entities_to_insert:
                cursor.executemany(sql_entity, entities_to_insert)

        conn.commit()
        print(f"✅ Case {case_id} saved to MySQL successfully.")
        return True

    except Exception as e:
        conn.rollback()
        print(f"❌ Database error saving case {case_id}: {e}")
        return False
    finally:
        conn.close()
def get_all_cases_from_db(limit=50):
    conn = get_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute("""
                SELECT case_id, crime_category, crime_subcategory, total_amount_lost, 
                       victim_city, status, created_at 
                FROM cases ORDER BY created_at DESC LIMIT %s
            """, (limit,))
            return cursor.fetchall()
    finally:
        conn.close()
def get_case_by_id_from_db(case_id):
    """Fetches a single case from MySQL by its Case ID."""
    conn = get_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute("SELECT * FROM cases WHERE case_id = %s", (case_id,))
            row = cursor.fetchone()
            
            if row:
                # Parse JSON strings back into Python dictionaries for the frontend
                if isinstance(row.get('final_structured_data'), str):
                    row['final_structured_data'] = json.loads(row['final_structured_data'])
                if isinstance(row.get('original_nlp_output'), str):
                    row['original_nlp_output'] = json.loads(row['original_nlp_output'])
            return row
    finally:
        conn.close()