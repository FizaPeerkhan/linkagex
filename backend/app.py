from flask import Flask, request, jsonify
from flask_cors import CORS
import uuid
import os
import json

#clusters
from services.cluster_service import get_clusters
#dashboard
from services.dashboard_service import get_dashboard

#cases repo
from services.case_list_service import get_case_list

#patterns
from services.pattern_service import get_patterns

# 1. Authentication Imports
from werkzeug.security import generate_password_hash, check_password_hash

# 2. NLP and Linkage Services
from services.nlp_service import analyze_complaint
from services.linkage_service import find_related_cases, get_case_by_id

# 3. Database Functions
from database.db import get_connection, save_case_to_db, get_all_cases_from_db, get_case_by_id_from_db

app = Flask(__name__)
CORS(app)

# ============================================================
# AUTHENTICATION HELPERS
# ============================================================
ALLOWED_ORGANIZATIONS = {
    "Police Department": ["mahapolice.gov.in", "gov.in", "nic.in"],
    "Cyber Crime Department": ["mahapolice.gov.in", "gov.in", "nic.in"],
}

def verify_investigator(organization_name, email):
    if organization_name not in ALLOWED_ORGANIZATIONS: return False
    email_domain = email.split("@")[-1].lower()
    allowed_domains = [domain.lower() for domain in ALLOWED_ORGANIZATIONS[organization_name]]
    return email_domain in allowed_domains

# ============================================================
# ML: EMPIRICAL DEMOGRAPHIC RISK ENGINE
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Navigate UP one level (..) to the root LINKAGEX folder, then into 'models'
RISK_PROFILE_PATH = os.path.join(BASE_DIR, "..", "models", "demographic_risk_profiles.json")

RISK_PROFILES = None

if os.path.exists(RISK_PROFILE_PATH):
    with open(RISK_PROFILE_PATH, 'r') as f:
        RISK_PROFILES = json.load(f)
    print("✅ Empirical Demographic Risk Engine loaded successfully!")
else:
    print(f"⚠️ CRITICAL: JSON missing! Checked path: {RISK_PROFILE_PATH}")

def map_to_broad_risk(crime_name):
    """Helper to group specific crimes into broad UI categories."""
    financial = ['Online Financial Fraud', 'Phishing', 'Account Compromise', 'Data Theft']
    harassment = ['Cyberbullying', 'Cyberstalking', 'Online Extortion', 'Online/Social Media Related Crime']
    technical = ['Malware Attack', 'Ransomware']
    
    if crime_name in financial: return 'Financial Scam Risk'
    if crime_name in harassment: return 'Social/Harassment Risk'
    if crime_name in technical: return 'Technical Attack Risk'
    return 'Other Cyber Risks'

# ============================================================
# ROUTES
# ============================================================
@app.route("/")
def home():
    return jsonify({"status": "success", "message": "LinkageX backend is running"})

@app.route("/api/register", methods=["POST"])
def register():
    try:
        data = request.get_json()
        if not data:
            return jsonify({"success": False, "message": "No JSON data received"}), 400

        # Extract data
        full_name = data.get("full_name", "").strip()
        email = data.get("email", "").strip().lower()
        mobile_number = data.get("mobile_number", "").strip()
        age_group = data.get("age_group", "").strip()
        profession = data.get("profession", "").strip()
        city_region = data.get("city_region", "").strip()
        preferred_language = data.get("preferred_language", "").strip()
        password = data.get("password", "")
        
        role = data.get("role", "citizen").strip().lower()
        organization_name = data.get("organization_name", "").strip()

        # --- CRITICAL FIX FOR CITIZENS ---
        # If the user is a citizen, completely ignore the organization field 
        # and force it to None so it doesn't break the database insert.
        if role == "citizen":
            organization_name = None
        else:
            if not organization_name:
                return jsonify({"success": False, "message": "Organization is required for investigators."}), 400

        # Validate role
        if role not in ["citizen", "investigator"]:
            return jsonify({"success": False, "message": "Invalid account role."}), 400

        # Validate required fields
        if not all([full_name, email, mobile_number, age_group, profession, city_region, password]):
            return jsonify({"success": False, "message": "Please fill all required fields."}), 400

        # City/Region Validation (Backend Safety)
        if "@" in city_region:
            return jsonify({"success": False, "message": "City/Region cannot contain an email address."}), 400

        verification_status = None

        # Investigator verification
        if role == "investigator":
            if not verify_investigator(organization_name, email):
                return jsonify({"success": False, "message": "Organization or official email is not recognized."}), 403
            verification_status = "verified"

        # Database connection
        conn = get_connection()
        cursor = conn.cursor()

        # Check existing email
        cursor.execute("SELECT id FROM users WHERE email = %s", (email,))
        if cursor.fetchone():
            cursor.close(); conn.close()
            return jsonify({"success": False, "message": "An account with this email already exists."}), 409

        # Hash password
        password_hash = generate_password_hash(password)

        # Insert user
        cursor.execute(
            """INSERT INTO users (
                full_name, email, mobile_number, age_group, profession, city_region, 
                preferred_language, password_hash, role, organization_name, verification_status
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
            (
                full_name, email, mobile_number, age_group, profession, city_region, 
                preferred_language, password_hash, role, organization_name, verification_status
            )
        )

        conn.commit()
        cursor.close()
        conn.close()

        return jsonify({"success": True, "message": "Registration successful."}), 201

    except Exception as e:
        print("Registration error:", str(e))
        return jsonify({"success": False, "message": "Registration failed."}), 500

@app.route("/api/login", methods=["POST"])
def login():
    try:
        data = request.get_json()
        if not data: return jsonify({"success": False, "message": "No JSON data received"}), 400
        email = data.get("email", "").strip().lower()
        password = data.get("password", "")
        if not email or not password: return jsonify({"success": False, "message": "Email and password are required."}), 400

        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT id, full_name, email, mobile_number, age_group, profession, city_region, preferred_language, password_hash, role, organization_name, verification_status FROM users WHERE email = %s", (email,))
        user = cursor.fetchone()
        cursor.close(); conn.close()

        if not user: return jsonify({"success": False, "message": "Invalid email or password."}), 401
        if not check_password_hash(user["password_hash"], password): return jsonify({"success": False, "message": "Invalid email or password."}), 401
        if user["role"] == "investigator" and user["verification_status"] != "verified": return jsonify({"success": False, "message": "Your investigator account is not verified."}), 403

        user.pop("password_hash", None)
        return jsonify({"success": True, "message": "Login successful.", "user": user})
    except Exception as e:
        print("Login error:", str(e))
        return jsonify({"success": False, "message": "Login failed."}), 500

@app.route("/api/analyze", methods=["POST"])
def analyze():
    try:
        data = request.get_json(silent=True)
        if not data or not data.get("complaint_text"): return jsonify({"status": "error", "message": "Complaint text is required"}), 400
        result = analyze_complaint(data["complaint_text"].strip())
        return jsonify({"status": "success", "data": result})
    except Exception as e: return jsonify({"status": "error", "message": str(e)}), 500

@app.route("/api/submit", methods=["POST"])
def submit_case():
    try:
        data = request.get_json(silent=True)
        if not data or "incident" not in data: return jsonify({"status": "error", "message": "Missing incident data"}), 400
        case_id = f"CASE-{uuid.uuid4().hex[:8].upper()}"
        data["case_id"] = case_id
        if "source_type" not in data: data["source_type"] = "CITIZEN"
        success = save_case_to_db(data)
        if success: return jsonify({"status": "success", "message": "Complaint submitted successfully", "case_id": case_id}), 201
        else: return jsonify({"status": "error", "message": "Failed to save to database"}), 500
    except Exception as e: return jsonify({"status": "error", "message": str(e)}), 500

@app.route("/api/cases", methods=["GET"])
def list_cases():
    try:
        cases = get_all_cases_from_db(limit=50)
        return jsonify({"status": "success", "total": len(cases), "cases": cases}), 200
    except Exception as e: return jsonify({"status": "error", "message": str(e)}), 500

@app.route("/api/cases/<case_id>", methods=["GET"])
def case_details(case_id):
    try:
        case = get_case_by_id(case_id) or get_case_by_id_from_db(case_id)
        if case:
            return jsonify({"status": "success", "case": case})
        return jsonify({"status": "error", "message": "Case not found"}), 404
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route("/api/linkage", methods=["POST"])
def linkage():
    try:
        data = request.get_json(silent=True)
        if not data: return jsonify({"status": "error", "message": "No data received"}), 400
        incident = data.get("incident", data)
        results = find_related_cases(incident, top_k=5)
        return jsonify({"status": "success", "match_count": len(results), "results": results})
    except Exception as e: return jsonify({"status": "error", "message": str(e)}), 500

# ============================================================
# ML: AWARENESS PROFILE ENDPOINT
# ============================================================
@app.route("/api/awareness-profile", methods=["POST"])
def get_awareness_profile():
    if not RISK_PROFILES:
        return jsonify({"status": "error", "message": "Risk profiles not loaded on server"}), 500

    try:
        data = request.get_json(silent=True) or {}

        # 1. Extract registration data
        age = data.get('age_group', 'Unknown')
        profession = data.get('profession', 'Unknown')
        
        # 2. Look up the exact demographic profile
        lookup_key = f"{age}_{profession}"
        profile_data = RISK_PROFILES.get(lookup_key, RISK_PROFILES.get("FALLBACK"))

        # 3. Sort the crimes from highest risk to lowest
        sorted_risks = sorted(profile_data.items(), key=lambda x: x[1], reverse=True)

        # 4. Group them into Broad Categories for the UI
        broad_risks = {
            'Financial Scam Risk': 0.0,
            'Social/Harassment Risk': 0.0,
            'Technical Attack Risk': 0.0,
            'Other Cyber Risks': 0.0
        }

        for crime, score in sorted_risks:
            broad_category = map_to_broad_risk(crime)
            broad_risks[broad_category] += score

        # 5. Format for Frontend (removes 0% categories)
        final_predictions = [
            {"crime_category": category, "vulnerability_score": round(score, 2)} 
            for category, score in sorted(broad_risks.items(), key=lambda x: x[1], reverse=True)
            if score > 0 
        ]

        return jsonify({
            "status": "success",
            "profile": {"age_group": age, "profession": profession},
            "ml_predictions": final_predictions 
        })

    except Exception as e:
        print(f"Empirical Engine Error: {e}")
        return jsonify({"status": "error", "message": str(e)}), 500
#clusters
@app.route("/api/clusters", methods=["GET"])
def clusters():
    method = "geo" if request.args.get("method") == "geo" else "st"
    return jsonify({"status": "success", **get_clusters(method, request.args)})

#dashboard
@app.route("/api/dashboard", methods=["GET"])
def dashboard():
    return jsonify({"status": "success", **get_dashboard()})

#cases
@app.route("/api/case-list", methods=["GET"])
def case_list():
    return jsonify({"status": "success", **get_case_list()})

#patterns
@app.route("/api/patterns", methods=["GET"])
def patterns():
    return jsonify({"status": "success", **get_patterns(request.args)})

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)