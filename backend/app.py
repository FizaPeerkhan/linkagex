from flask import Flask, request, jsonify
from flask_cors import CORS
import uuid

# 1. NLP and Linkage Services
from services.nlp_service import analyze_complaint
from services.linkage_service import find_related_cases, get_case_by_id

# 2. Database Functions (Notice get_case_by_id_from_db is HERE, not above)
from database.db import save_case_to_db, get_all_cases_from_db, get_case_by_id_from_db
app = Flask(__name__)
CORS(app)

# ============================================================
# HOME
# ============================================================
@app.route("/")
def home():
    return jsonify({"status": "success", "message": "LinkageX backend is running"})

# ============================================================
# NLP ANALYSIS
# ============================================================
@app.route("/api/analyze", methods=["POST"])
def analyze():
    try:
        data = request.get_json(silent=True)
        if not data or not data.get("complaint_text"):
            return jsonify({"status": "error", "message": "Complaint text is required"}), 400

        result = analyze_complaint(data["complaint_text"].strip())
        return jsonify({"status": "success", "data": result})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

# ============================================================
# SUBMIT CASE TO DATABASE (NEW!)
# ============================================================
@app.route("/api/submit", methods=["POST"])
def submit_case():
    try:
        data = request.get_json(silent=True)
        if not data or "incident" not in data:
            return jsonify({"status": "error", "message": "Missing incident data"}), 400

        # Generate a unique Case ID
        case_id = f"CASE-{uuid.uuid4().hex[:8].upper()}"
        data["case_id"] = case_id
        
        # Default to CITIZEN if not specified
        if "source_type" not in data:
            data["source_type"] = "CITIZEN"

        # Save to MySQL
        success = save_case_to_db(data)

        if success:
            return jsonify({
                "status": "success",
                "message": "Complaint submitted successfully",
                "case_id": case_id
            }), 201
        else:
            return jsonify({"status": "error", "message": "Failed to save to database"}), 500

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

# ============================================================
# INVESTIGATOR DASHBOARD: LIST ALL CASES (NEW!)
# ============================================================
@app.route("/api/cases", methods=["GET"])
def list_cases():
    try:
        # Fetch the latest 50 cases from MySQL
        cases = get_all_cases_from_db(limit=50)
        return jsonify({"status": "success", "total": len(cases), "cases": cases}), 200
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

# ============================================================
# CASE DETAILS (Existing, kept for linkage)
# ============================================================
@app.route("/api/cases/<case_id>", methods=["GET"])
def case_details(case_id):
    try:
        # 1. First, check the MySQL database (for newly submitted citizen cases)
        case = get_case_by_id_from_db(case_id)
        
        if case:
            return jsonify({"status": "success", "case": case})
        
        # 2. Fallback: If not in DB, check the historical CSV dataset (for Linkage Engine)
        from services.linkage_service import get_case_by_id as get_csv_case
        csv_case = get_csv_case(case_id)
        
        if csv_case:
            return jsonify({"status": "success", "case": csv_case})

        # 3. If it's in neither, return 404
        return jsonify({"status": "error", "message": "Case not found"}), 404
        
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

# ============================================================
# CASE LINKAGE
# ============================================================
@app.route("/api/linkage", methods=["POST"])
def linkage():
    try:
        data = request.get_json(silent=True)
        if not data:
            return jsonify({"status": "error", "message": "No data received"}), 400

        incident = data.get("incident", data)
        results = find_related_cases(incident, top_k=5)

        return jsonify({
            "status": "success",
            "match_count": len(results),
            "results": results
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

# ============================================================
# RUN SERVER
# ============================================================
if __name__ == "__main__":
    # Turn off debug=True so it doesn't reload the 20k embeddings on every save!
    app.run(host="127.0.0.1", port=5000, debug=False) 