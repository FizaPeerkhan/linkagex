from flask import Flask, request, jsonify  # type: ignore[import-not-found]
from flask_cors import CORS  # type: ignore[import-not-found]

from werkzeug.security import generate_password_hash, check_password_hash

from database import get_db_connection

from services.nlp_service import analyze_complaint
from services.linkage_service import find_related_cases


# ============================================================
# FLASK APP
# ============================================================

app = Flask(__name__)

CORS(app)

# Allowed investigator organizations
ALLOWED_ORGANIZATIONS = {
    "Police Department": [
        "mahapolice.gov.in",
        "gov.in",
        "nic.in",
    ],
    "Cyber Crime Department": [
        "mahapolice.gov.in",
        "gov.in",
        "nic.in",
    ],
}


def verify_investigator(organization_name, email):

    if organization_name not in ALLOWED_ORGANIZATIONS:
        return False

    email_domain = email.split("@")[-1].lower()

    allowed_domains = [
        domain.lower()
        for domain in ALLOWED_ORGANIZATIONS[organization_name]
    ]

    return email_domain in allowed_domains

# ============================================================
# HOME
# ============================================================

@app.route("/")
def home():

    return jsonify({
        "status": "success",
        "message": "LinkageX backend is running"
    })


# ============================================================
# REGISTER
# ============================================================


@app.route("/api/register", methods=["POST"])
def register():

    try:
        data = request.get_json()

        if not data:
            return jsonify({
                "success": False,
                "message": "No JSON data received"
            }), 400

        # Get registration details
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

        # Validate role
        if role not in ["citizen", "investigator"]:
            return jsonify({
                "success": False,
                "message": "Invalid account role."
            }), 400

        # Validate required fields
        if not all([
            full_name, email, mobile_number,
            age_group, profession, city_region, password
        ]):
            return jsonify({
                "success": False,
                "message": "Please fill all required fields."
            }), 400

        verification_status = None

        # Investigator verification
        if role == "investigator":

            if not organization_name:
                return jsonify({
                    "success": False,
                    "message": "Organization name is required."
                }), 400

            if not verify_investigator(organization_name, email):
                return jsonify({
                    "success": False,
                    "message": "Organization or official email is not recognized."
                }), 403

            verification_status = "verified"

        # Database connection
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)

        # Check existing email
        cursor.execute(
            "SELECT id FROM users WHERE email = %s",
            (email,)
        )

        if cursor.fetchone():
            cursor.close()
            conn.close()

            return jsonify({
                "success": False,
                "message": "An account with this email already exists."
            }), 409

        # Hash password
        password_hash = generate_password_hash(password)

        # Insert user
        cursor.execute(
            """
            INSERT INTO users (
                full_name, email, mobile_number,
                age_group, profession, city_region,
                preferred_language, password_hash,
                role, organization_name, verification_status
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                full_name, email, mobile_number,
                age_group, profession, city_region,
                preferred_language, password_hash,
                role,
                organization_name if role == "investigator" else None,
                verification_status
            )
        )

        conn.commit()

        cursor.close()
        conn.close()

        return jsonify({
            "success": True,
            "message": "Registration successful."
        }), 201

    except Exception as e:

        print("Registration error:", str(e))

        return jsonify({
            "success": False,
            "message": "Registration failed."
        }), 500


        # ----------------------------------------------------
        # Connect to database
        # ----------------------------------------------------

        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)

        # ----------------------------------------------------
        # Check whether email already exists
        # ----------------------------------------------------

        cursor.execute(
            "SELECT id FROM users WHERE email = %s",
            (email,)
        )

        existing_user = cursor.fetchone()

        if existing_user:

            cursor.close()
            conn.close()

            return jsonify({
                "success": False,
                "message": "An account with this email already exists."
            }), 409

        # ----------------------------------------------------
        # Hash password
        # ----------------------------------------------------

        password_hash = generate_password_hash(password)

        # ----------------------------------------------------
        # Insert new citizen
        # ----------------------------------------------------

        cursor.execute(
            """
            INSERT INTO users
            (
                full_name,
                email,
                mobile_number,
                age_group,
                profession,
                city_region,
                preferred_language,
                password_hash,
                role
            )
            VALUES
            (
                %s, %s, %s, %s, %s,
                %s, %s, %s, %s
            )
            """,
            (
                full_name,
                email,
                mobile_number,
                age_group,
                profession,
                city_region,
                preferred_language,
                password_hash,
                "citizen"
            )
        )

        conn.commit()

        cursor.close()
        conn.close()

        return jsonify({
            "success": True,
            "message": "Registration successful."
        }), 201

    except Exception as e:

        print("Registration error:", str(e))

        return jsonify({
            "success": False,
            "message": "Registration failed."
        }), 500


# ============================================================
# LOGIN
# ============================================================

@app.route("/api/login", methods=["POST"])
def login():

    try:

        data = request.get_json()

        if not data:
            return jsonify({
                "success": False,
                "message": "No JSON data received"
            }), 400

        email = data.get("email", "").strip().lower()
        password = data.get("password", "")

        if not email or not password:

            return jsonify({
                "success": False,
                "message": "Email and password are required."
            }), 400

        # ----------------------------------------------------
        # Connect to database
        # ----------------------------------------------------

        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)

        # ----------------------------------------------------
        # Find user by email
        # ----------------------------------------------------

        cursor.execute(
            """
            SELECT
                id,
                full_name,
                email,
                mobile_number,
                age_group,
                profession,
                city_region,
                preferred_language,
                password_hash,
                role,
                organization_name,
                verification_status
            FROM users
            WHERE email = %s
            """,
            (email,)
        )

        user = cursor.fetchone()

        cursor.close()
        conn.close()

        # ----------------------------------------------------
        # Check account
        # ----------------------------------------------------

        if not user:

            return jsonify({
                "success": False,
                "message": "Invalid email or password."
            }), 401

        # ----------------------------------------------------
        # Verify password
        # ----------------------------------------------------

        if not check_password_hash(
            user["password_hash"],
            password
        ):

            return jsonify({
                "success": False,
                "message": "Invalid email or password."
            }), 401


                # ----------------------------------------------------
        # Verify investigator account
        # ----------------------------------------------------

        if user["role"] == "investigator":

            if user["verification_status"] != "verified":

                return jsonify({
                    "success": False,
                    "message": "Your investigator account is not verified."
                }), 403

            
        # ----------------------------------------------------
        # Never send password hash to frontend
        # ----------------------------------------------------

        user.pop("password_hash", None)

        return jsonify({
            "success": True,
            "message": "Login successful.",
            "user": user
        })

    except Exception as e:

        print("Login error:", str(e))

        return jsonify({
            "success": False,
            "message": "Login failed."
        }), 500

# ============================================================
# NLP ANALYSIS
# ============================================================

@app.route(
    "/api/analyze",
    methods=["POST"]
)
def analyze():

    try:

        data = request.get_json()

        if not data:

            return jsonify({
                "status": "error",
                "message": "No JSON data received"
            }), 400

        complaint_text = data.get(
            "complaint_text",
            ""
        ).strip()

        if not complaint_text:

            return jsonify({
                "status": "error",
                "message": "Complaint text is required"
            }), 400

        result = analyze_complaint(
            complaint_text
        )

        return jsonify({
            "status": "success",
            "data": result
        })

    except Exception as e:

        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500


# ============================================================
# CASE LINKAGE
# ============================================================

@app.route(
    "/api/linkage",
    methods=["POST"]
)
def linkage():

    try:

        data = request.get_json()

        if not data:

            return jsonify({
                "status": "error",
                "message": "No JSON data received"
            }), 400

        # ----------------------------------------------------
        # The frontend sends the structured incident
        # produced by the NLP stage.
        # ----------------------------------------------------

        incident = data.get(
            "incident",
            data
        )

        if not incident:

            return jsonify({
                "status": "error",
                "message": "Incident data is required"
            }), 400

        # ----------------------------------------------------
        # Run historical case linkage
        # ----------------------------------------------------

        results = find_related_cases(
            incident,
            top_k=5
        )

        # ----------------------------------------------------
        # Return results
        # ----------------------------------------------------

        return jsonify({

            "status": "success",

            "match_count": len(results),

            "results": results
        })

    except Exception as e:

        print(
            "Linkage error:",
            str(e)
        )

        return jsonify({

            "status": "error",

            "message": str(e)

        }), 500


# ============================================================
# RUN SERVER
# ============================================================

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )