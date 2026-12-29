"""Convert the extractor's crime labels to LINKAGEX V3 codes.

Where one label covers several V3 codes, keywords decide. If nothing fits,
both values are None so that a person chooses them at review.
"""
import re

V3 = {
    "FINANCIAL_CYBER_FRAUD": "BANK_KYC_PHISHING_FRAUD COURIER_AND_CUSTOMS_IMPERSONATION_FRAUD CREDIT_DEBIT_CARD_FRAUD DIGITAL_ARREST_FINANCIAL_SCAM FAKE_CUSTOMER_CARE_FRAUD FAKE_LOAN_ADVANCE_FEE_FRAUD FAKE_REFUND_FRAUD INTERNET_BANKING_FRAUD INVESTMENT_FRAUD JOB_FRAUD ONLINE_SHOPPING_FRAUD OTHER_FINANCIAL_CYBER_FRAUD UPI_FRAUD UTILITY_BILL_DISCONNECTION_SCAM",
    "CYBER_HARASSMENT_AND_BLACKMAIL": "IMAGE_BASED_ABUSE MORPHED_IMAGE_ABUSE ONLINE_BLACKMAIL ONLINE_THREATS SEXTORTION",
    "DATA_AND_PRIVACY_OFFENCES": "PERSONAL_DATA_LEAK_AND_MISUSE PERSONAL_DATA_THEFT PRIVACY_VIOLATION UNAUTHORISED_DATA_ACCESS",
    "IDENTITY_AND_IMPERSONATION": "BANK_OFFICIAL_IMPERSONATION FAKE_CUSTOMER_SUPPORT_IMPERSONATION FAKE_PROFILE_IMPERSONATION GOVERNMENT_OFFICIAL_IMPERSONATION IDENTITY_MISUSE ORGANIZATION_BRAND_IMPERSONATION POLICE_OFFICIAL_IMPERSONATION",
    "OTHER_CYBERCRIME": "CRYPTOCURRENCY_RELATED_CRIME MALWARE_ATTACK RANSOMWARE_ATTACK SPYWARE WEBSITE_DEFACEMENT",
    "PHISHING_AND_ACCOUNT_COMPROMISE": "CREDENTIAL_THEFT EMAIL_PHISHING OTP_THEFT SIM_SWAP_FRAUD SMS_PHISHING WHATSAPP_PHISHING",
    "SOCIAL_MEDIA_AND_ACCOUNT_ABUSE": "CYBERBULLYING CYBERSTALKING FAKE_SOCIAL_MEDIA_PROFILE SOCIAL_MEDIA_ACCOUNT_HACKING SOCIAL_MEDIA_ACCOUNT_TAKEOVER UNAUTHORISED_ACCOUNT_ACCESS",
}
CATEGORY_OF = {sub: category for category, subs in V3.items() for sub in subs.split()}

# extractor subcategory -> [(keyword pattern, V3 code)]; "" matches anything
RULES = {
    "UPI/Payment Fraud": [(r"\bkyc\b", "BANK_KYC_PHISHING_FRAUD"), (r"\brefund\b", "FAKE_REFUND_FRAUD"), ("", "UPI_FRAUD")],
    "Credit Card Fraud": [("", "CREDIT_DEBIT_CARD_FRAUD")],
    "Cryptocurrency Scams": [("", "CRYPTOCURRENCY_RELATED_CRIME")],
    "Investment/Loan Scams": [(r"\bloan\b", "FAKE_LOAN_ADVANCE_FEE_FRAUD"), (r"\binvest|\breturns\b", "INVESTMENT_FRAUD")],
    "Phishing/Fake Websites": [(r"\bkyc\b", "BANK_KYC_PHISHING_FRAUD"), (r"\bwhatsapp\b", "WHATSAPP_PHISHING"), (r"\bsms\b|text message", "SMS_PHISHING"), (r"\be-?mail", "EMAIL_PHISHING")],
    "Authority/Courier Impersonation": [(r"digital arrest", "DIGITAL_ARREST_FINANCIAL_SCAM"), (r"courier|customs|parcel|fedex", "COURIER_AND_CUSTOMS_IMPERSONATION_FRAUD"), (r"police|cbi", "POLICE_OFFICIAL_IMPERSONATION"), ("", "GOVERNMENT_OFFICIAL_IMPERSONATION")],
    "Fake Job Offers": [("", "JOB_FRAUD")],
    "Fake Shopping Websites": [("", "ONLINE_SHOPPING_FRAUD")],
    "Non-Delivery of Goods": [("", "ONLINE_SHOPPING_FRAUD")],
    "Ransomware Attack": [("", "RANSOMWARE_ATTACK")],
    "Malware": [(r"spyware|keylogger", "SPYWARE"), ("", "MALWARE_ATTACK")],
    "Morphed Images/Deepfakes": [("", "MORPHED_IMAGE_ABUSE")],
    "Fake Accounts/Impersonation": [("", "FAKE_SOCIAL_MEDIA_PROFILE")],
    "Email/Social Media Hacking": [("", "SOCIAL_MEDIA_ACCOUNT_HACKING")],
    "Account Takeover": [(r"instagram|facebook|whatsapp|telegram|twitter|snapchat", "SOCIAL_MEDIA_ACCOUNT_TAKEOVER"), ("", "UNAUTHORISED_ACCOUNT_ACCESS")],
    "Identity Theft": [("", "IDENTITY_MISUSE")],
    "Data Breach": [("", "PERSONAL_DATA_LEAK_AND_MISUSE")],
    "Stalking": [("", "CYBERSTALKING")],
    "Cyberbullying": [("", "CYBERBULLYING")],
    "Threatening Messages": [(r"(nude|intimate|obscene|private (photos|video))", "SEXTORTION"), (r"blackmail|demand", "ONLINE_BLACKMAIL"), ("", "ONLINE_THREATS")],
}


def to_v3(subcategory, text):
    for pattern, code in RULES.get(subcategory, []):
        if re.search(pattern, text, re.IGNORECASE):
            return CATEGORY_OF[code], code
    return None, None


def apply_v3(incident, text):
    incident["extractor_category"] = incident.get("crime_category")
    incident["extractor_subcategory"] = incident.get("crime_subcategory")
    category, subcategory = to_v3(incident.get("crime_subcategory"), text)
    incident["crime_category"], incident["crime_subcategory"] = category, subcategory
    if not subcategory:
        incident["needs_review"] = True
        missing = incident.setdefault("missing_fields", [])
        missing += [f for f in ("crime_category", "crime_subcategory") if f not in missing]
    return incident