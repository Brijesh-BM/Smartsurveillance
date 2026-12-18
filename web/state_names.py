from __future__ import annotations

import re

INDIAN_STATES: dict[str, str] = {
    "AN": "Andaman & Nicobar",
    "AP": "Andhra Pradesh",
    "AR": "Arunachal Pradesh",
    "AS": "Assam",
    "BR": "Bihar",
    "CG": "Chhattisgarh",
    "CH": "Chandigarh",
    "DD": "Dadra & Nagar Haveli and Daman & Diu",
    "DL": "Delhi",
    "DN": "Dadra & Nagar Haveli",
    "GA": "Goa",
    "GJ": "Gujarat",
    "HP": "Himachal Pradesh",
    "HR": "Haryana",
    "JH": "Jharkhand",
    "JK": "Jammu & Kashmir",
    "KA": "Karnataka",
    "KL": "Kerala",
    "LA": "Ladakh",
    "LD": "Lakshadweep",
    "MH": "Maharashtra",
    "ML": "Meghalaya",
    "MN": "Manipur",
    "MP": "Madhya Pradesh",
    "MZ": "Mizoram",
    "NL": "Nagaland",
    "OD": "Odisha",
    "OR": "Odisha",
    "PB": "Punjab",
    "PY": "Puducherry",
    "RJ": "Rajasthan",
    "SK": "Sikkim",
    "TG": "Telangana",
    "TN": "Tamil Nadu",
    "TR": "Tripura",
    "TS": "Telangana",
    "UK": "Uttarakhand",
    "UP": "Uttar Pradesh",
    "WB": "West Bengal",
}

_NORMAL_RE = re.compile(r"^([A-Z]{2})(\d{1,2})([A-Z]{0,3})(\d{4})$")
_BH_RE = re.compile(r"^(\d{2})(BH)(\d{4})([A-Z]{1,2})$")


def format_plate_display(plate_text: str) -> str:
    """Format compact Indian plate text like HR51AR6068 -> HR51 AR 6068."""
    clean = re.sub(r"[^0-9A-Z]", "", (plate_text or "").upper())
    m = _NORMAL_RE.match(clean)
    if m:
        state, rto, series, num = m.groups()
        parts = [f"{state}{rto}"]
        if series:
            parts.append(series)
        parts.append(num)
        return " ".join(parts)
    mbh = _BH_RE.match(clean)
    if mbh:
        yy, bh, num, series = mbh.groups()
        return f"{yy} {bh} {num} {series}"
    return clean


def resolve_plate_state(plate_text: str) -> str:
    """Resolve Indian state/UT name from plate prefix."""
    clean = re.sub(r"[^0-9A-Z]", "", (plate_text or "").upper())
    if _BH_RE.match(clean):
        return "Bharat Series"
    if len(clean) >= 2 and clean[:2] in INDIAN_STATES:
        return INDIAN_STATES[clean[:2]]
    return "Unknown"
