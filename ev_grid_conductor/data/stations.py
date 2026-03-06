import math

STATIONS = [
    {"id": "S01", "name": "Statiq – Teynampet",          "operator": "Statiq",          "area": "Teynampet",      "lat": 13.0454, "lng": 80.2572, "total_slots": 6,  "fast_charger": True,  "max_kw": 60,  "rating": 4.4, "open_24h": True},
    {"id": "S02", "name": "Tata Power – Nungambakkam",   "operator": "Tata Power",      "area": "Nungambakkam",   "lat": 13.0583, "lng": 80.2479, "total_slots": 8,  "fast_charger": True,  "max_kw": 60,  "rating": 3.4, "open_24h": True},
    {"id": "S03", "name": "Statiq – Aminjikarai",        "operator": "Statiq",          "area": "Aminjikarai",    "lat": 13.0718, "lng": 80.2223, "total_slots": 4,  "fast_charger": True,  "max_kw": 60,  "rating": 3.7, "open_24h": True},
    {"id": "S04", "name": "Zeon – T. Nagar",             "operator": "Zeon",            "area": "T. Nagar",       "lat": 13.0403, "lng": 80.2451, "total_slots": 6,  "fast_charger": False, "max_kw": 22,  "rating": 4.6, "open_24h": True},
    {"id": "S05", "name": "EV Charge Partners – DPI",    "operator": "EV Charge",       "area": "Nungambakkam",   "lat": 13.0682, "lng": 80.2525, "total_slots": 8,  "fast_charger": True,  "max_kw": 50,  "rating": 3.8, "open_24h": False},
    {"id": "S06", "name": "Mercedes-Benz – Anna Salai",  "operator": "Mercedes-Benz",   "area": "Anna Salai",     "lat": 13.0626, "lng": 80.2640, "total_slots": 6,  "fast_charger": True,  "max_kw": 150, "rating": 4.3, "open_24h": True},
    {"id": "S07", "name": "Statiq – Royapettah",         "operator": "Statiq",          "area": "Royapettah",     "lat": 13.0589, "lng": 80.2647, "total_slots": 6,  "fast_charger": True,  "max_kw": 60,  "rating": 4.0, "open_24h": True},
    {"id": "S08", "name": "Relux – Triplicane",          "operator": "Relux",           "area": "Triplicane",     "lat": 13.0664, "lng": 80.2696, "total_slots": 4,  "fast_charger": False, "max_kw": 22,  "rating": 2.3, "open_24h": True},
    {"id": "S09", "name": "TNEB EV Hub – Adyar",         "operator": "TNEB",            "area": "Adyar",          "lat": 13.0067, "lng": 80.2572, "total_slots": 10, "fast_charger": True,  "max_kw": 100, "rating": 4.1, "open_24h": True},
    {"id": "S10", "name": "BESCOM – Egmore",             "operator": "BESCOM",          "area": "Egmore",         "lat": 13.0784, "lng": 80.2610, "total_slots": 8,  "fast_charger": True,  "max_kw": 60,  "rating": 3.9, "open_24h": True},
]

# Electricity price (₹/kWh) by time of day — based on TANGEDCO tariff
TARIFF = {
    "off_peak":   {"hours": list(range(22, 24)) + list(range(0, 6)), "base_rate": 5.80},
    "normal":     {"hours": [6, 10, 11, 15, 16],                     "base_rate": 7.50},
    "peak":       {"hours": [7, 8, 9, 12, 13, 14],                   "base_rate": 9.20},
    "super_peak": {"hours": [17, 18, 19, 20, 21],                    "base_rate": 11.00},
}

def get_tariff(hour):
    h = int(hour) % 24
    for block in TARIFF.values():
        if h in block["hours"]:
            return block
    return TARIFF["normal"]
