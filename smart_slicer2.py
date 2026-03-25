import json
import os
import cv2

LEGEND_JSON   = 'symbol_database.json'
OUTPUT_JSON   = 'symbol_database_clean.json'
LEGEND_FOLDER = 'sliced_symbols_db'

with open(LEGEND_JSON, 'r') as f:
    data = json.load(f)

print(f"📚 Original entries: {len(data)}")
print(f"\nAll entries:")
for i, item in enumerate(data):
    print(f"  [{i}] '{item['name'][:70]}'")

# ── Filter out noise/header entries ──
SKIP_KEYWORDS = [
    'ELECTRICAL SYMBOL LEGEND',
    'LECTRICAL SYMBOL LEGEND',
    'NOT ALL SYMBOLS',
    'SYMBOL LEGEND',
    'MAY BE USED IN SET',
]

clean = []
removed = []

for item in data:
    name_upper = item['name'].upper()
    skip = False
    for kw in SKIP_KEYWORDS:
        if kw in name_upper:
            skip = True
            removed.append(item['name'])
            break
    if not skip:
        clean.append(item)

print(f"\n❌ Removed {len(removed)} header/noise entries:")
for r in removed:
    print(f"   - '{r[:70]}'")

print(f"\n✅ Clean entries: {len(clean)}")
for item in clean:
    print(f"   '{item['name'][:70]}'")

with open(OUTPUT_JSON, 'w') as f:
    json.dump(clean, f, indent=4)

print(f"\n💾 Saved to: {OUTPUT_JSON}")
print("Now update clip_matching.py: LEGEND_JSON = 'symbol_database_clean.json'")