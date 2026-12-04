import json
import csv
from datetime import datetime

INPUT = "logs/chat_logs.jsonl"
OUTPUT_CSV = "logs/exports/chat_logs_export.csv"
OUTPUT_XLSX = "logs/exports/chat_logs_export.xlsx"

rows = []
with open(INPUT, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue

        ts = entry.get("timestamp", "")
        try:
            dt = datetime.fromisoformat(ts)
            ts_fa = dt.strftime("%Y-%m-%d %H:%M:%S")
        except Exception:
            ts_fa = ts

        rows.append({
            "تاریخ و ساعت": ts_fa,
            "سؤال کاربر": entry.get("question", "").strip(),
            "پاسخ سیستم": entry.get("response", "").strip(),
            "تعداد منبع": entry.get("retrieved_count", 0),
        })

# مرتب‌سازی بر اساس تاریخ
rows.sort(key=lambda x: x["تاریخ و ساعت"])

# CSV با BOM برای Excel فارسی
with open(OUTPUT_CSV, "w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["تاریخ و ساعت", "سؤال کاربر", "پاسخ سیستم", "تعداد منبع"])
    writer.writeheader()
    writer.writerows(rows)
print(f"✅ CSV: {OUTPUT_CSV} ({len(rows)} ردیف)")

# Excel
try:
    import pandas as pd
    df = pd.DataFrame(rows)
    with pd.ExcelWriter(OUTPUT_XLSX, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="مکالمات")
        ws = writer.sheets["مکالمات"]
        ws.column_dimensions["A"].width = 20
        ws.column_dimensions["B"].width = 50
        ws.column_dimensions["C"].width = 80
        ws.column_dimensions["D"].width = 12
        # راست‌چین کردن ستون‌ها
        from openpyxl.styles import Alignment
        for row in ws.iter_rows(min_row=1):
            for cell in row:
                cell.alignment = Alignment(horizontal="right", vertical="top", wrap_text=True)
    print(f"✅ Excel: {OUTPUT_XLSX}")
except ImportError:
    print("⚠️ pandas/openpyxl نصب نیست — فقط CSV ساخته شد")
