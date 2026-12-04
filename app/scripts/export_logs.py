"""Export chat_logs.jsonl → CSV (+ XLSX if pandas/openpyxl installed).

Usage:
    python -m app.scripts.export_logs
    # or via Makefile: make export-logs

Reads:  ./logs/chat_logs.jsonl  (written by app.core.logging.log_interaction)
Writes: ./logs/exports/chat_logs_export.csv
        ./logs/exports/chat_logs_export.xlsx  (if pandas + openpyxl available)

CSV uses UTF-8 with BOM (utf-8-sig) so Excel opens Persian correctly.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

INPUT = Path("logs/chat_logs.jsonl")
OUTPUT_DIR = Path("logs/exports")
OUTPUT_CSV = OUTPUT_DIR / "chat_logs_export.csv"
OUTPUT_XLSX = OUTPUT_DIR / "chat_logs_export.xlsx"

COLUMNS = [
    "تاریخ و ساعت",
    "شناسه گفتگو",
    "سؤال کاربر",
    "پاسخ سیستم",
    "تعداد منبع",
]


def _format_ts(ts: str) -> str:
    try:
        return datetime.fromisoformat(ts).strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        return ts


def main() -> None:
    if not INPUT.exists():
        raise SystemExit(f"log file not found: {INPUT}")

    rows: list[dict] = []
    with INPUT.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue

            rows.append(
                {
                    "تاریخ و ساعت": _format_ts(entry.get("timestamp", "")),
                    "شناسه گفتگو": entry.get("conversation_id") or "",
                    "سؤال کاربر": (entry.get("question") or "").strip(),
                    "پاسخ سیستم": (entry.get("response") or "").strip(),
                    "تعداد منبع": entry.get("retrieved_count", 0),
                }
            )

    rows.sort(key=lambda x: x["تاریخ و ساعت"])
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # CSV with BOM for Excel
    with OUTPUT_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"✅ CSV: {OUTPUT_CSV} ({len(rows)} ردیف)")

    # XLSX (optional)
    try:
        import pandas as pd
        from openpyxl.styles import Alignment

        df = pd.DataFrame(rows)
        with pd.ExcelWriter(OUTPUT_XLSX, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="مکالمات")
            ws = writer.sheets["مکالمات"]
            widths = {"A": 20, "B": 38, "C": 50, "D": 80, "E": 12}
            for col, w in widths.items():
                ws.column_dimensions[col].width = w
            for row in ws.iter_rows(min_row=1):
                for cell in row:
                    cell.alignment = Alignment(
                        horizontal="right", vertical="top", wrap_text=True
                    )
        print(f"✅ Excel: {OUTPUT_XLSX}")
    except ImportError:
        print("⚠️ pandas/openpyxl نصب نیست — فقط CSV ساخته شد")


if __name__ == "__main__":
    main()
