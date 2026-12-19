"""Analytics aggregation and zero-dependency PDF, Excel (.xlsx), CSV, and JSON report exports."""

from __future__ import annotations

import csv
import io
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any
from xml.sax.saxutils import escape as xml_escape


def _is_resolved(status: str) -> bool:
    return status in ("Resolved", "Verified Resolved")


def _is_pothole(inc: dict[str, Any]) -> bool:
    cat = str(inc.get("category", "")).lower()
    cls = str(inc.get("detection_class") or "").lower()
    return cat == "road_damage" or "pothole" in cat or "pothole" in cls


def _is_garbage(inc: dict[str, Any]) -> bool:
    cat = str(inc.get("category", "")).lower()
    cls = str(inc.get("detection_class") or "").lower()
    return (
        cat in ("garbage_accumulation", "street_litter", "overflowing_dustbin")
        or "garbage" in cat
        or "litter" in cat
        or "garbage" in cls
    )


def compute_analytics_summary(
    *,
    incidents: list[dict[str, Any]],
    cameras: list[dict[str, Any]],
    jobs: list[dict[str, Any]],
    verifications: list[dict[str, Any]],
    departments: list[dict[str, Any]],
    detection_stats: dict[str, Any],
) -> dict[str, Any]:
    """Compute real database-backed analytics for dashboard charts and departmental reports."""
    dept_names = {str(d["id"]): str(d["name"]) for d in departments}

    total_incidents = len(incidents)
    resolved_incidents = [i for i in incidents if _is_resolved(str(i.get("status", "")))]
    active_incidents = [i for i in incidents if not _is_resolved(str(i.get("status", ""))) and str(i.get("status", "")) != "Rejected"]
    critical_incidents = [i for i in incidents if str(i.get("severity", "")).lower() == "critical"]
    pending_incidents = [i for i in incidents if str(i.get("status", "")) in ("New", "Detected", "Reported", "Under review", "Assigned", "In Progress", "Resolved — Pending Verification")]

    pothole_incs = [i for i in incidents if _is_pothole(i)]
    garbage_incs = [i for i in incidents if _is_garbage(i)]

    def _avg_res_hours(subset: list[dict[str, Any]]) -> float:
        durations: list[float] = []
        for i in subset:
            c_at = i.get("created_at")
            r_at = i.get("resolved_at")
            if c_at and r_at:
                try:
                    dt_c = datetime.fromisoformat(str(c_at))
                    dt_r = datetime.fromisoformat(str(r_at))
                    diff_h = (dt_r - dt_c).total_seconds() / 3600.0
                    if diff_h >= 0:
                        durations.append(diff_h)
                except Exception:
                    continue
        return round(sum(durations) / len(durations), 2) if durations else 0.0

    by_category: dict[str, int] = defaultdict(int)
    by_status: dict[str, int] = defaultdict(int)
    by_severity: dict[str, int] = defaultdict(int)
    by_department: dict[str, int] = defaultdict(int)
    by_camera: dict[str, int] = defaultdict(int)
    over_time: dict[str, int] = defaultdict(int)
    dept_perf: dict[str, dict[str, Any]] = {}

    for d in departments:
        did = str(d["id"])
        dept_perf[did] = {
            "department_id": did,
            "department_name": str(d["name"]),
            "total": 0,
            "active": 0,
            "resolved": 0,
            "critical": 0,
            "resolution_rate_pct": 0.0,
        }

    for inc in incidents:
        cat = str(inc.get("category") or "unknown")
        st = str(inc.get("status") or "unknown")
        sev = str(inc.get("severity") or "medium").lower()
        did = str(inc.get("department_id") or "dept-municipal")
        dname = dept_names.get(did, did)
        cam_id = str(inc.get("camera_id") or "unknown")
        day = str(inc.get("created_at") or "")[:10]

        by_category[cat] += 1
        by_status[st] += 1
        by_severity[sev] += 1
        by_department[dname] += 1
        by_camera[cam_id] += 1
        if day:
            over_time[day] += 1

        bucket = dept_perf.setdefault(
            did,
            {
                "department_id": did,
                "department_name": dname,
                "total": 0,
                "active": 0,
                "resolved": 0,
                "critical": 0,
                "resolution_rate_pct": 0.0,
            },
        )
        bucket["total"] += 1
        if _is_resolved(st):
            bucket["resolved"] += 1
        elif st != "Rejected":
            bucket["active"] += 1
        if sev == "critical":
            bucket["critical"] += 1

    for bucket in dept_perf.values():
        if bucket["total"] > 0:
            bucket["resolution_rate_pct"] = round((bucket["resolved"] / bucket["total"]) * 100.0, 1)

    ver_outcomes: dict[str, int] = defaultdict(int)
    for v in verifications:
        ver_outcomes[str(v.get("outcome") or "unknown")] += 1

    pending_jobs = sum(1 for j in jobs if str(j.get("status")) in ("pending", "running"))
    failed_jobs = sum(1 for j in jobs if str(j.get("status")) == "failed")
    completed_jobs = sum(1 for j in jobs if str(j.get("status")) == "completed")

    cam_online = sum(1 for c in cameras if c.get("connection_status") == "connected")
    cam_offline = len(cameras) - cam_online
    cam_sim = sum(1 for c in cameras if bool(c.get("is_simulated")))
    cam_real = len(cameras) - cam_sim

    resolution_rate = round((len(resolved_incidents) / total_incidents) * 100.0, 1) if total_incidents else 0.0

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "totals": {
            "total_incidents": total_incidents,
            "active_incidents": len(active_incidents),
            "pending_incidents": len(pending_incidents),
            "resolved_incidents": len(resolved_incidents),
            "critical_incidents": len(critical_incidents),
            "resolution_rate_pct": resolution_rate,
            "avg_resolution_hours": _avg_res_hours(resolved_incidents),
            "total_detections": int(detection_stats.get("total_detections", 0)),
            "pothole_detections": int(detection_stats.get("pothole_count", 0)),
            "garbage_detections": int(detection_stats.get("garbage_count", 0)),
        },
        "garbage_metrics": {
            "total_incidents": len(garbage_incs),
            "active": sum(1 for i in garbage_incs if not _is_resolved(str(i.get("status", ""))) and i.get("status") != "Rejected"),
            "resolved": sum(1 for i in garbage_incs if _is_resolved(str(i.get("status", "")))),
            "pending": sum(1 for i in garbage_incs if str(i.get("status", "")) in ("New", "Detected", "Reported", "Under review", "Assigned", "In Progress")),
            "avg_resolution_hours": _avg_res_hours([i for i in garbage_incs if _is_resolved(str(i.get("status", "")))]),
        },
        "pothole_metrics": {
            "total_incidents": len(pothole_incs),
            "active": sum(1 for i in pothole_incs if not _is_resolved(str(i.get("status", ""))) and i.get("status") != "Rejected"),
            "critical": sum(1 for i in pothole_incs if str(i.get("severity", "")).lower() == "critical"),
            "resolved": sum(1 for i in pothole_incs if _is_resolved(str(i.get("status", "")))),
            "avg_repair_hours": _avg_res_hours([i for i in pothole_incs if _is_resolved(str(i.get("status", "")))]),
        },
        "cameras": {
            "total": len(cameras),
            "online": cam_online,
            "offline": cam_offline,
            "simulated": cam_sim,
            "real": cam_real,
        },
        "verifications": {
            "pending_jobs": pending_jobs,
            "completed_jobs": completed_jobs,
            "failed_jobs": failed_jobs,
            "total_records": len(verifications),
            "outcomes": dict(ver_outcomes),
        },
        "charts": {
            "by_category": dict(by_category),
            "by_status": dict(by_status),
            "by_severity": dict(by_severity),
            "by_department": dict(by_department),
            "by_camera": dict(by_camera),
            "over_time": dict(sorted(over_time.items())),
            "verification_outcomes": dict(ver_outcomes),
        },
        "department_performance": list(dept_perf.values()),
    }


def _pdf_escape(text: str) -> str:
    safe = (text or "").replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    return safe.encode("latin-1", "replace").decode("latin-1")


def generate_pdf_report(
    *,
    title: str,
    subtitle: str,
    summary: dict[str, Any],
    incidents: list[dict[str, Any]],
    dept_names: dict[str, str] | None = None,
) -> bytes:
    """Generate a clean multi-page PDF 1.4 document with zero external dependencies."""
    dmap = dept_names or {}
    totals = summary.get("totals", {})
    ver = summary.get("verifications", {})

    lines: list[tuple[str, int, str]] = []  # (font, size, text)
    lines.append(("F2", 16, title))
    lines.append(("F1", 10, subtitle))
    lines.append(("F1", 9, f"Generated (UTC): {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}"))
    lines.append(("F1", 9, "-" * 96))
    lines.append(("F2", 11, "EXECUTIVE SUMMARY"))
    lines.append(("F1", 9, (
        f"Total Incidents: {totals.get('total_incidents', 0)}   |   "
        f"Active: {totals.get('active_incidents', 0)}   |   "
        f"Resolved: {totals.get('resolved_incidents', 0)}   |   "
        f"Critical: {totals.get('critical_incidents', 0)}   |   "
        f"Resolution Rate: {totals.get('resolution_rate_pct', 0)}%"
    )))
    lines.append(("F1", 9, (
        f"Pothole Detections: {totals.get('pothole_detections', 0)}   |   "
        f"Garbage Detections: {totals.get('garbage_detections', 0)}   |   "
        f"Avg Resolution Time: {totals.get('avg_resolution_hours', 0)} h"
    )))
    lines.append(("F1", 9, (
        f"24h Verifications — Pending: {ver.get('pending_jobs', 0)}   |   "
        f"Completed: {ver.get('completed_jobs', 0)}   |   "
        f"Failed: {ver.get('failed_jobs', 0)}"
    )))
    lines.append(("F1", 9, "-" * 96))
    lines.append(("F2", 11, "DEPARTMENT PERFORMANCE"))
    for row in summary.get("department_performance", []):
        lines.append((
            "F1",
            9,
            f"{row['department_name'][:34]:<34}  Total:{row['total']:<4} Active:{row['active']:<4} Resolved:{row['resolved']:<4} Critical:{row['critical']:<4} Rate:{row['resolution_rate_pct']}%",
        ))

    lines.append(("F1", 9, "-" * 96))
    lines.append(("F2", 11, f"INCIDENT RECORDS ({len(incidents)})"))
    lines.append(("F2", 8, "ID                       Category             Severity  Conf   Dept                      Status               Source"))
    for inc in incidents:
        iid = str(inc.get("id", ""))[:23]
        cat = str(inc.get("category", ""))[:19]
        sev = str(inc.get("severity", ""))[:8]
        conf = f"{float(inc.get('confidence', 0.0)):.2f}"
        dept = dmap.get(str(inc.get("department_id", "")), str(inc.get("department_id") or "-"))[:24]
        st = str(inc.get("status", ""))[:19]
        src = "SIM" if inc.get("is_simulated") else "REAL"
        lines.append(("F1", 8, f"{iid:<24} {cat:<20} {sev:<9} {conf:<6} {dept:<25} {st:<20} {src}"))
        if inc.get("admin_notes"):
            note = str(inc["admin_notes"]).replace("\n", " ")[:92]
            lines.append(("F1", 7, f"   Note: {note}"))

    lines.append(("F1", 8, ""))
    lines.append(("F1", 7, "CityScan AI — Security Note: Camera RTSP credentials, passwords, and API secrets are excluded from all reports."))

    # Paginate (54 lines per Letter page)
    per_page = 52
    pages_lines = [lines[i : i + per_page] for i in range(0, len(lines), per_page)] or [[]]

    objects: list[bytes] = []
    def _add_obj(data: bytes) -> int:
        objects.append(data)
        return len(objects)

    catalog_id = _add_obj(b"")  # placeholder 1
    pages_id = _add_obj(b"")    # placeholder 2
    font1_id = _add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    font2_id = _add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>")

    page_ids: list[int] = []
    for p_idx, p_lines in enumerate(pages_lines, start=1):
        stream_cmds = ["BT", "36 756 Td"]
        y = 756
        for font_key, font_size, text in p_lines:
            step = font_size + 5
            if font_key == "F2":
                stream_cmds.append(f"/F2 {font_size} Tf")
            else:
                stream_cmds.append(f"/F1 {font_size} Tf")
            stream_cmds.append(f"({_pdf_escape(text)}) Tj")
            stream_cmds.append(f"0 -{step} Td")
            y -= step
        stream_cmds.append(f"/F1 7 Tf 0 -8 Td (Page {p_idx} of {len(pages_lines)}) Tj")
        stream_cmds.append("ET")
        stream_bytes = "\n".join(stream_cmds).encode("latin-1", "replace")
        content_id = _add_obj(
            f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
            + stream_bytes
            + b"\nendstream"
        )
        page_id = _add_obj(
            f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font1_id} 0 R /F2 {font2_id} 0 R >> >> "
            f"/Contents {content_id} 0 R >>".encode("ascii")
        )
        page_ids.append(page_id)

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[catalog_id - 1] = f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode("ascii")
    objects[pages_id - 1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii")

    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets: list[int] = [0]
    for idx, obj in enumerate(objects, start=1):
        offsets.append(buf.tell())
        buf.write(f"{idx} 0 obj\n".encode("ascii"))
        buf.write(obj)
        buf.write(b"\nendobj\n")

    xref_pos = buf.tell()
    buf.write(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    buf.write(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.write(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.write(
        f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return buf.getvalue()


def generate_xlsx_report(incidents: list[dict[str, Any]], dept_names: dict[str, str] | None = None) -> bytes:
    """Generate a genuine standards-compliant .xlsx workbook using only the Python stdlib."""
    dmap = dept_names or {}
    headers = [
        "Incident ID",
        "Camera ID",
        "Location",
        "Category",
        "Detection Class",
        "Severity",
        "Confidence",
        "Affected Area % (2D)",
        "Department",
        "Assigned To",
        "Status",
        "Verification Outcome",
        "Source Type",
        "Observations",
        "Created At (UTC)",
        "Verification Due (UTC)",
        "Resolved At (UTC)",
        "Evidence Path",
        "Admin Notes",
    ]

    def _col_name(idx: int) -> str:
        res = ""
        n = idx + 1
        while n > 0:
            n, rem = divmod(n - 1, 26)
            res = chr(65 + rem) + res
        return res

    rows_xml: list[str] = []
    # Header row
    h_cells = "".join(
        f'<c r="{_col_name(c)}1" t="inlineStr"><is><t>{xml_escape(h)}</t></is></c>'
        for c, h in enumerate(headers)
    )
    rows_xml.append(f'<row r="1">{h_cells}</row>')

    for r_idx, inc in enumerate(incidents, start=2):
        vals = [
            inc.get("id", ""),
            inc.get("camera_id", ""),
            inc.get("location", ""),
            inc.get("category", ""),
            inc.get("detection_class") or "",
            inc.get("severity", ""),
            f"{float(inc.get('confidence', 0.0)):.4f}",
            "" if inc.get("affected_area_pct") is None else f"{float(inc['affected_area_pct']):.2f}",
            dmap.get(str(inc.get("department_id", "")), str(inc.get("department_id") or "")),
            inc.get("assigned_to") or "",
            inc.get("status", ""),
            inc.get("verification_outcome", ""),
            "SIMULATED" if inc.get("is_simulated") else "REAL",
            str(inc.get("observation_count", 1)),
            inc.get("created_at", ""),
            inc.get("verification_due_at", ""),
            inc.get("resolved_at") or "",
            inc.get("evidence_path", ""),
            inc.get("admin_notes") or "",
        ]
        cells = "".join(
            f'<c r="{_col_name(c)}{r_idx}" t="inlineStr"><is><t>{xml_escape(str(v))}</t></is></c>'
            for c, v in enumerate(vals)
        )
        rows_xml.append(f'<row r="{r_idx}">{cells}</row>')

    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<sheetData>{"".join(rows_xml)}</sheetData></worksheet>'
    )
    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<sheets><sheet name="Incidents" sheetId="1" r:id="rId1"/></sheets></workbook>'
    )
    workbook_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
        '</Relationships>'
    )
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        '</Relationships>'
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        '</Types>'
    )

    out = io.BytesIO()
    with zipfile.ZipFile(out, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("xl/workbook.xml", workbook_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", workbook_rels)
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml)
    return out.getvalue()


def generate_csv_report(incidents: list[dict[str, Any]], dept_names: dict[str, str] | None = None) -> str:
    """Generate enriched CSV report excluding any sensitive camera credentials."""
    dmap = dept_names or {}
    output = io.StringIO()
    fieldnames = [
        "id",
        "camera_id",
        "location",
        "category",
        "detection_class",
        "severity",
        "confidence",
        "affected_area_pct",
        "department",
        "assigned_to",
        "status",
        "verification_outcome",
        "admin_review_status",
        "is_simulated",
        "observation_count",
        "created_at",
        "verification_due_at",
        "resolved_at",
        "evidence_path",
        "admin_notes",
    ]
    writer = csv.DictWriter(output, fieldnames=fieldnames)
    writer.writeheader()
    for row in incidents:
        out_row = {k: row.get(k) for k in fieldnames if k != "department"}
        out_row["department"] = dmap.get(str(row.get("department_id", "")), str(row.get("department_id") or ""))
        writer.writerow(out_row)
    return output.getvalue()
