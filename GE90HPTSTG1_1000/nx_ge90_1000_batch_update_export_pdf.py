import csv
import os
import traceback

import NXOpen


DATASET_DIR = r"D:\sdfdata\GE90HPTSTG1_1000"
PART_PATH = os.path.join(DATASET_DIR, "GE90HPTSTG1.prt")
CSV_PATH = os.path.join(DATASET_DIR, "design_1000.csv")
OUTPUT_DIR = os.path.join(DATASET_DIR, "data", "raw", "pdf")
LOG_PATH = os.path.join(OUTPUT_DIR, "batch_pdf_export_log.csv")

PARAMETERS = [
    ("angle_web_deg", "Degrees"),
    ("r_bore_mm", "MilliMeter"),
    ("r_bore2_mm", "MilliMeter"),
    ("r_outer2_mm", "MilliMeter"),
    ("r_trans_bore_web_mm", "MilliMeter"),
    ("z_min", "MilliMeter"),
]


def read_design_rows(csv_path):
    with open(csv_path, "r", newline="") as csvfile:
        reader = csv.DictReader(csvfile)
        missing = ["id"] + [name for name, _ in PARAMETERS]
        missing = [name for name in missing if name not in reader.fieldnames]
        if missing:
            raise ValueError("CSV is missing required columns: {}".format(", ".join(missing)))
        return list(reader)


def get_work_part(session):
    work_part = session.Parts.Work
    if work_part is not None:
        return work_part

    if not os.path.exists(PART_PATH):
        raise RuntimeError("No active work part and PART_PATH does not exist: {}".format(PART_PATH))

    opened = session.Parts.OpenBaseDisplay(PART_PATH)
    if isinstance(opened, tuple):
        part = opened[0]
        if len(opened) > 1 and opened[1] is not None:
            opened[1].Dispose()
        return part
    return opened


def update_expressions(session, work_part, row):
    session.Preferences.Modeling.UpdatePending = False
    mark_id = session.SetUndoMark(NXOpen.Session.MarkVisibility.Visible, "batch parameter update")

    edited_expressions = []
    for expression_name, unit_name in PARAMETERS:
        expression = work_part.Expressions.FindObject(expression_name)
        unit = work_part.UnitCollection.FindObject(unit_name)
        value_text = str(row[expression_name]).strip()
        work_part.Expressions.EditExpressionWithUnits(expression, unit, value_text)
        edited_expressions.append(expression)

    up_to_date_mark = session.SetUndoMark(
        NXOpen.Session.MarkVisibility.Invisible,
        "batch make up to date",
    )
    session.UpdateManager.MakeUpToDate(edited_expressions, up_to_date_mark)

    update_mark = session.SetUndoMark(NXOpen.Session.MarkVisibility.Invisible, "batch NX update")
    errors = session.UpdateManager.DoUpdate(update_mark)

    session.DeleteUndoMark(update_mark, "batch NX update")
    session.DeleteUndoMark(up_to_date_mark, None)
    session.SetUndoMarkName(mark_id, "batch parameter update")

    return errors


def export_pdf(session, work_part, pdf_path):
    if os.path.exists(pdf_path):
        os.remove(pdf_path)

    mark_id = session.SetUndoMark(NXOpen.Session.MarkVisibility.Invisible, "batch export PDF")
    builder = work_part.PlotManager.CreatePrintPdfbuilder()
    try:
        builder.Scale = 1.0
        builder.Colors = NXOpen.PrintPDFBuilder.Color.BlackOnWhite
        builder.Widths = NXOpen.PrintPDFBuilder.Width.CustomThreeWidths
        builder.Size = NXOpen.PrintPDFBuilder.SizeOption.ScaleFactor
        builder.XDimension = 215.90000000000001
        builder.YDimension = 279.39999999999998
        builder.OutputText = NXOpen.PrintPDFBuilder.OutputTextOption.Polylines
        builder.RasterImages = True
        builder.Watermark = ""

        sheets = [NXOpen.NXObject.Null] * 1
        sheets[0] = NXOpen.NXObject.Null
        builder.SourceBuilder.SetSheets(sheets)

        builder.Filename = pdf_path
        builder.Commit()
    finally:
        builder.Destroy()
        session.DeleteUndoMark(mark_id, None)


def write_log(log_rows):
    fieldnames = [
        "id",
        "status",
        "pdf_path",
        "update_errors",
        "message",
    ]
    with open(LOG_PATH, "w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(log_rows)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    session = NXOpen.Session.GetSession()
    work_part = get_work_part(session)
    rows = read_design_rows(CSV_PATH)

    log_rows = []
    for row in rows:
        sample_id = str(row["id"]).strip()
        pdf_path = os.path.join(OUTPUT_DIR, "{}.pdf".format(sample_id))

        try:
            update_errors = update_expressions(session, work_part, row)
            export_pdf(session, work_part, pdf_path)
            log_rows.append(
                {
                    "id": sample_id,
                    "status": "ok",
                    "pdf_path": pdf_path,
                    "update_errors": update_errors,
                    "message": "",
                }
            )
        except Exception:
            log_rows.append(
                {
                    "id": sample_id,
                    "status": "failed",
                    "pdf_path": pdf_path,
                    "update_errors": "",
                    "message": traceback.format_exc().replace("\r", " ").replace("\n", " | "),
                }
            )

    write_log(log_rows)


if __name__ == "__main__":
    main()
