"""Generate original synthetic workplace documents and a tiny text-layer PDF."""

from pathlib import Path

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject


def write_pdf(path: Path, pages: list[str]) -> None:
    writer = PdfWriter()
    for text in pages:
        page = writer.add_blank_page(width=612, height=792)
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
        )
        stream = DecodedStreamObject()
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream.set_data(f"BT /F1 12 Tf 50 720 Td ({escaped}) Tj ET".encode("ascii"))
        page[NameObject("/Contents")] = stream
    with path.open("wb") as handle:
        writer.write(handle)


def main() -> None:
    root = Path("examples/documents")
    root.mkdir(parents=True, exist_ok=True)
    documents = {
        "equipment.md": (
            "# Equipment loans\nEquipment return deadline: return borrowed equi"
            "pment within 7 calendar days.\nRequest an extension from Workplace"
            " Services before the due date.\n设备归还期限：借用设备须在七个自然日内归还。"
            "延期须提前向行政团队申请"
            "。\n"
        ),
        "expenses.txt": (
            "Expense reimbursement policy\nSubmit expense reimbursement request"
            "s within 30 calendar days.\nAttach an itemized receipt and the pro"
            "ject code.\n报销申请须在三十个自然日内提交，并附上明细发票和项目编号。\n"
        ),
        "leave.md": (
            "# Annual leave\nAnnual leave requests require manager approval at "
            "least 5 working days before departure.\nEmergency leave should be "
            "reported as soon as possible.\n年假申请须提前五个工作日获得主管批准。\n"
        ),
        "security.md": (
            "# Information security\nReport a lost company device to the securi"
            "ty team within one hour.\nNever include passwords or access tokens"
            " in support tickets.\n设备丢失后须在一小时内向安全团队报告。\n"
        ),
        "onboarding.txt": (
            "New employee onboarding\nComplete security awareness training with"
            "in your first 10 working days.\nYour onboarding buddy can help loc"
            "ate the employee handbook.\n新员工须在入职十个工作日内完成安全意识培训。\n"
        ),
        "remote-work.md": (
            "# Remote work\nEmployees may request up to 2 remote working days p"
            "er week with manager approval.\nUse the approved VPN when accessin"
            "g internal systems.\n每周最多可申请两天远程办公，须获得主管批准。\n"
        ),
    }
    for name, content in documents.items():
        (root / name).write_text(content, encoding="utf-8")
    write_pdf(
        root / "travel-policy.pdf",
        [
            "Travel booking: obtain written manager approval before booking business travel.",
            "Hotel allowance: the nightly limit is 150 demo credits. Keep the hotel receipt.",
        ],
    )


if __name__ == "__main__":
    main()
