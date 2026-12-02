"""보고서를 한글(.hwp)로 바로 작성: python report_materials/build_hwp.py → report_materials/report_draft.hwp

본문 내용은 build_report.js 하나에만 있다. 그 파일을 JSON_OUT 모드로 실행해 문단·표·그림 목록을 받고,
한글 자동화(HWPFrame.HwpObject, 한글 2022 + pywin32)로 한 줄씩 입력한 뒤 저장한다.
build_report.js는 docx 패키지가 필요하다 (report_materials에서 npm i docx).
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import win32com.client

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("HWP_OUT", HERE / "report_draft.hwp"))  # 원본이 열려 있을 때 다른 이름으로
BODY_MM = 150.0          # 한글 기본 A4 본문 폭 (좌우 여백 30 mm)
DOCX_BODY_TWIP = 9026    # build_report.js의 W (표 폭 기준)
FONT = "맑은 고딕"


def load_body() -> list:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "body.json"
        subprocess.run(["node", str(HERE / "build_report.js")], check=True,
                       env={**os.environ, "JSON_OUT": str(out)})
        return json.loads(out.read_text(encoding="utf-8"))


class Writer:
    def __init__(self, hwp):
        self.h = hwp

    # ---------------------------------------------------------------- 서식
    def para(self, align="left", left_twip=0, hanging_twip=0, before_twip=0, after_twip=0, line=160):
        h = self.h
        ps = h.HParameterSet.HParaShape
        h.HAction.GetDefault("ParagraphShape", ps.HSet)
        ps.AlignType = {"both": 0, "left": 1, "right": 2, "center": 3}[align]
        # 한글 내어쓰기는 첫 줄을 왼쪽 여백에 두고 둘째 줄부터 더 들여 쓴다 (Word는 반대) → 여백에서 hanging을 뺀다
        ps.LeftMargin = h.PointToHwpUnit((left_twip - hanging_twip) / 20)
        ps.Indentation = -h.PointToHwpUnit(hanging_twip / 20)
        ps.PrevSpacing = h.PointToHwpUnit(before_twip / 20)
        ps.NextSpacing = h.PointToHwpUnit(after_twip / 20)
        ps.LineSpacingType = 0
        ps.LineSpacing = line
        h.HAction.Execute("ParagraphShape", ps.HSet)

    def char(self, size=10.5, bold=False, italic=False, color="000000", latin=FONT, hangul=FONT):
        h = self.h
        cs = h.HParameterSet.HCharShape
        h.HAction.GetDefault("CharShape", cs.HSet)
        cs.Height = h.PointToHwpUnit(size)
        cs.Bold, cs.Italic = int(bold), int(italic)
        cs.TextColor = h.RGBColor(int(color[0:2], 16), int(color[2:4], 16), int(color[4:6], 16))
        for lang, face in (("Hangul", hangul), ("Latin", latin), ("Hanja", hangul), ("Japanese", hangul),
                           ("Other", latin), ("Symbol", latin), ("User", latin)):
            setattr(cs, f"FaceName{lang}", face)
            setattr(cs, f"FontType{lang}", 1)   # TTF
        h.HAction.Execute("CharShape", cs.HSet)

    def text(self, t: str):
        if not t:
            return
        h = self.h
        it = h.HParameterSet.HInsertText
        h.HAction.GetDefault("InsertText", it.HSet)
        it.Text = t
        h.HAction.Execute("InsertText", it.HSet)

    # ---------------------------------------------------------------- 블록
    def run(self, r: dict, base_size=10.5):
        font = r.get("font")
        latin, hangul = FONT, FONT
        if isinstance(font, dict):
            latin, hangul = font.get("ascii", FONT), FONT
        elif font and font != "Malgun Gothic":
            latin = hangul = font
        self.char(size=r.get("size", base_size * 2) / 2, bold=r.get("bold", False), italic=r.get("italics", False),
                  color=r.get("color", "000000"), latin=latin, hangul=hangul)
        # 알고리즘 상자의 탭(줄 번호 뒤)은 한글 기본 탭 간격이 넓어 공백으로 바꾼다
        self.text(r.get("text", "").replace("\t", "  "))

    def paragraph(self, p: dict, in_cell=False):
        h = self.h
        if p.get("pageBreakBefore"):
            h.HAction.Run("BreakPage")
        sp, ind = p.get("spacing", {}), p.get("indent", {})
        title = p.get("heading") == "Title"
        line = 130 if in_cell else round(160 * sp.get("line", 276) / 276)
        self.para(align="center" if title else p.get("alignment", "left"),
                  left_twip=ind.get("left", 0), hanging_twip=ind.get("hanging", 0),
                  before_twip=sp.get("before", 0), after_twip=sp.get("after", 0 if in_cell else 120), line=line)
        runs = p.get("children", [])
        if p.get("hwpEq"):   # 한글 수식 개체 + 글자로 된 식 번호(마지막 run)만 남김
            self.equation(p["hwpEq"])
            runs = runs[-1:]
        for r in runs:
            if r["k"] == "ImageRun":
                t = r["transformation"]
                w_mm = min(t["width"] * 25.4 / 96, BODY_MM)
                h.InsertPicture(r["src"], True, 1, False, False, 0, w_mm, w_mm * t["height"] / t["width"])
            elif title:
                self.run({**r, "size": 34, "bold": True})
            else:
                self.run(r)

    def equation(self, script: str, size=10.5):
        h = self.h
        eq = h.HParameterSet.HEqEdit
        h.HAction.GetDefault("EquationCreate", eq.HSet)
        eq.string = script
        eq.BaseUnit = h.PointToHwpUnit(size)
        h.HAction.Execute("EquationCreate", eq.HSet)

    def table(self, t: dict):
        h = self.h
        widths = t["columnWidths"]
        scale = BODY_MM / DOCX_BODY_TWIP
        tc = h.HParameterSet.HTableCreation
        h.HAction.GetDefault("TableCreate", tc.HSet)
        tc.Rows, tc.Cols = len(t["rows"]), len(widths)
        tc.WidthType, tc.HeightType = 2, 0
        tc.WidthValue = h.MiliToHwpUnit(sum(widths) * scale)
        tc.CreateItemArray("ColWidth", len(widths))
        for i, w in enumerate(widths):
            tc.ColWidth.SetItem(i, h.MiliToHwpUnit(w * scale - 3.6))   # 셀 안 여백(좌우 1.8 mm) 제외
        # 글자처럼 취급한 표는 쪽을 넘어 나뉘지 않는다: 알고리즘 상자(cantSplit)만 그렇게 두고 긴 표는 나뉘게 둔다
        tc.TableProperties.TreatAsChar = 1   # 떠 있는 표는 다음 쪽으로 밀릴 때 앞쪽에 큰 빈칸을 남김 (본문 표는 모두 한 쪽 미만)
        tc.TableProperties.TextWrap = 1
        h.HAction.Execute("TableCreate", tc.HSet)
        cells = [c for row in t["rows"] for c in row["children"]]
        for n, cell in enumerate(cells):
            for i, p in enumerate(cell["children"]):
                if i:
                    h.HAction.Run("BreakPara")
                self.paragraph(p, in_cell=True)
            if cell.get("shading"):
                self.shade(cell["shading"]["fill"])
            if n < len(cells) - 1:
                h.HAction.Run("TableRightCell")
        h.HAction.Run("Cancel")
        h.HAction.Run("CloseEx")      # 표 밖으로
        h.HAction.Run("MoveDocEnd")

    def shade(self, fill: str):
        h = self.h
        h.HAction.Run("TableCellBlock")   # 셀 서식은 셀을 블록으로 잡아야 적용됨
        cb = h.HParameterSet.HCellBorderFill
        h.HAction.GetDefault("CellFill", cb.HSet)
        cb.FillAttr.type = h.BrushType("NullBrush|WinBrush")
        cb.FillAttr.WinBrushFaceColor = h.RGBColor(int(fill[0:2], 16), int(fill[2:4], 16), int(fill[4:6], 16))
        cb.FillAttr.WinBrushHatchColor = h.RGBColor(0, 0, 0)
        cb.FillAttr.WinBrushFaceStyle = h.HatchStyle("None")
        cb.FillAttr.WindowsBrush = 1
        h.HAction.Execute("CellFill", cb.HSet)
        h.HAction.Run("Cancel")

    def page_numbers(self):
        h = self.h
        pn = h.HParameterSet.HPageNumPos
        h.HAction.GetDefault("PageNumPos", pn.HSet)
        pn.DrawPos = h.PageNumPosition("BottomCenter")
        h.HAction.Execute("PageNumPos", pn.HSet)


def main() -> int:
    body = load_body()
    hwp = win32com.client.Dispatch("HWPFrame.HwpObject")
    hwp.SetMessageBoxMode(0x2FFF1)   # 숨은 창의 메시지 상자에 기본값으로 자동 응답 (안 하면 대화 상자에서 멈춤)
    try:
        w = Writer(hwp)
        w.page_numbers()
        for i, block in enumerate(body):
            if i:
                hwp.HAction.Run("BreakPara")
            (w.table if block["k"] == "Table" else w.paragraph)(block)
        if not hwp.SaveAs(str(OUT), "HWP", ""):
            raise RuntimeError("HWP 저장 실패")
        print(f"{OUT} ({hwp.PageCount}쪽)")
        if "--pdf" in sys.argv:
            hwp.SaveAs(str(OUT.with_suffix(".pdf")), "PDF", "")
    finally:
        hwp.Clear(1)
        hwp.Quit()
    return 0


if __name__ == "__main__":
    sys.exit(main())
