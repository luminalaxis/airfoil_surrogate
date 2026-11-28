// 보고서 초안 생성: node report_materials/build_report.js  → report_materials/report_draft.docx
// 한글(.hwp)은 python report_materials/build_hwp.py (이 파일을 JSON_OUT 모드로 실행해 본문을 받아 감)
const fs = require("fs");
const path = require("path");
const docx = require("docx");
const {
  Document, Packer, AlignmentType, HeadingLevel, WidthType, ShadingType, BorderStyle, LevelFormat, PageNumber, Footer,
} = docx;
// JSON_OUT=파일: docx 객체 대신 옵션만 담은 평범한 객체로 본문을 만들어 JSON으로 내보냄 (k = 종류)
const JSON_OUT = process.env.JSON_OUT;
const NAMES = ["Paragraph", "TextRun", "Table", "TableRow", "TableCell", "ImageRun"];
const [Paragraph, TextRun, Table, TableRow, TableCell, ImageRun] = JSON_OUT
  ? NAMES.map(k => class { constructor(o) { Object.assign(this, typeof o === "string" ? { text: o } : o, { k }); } })
  : NAMES.map(k => docx[k]);

const FONT = "Malgun Gothic";
const ROOT = path.join(__dirname, "..");
const EDGE = path.join(ROOT, "examples/airfoil_dataset/runs/ml/main_base/edge_cases_mlp");
const W = 9026; // A4 본문 폭 (여백 1인치) [DXA]

const p = (text, opts = {}) => new Paragraph({
  spacing: { after: 120, line: 300 }, ...opts,
  children: (Array.isArray(text) ? text : [text]).map(t => typeof t === "string" ? new TextRun(t) : t),
});
const b = t => new TextRun({ text: t, bold: true });
// HWP=1: 한글 변환용. 한글은 Word 제목 스타일에 자동 개요 번호를 붙이고 글머리 번호 목록을 버리므로,
// 제목은 직접 서식, 글머리표는 "• " 글자로 넣는다
const HWP = !!process.env.HWP || !!JSON_OUT;
const heading = (t, lvl, size, color, before, after) => HWP
  ? new Paragraph({ keepNext: true, spacing: { before, after },
      children: [new TextRun({ text: t, bold: true, size, color, font: FONT })] })
  : new Paragraph({ heading: lvl, children: [new TextRun(t)] });
const h1 = t => heading(t, HeadingLevel.HEADING_1, 28, "1F3864", 320, 140);
const h2 = t => heading(t, HeadingLevel.HEADING_2, 23, "2E5496", 220, 100);
const bullet = (t, level = 0) => {
  const runs = (Array.isArray(t) ? t : [t]).map(x => typeof x === "string" ? new TextRun(x) : x);
  return HWP
    ? new Paragraph({ spacing: { after: 60, line: 288 }, indent: { left: 400 + level * 400, hanging: 260 },
        children: [new TextRun(level ? "– " : "• "), ...runs] })
    : new Paragraph({ numbering: { reference: "bul", level }, spacing: { after: 60, line: 288 }, children: runs });
};
const caption = t => new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { before: 60, after: 200 },
  children: [new TextRun({ text: t, size: 18, italics: true })],
});
// 알고리즘 상자: 위·아래 굵은 선, 줄 번호, 키워드 굵게, ▷ 뒤는 주석(회색). 줄 수준 -1 = 번호 없는 Input/Output 줄
const MONO = { ascii: "Consolas", hAnsi: "Consolas", cs: "Consolas", eastAsia: FONT };
const KW = "Input:|Output:|for each|for|to|do|if|then|else|return|break";
function algo(title, lines) {
  const rule = { style: BorderStyle.SINGLE, size: 12, color: "000000" };
  const none = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
  const isKw = new RegExp(`^(${KW})$`);
  let n = 0;
  const line = ([lvl, text]) => {
    const [code, note] = text.split("▷");
    const runs = code.split(new RegExp(`(?<![\\w])(${KW})(?![\\w])`)).filter(Boolean)
      .map(t => new TextRun({ text: t, font: MONO, size: 18, bold: isKw.test(t) }));
    if (note !== undefined) runs.push(new TextRun({ text: "▷" + note, font: MONO, size: 18, color: "6A6A6A", italics: true }));
    return new Paragraph({ spacing: { after: 20, line: 264 }, tabStops: [{ type: "left", position: 520 }],
      indent: { left: 520 + Math.max(lvl, 0) * 360, hanging: 520 + Math.max(lvl, 0) * 360 },
      children: [new TextRun({ text: lvl < 0 ? "" : `${++n}:`, font: MONO, size: 16, color: "6A6A6A" }),
                 new TextRun({ text: "\t" + "    ".repeat(Math.max(lvl, 0)), font: MONO, size: 18 }), ...runs] });
  };
  const cell = (children, b) => new TableCell({ borders: b, width: { size: W, type: WidthType.DXA },
    margins: { top: 60, bottom: 60, left: 120, right: 120 }, children });
  return new Table({ width: { size: W, type: WidthType.DXA }, columnWidths: [W], rows: [
    new TableRow({ cantSplit: true, children: [cell([new Paragraph({ keepNext: true, children: [new TextRun({ text: title, bold: true, size: 20 })] })],
      { top: rule, bottom: { ...rule, size: 6 }, left: none, right: none })] }),
    new TableRow({ cantSplit: true, children: [cell(lines.map(line), { top: none, bottom: rule, left: none, right: none })] }),
  ] });
}

const todo = t => new Paragraph({
  spacing: { after: 120 },
  children: [new TextRun({ text: `[작성 필요] ${t}`, color: "C00000", bold: true })],
});

const border = { style: BorderStyle.SINGLE, size: 4, color: "999999" };
const borders = { top: border, bottom: border, left: border, right: border };
function table(header, rows, widths, left = false) {  // left: 글이 긴 표는 본문 칸도 왼쪽 정렬
  const total = widths.reduce((a, c) => a + c, 0);
  const cell = (text, i, head) => new TableCell({
    borders, width: { size: widths[i], type: WidthType.DXA },
    shading: head ? { fill: "DCE6F1", type: ShadingType.CLEAR } : undefined,
    margins: { top: 50, bottom: 50, left: 90, right: 90 },
    children: [new Paragraph({
      alignment: i === 0 || (left && !head) ? AlignmentType.LEFT : AlignmentType.CENTER,
      children: [new TextRun({ text: String(text), bold: head, size: 18 })],
    })],
  });
  return new Table({
    width: { size: total, type: WidthType.DXA }, columnWidths: widths,
    rows: [new TableRow({ tableHeader: true, children: header.map((t, i) => cell(t, i, true)) }),
           ...rows.map(r => new TableRow({ children: r.map((t, i) => cell(t, i, false)) }))],
  });
}
const img = (file, w, h) => new Paragraph({
  alignment: AlignmentType.CENTER,
  children: [new ImageRun({ type: "png", src: path.join(EDGE, file),
                            data: JSON_OUT ? undefined : fs.readFileSync(path.join(EDGE, file)),
                            transformation: { width: w, height: h } })],
});

const body = [
  new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun("CFD 없이 에어포일 양항계수를 예측하는 회귀 모델")] }),
  p([new TextRun({ text: "인공지능개론 텀프로젝트 최종 보고서 (초안) · 2026 가을", size: 20 })], { alignment: AlignmentType.CENTER }),
  todo("팀원 전원의 이름·학번을 제목 바로 아래에 표기 (CS231n 양식: 저자는 제목 아래)"),

  // ---------------------------------------------------------------- 초록 (300단어 이내)
  // 수치는 본문 표에서 옮겨 옴. 재실행 후 본문 표와 함께 갱신할 것
  h1("초록"),
  p("에어포일의 양력·항력계수를 CFD 없이 즉시 예측하는 회귀 대리 모델을 만들고, 어떤 조건에서 믿을 수 있는지 검증했다. UIUC·NACA 형상 633개 × 받음각 12개, 총 7,596건을 Ansys Fluent 2D(k-ω SST, Re 4.56×10⁵)로 해석해 데이터를 만들고, 형상을 CST 계수 16개로 표현해 받음각과 함께 입력으로 썼다. 얇은 익형 이론 기준 방법, LightGBM, MLP 5-시드 앙상블을 형상 단위 분할과 처음 보는 고캠버 계열(test_ood)에서 비교했다. MLP는 같은 분포에서 CL 상대오차 2.4%, CD 6.9%로 기준 방법 대비 CL 오차를 약 1/10로 줄였지만, 처음 보는 고캠버 형상에서는 오차가 약 2.5~3배로 커졌다. 형상 물리량을 입력에 더하면 처음 보는 형상의 CD가 유의하게 개선됐고, 검증 세트로 보정한 90% 예측 구간은 test에서 88~92%의 실제 포함률을 보였다. 새 형상 261개를 추가하자 처음 보는 형상의 오차가 오히려 커졌는데, 이는 데이터의 양보다 분포가 일반화를 좌우함을 시사한다."),

  // ---------------------------------------------------------------- 1. 서론
  h1("1. 서론"),
  p("에어포일의 양력계수(CL)와 항력계수(CD)는 날개 설계의 기본 입력이다. 전산유체역학(CFD) 해석은 정확하지만 본 프로젝트에서 케이스 하나에 평균 1.4분, 7,596건 전체에 계산 시간 약 174시간이 들었다. 형상과 받음각을 바꿔 가며 수천 번 평가해야 하는 초기 설계 탐색에는 부담이 크다. 본 프로젝트는 CFD 결과로 회귀 모델을 학습해, 형상과 받음각만으로 CL·CD를 즉시 예측하는 대리 모델(surrogate model)을 만들고 그 적용 범위를 검증한다."),
  p("본 과제의 범위는 다음과 같다."),
  bullet([b("입력: "), "CST 형상 계수 16개(윗면·아랫면 각 8개) + 받음각 α = 17개"]),
  bullet([b("목표값: "), "CL, log10 CD (CD는 0.013~0.22로 17배 범위라 로그 변환)"]),
  bullet([b("조건: "), "Re = 4.56×10⁵ 단일(코드 0.3 m, 유속 22.22 m/s), 받음각 4°, 6°, 7~16° (12개)"]),
  bullet([b("검증 질문: "), "처음 보는 형상(고캠버 계열)과 실속 부근에서도 예측이 유지되는가"]),
  p("주요 결과는 다음과 같다."),
  bullet("실패는 처음 보는 고캠버 형상과 실속 부근에 집중된다. 최악 사례 5건 중 4건이 고캠버 형상이며 모두 CL 과소·CD 과대 예측 (표 11)"),
  bullet("데이터를 늘린다고 일반화가 좋아지지 않는다. 새 형상 261개 추가 후 처음 보는 형상의 CL 오차가 0.059 → 0.072로 악화 — 고캠버 비율이 절반으로 줄었기 때문 (표 12)"),
  bullet("형상 물리량(두께·캠버·α0 등)을 입력에 넣은 개선 4만이 처음 보는 형상의 CD를 유의하게 개선 (표 9)"),

  // ---------------------------------------------------------------- 2. 관련 연구
  h1("2. 관련 연구"),
  h2("2.1 선행연구 분석 — 무엇을 가져오고, 무엇이 비어 있었나"),
  p("선행연구는 세 갈래다. ① 빠르지만 물리를 단순화한 고전 해석(얇은 익형 이론 [4], XFOIL [10]), ② CFD 결과로 학습한 딥러닝 대리 모델(유동장 예측 [1], 공개 데이터셋과 벤치마크 [2]), ③ 형상 표현·난류 모델·통계 방법 같은 도구([3], [6]–[9]). 각 연구에서 가져온 것과 본 과제 관점에서 비어 있던 부분을 표 1에 정리했다."),
  table(["선행연구", "핵심 내용", "본 과제가 가져온 것", "비어 있던 부분 → 본 과제의 대응"], [
    ["얇은 익형 이론 [4]", "CL = 2π(α − α0) 해석해", "기준 방법(하한선), 잔차 학습(개선 3), α0를 형상 물리량으로 사용(개선 4)", "두께·점성·실속을 무시하고 CD는 예측 못 함 → 학습 모델이 넘어야 할 기준으로만 사용"],
    ["XFOIL [10]", "선형 와도 패널법(비점성)과 적분형 경계층 해석을 결합해 CL·CD를 빠르게 계산", "'빠른 대안'의 비교 기준(서론)", "사용 설명서도 실속 부근·실속 후에서 정확도가 떨어진다고 밝힘 → 실속 부근·실속 후를 별도 조건으로 평가 (직접 비교는 하지 않음)"],
    ["Thuerey 외 [1]", "UIUC 형상 1,505개의 RANS 해석(OpenFOAM, Spalart–Allmaras, Re 0.5~5×10⁶, α ±22.5°) 결과로 U-Net을 학습해 압력·속도장 예측. 학습 데이터 양·가중치 수에 따른 오차 분석", "UIUC 좌표 + RANS 해석으로 학습 데이터를 만드는 방식, 학습에 없던 형상(30개)으로 시험, 모델 크기 비교(통제 실험 2)", "유동장 오차만 보고하고 CL·CD는 평가하지 않음. 시드 간 변동만 보고하고 예측 불확실성은 주지 않음 → 계수를 직접 예측하는 입력 17개 모델 + 보정된 90% 예측 구간"],
    ["AirfRANS [2]", "NACA 4·5자리 형상 1,000건의 RANS(OpenFOAM, k-ω SST, Re 2~6×10⁶, α −5~15°) 공개 데이터셋. 유동장 오차가 작아도 힘 계수(특히 항력) 정확도를 보장하지 않음을 보임", "CL·CD(적분량) 기준 평가, 분포 밖 시험 과제(Re·받음각 외삽)를 따로 두는 설계", "받음각 상한 15°는 실속을 피하려고 정한 것이고, 분포 밖 형상 시험은 하지 않았다고 스스로 한계로 밝힘 → 고캠버 계열을 통째로 뺀 test_ood, 실속 부근·실속 후 조건별 평가"],
    ["CST [3]", "Bernstein 다항식 계수로 매끄러운 형상 표현", "형상 입력을 면당 8개(실험 1: 4개) 계수로 축소", "계수만으로는 두께·캠버 같은 물리량이 직접 드러나지 않음 → 형상 물리량 입력(개선 4), 계수 수 통제 실험(실험 1)"],
    ["k-ω SST [6]", "역압력 구배·박리 예측에 강한 2방정식 난류 모델", "정답 생성용 난류 모델", "큰 박리에서는 정상 해석이 진동함 → 수렴 판정으로 진동 케이스를 학습에서 분리"],
  ], [1500, 2300, 2500, 2726], true),
  caption("표 1. 선행연구에서 가져온 것과 본 과제의 대응"),
  p([b("방법론에서 가져와 바꾼 것: "), "LightGBM [7]의 분위 회귀로 예측 구간을 만들었다. 부트스트랩 [8]은 같은 형상의 케이스가 독립이 아니므로 케이스가 아닌 형상 단위로 다시 뽑도록 바꿨다. conformal 보정 [9]은 전체에 한 배수를 쓰는 대신 유동 구간마다 따로 배수를 구하는 그룹별 보정([9]의 group-balanced conformal)으로 적용했다."]),
  todo("참고문헌 [1]의 권·쪽수, [3]·[6]·[8]·[10]의 서지 정보는 출판사 사이트 접근이 막혀 원문 확인을 못 함 — 학교 도서관 DB로 확인"),
  h2("2.2 선행연구 대비 개선 목표"),
  table(["선행연구의 방식", "본 과제의 개선", "검증한 곳"], [
    ["유동장을 예측한 뒤 계수를 적분", "CL·log10 CD를 직접 예측하는 작은 모델 (입력 17개)", "5.2"],
    ["전체 평균 오차로 성능 보고", "부착 유동 / 실속 부근 / 실속 후 / 처음 보는 형상 조건별 오차", "5.3, 5.7"],
    ["처음 보는 개별 형상으로 시험", "처음 보는 형상 계열(고캠버)을 통째로 시험 + 형상 단위 부트스트랩 CI", "3.2, 5.1"],
    ["점 예측만 제공", "검증 세트로 보정한 90% 예측 구간", "5.6"],
    ["해석 결과를 모두 정답으로 사용", "수렴 판정으로 진동·발산 케이스 분리", "3.1"],
  ], [2700, 4826, 1500], true),
  caption("표 2. 선행연구 대비 개선 목표"),

  // ---------------------------------------------------------------- 3. 데이터
  h1("3. 데이터"),
  h2("3.1 Fluent 2D 해석 7,596건으로 정답을 만들었다"),
  bullet([b("형상: "), "NACA 4자리(공식 생성)와 UIUC 에어포일 좌표 데이터베이스 [5]에서 633개 형상. 뒷전 틈·칼날형 뒷전은 자동 정리"]),
  bullet([b("메시: "), "gmsh로 형상당 1개 생성, 원형 원거리 경계(반지름 50c), 첫 셀 y⁺ ≈ 1, 성장률 1.15"]),
  bullet([b("해석: "), "Ansys Fluent 2D, 압력 기반 정상 해석(가상 시간), k-ω SST 난류 모델 [6], 최대 600회 반복. 7,596건을 4개씩 병렬 실행"]),
  bullet([b("수렴 판정: "), "마지막 200회의 CL·CD 진폭으로 converged / oscillating / diverged 분류. 정답은 마지막 200회 평균"]),
  table(["항목", "값"], [
    ["전체 케이스 (형상 × 받음각)", "7,596 (633 × 12)"],
    ["converged / oscillating", "5,269 / 2,327"],
    ["학습에 쓴 수렴 상태", "converged만 (진동 케이스는 정답이 불확실해 제외)"],
  ], [4200, 4826]),
  caption("표 3. 데이터 구성"),

  h2("3.2 형상 단위로 나눠 누수를 막고, 고캠버 계열은 시험용으로만 남겼다"),
  bullet([b("CST 피팅: "), "좌표를 앞전에서 윗면·아랫면으로 나눠 Bernstein 다항식 계수를 최소제곱으로 구함 (면당 8개, 실험 1용 4개)"]),
  bullet([b("형상 단위 분할: "), "같은 형상의 받음각 케이스는 모두 같은 분할에 배치해 누수를 막음. family별 층화 70/15/15"]),
  bullet([b("처음 보는 형상: "), "고캠버 계열(high_camber) 10개 형상은 학습·검증에서 통째로 빼고 최종 평가(test_ood)에만 사용"]),
  table(["분할", "형상", "converged 케이스", "용도"], [
    ["train", "527", "4,273", "학습"],
    ["val", "49", "459", "조기 종료, 예측 구간 보정"],
    ["test", "47", "425", "최종 평가 (같은 분포)"],
    ["test_ood", "10", "112", "최종 평가 (처음 보는 고캠버)"],
  ], [1800, 1400, 2200, 3626]),
  caption("표 4. 형상 단위 분할"),


  // ---------------------------------------------------------------- 4. 방법
  h1("4. 방법"),
  h2("4.1 이론 기준 1개와 학습 모델 2개를 같은 조건에서 비교했다"),
  table(["모델", "구성", "90% 예측 구간"], [
    ["기준 방법", "얇은 익형 이론 CL = 2π(α − α0), log10 CD = 학습 평균", "없음"],
    ["LightGBM [7]", "목표값별 그래디언트 부스팅, 검증 손실로 조기 종료", "분위 회귀(5%, 95%)"],
    ["MLP", "은닉층 64×64, SiLU, Adam(lr 1e-3), 배치 256, 조기 종료(인내 100). 시드 5개", "5개 시드 예측의 표준편차 × 1.645"],
  ], [1700, 4826, 2500]),
  caption("표 5. 비교 모델 (모델 구조는 기획서대로 고정)"),

  h2("4.2 학습과 평가는 한 번의 실행으로 같은 분할·같은 지표에서 이루어진다"),
  p("알고리즘 1은 데이터셋에서 평가표가 나오기까지의 전체 흐름(code/learn.py의 train), 알고리즘 2는 그중 MLP 앙상블의 학습(MLPEnsemble)이다. 통제·개선 실험은 ▷로 표시한 선택 항목만 바꿔 같은 흐름을 다시 실행한다."),
  algo("알고리즘 1. 대리 모델 학습과 평가", [
    [-1, "Input: 데이터셋 D = {(형상 s, α, CST 계수 c, CL, log10 CD, 수렴 상태)}, 모델 M = {기준, LightGBM, MLP}, 보정 방식 κ ∈ {none, global, regime}"],
    [-1, "Output: 분할 × 조건별 MAE, 90% 구간 포함률과 95% CI"],
    [0, "x ← [c(16), α]   ▷ 실험 1: c(8) / 개선 3: + α−α0 / 개선 4: + 형상 물리량"],
    [0, "D_tr ← {train, converged},  D_val ← {val, converged},  D_ev ← test ∪ test_ood"],
    [0, "발산 케이스는 D_ev에서 빼고 건수만 기록"],
    [0, "for each 학습 케이스 i do  w_i ← λ if 실속 부근 else 1   ▷ 기본 λ = 1, 개선 1: λ = 3"],
    [0, "for each m ∈ M do"],
    [1, "f_m ← FIT(m, D_tr, D_val, w)   ▷ 기준: CL = 2π(α−α0), log10 CD = 학습 평균"],
    [2, "▷ LightGBM: 평균·5%·95% 분위 모델, 검증 손실이 100회 정체하면 조기 종료"],
    [2, "▷ MLP: 알고리즘 2"],
    [1, "(ŷ, lo, hi)_val ← f_m(D_val);  (ŷ, lo, hi)_ev ← f_m(D_ev)"],
    [1, "if κ ≠ none and f_m이 구간을 내면 then"],
    [2, "for each 그룹 g do   ▷ global: 전체 / regime: 예측 CL로 정한 유동 구간 (n ≥ 10)"],
    [3, "s_i ← |y_i − mid_i| / half_i,  i ∈ D_val ∩ g"],
    [3, "q_g ← s의 ⌈(n+1)·0.9⌉/n 분위수"],
    [3, "D_ev ∩ g의 구간 ← mid ± q_g · half"],
    [1, "for each (분할, 조건) ∈ {test, test_ood} × {all, attached, near_stall, post_stall, 수렴 상태} do"],
    [2, "MAE, 포함률 계산;  95% CI ← 형상 단위 부트스트랩 2,000회"],
    [0, "return metrics.csv, predictions.csv"],
  ]),
  caption("알고리즘 1. code/learn.py: train()"),
  algo("알고리즘 2. MLP 앙상블 학습 (FIT_MLP)", [
    [-1, "Input: D_tr, D_val, 가중치 w, 은닉층 H = (64, 64), 시드 수 K = 5, 학습률 10⁻³, 배치 256, 최대 2,000 에폭, 인내 P = 100"],
    [-1, "Output: 예측 평균 μ(x)와 보정 전 90% 구간"],
    [0, "x, y를 학습 세트의 평균·표준편차로 표준화   ▷ y = (CL, log10 CD)"],
    [0, "for k = 1 to K do"],
    [1, "시드 k로 초기화: f_k = Linear → SiLU → Linear → SiLU → Linear(2)"],
    [1, "best ← ∞, wait ← 0"],
    [1, "for epoch = 1 to 2,000 do"],
    [2, "for each 미니배치 B (매 에폭 셔플) do"],
    [3, "L ← (1/|B|) Σ_i w_i · ‖f_k(x_i) − y_i‖² / 2"],
    [3, "Adam으로 갱신 (weight decay 10⁻⁵)"],
    [2, "v ← D_val의 MSE"],
    [2, "if v < best − 10⁻⁶ then  best ← v,  가중치 저장,  wait ← 0"],
    [2, "else  wait ← wait + 1;  if wait ≥ P then break"],
    [1, "f_k ← 저장한 최적 가중치"],
    [0, "μ(x) ← mean_k f_k(x),  σ(x) ← std_k f_k(x)"],
    [0, "return μ,  [μ − 1.645σ, μ + 1.645σ]   ▷ 시드 간 불일치만 반영하므로 알고리즘 1에서 보정"],
  ]),
  caption("알고리즘 2. code/learn.py: MLPEnsemble.fit(), _train_one()"),

  // ---------------------------------------------------------------- 5. 실험
  h1("5. 실험"),
  h2("5.1 평균 오차가 아니라 어려운 조건별 오차와 신뢰구간으로 판단했다"),
  bullet([b("지표: "), "CL MAE, log10 CD MAE, 90% 예측 구간의 실제 포함률"]),
  bullet([b("조건별 평가: "), "부착 유동(attached), 실속 부근(CL 최대 받음각 ± 2°), 실속 후(post_stall), 처음 보는 형상(test_ood)"]),
  bullet([b("신뢰구간: "), "같은 형상의 케이스는 독립이 아니므로 형상 단위 부트스트랩(2,000회) [8]으로 95% 신뢰구간을 구함"]),
  bullet([b("공정 비교: "), "모든 비교는 같은 분할, 같은 평가 케이스, 같은 지표로 수행. test는 설정 확정 후 결과 확인에만 사용"]),

  h2("5.2 학습 모델은 기준 방법 대비 CL 오차를 약 1/10로 줄였다"),
  p([b("→ "), "두 학습 모델 모두 모든 조건에서 기준 방법보다 유의하게 정확하다(차이의 95% CI가 0을 포함하지 않음). CL은 MLP, 처음 보는 형상의 CD는 LightGBM이 앞서며, 한 모델이 모든 조건에서 우세하지는 않다."]),
  table(["분할", "모델", "CL MAE [95% CI]", "CL 상대오차", "log10 CD MAE [95% CI]", "CD 상대오차"], [
    ["test", "기준 방법", "0.372 [0.316, 0.423]", "30.5%", "0.177 [0.166, 0.189]", "40.8%"],
    ["test", "LightGBM", "0.046 [0.037, 0.056]", "3.8%", "0.032 [0.026, 0.038]", "7.7%"],
    ["test", "MLP", "0.030 [0.025, 0.035]", "2.4%", "0.028 [0.023, 0.034]", "6.9%"],
    ["test_ood", "기준 방법", "0.650 [0.538, 0.772]", "42.6%", "0.254 [0.208, 0.303]", "51.9%"],
    ["test_ood", "LightGBM", "0.130 [0.059, 0.219]", "8.5%", "0.058 [0.035, 0.083]", "15.3%"],
    ["test_ood", "MLP", "0.087 [0.060, 0.117]", "5.7%", "0.070 [0.049, 0.090]", "18.5%"],
  ], [1100, 1200, 1900, 1100, 2026, 1700]),
  caption("표 6. 기준 방법 대비 비교 (상대오차 = MAE ÷ 정답 평균, CD는 실제 CD로 환산)"),

  h2("5.3 실속 부근 × 처음 보는 형상에서 오차가 가장 크다"),
  p([b("→ "), "실속 부근과 처음 보는 형상이 겹치는 조건에서 오차가 가장 크다. 실속 후 표본은 test 21개, test_ood 13개로 적어 수치 변동이 크다."]),
  table(["조건", "n (test / ood)", "LightGBM CL", "MLP CL", "LightGBM log10 CD", "MLP log10 CD"], [
    ["실속 부근", "103 / 45", "0.064 / 0.130", "0.038 / 0.114", "0.035 / 0.053", "0.030 / 0.086"],
    ["실속 후", "21 / 13", "0.074 / 0.142", "0.061 / 0.078", "0.031 / 0.134", "0.042 / 0.066"],
  ], [1500, 1500, 1500, 1500, 1513, 1513]),
  caption("표 7. 유동 구간별 MAE (test / test_ood)"),

  h2("5.4 입력과 모델을 줄여도 같은 분포 성능은 그대로, 처음 보는 형상은 오히려 좋아졌다"),
  p([b("→ "), "같은 분포(test)에서는 차이가 작다. 처음 보는 형상에서는 입력을 줄이거나 작은 모델이 더 낫다 → 입력 차원이 작을수록 외삽이 덜 흔들린다는 가설."]),
  table(["실험", "바꾼 조건", "모델", "Δ test CL", "Δ test_ood CL", "Δ test_ood log10 CD"], [
    ["실험 1", "CST 16 → 8개", "LightGBM", "−0.007", "−0.016", "−0.003"],
    ["실험 1", "CST 16 → 8개", "MLP", "−0.001", "−0.040 *", "−0.041 *"],
    ["실험 2", "은닉층 32×32", "MLP", "+0.001", "−0.017 *", "−0.009 *"],
    ["실험 2", "은닉층 128×3", "MLP", "−0.003 *", "−0.014 *", "+0.002"],
  ], [1100, 1700, 1200, 1500, 1700, 1826]),
  caption("표 8. 기준 설정(CST 16개, 64×64) 대비 MAE 차이. 음수 = 개선, * = 95% CI가 0을 포함하지 않음"),

  h2("5.5 개선안 4개 중 형상 물리량 입력만 처음 보는 형상을 유의하게 개선했다"),
  p([b("→ "), "개선 4(두께·캠버와 그 위치, 뒷전 두께, α0를 입력에 추가)가 처음 보는 형상의 CD를 유의하게 개선했다. 개선 1·2는 유의한 효과가 없다."]),
  table(["개선", "내용", "모델", "Δ test CL", "Δ test_ood CL", "Δ test_ood log10 CD"], [
    ["개선 1", "실속 부근 가중치 ×3", "MLP", "+0.001", "−0.010", "−0.005"],
    ["개선 2", "처음 보는 계열 30% 학습", "MLP", "−0.001", "+0.012", "+0.010"],
    ["개선 3", "얇은 익형 이론과의 차이 학습", "MLP", "−0.006 *", "−0.009", "−0.006"],
    ["개선 4", "CST 8개 + 형상 물리량", "MLP", "−0.005", "−0.038", "−0.036 *"],
  ], [1000, 2400, 1000, 1400, 1500, 1726]),
  caption("표 9. 개선 실험 (개선 3·4는 기획서 수정으로 추가). 개선 2는 학습에 넣은 형상을 평가에서 빼 test_ood 77개로 비교"),

  h2("5.6 보정 후 90% 구간이 실제로 90% 근처를 맞춘다 — 처음 보는 형상은 MLP만"),
  p("모델이 내놓는 90% 구간은 실제 포함률이 37~71%로 지나치게 좁았다. 검증 세트로 구간 폭을 조정하는 split conformal 보정 [9]을 전체(global)와 유동 구간별(regime)로 적용했다."),
  p([b("→ "), "보정 후 test 포함률이 목표 90% 근처로 맞춰진다. 처음 보는 형상에서는 MLP만 유지되고 LightGBM은 62~76%에 그친다."]),
  table(["분할", "모델", "보정 없음", "global", "regime"], [
    ["test", "LightGBM", "0.55 / 0.71", "0.85 / 0.87", "0.86 / 0.89"],
    ["test", "MLP", "0.37 / 0.40", "0.87 / 0.92", "0.88 / 0.92"],
    ["test_ood", "LightGBM", "0.40 / 0.58", "0.62 / 0.75", "0.62 / 0.76"],
    ["test_ood", "MLP", "0.36 / 0.30", "0.88 / 0.96", "0.88 / 0.96"],
  ], [1500, 1700, 1942, 1942, 1942]),
  caption("표 10. 90% 예측 구간의 실제 포함률 (CL / log10 CD)"),

  h2("5.7 최악 사례 5건 중 4건이 처음 보는 고캠버 형상이다"),
  p("평가 세트에서 5개 범주(실속 직전·직후, 실속 후, 부착 유동 test·test_ood)마다 대표 사례(오차 점수가 범주 중앙값에 가장 가까움)와 최악 사례(오차 점수 최대)를 골라 10개를 분석했다. 오차 점수는 CL·log10 CD 오차를 각각 모델 평균 오차로 나눠 더한 값이다."),
  table(["범주", "대표 (점수)", "최악 (점수)"], [
    ["실속 직전", "naca6315 α13 (1.9)", "dae21 α15, ood (10.5)"],
    ["실속 직후", "naca5412 α15 (2.2)", "dae11 α16, ood (10.7)"],
    ["실속 후", "goe226 α16, ood (2.8)", "naca633218 α15 (7.4)"],
    ["부착 유동 test", "e398 α4 (0.8)", "goe670 α9 (6.2)"],
    ["부착 유동 ood", "e591 α9 (2.4)", "s1210 α10 (9.4)"],
  ], [2400, 3313, 3313]),
  caption("표 11. 사례 분석 10개 (MLP, 기준 설정)"),
  img("02_stall_pre_worst_dae21_Re456346_a15.png", 560, 223),
  caption("그림 1. 최악 사례 dae21 (처음 보는 고캠버 형상): CL을 받음각 전 구간에서 낮게, CD를 높게 예측"),
  bullet([b("관찰: "), "최악 사례 5개 중 4개가 처음 보는 고캠버 형상이며, 모두 CL은 과소·CD는 과대 예측"]),
  bullet([b("가설: "), "학습 데이터에서 캠버가 큰 형상의 비율이 작아, 모델이 고캠버의 양력 증가를 평균 쪽으로 끌어내림 (5.8절에서 검토)"]),
  h2("5.8 데이터의 양보다 분포가 일반화를 결정한다"),
  p("새 UIUC 형상 261개를 추가했을 때 같은 분포(test)의 CL 오차는 설정마다 2~13% 줄었지만, 처음 보는 형상(test_ood)의 CL 오차는 오히려 늘었다(MLP CST 16개·64×3, 시드 묶음 5벌 평균: 0.059 → 0.072). 형상 물리량을 입력에 넣은 설정은 변화가 거의 없었다(0.053 → 0.054)."),
  table(["캠버", "추가 전 학습 형상", "추가 후 학습 형상"], [
    ["≥ 0.06", "10.9% (29개)", "6.1% (32개)"],
    ["≥ 0.07", "4.9% (13개)", "2.5% (13개)"],
  ], [2400, 3313, 3313]),
  caption("표 12. 고캠버 형상의 학습 비율 (새 형상의 평균 캠버 0.031, test_ood 평균 0.080)"),
  p("고캠버 형상의 개수는 그대로였지만 비율이 절반으로 줄었다. test_ood 형상 중 주변에 새 형상이 추가되지 않은 5개는 모두 오차가 커졌고, 새 형상이 근처에 추가된 형상 일부는 좋아졌다(형상별 상관 −0.49, 형상 10개라 약한 근거). 데이터의 양보다 분포가 일반화에 더 중요하다는 근거로 해석한다."),
  h2("5.9 한계와 리스크"),
  table(["리스크", "영향", "완화책", "남은 위험"], [
    ["정답이 SST 단일 모델의 2D 정상 해석", "실제 날개 성능과 차이 가능", "풍동 데이터와 비교는 범위 밖으로 명시", "절대값 신뢰도 미검증"],
    ["진동 케이스 2,327개 제외", "실속 영역이 평가에서 빠져 test 성능이 낙관적", "실속 부근은 보정 구간과 함께 사용(6.2절 판정 ◐)", "재해석 여부 결정 필요"],
    ["Re 하나만 해석", "다른 Re로 일반화 미검증", "적용 범위를 Re 4.56×10⁵로 한정", "다른 Re에서는 사용 불가"],
    ["처음 보는 형상 10개", "test_ood 신뢰구간이 넓음", "형상 단위 부트스트랩 CI 함께 보고", "결론의 근거가 약함"],
    ["시드 한 벌(5개)로 비교", "test_ood 0.01~0.02 차이는 시드 변동일 수 있음", "주요 실험 시드 5벌 반복", "반복 전까지 작은 차이는 판단 보류"],
  ], [2200, 2300, 2500, 2026], true),
  caption("표 13. 한계와 리스크"),

  // ---------------------------------------------------------------- 6. 결론
  h1("6. 결론"),
  h2("6.1 핵심 결과와 배운 점"),
  bullet("학습 모델은 기준 방법 대비 CL 오차를 약 10분의 1로 줄였으며, 같은 분포에서 CL 상대오차 2~4%, CD 7~8% 수준 (표 6)"),
  bullet("처음 보는 고캠버 형상과 실속 부근이 주된 실패 조건이며, 형상 물리량 입력(개선 4)이 처음 보는 형상의 CD를 유의하게 개선 (표 9, 11)"),
  bullet("예측 구간은 보정 없이는 지나치게 좁고, 검증 세트 보정으로 test에서 90% 근처의 포함률을 얻음 (표 10)"),
  bullet("배운 점: 같은 분포의 평균 오차만 보면 모델이 충분해 보이지만, 처음 보는 형상 계열과 실속 부근으로 나눠 보면 실패 조건이 드러난다. 평가 분할과 조건을 먼저 설계해야 개선 방향이 보인다"),
  h2("6.2 적용 범위"),
  table(["적용 조건", "판정", "근거"], [
    ["부착 유동, 학습 분포 안의 형상", "● 사용 가능", "CL MAE 0.030 (표 6)"],
    ["실속 부근 · 실속 후", "◐ 보정된 예측 구간과 함께 사용", "MAE 1.3~2배 (표 7)"],
    ["처음 보는 고캠버 형상", "○ 단독 사용 금지 — CFD 확인 필요", "CL MAE 0.087, 최악 사례 집중 (표 6, 11)"],
  ], [3400, 3226, 2400]),
  h2("6.3 향후 과제"),
  table(["항목", "권고안", "근거"], [
    ["채택 모델", "MLP + 형상 물리량 입력 + regime conformal 구간", "표 9, 10"],
    ["다음 데이터 투자", "형상 수보다 고캠버(캠버 ≥ 0.06) 비율 확보", "5.8절, 표 12"],
    ["진동 케이스 2,327개", "재해석해 실속 영역 평가에 포함할지 결정", "표 13"],
  ], [2400, 4626, 2000]),
  todo("향후 계획과 일정: 주요 실험 시드 5벌 반복, 진동 케이스 재해석(A 계획) 여부, 15주차 설정 확정"),

  // ---------------------------------------------------------------- 참고문헌
  h1("참고문헌"),
  ...[
    "[1] Thuerey, N., Weißenow, K., Prantl, L., & Hu, X. (2020). Deep learning methods for Reynolds-averaged Navier–Stokes simulations of airfoil flows. AIAA Journal, 58(1), 25–36. https://doi.org/10.2514/1.J058291",
    "[2] Bonnet, F., Mazari, J. A., Cinnella, P., & Gallinari, P. (2022). AirfRANS: High fidelity computational fluid dynamics dataset for approximating Reynolds-averaged Navier–Stokes solutions. NeurIPS Datasets and Benchmarks Track.",
    "[3] Kulfan, B. M. (2008). Universal parametric geometry representation method. Journal of Aircraft, 45(1), 142–158.",
    "[4] Anderson, J. D. Fundamentals of Aerodynamics. McGraw-Hill. (얇은 익형 이론)",
    "[5] UIUC Applied Aerodynamics Group. UIUC Airfoil Coordinates Database. https://m-selig.ae.illinois.edu/ads/coord_database.html",
    "[6] Menter, F. R. (1994). Two-equation eddy-viscosity turbulence models for engineering applications. AIAA Journal, 32(8), 1598–1605.",
    "[7] Ke, G., et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. Advances in Neural Information Processing Systems 30.",
    "[8] Efron, B. (1979). Bootstrap methods: Another look at the jackknife. The Annals of Statistics, 7(1), 1–26.",
    "[9] Angelopoulos, A. N., & Bates, S. (2021). A gentle introduction to conformal prediction and distribution-free uncertainty quantification. arXiv:2107.07511.",
    "[10] Drela, M. (1989). XFOIL: An analysis and design system for low Reynolds number airfoils. In T. J. Mueller (Ed.), Low Reynolds Number Aerodynamics (Lecture Notes in Engineering, Vol. 54, pp. 1–12). Springer.",
  ].map(t => p(t, { spacing: { after: 80 } })),

  // ---------------------------------------------------------------- 부록
  h1("부록 (보충 자료)"),
  h2("A. 재현 방법"),
  bullet("코드: airfoil_surrogate 패키지 (저장소 루트), 설정: examples/airfoil_dataset/project.toml"),
  bullet("데이터 생성: afs mesh → afs run → afs collect → afs dataset"),
  bullet("본 보고서의 결과: examples/airfoil_dataset/run_main.sh (학습·비교·사례 분석 일괄 실행)"),
  h2("B. 생성형 AI 활용 기록 (최대 3건)"),
  todo("요청 / 확인 / 수정 내용을 팀이 직접 작성"),
  h2("C. 팀원 기여"),
  todo("팀원별 기여(자료 생성 / 모델 / 평가 / 보고서)를 한두 문장씩 작성"),
];

if (JSON_OUT) { fs.writeFileSync(JSON_OUT, JSON.stringify(body)); process.exit(0); }

const doc = new Document({
  styles: {
    default: { document: { run: { font: FONT, size: 21 } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", run: { font: FONT, size: 34, bold: true },
        paragraph: { alignment: AlignmentType.CENTER, spacing: { before: 0, after: 120 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 28, bold: true, color: "1F3864" },
        paragraph: { spacing: { before: 320, after: 140 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 23, bold: true, color: "2E5496" },
        paragraph: { spacing: { before: 220, after: 100 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [{ reference: "bul", levels: [
    { level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 400, hanging: 260 } } } },
    { level: 1, format: LevelFormat.BULLET, text: "–", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 800, hanging: 260 } } } },
  ] }] },
  sections: [{
    properties: { page: { margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ children: [PageNumber.CURRENT], size: 18 })] })] }) },
    children: body,
  }],
});

Packer.toBuffer(doc).then(buf => {
  const out = process.env.OUT || path.join(__dirname, "report_draft.docx");
  fs.writeFileSync(out, buf);
  console.log(out);
});
