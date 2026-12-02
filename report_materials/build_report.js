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
const EDGE = path.join(__dirname, "figures/edge_cases_lr03_base");  // collect.sh가 runs/ml/lr03_base/edge_cases_mlp에서 복사
const FIG = path.join(__dirname, "figures");
const W = 9026; // A4 본문 폭 (여백 1인치) [DXA]

const p = (text, opts = {}) => new Paragraph({
  spacing: { after: 120, line: 300 }, ...opts,
  children: (Array.isArray(text) ? text : [text]).map(t => typeof t === "string" ? new TextRun(t) : t),
});
const b = t => new TextRun({ text: t, bold: true });
// HWP=1: 한글 변환용. 한글은 Word 제목 스타일에 자동 개요 번호를 붙이고 글머리 번호 목록을 버리므로,
// 제목은 직접 서식, 글머리표는 "• " 글자로 넣는다
const HWP = !!process.env.HWP || !!JSON_OUT;
const heading = (t, lvl, size, color, before, after, pageBreakBefore = false) => HWP
  ? new Paragraph({ keepNext: true, pageBreakBefore, spacing: { before, after },
      children: [new TextRun({ text: t, bold: true, size, color, font: FONT })] })
  : new Paragraph({ heading: lvl, pageBreakBefore, children: [new TextRun(t)] });
const h1 = (t, newPage = false) => heading(t, HeadingLevel.HEADING_1, 28, "1F3864", 320, 140, newPage);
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
const img = (file, w, h) => new Paragraph({  // file: 전체 경로
  alignment: AlignmentType.CENTER,
  children: [new ImageRun({ type: "png", src: file, data: JSON_OUT ? undefined : fs.readFileSync(file),
                            transformation: { width: w, height: h } })],
});
// 번호 붙은 수식: 가운데 정렬 글자 + (n). 한글 변환도 평범한 문단으로 처리됨
const eq = (text, n, hwpEq) => new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { before: 80, after: 120 }, ...(JSON_OUT && hwpEq ? { hwpEq } : {}),
  children: [new TextRun({ text, italics: true }), new TextRun(`        (${n})`)],
});

const body = [
  new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun("CFD 없이 에어포일 양항계수를 예측하는 회귀 모델")] }),
  p([new TextRun({ text: "4조 임윤서 김태형 윤제영 박정명", size: 20 })], { alignment: AlignmentType.CENTER }),

  // ---------------------------------------------------------------- 초록 (300단어 이내)
  // 수치는 본문 표에서 옮겨 옴. 재실행 후 본문 표와 함께 갱신할 것
  h1("초록"),
  p("에어포일의 양력·항력계수를 CFD 없이 즉시 예측하는 회귀 대리 모델을 만들고, 어떤 조건에서 믿을 수 있는지 검증했다. 형상 633개 × 받음각 12개의 CFD 해석 7,596건으로 CST 계수 16개와 받음각을 입력으로 쓰는 얇은 익형 이론 기준 방법, LightGBM, MLP 앙상블을 형상 단위 분할과 처음 보는 고캠버 계열(test_ood)에서 비교했다. 학습률 등 하이퍼파라미터는 검증 세트로만 골랐다. MLP는 같은 분포에서 CL 상대오차 1.9%, CD 5.9%로 기준 방법 대비 CL 오차를 약 1/16로 줄였지만, 처음 보는 고캠버 형상에서는 오차가 약 2.5~3배로 커졌다. 형상 입력을 CST 계수 8개로 줄이면 처음 보는 형상의 오차가 평균적으로 줄었으나 시드 묶음마다 유의하지는 않았고, 같은 분포의 정확도는 떨어졌다. 검증 세트로 보정한 MLP의 90% 예측 구간은 test에서 88~89%의 실제 포함률을 보였다. 새 형상 261개를 추가하자 처음 보는 형상의 오차가 오히려 커졌는데, 이는 데이터의 양보다 분포가 일반화를 좌우함을 시사한다."),

  // ---------------------------------------------------------------- 1. 서론
  h1("1. 서론"),
  p("에어포일의 양력계수(CL)와 항력계수(CD)는 날개 설계의 기본 입력이다. 전산유체역학(CFD) 해석은 정확하지만 본 연구에서 케이스 하나에 평균 1.4분, 7,596건 전체에 계산 시간 약 174시간이 들었다. 형상과 받음각을 바꿔 가며 수천 번 평가해야 하는 초기 설계 탐색에는 부담이 크다."),
  p("본 연구는 CFD 결과로 회귀 모델을 학습해, 형상과 받음각만으로 CL·CD를 즉시 예측하는 대리 모델(surrogate model)을 만든다(그림 1). 입력은 CST 형상 계수 16개(윗면·아랫면 각 8개)와 받음각 α의 17개이고, 목표값은 CL과 log10 CD다(CD는 0.013~0.22로 17배 범위라 로그 변환). 조건은 Re = 4.56×10⁵ 하나(코드 0.3 m, 유속 22.22 m/s)와 받음각 4°, 6°, 7~16°의 12개다. 평균 오차보다 '처음 보는 형상과 실속 부근에서도 예측이 유지되는가'를 핵심 질문으로 두고, 평가 분할과 조건을 먼저 설계했다. 모델은 CFD를 돌리기 전, 형상과 받음각만 정해진 초기 설계 탐색 단계에서 후보를 거르는 데 쓴다."),
  p("입력 한 건의 예: 형상 e398, α = 4°의 입력은 윗면 CST 계수 (0.180, 0.380, 0.119, 0.577, 0.112, 0.472, 0.210, 0.373), 아랫면 (−0.125, −0.125, −0.040, −0.070, 0.004, 0.036, 0.030, 0.200)과 α = 4의 17개 값이고, CFD 정답은 CL = 1.016, CD = 0.0184(log10 CD = −1.735)다. 자료 출처는 형상 좌표가 UIUC 좌표 데이터베이스 [5]와 NACA 4자리 공식, CL·CD는 본 팀이 직접 수행한 Ansys Fluent 해석이다(4.1절)."),
  img(path.join(FIG, "fig1_pipeline.png"), 600, 86),
  caption("그림 1. 데이터 생성부터 평가까지의 순서도"),

  // ---------------------------------------------------------------- 2. 관련 연구
  h1("2. 관련 연구"),
  p("얇은 익형 이론 [4]은 CL = 2π(α − α0)의 해석해를 주지만 두께·점성·실속을 무시하고 CD는 예측하지 못하며, XFOIL [10]은 빠르지만 실속 부근·실속 후에서 정확도가 떨어진다. 본 연구는 얇은 익형 이론을 기준 방법으로, 실속 부근·실속 후를 별도 평가 조건으로 삼았다. CFD로 학습한 대리 모델인 Thuerey 외 [1]와 AirfRANS [2]는 유동장 전체를 예측한 뒤 계수를 적분하며, 예측 불확실성을 주지 않고 처음 보는 형상 계열은 시험하지 않았다. 본 연구는 계수를 직접 예측하는 입력 17개의 작은 모델을 쓰고, 고캠버 계열을 통째로 뺀 test_ood와 보정된 90% 예측 구간으로 이 공백을 다룬다. 선행연구별 대응은 부록 B에 정리했다."),

  // ---------------------------------------------------------------- 3. 방법
  h1("3. 방법"),
  h2("3.1 문제 정의"),
  p("형상 s와 받음각 α가 주어질 때 y = (CL, log10 CD)를 예측하는 회귀 f(x) ≈ y를 학습한다. 형상은 CST [3]로 윗면·아랫면을 각각 식 (1)로 표현하고, 면당 n = 8개의 계수 A_i(총 16개)를 받음각과 함께 입력 x = [A, α]로 쓴다."),
  eq("y(x) = C(x) · Σᵢ Aᵢ Kᵢ xⁱ (1 − x)ⁿ⁻¹⁻ⁱ + x · y_te,    C(x) = x^0.5 (1 − x)", 1),
  p("여기서 Kᵢ는 이항계수, y_te는 뒷전 두께에 해당하는 면별 높이다. 기준 방법은 얇은 익형 이론 [4]의 식 (2)로 CL을 구하고, log10 CD는 학습 세트의 평균으로 둔다. α0는 형상의 캠버선에서 구한 무양력 받음각이다."),
  eq("CL = 2π (α − α0)", 2),

  h2("3.2 모델"),
  p("기준 방법과 학습 모델 두 개를 같은 입력·같은 분할에서 비교한다(표 1). LightGBM [7]은 목표값별 그래디언트 부스팅으로, 평균 모델과 5%·95% 분위 회귀 모델을 함께 학습해 90% 예측 구간을 얻는다. MLP는 은닉층 64×64(SiLU)를 시드만 바꿔 K = 5개 학습하고, 가중 평균제곱오차 식 (3)을 Adam으로 최소화한다. w_i는 케이스 가중치로 기본 1이며, 개선 1에서만 실속 부근 케이스에 3을 준다."),
  p("하이퍼파라미터는 검증 세트 MAE로만 골랐다. MLP는 학습률 {3×10⁻⁴, …, 0.1} × weight decay {0, …, 10⁻²}의 29개 설정에서 학습률 0.03, weight decay 10⁻⁵를 택했다. 최초 설정(학습률 10⁻³)은 약 60 에폭에서 조기 종료돼 덜 학습된 상태였고, 학습률만 0.03으로 바꿔도 test CL 오차가 시드 묶음 5벌 평균 0.029에서 0.023으로 줄었다(4/5벌 유의). LightGBM은 잎 수·잎 최소 표본·학습률·특성 비율 48개 설정을 비교했으나 검증 CL 오차가 최대 6% 줄고 test에서는 유의한 차이가 없어 기본값을 유지했다. 학습률이 크면 조기 종료가 우연히 낮은 검증 손실을 고를 수 있어, 선택은 검증 세트로 하되 효과는 시드 묶음 5벌의 test 결과로 확인했다."),
  eq("L = (1 / |B|) Σ_{i∈B} wᵢ ‖f(xᵢ) − yᵢ‖² / 2", 3, "L=(1/ vert  B`` vert  ) SIGMA  _{i IN  B} ``wᵢ``‖f(xᵢ)−yᵢ‖`²/`2"),
  p("MLP의 예측은 K개 모델의 평균 μ이고, 보정 전 90% 구간은 모델 간 표준편차 σ로 식 (4)와 같이 만든다. 이 구간은 시드 간 불일치만 반영하므로 3.3절에서 보정한다. 전체 학습·평가 흐름(알고리즘 1)과 MLP 학습(알고리즘 2)의 의사코드는 부록 A에 두었다."),
  eq("[μ − 1.645 σ,  μ + 1.645 σ]", 4),
  table(["모델", "선택 이유", "구성", "90% 예측 구간"], [
    ["기준 방법", "학습 없이 형상만으로 계산되는 물리 해석해 — 학습 모델이 넘어야 할 하한선", "얇은 익형 이론 CL = 2π(α − α0), log10 CD = 학습 평균", "없음"],
    ["LightGBM [7]", "표 형태 입력 17개에 강하고 학습이 빠르며, 분위 회귀로 구간을 직접 냄", "목표값별 그래디언트 부스팅, 검증 손실로 조기 종료", "분위 회귀(5%, 95%)"],
    ["MLP", "받음각에 따라 매끄럽게 변하는 CL·CD 곡선을 연속 함수로 근사, 시드 앙상블로 불확실성 추정", "은닉층 64×64, SiLU, Adam(lr 0.03, weight decay 1e-5), 배치 256, 조기 종료(인내 100). 시드 5개", "5개 시드 예측의 표준편차 × 1.645"],
  ], [1300, 2900, 3026, 1800], true),
  caption("표 1. 비교 모델"),

  h2("3.3 예측 구간 보정"),
  p("모델이 내놓는 구간 [lo, hi]의 중심을 m, 반폭을 h라 하면, 검증 세트의 각 케이스 i에서 정답이 구간 반폭의 몇 배만큼 떨어져 있는지를 식 (5)의 점수로 잰다."),
  eq("sᵢ = |yᵢ − mᵢ| / hᵢ", 5),
  p("검증 점수 n개의 ⌈(n+1)·0.9⌉/n 분위수 q̂로 평가 세트의 구간을 식 (6)과 같이 넓히거나 좁힌다(split conformal [9]). global은 전체에서 q̂ 하나를, regime은 예측 CL 곡선으로 정한 유동 구간(부착 / 실속 부근 / 실속 후)마다 따로 q̂를 구한다. 유동 구간을 CFD 정답이 아니라 예측으로 정하므로 새 형상에도 그대로 쓸 수 있고, 검증 표본이 10개 미만인 구간은 전체 값을 쓴다."),
  eq("[m − q̂ · h,  m + q̂ · h]", 6),

  // ---------------------------------------------------------------- 4. 데이터셋
  h1("4. 데이터셋"),
  h2("4.1 CFD 해석"),
  p("형상은 NACA 4자리 공식으로 생성한 것과 UIUC 에어포일 좌표 데이터베이스 [5]에서 받은 것을 합쳐 633개다. gmsh 메시(첫 셀 y⁺ ≈ 1)에서 Ansys Fluent 2D 정상 해석과 k-ω SST 난류 모델 [6]로 최대 600회 반복했다. 마지막 200회의 CL·CD 진폭으로 수렴 상태를 converged / oscillating / diverged로 나누고, 정답은 마지막 200회의 평균으로 정했다. 전체 7,596건(633 × 12) 중 converged는 5,269건, oscillating은 2,327건이며, 진동 케이스는 정답이 불확실하므로 학습과 평가에서 제외했다."),

  h2("4.2 형상 표현과 분할"),
  p("좌표를 앞전에서 윗면·아랫면으로 나눠 식 (1)의 계수를 최소제곱으로 구했다(면당 8개, 실험 1은 면당 4개; 피팅 오차는 부록 D). 같은 형상의 받음각 케이스가 학습과 평가에 나뉘어 들어가면 누수가 생기므로, 분할은 형상 단위로 했다. 처음 만든 형상 321개는 family별 층화로 70/15/15로 나눴고, 평가 세트를 고정하려고 나중에 추가한 형상 302개는 모두 학습에 넣었다(전체 약 85/8/8). 고캠버 계열(high_camber) 10개는 학습·검증에서 통째로 빼고 최종 평가(test_ood)에만 썼다(표 2)."),
  table(["분할", "형상", "converged 케이스", "용도"], [
    ["train", "527", "4,273", "학습"],
    ["val", "49", "459", "조기 종료, 예측 구간 보정"],
    ["test", "47", "425", "최종 평가 (같은 분포)"],
    ["test_ood", "10", "112", "최종 평가 (처음 보는 고캠버)"],
  ], [1800, 1400, 2200, 3626]),
  caption("표 2. 형상 단위 분할"),

  // ---------------------------------------------------------------- 5. 실험
  h1("5. 실험"),
  h2("5.1 평가 방법"),
  p("지표는 CL MAE, log10 CD MAE, 90% 예측 구간의 실제 포함률이다. 상대오차는 식 (7)로 정의하며, CD는 실제 CD로 환산해 계산한다."),
  eq("상대오차 = MAE / mean(y)", 7),
  p("전체 평균 외에 부착 유동(attached), 실속 부근(CL 최대 받음각 ± 2°), 실속 후(post_stall), 처음 보는 형상(test_ood)으로 나눠 평가한다. 이 중 처음 보는 고캠버 형상과 실속 부근·실속 후를 실험 전에 어려운 조건으로 정했다. 같은 형상의 케이스는 독립이 아니므로 95% 신뢰구간은 형상 단위 부트스트랩(2,000회) [8]으로 구한다. 모든 비교는 같은 분할, 같은 평가 케이스, 같은 지표로 수행하고, test는 설정을 확정한 뒤 결과 확인에만 썼다. MLP 실험 비교(표 5·6)는 시드 묶음 5벌(시드 0–4, …, 20–24)로 반복해 같은 시드의 기준 설정과의 차이를 평균 ± 표준편차와 유의한 묶음 수로 보고한다. LightGBM은 시드 영향이 없어 한 번만 실행했다."),

  h2("5.2 주요 결과"),
  p("두 학습 모델 모두 모든 조건에서 기준 방법보다 유의하게 정확하며(차이의 95% CI가 0을 포함하지 않음), CL 오차를 1/8~1/16로 줄였다(표 3). MLP가 CL과 같은 분포의 CD에서 앞서고, 처음 보는 형상의 CD는 두 모델이 같다(0.058). 그림 2에서 같은 분포(test)의 예측은 대각선에 모이지만, 처음 보는 고캠버 형상은 CL이 큰 영역에서 대각선 아래(과소 예측)로, log10 CD는 대각선 위(과대 예측)로 치우친다. CFD CL 1.35~1.45 부근에서 대각선 위로 벗어난 점들은 실속을 늦게 예측한 경우다(그림 7)."),
  table(["분할", "모델", "CL MAE [95% CI]", "CL 상대오차", "log10 CD MAE [95% CI]", "CD 상대오차"], [
    ["test", "기준 방법", "0.372 [0.316, 0.423]", "30.5%", "0.177 [0.166, 0.189]", "40.8%"],
    ["test", "LightGBM", "0.046 [0.037, 0.056]", "3.8%", "0.032 [0.026, 0.038]", "7.7%"],
    ["test", "MLP", "0.023 [0.017, 0.031]", "1.9%", "0.024 [0.017, 0.032]", "5.9%"],
    ["test_ood", "기준 방법", "0.650 [0.538, 0.772]", "42.6%", "0.254 [0.208, 0.303]", "51.9%"],
    ["test_ood", "LightGBM", "0.130 [0.059, 0.219]", "8.5%", "0.058 [0.035, 0.083]", "15.3%"],
    ["test_ood", "MLP", "0.061 [0.043, 0.084]", "4.0%", "0.058 [0.034, 0.086]", "13.9%"],
  ], [1100, 1200, 1900, 1100, 2026, 1700]),
  caption("표 3. 기준 방법 대비 비교 (평가 케이스 test 425건 / 형상 47개, test_ood 112건 / 10개; 상대오차는 식 (7)). MLP는 시드 묶음 0. 5벌 평균은 test 0.023 / 0.023으로 같지만 test_ood는 CL 0.074, log10 CD 0.056으로 시드 변동이 크다"),
  img(path.join(FIG, "fig2_parity.png"), 500, 235),
  caption("그림 2. CFD 정답과 MLP 예측 (test, test_ood의 converged 케이스)"),

  h2("5.3 유동 구간별 오차"),
  p("실속 부근과 처음 보는 형상이 겹치는 조건에서 오차가 가장 크다(표 4). test에서 CL 오차는 부착 유동 대비 실속 부근이 약 1.7배, 실속 후가 약 2배다. 실속 후 표본은 test 21개, test_ood 13개로 적어 수치 변동이 크다. 실속 부근의 폭(± 2°)은 근거 없이 정한 값이라 ± 1°, ± 3°로 바꿔 다시 계산했고, 실속 부근 / 부착 유동의 오차 비율(MLP test CL 1.7배)과 부착 유동·실속 부근의 보정 후 test 포함률(0.86~0.93)은 세 경우 모두 유지됐다. 다만 test_ood 실속 후는 표본이 18 / 13 / 9개로 바뀌며 MLP CL 포함률이 0.83 / 0.77 / 0.56, LightGBM log10 CD 포함률이 0.56 / 0.31 / 0.22로 흔들려 결론을 내리지 않는다."),
  table(["조건", "n (test / ood)", "LightGBM CL", "MLP CL", "LightGBM log10 CD", "MLP log10 CD"], [
    ["부착 유동", "301 / 54", "0.038 / 0.127", "0.019 / 0.040", "0.031 / 0.044", "0.023 / 0.052"],
    ["실속 부근", "103 / 45", "0.064 / 0.130", "0.032 / 0.079", "0.035 / 0.053", "0.024 / 0.070"],
    ["실속 후", "21 / 13", "0.074 / 0.142", "0.042 / 0.085", "0.031 / 0.134", "0.032 / 0.042"],
  ], [1500, 1500, 1500, 1500, 1513, 1513]),
  caption("표 4. 유동 구간별 MAE (test / test_ood)"),

  h2("5.4 입력 차원과 모델 크기"),
  p("두 통제 실험은 분할·평가 지표·평가 케이스를 고정하고 한 조건만 바꿨다."),
  bullet([b("실험 1 (입력 특성): "), "질문 — 형상 계수를 줄여도 성능이 유지되는가. 바꿀 항목 — CST 계수 16 → 8개. 고정 — 분할, 모델 구조(64×64), 학습 설정(학습률 0.03 포함), 지표."]),
  bullet([b("실험 2 (모델 설정): "), "질문 — 은닉층 크기가 성능을 좌우하는가. 바꿀 항목 — 은닉층 64×64 → 32×32, 128×3. 고정 — 분할, 입력(CST 16개), 학습 설정, 지표."]),
  todo("실험 전에 기록한 예상과 그 이유를 기획서에서 옮겨 적기 (결과를 본 뒤 새로 쓰지 말 것)"),
  p("CST 계수를 16개에서 8개로 줄이면 처음 보는 형상의 CL·CD 오차가 평균 0.017 줄었지만, 시드 묶음별로는 0~1벌에서만 유의했다(표 5). 반대로 같은 분포(test)의 CL 오차는 늘었다(+0.005, 2/5벌 유의). 학습률 10⁻³으로 실험했을 때는 처음 보는 형상의 개선이 5벌 모두 유의했으나(CL −0.040), 기준 모델이 덜 학습된 탓에 효과가 부풀려진 것이었다. 따라서 CST 축소는 처음 보는 형상의 오차를 줄이는 경향이 있지만 같은 분포의 정확도를 내주며, 시드 변동을 넘는 효과로 보기는 어렵다. 은닉층 크기는 어느 지표에서도 일관된 차이가 없다."),
  table(["실험", "바꾼 조건", "모델", "Δ test CL", "Δ test_ood CL", "Δ test_ood log10 CD"], [
    ["실험 1", "CST 16 → 8개", "LightGBM", "−0.007", "−0.016", "−0.003"],
    ["실험 1", "CST 16 → 8개", "MLP", "+0.005 ± 0.002 (2/5)", "−0.017 ± 0.011 (0/5)", "−0.018 ± 0.007 (1/5)"],
    ["실험 2", "은닉층 32×32", "MLP", "+0.002 ± 0.002 (1/5)", "−0.005 ± 0.013 (2/5)", "−0.001 ± 0.012 (2/5)"],
    ["실험 2", "은닉층 128×3", "MLP", "−0.001 ± 0.002 (0/5)", "+0.006 ± 0.013 (1/5)", "−0.015 ± 0.009 (2/5)"],
  ], [900, 1500, 1200, 1800, 1800, 1826]),
  caption("표 5. 기준 설정(CST 16개, 64×64, MLP 학습률 0.03) 대비 MAE 차이. 음수 = 개선. MLP: 시드 묶음 5벌 평균 ± 표준편차 (95% CI가 0을 포함하지 않은 묶음 수/5, 개선·악화 모두 셈)"),

  h2("5.5 개선 실험"),
  p("네 가지 개선안 중 처음 보는 형상을 시드와 무관하게 개선한 것은 없다(표 6). 개선 3(잔차 학습)이 처음 보는 형상의 CL·CD를 3/5벌에서 유의하게 줄여 가장 일관됐고, 같은 분포에서는 차이가 없었다. 개선 4(CST 8개 + 두께·캠버와 그 위치, 뒷전 두께, α0)는 처음 보는 형상의 log10 CD를 3/5벌에서 줄였지만 그 크기는 CST만 8개로 줄인 실험 1과 비슷하다. CST 8개·64×64 설정에 물리량만 더한 대조 실험은 같은 분포의 CL을 5벌 모두에서 줄였고(−0.005) 처음 보는 형상에는 영향이 없었다. 개선 1(실속 가중)과 개선 2(처음 보는 계열 일부 학습)는 일관된 효과가 없다. 학습률 10⁻³에서는 잔차 학습이 같은 분포의 CL을 줄이고(4/5) 물리량 추가가 처음 보는 형상을 악화시키는 것으로 나왔으나, 학습률을 맞추자 두 결론 모두 바뀌었다."),
  table(["개선", "내용 (비교 기준)", "Δ test CL", "Δ test_ood CL", "Δ test_ood log10 CD"], [
    ["개선 1", "실속 부근 가중치 ×3", "+0.002 ± 0.002 (1/5)", "−0.007 ± 0.012 (1/5)", "−0.011 ± 0.010 (2/5)"],
    ["개선 2", "처음 보는 계열 30% 학습", "−0.000 ± 0.002 (0/5)", "−0.013 ± 0.015 (2/5)", "−0.011 ± 0.016 (2/5)"],
    ["개선 3", "얇은 익형 이론과의 차이 학습", "−0.001 ± 0.001 (0/5)", "−0.011 ± 0.011 (3/5)", "−0.010 ± 0.008 (3/5)"],
    ["개선 4", "CST 8개 + 형상 물리량, 64×3", "−0.000 ± 0.002 (0/5)", "−0.015 ± 0.009 (1/5)", "−0.020 ± 0.008 (3/5)"],
    ["대조", "형상 물리량만 추가 (CST 8개·64×64 대비)", "−0.005 ± 0.002 (5/5)", "+0.002 ± 0.004 (0/5)", "+0.002 ± 0.005 (0/5)"],
  ], [900, 2526, 1866, 1866, 1868]),
  caption("표 6. 개선 실험 (MLP, 시드 묶음 5벌; 개선 3·4는 기획서 수정으로 추가). 대조 행 외에는 기준 설정 대비. 개선 2는 학습에 넣은 형상을 평가에서 빼 test_ood 77개로 비교"),

  h2("5.6 예측 구간"),
  p("보정 전 90% 구간의 실제 포함률은 40~71%로 지나치게 좁았다(표 7). 식 (5)–(6)의 보정을 적용하면 test 포함률이 목표 90% 근처로 맞춰진다. 처음 보는 형상에서는 LightGBM의 CL 포함률이 62%에 그치고, MLP도 log10 CD는 83~84%로 목표에 못 미친다. 검증 세트와 분포가 다른 처음 보는 형상에서는 conformal 보장이 성립하지 않으므로, 이 부족분이 보정의 한계를 보여 준다. MLP 학습률을 10⁻³에서 0.03으로 바꾸면 보정 후 test 구간 폭이 CL 0.177 → 0.121, log10 CD 0.178 → 0.112로 약 1/3 좁아진다."),
  table(["분할", "모델", "보정 없음", "global", "regime"], [
    ["test", "LightGBM", "0.55 / 0.71", "0.85 / 0.87", "0.86 / 0.89"],
    ["test", "MLP", "0.71 / 0.71", "0.88 / 0.89", "0.89 / 0.89"],
    ["test_ood", "LightGBM", "0.40 / 0.58", "0.62 / 0.75", "0.62 / 0.76"],
    ["test_ood", "MLP", "0.59 / 0.45", "0.91 / 0.83", "0.95 / 0.84"],
  ], [1500, 1700, 1942, 1942, 1942]),
  caption("표 7. 90% 예측 구간의 실제 포함률 (CL / log10 CD, 기준 설정 CST 16개, MLP 학습률 0.03)"),

  h2("5.7 사례 분석"),
  p("평가 세트에서 5개 범주(실속 직전·직후, 실속 후, 부착 유동 test·test_ood)마다 대표 사례와 최악 사례를 골라 10개를 분석했다(표 8). 케이스의 오차 점수는 CL·log10 CD 오차를 각각 그 모델의 평가 세트 평균 오차로 나눠 더한 식 (8)이며, 최악 사례는 점수가 가장 큰 케이스, 대표 사례는 점수가 범주 중앙값에 가장 가까운 케이스다. 안내의 정상·실패·경계 구분에 맞춰 최악 사례 5개를 실패, 부착 유동의 대표 사례 2개를 정상, 실속 직전·직후·실속 후의 대표 사례 3개를 경계 사례로 분류했다."),
  eq("score = |e_CL| / MAE_CL + |e_log10CD| / MAE_log10CD", 8),
  table(["범주", "대표 사례 (점수)", "최악 사례 = 실패 (점수)"], [
    ["실속 직전", "경계: naca4212 α14 (1.6)", "s1210 α12, ood (9.9)"],
    ["실속 직후", "경계: naca6318 α14 (2.2)", "fx74cl5140 α10, ood (10.4)"],
    ["실속 후", "경계: naca8415 α16 (1.8)", "fx63137 α15 (7.4)"],
    ["부착 유동 test", "정상: fx60100 α6 (0.8)", "s4083 α11 (12.4)"],
    ["부착 유동 ood", "정상: ch10sm α9 (2.1)", "s1223 α10, ood (8.6)"],
  ], [2400, 3313, 3313]),
  caption("표 8. 사례 분석 10개 (MLP, 기준 설정; 그림은 부록 E의 그림 4–13)"),
  p([b("관찰: "), "실패 사례 5개 중 3개(s1210, fx74cl5140, s1223)가 처음 보는 고캠버 형상이다. s1210과 s1223은 실속 전 CL을 낮게, CD를 높게 예측했고(부록 E, 그림 5), fx74cl5140은 CFD가 8°에서 실속하는데 모델은 11°까지 CL이 오르는 곡선을 그려 실속 직후 CL을 과대 예측했다(그림 7). 같은 분포의 실패 2개(fx63137, s4083)도 CL 최대 부근에서 CL 과소·CD 과대였다. 정상 사례는 수렴한 받음각에서 CFD와 거의 겹친다(그림 10)."]),
  p([b("가설: "), "학습 데이터에서 캠버가 큰 형상의 비율이 작아, 모델이 고캠버의 양력 증가를 평균 쪽으로 끌어내린다. 5.8절에서 검토했다."]),

  h2("5.8 데이터 분포의 영향"),
  p("새 UIUC 형상 261개를 추가했을 때 같은 분포(test)의 CL 오차는 설정마다 2~13% 줄었지만, 처음 보는 형상(test_ood)의 CL 오차는 오히려 늘었다(MLP CST 16개·64×3, 시드 묶음 5벌 평균: 0.059 → 0.072). 고캠버 형상의 개수는 그대로였지만 비율이 절반으로 줄었다(캠버 ≥ 0.06: 10.9% → 6.1%, ≥ 0.07: 4.9% → 2.5%; 새 형상의 평균 캠버 0.031, test_ood 평균 0.080). 근처에 새 형상이 추가되지 않은 test_ood 형상 5개는 모두 오차가 커졌다(형상별 상관 −0.49, 형상 10개라 약한 근거). 이 관찰은 5.7절의 가설과 맞으며, 데이터의 양보다 분포가 일반화에 더 중요하다는 근거로 해석한다. 다만 고캠버 비율만 바꾼 통제 실험은 하지 않아 원인으로 확정하지는 않으며, 이 비교는 학습률 0.03으로 바꾸기 전(10⁻³)에 수행했다. 형상 추가 전 데이터셋은 남아 있지 않아 같은 조건으로 다시 실행하지 못했다."),

  // ---------------------------------------------------------------- 6. 결론
  h1("6. 결론"),
  h2("6.1 결론"),
  p("대리 모델은 기준 방법 대비 CL 오차를 약 16분의 1로 줄였지만(표 3), 처음 보는 고캠버 형상과 실속 부근으로 나눠 보면 실패 조건이 드러난다(표 4, 8). 가장 큰 개선은 구조나 입력이 아니라 검증 세트로 고른 학습률에서 나왔고(test CL 0.029 → 0.023), 학습률을 맞추고 나면 입력 차원·모델 크기·개선안 중 처음 보는 형상의 오차를 시드와 무관하게 줄인 것은 없었다(표 5, 6). 덜 학습된 기준 모델과 비교하면 개선 효과가 부풀려지거나 뒤바뀔 수 있음을 확인했다. 예측 구간은 검증 세트 보정 후 test에서 90% 근처의 포함률을 얻었지만, 처음 보는 형상의 CD에서는 84%에 그쳤다(표 7)."),

  h2("6.2 한계와 적용 범위"),
  p("정답은 SST 단일 난류 모델의 2D 정상 해석이므로 실제 날개 성능과 차이가 있을 수 있고, 풍동 데이터와의 비교는 범위 밖이다. 진동 케이스 2,327개를 제외했기 때문에 실속 영역의 상당 부분이 평가에서 빠져 test 성능이 낙관적일 수 있다. Re를 하나만 해석해 다른 Re로의 일반화는 검증하지 않았다. 처음 보는 형상이 10개뿐이라 test_ood의 신뢰구간이 넓고 관련 결론의 근거가 약하며, 표 3·4·7·8은 시드 한 벌 기준이다(test_ood CL은 시드 묶음에 따라 0.061~0.074로 달라짐). 활성화 함수(SiLU), 배치 크기, 조기 종료 인내, 분할 비율은 비교 없이 정했다. 이를 반영한 적용 범위는 표 9와 같다."),
  table(["적용 조건", "판정", "근거"], [
    ["부착 유동, 학습 분포 안의 형상", "● 사용 가능", "CL MAE 0.019 (표 4)"],
    ["실속 부근 · 실속 후", "◐ 보정된 예측 구간과 함께 사용", "CL MAE 1.7~2.2배 (표 4)"],
    ["처음 보는 고캠버 형상", "○ 단독 사용 금지 — CFD 확인 필요", "CL MAE 0.061~0.074, CD 구간 포함률 84%, 최악 사례 집중 (표 3, 7, 8)"],
  ], [3400, 3226, 2400]),
  caption("표 9. 적용 범위 (Re 4.56×10⁵에 한정)"),

  h2("6.3 향후 과제"),
  p("채택 모델은 CST 16개 입력·학습률 0.03의 MLP에 regime 보정 구간을 붙인 것이다(표 3, 7). CST 8개는 처음 보는 형상의 오차를 평균적으로 줄이지만 시드 변동을 넘지 못하고 같은 분포의 정확도를 잃으며, 처음 보는 고캠버 형상은 어느 모델로도 CFD 확인이 필요하므로(표 9) 사용 범위 안의 정확도를 우선했다. 다음 데이터는 형상 수보다 고캠버 형상의 비율을 늘리는 데 쓰고(5.8절), 진동 케이스 2,327개는 재해석해 실속 영역 평가에 포함해야 한다."),

  // ---------------------------------------------------------------- 참고문헌
  h1("참고문헌", true),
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
  h1("부록", true),
  h2("A. 학습·평가 알고리즘"),
  algo("알고리즘 1. 대리 모델 학습과 평가", [
    [-1, "Input: 데이터셋 D = {(형상 s, α, CST 계수 c, CL, log10 CD, 수렴 상태)}, 모델 M = {기준, LightGBM, MLP}, 보정 방식 κ ∈ {none, global, regime}"],
    [-1, "Output: 분할 × 조건별 MAE, 90% 구간 포함률과 95% CI"],
    [0, "x ← [c(16), α]   ▷ 실험 1: c(8) / 개선 3: + α−α0 / 개선 4: + 형상 물리량"],
    [0, "D_tr ← {train, converged},  D_val ← {val, converged},  D_ev ← test ∪ test_ood"],
    [0, "발산 케이스는 D_ev에서 빼고 건수만 기록"],
    [0, "for each 학습 케이스 i do  w_i ← λ if 실속 부근 else 1   ▷ 기본 λ = 1, 개선 1: λ = 3"],
    [0, "for each m ∈ M do"],
    [1, "f_m ← FIT(m, D_tr, D_val, w)   ▷ 기준: 식 (2), log10 CD = 학습 평균"],
    [2, "▷ LightGBM: 평균·5%·95% 분위 모델, 검증 손실이 100회 정체하면 조기 종료"],
    [2, "▷ MLP: 알고리즘 2"],
    [1, "(ŷ, lo, hi)_val ← f_m(D_val);  (ŷ, lo, hi)_ev ← f_m(D_ev)"],
    [1, "if κ ≠ none and f_m이 구간을 내면 then"],
    [2, "for each 그룹 g do   ▷ global: 전체 / regime: 예측 CL로 정한 유동 구간 (n ≥ 10)"],
    [3, "s_i ← |y_i − mid_i| / half_i,  i ∈ D_val ∩ g   ▷ 식 (5)"],
    [3, "q_g ← s의 ⌈(n+1)·0.9⌉/n 분위수"],
    [3, "D_ev ∩ g의 구간 ← mid ± q_g · half   ▷ 식 (6)"],
    [1, "for each (분할, 조건) ∈ {test, test_ood} × {all, attached, near_stall, post_stall, 수렴 상태} do"],
    [2, "MAE, 포함률 계산;  95% CI ← 형상 단위 부트스트랩 2,000회"],
    [0, "return metrics.csv, predictions.csv"],
  ]),
  caption("알고리즘 1. code/learn.py: train()"),
  algo("알고리즘 2. MLP 앙상블 학습 (FIT_MLP)", [
    [-1, "Input: D_tr, D_val, 가중치 w, 은닉층 H = (64, 64), 시드 수 K = 5, 학습률 0.03, 배치 256, 최대 2,000 에폭, 인내 P = 100"],
    [-1, "Output: 예측 평균 μ(x)와 보정 전 90% 구간"],
    [0, "x, y를 학습 세트의 평균·표준편차로 표준화   ▷ y = (CL, log10 CD)"],
    [0, "for k = 1 to K do"],
    [1, "시드 k로 초기화: f_k = Linear → SiLU → Linear → SiLU → Linear(2)"],
    [1, "best ← ∞, wait ← 0"],
    [1, "for epoch = 1 to 2,000 do"],
    [2, "for each 미니배치 B (매 에폭 셔플) do"],
    [3, "L ← 식 (3)"],
    [3, "Adam으로 갱신 (weight decay 10⁻⁵)"],
    [2, "v ← D_val의 MSE"],
    [2, "if v < best − 10⁻⁶ then  best ← v,  가중치 저장,  wait ← 0"],
    [2, "else  wait ← wait + 1;  if wait ≥ P then break"],
    [1, "f_k ← 저장한 최적 가중치"],
    [0, "μ(x) ← mean_k f_k(x),  σ(x) ← std_k f_k(x)"],
    [0, "return μ,  식 (4)의 구간   ▷ 시드 간 불일치만 반영하므로 알고리즘 1에서 보정"],
  ]),
  caption("알고리즘 2. code/learn.py: MLPEnsemble.fit(), _train_one()"),
  h2("B. 선행연구와 본 연구의 대응"),
  table(["선행연구", "핵심 내용", "본 연구가 가져온 것", "비어 있던 부분 → 본 연구의 대응"], [
    ["얇은 익형 이론 [4]", "CL = 2π(α − α0) 해석해", "기준 방법(하한선), 잔차 학습(개선 3), α0를 형상 물리량으로 사용(개선 4)", "두께·점성·실속을 무시하고 CD는 예측 못 함 → 학습 모델이 넘어야 할 기준으로만 사용"],
    ["XFOIL [10]", "선형 와도 패널법(비점성)과 적분형 경계층 해석을 결합해 CL·CD를 빠르게 계산", "'빠른 대안'의 비교 기준(서론)", "사용 설명서도 실속 부근·실속 후에서 정확도가 떨어진다고 밝힘 → 실속 부근·실속 후를 별도 조건으로 평가 (직접 비교는 하지 않음)"],
    ["Thuerey 외 [1]", "UIUC 형상 1,505개의 RANS 해석(OpenFOAM, Spalart–Allmaras, Re 0.5~5×10⁶, α ±22.5°) 결과로 U-Net을 학습해 압력·속도장 예측. 학습 데이터 양·가중치 수에 따른 오차 분석", "UIUC 좌표 + RANS 해석으로 학습 데이터를 만드는 방식, 학습에 없던 형상(30개)으로 시험, 모델 크기 비교(통제 실험 2)", "유동장 오차만 보고하고 CL·CD는 평가하지 않음. 시드 간 변동만 보고하고 예측 불확실성은 주지 않음 → 계수를 직접 예측하는 입력 17개 모델 + 보정된 90% 예측 구간"],
    ["AirfRANS [2]", "NACA 4·5자리 형상 1,000건의 RANS(OpenFOAM, k-ω SST, Re 2~6×10⁶, α −5~15°) 공개 데이터셋. 유동장 오차가 작아도 힘 계수(특히 항력) 정확도를 보장하지 않음을 보임", "CL·CD(적분량) 기준 평가, 분포 밖 시험 과제(Re·받음각 외삽)를 따로 두는 설계", "받음각 상한 15°는 실속을 피하려고 정한 것이고, 분포 밖 형상 시험은 하지 않았다고 스스로 한계로 밝힘 → 고캠버 계열을 통째로 뺀 test_ood, 실속 부근·실속 후 조건별 평가"],
    ["CST [3]", "Bernstein 다항식 계수로 매끄러운 형상 표현", "형상 입력을 면당 8개(실험 1: 4개) 계수로 축소", "계수만으로는 두께·캠버 같은 물리량이 직접 드러나지 않음 → 형상 물리량 입력(개선 4, 같은 분포 CL만 개선 — 5.5절), 계수 수 통제 실험(실험 1)"],
    ["k-ω SST [6]", "역압력 구배·박리 예측에 강한 2방정식 난류 모델", "정답 생성용 난류 모델", "큰 박리에서는 정상 해석이 진동함 → 수렴 판정으로 진동 케이스를 학습에서 분리"],
  ], [1500, 2300, 2500, 2726], true),
  caption("표 B1. 선행연구에서 가져온 것과 본 연구의 대응"),
  h2("C. 재현 방법"),
  bullet("코드: airfoil_surrogate 패키지 (저장소 루트), 설정: examples/airfoil_dataset/project.toml"),
  bullet("데이터 생성: afs mesh → afs run → afs collect → afs dataset (원형 원거리 경계 반지름 50c, 첫 셀 y⁺ ≈ 1, 성장률 1.15, 압력 기반 정상 해석·가상 시간)"),
  bullet("LightGBM과 표 3·5·6·7의 학습률 10⁻³ 결과: examples/airfoil_dataset/run_main.sh, run_seeds.sh"),
  bullet("하이퍼파라미터 탐색(검증 세트): python tools/tune.py lgbm / mlp / summary, 실속 부근 폭 민감도: python tools/tune.py stall lr03_base"),
  bullet("MLP 학습률 0.03 결과(표 3~8의 MLP, 표 5·6): examples/airfoil_dataset/run_lr03.sh → python tools/seed_summary.py lr03seed, 사례 분석: afs edge-cases --run lr03_base"),
  bullet("그림 1·2: python report_materials/make_figures.py"),
  h2("D. CST 형상 피팅"),
  img(path.join(__dirname, "data/cst_fits.png"), 400, 540),
  caption("그림 3. 피팅 오차가 가장 큰 형상 6개의 원래 좌표와 CST 재구성 (최대 오차: CST 16개 중앙값 0.0008c·최대 0.0065c, CST 8개 중앙값 0.0021c·최대 0.0066c, 633개 형상)"),
  h2("E. 사례 분석 그림 (표 8의 10개)"),
  p("각 그림의 왼쪽은 CL, 오른쪽은 log10 CD를 받음각에 따라 그린 것으로, 검은 점은 CFD 정답, 파란 선과 띠는 MLP 예측과 90% 예측 구간이다. 회색 파선은 분석한 케이스의 받음각, 초록 점선은 CFD의 CL 최대 받음각이다."),
  img(path.join(EDGE, "01_stall_pre_typical_naca4212_Re456346_a14.png"), 520, 226),
  caption("그림 4. [경계] 실속 직전 대표 naca4212 α14"),
  img(path.join(EDGE, "02_stall_pre_worst_s1210_Re456346_a12.png"), 520, 226),
  caption("그림 5. [실패] 실속 직전 최악 s1210 α12 (처음 보는 고캠버): 실속 전 CL을 낮게, CD를 높게 예측"),
  img(path.join(EDGE, "03_stall_post_typical_naca6318_Re456346_a14.png"), 520, 226),
  caption("그림 6. [경계] 실속 직후 대표 naca6318 α14"),
  img(path.join(EDGE, "04_stall_post_worst_fx74cl5140_Re456346_a10.png"), 520, 226),
  caption("그림 7. [실패] 실속 직후 최악 fx74cl5140 α10 (처음 보는 고캠버): CFD는 8°에서 실속하지만 예측 CL은 11°까지 증가"),
  img(path.join(EDGE, "05_post_stall_typical_naca8415_Re456346_a16.png"), 520, 226),
  caption("그림 8. [경계] 실속 후 대표 naca8415 α16"),
  img(path.join(EDGE, "06_post_stall_worst_fx63137_Re456346_a15.png"), 520, 226),
  caption("그림 9. [실패] 실속 후 최악 fx63137 α15"),
  img(path.join(EDGE, "07_attached_test_typical_fx60100_Re456346_a6.png"), 520, 226),
  caption("그림 10. [정상] 부착 유동 test 대표 fx60100 α6: 수렴한 받음각(4~11°)에서 예측이 CFD와 거의 겹침"),
  img(path.join(EDGE, "08_attached_test_worst_s4083_Re456346_a11.png"), 520, 226),
  caption("그림 11. [실패] 부착 유동 test 최악 s4083 α11: CL 최대 부근에서 CL 과소·CD 과대"),
  img(path.join(EDGE, "09_attached_ood_typical_ch10sm_Re456346_a9.png"), 520, 226),
  caption("그림 12. [정상] 부착 유동 ood 대표 ch10sm α9 (처음 보는 고캠버)"),
  img(path.join(EDGE, "10_attached_ood_worst_s1223_Re456346_a10.png"), 520, 226),
  caption("그림 13. [실패] 부착 유동 ood 최악 s1223 α10 (처음 보는 고캠버)"),
  h2("F. 생성형 AI 활용 기록 (최대 3건)"),
  todo("핵심 도움 최대 3건을 요청 / 확인 / 수정 형식으로 팀이 직접 작성"),
  h2("G. 팀원 역할과 기여"),
  todo("주담당(자료 / 모델 / 평가 / 재현성)과 각자 설계·실행한 실험 1개, 교차 검토한 결과 1개를 팀원별로 작성"),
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
