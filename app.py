"""
전통시장 카드매출 / 유동인구 시각화 웹앱 (Flask)
  - 구분이 '골목상권'인 행은 불러올 때 제외합니다(EXCLUDE_GUBUN). 구분 열이 없거나 '미분류'인 시장은 남깁니다.

실행:  python app.py  →  http://127.0.0.1:5000

데이터 (data 폴더, pop_card_v5.py 가 만들어 주는 파일)
  - sales_by_category.csv : 상권명 | 기준년월 | 구분 | 업종카테고리 | 매출금액   (있으면 우선 사용)
  - sales.csv             : 상권명 | 기준년월 | 구분 | 매출금액                 (업종 구분 없이 합계만)
  - population.csv        : 상권명 | 기준년월 | 구분 | 주거인구 | 직장인구 | 방문인구 | 합계
  * 파일이 하나도 없으면 샘플(가상) 데이터로 화면을 보여 줍니다.
  * '구분'(전통시장/골목상권) 열이 없으면 '미분류'로 처리합니다.
  * 데이터를 바꾸려면 data 폴더의 파일을 교체한 뒤 다시 배포(git push)합니다.
"""

from __future__ import annotations

import hmac
import io
import os
import re

import numpy as np
import pandas as pd
from flask import Flask, Response, jsonify, render_template, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("DATA_DIR", os.path.join(BASE_DIR, "data"))

MARKET_COLS = ["상권명", "시장명", "시장", "전통시장", "SPOT", "market", "market_name"]
MONTH_COLS = ["기준년월", "년월", "연월", "기준월", "월", "STD_YM", "month", "ym", "date", "기준일자"]
AMOUNT_COLS = ["매출금액", "매출액", "카드매출", "카드매출금액", "매출", "금액", "합계", "amount", "sales"]
GUBUN_COLS = ["구분", "상권구분", "유형", "gubun"]
CATEGORY_COLS = ["업종카테고리", "업종", "카테고리", "category"]
POP_TYPES = ["주거인구", "직장인구", "방문인구"]
UNCLASSIFIED = "미분류"
# 불러올 때 제외할 구분(쉼표로 여러 개). 환경변수 EXCLUDE_GUBUN 으로 바꿀 수 있고, 빈 값이면 제외하지 않음
EXCLUDE_GUBUN = {g.strip() for g in os.environ.get("EXCLUDE_GUBUN", "골목상권").split(",") if g.strip()}
MAX_COMPONENTS = 8          # 구성 차트 범주 수 상한(초과분은 '기타')

# 화면에서 고를 수 있는 지표
METRICS = {
    "sales": {"label": "카드매출", "unit": "won", "family": "sales", "primary": True},
    "pop":   {"label": "유동인구", "unit": "people", "family": "pop", "col": "합계", "primary": True},
    "home":  {"label": "주거인구", "unit": "people", "family": "pop", "col": "주거인구"},
    "work":  {"label": "직장인구", "unit": "people", "family": "pop", "col": "직장인구"},
    "visit": {"label": "방문인구", "unit": "people", "family": "pop", "col": "방문인구"},
}
# 유동인구 = 해당 월 매일·24시간 시간대별 인구를 모두 더한 '월 누적(인원×시간)' 값
POP_NOTE = ("유동인구는 월 누적값입니다: 해당 월 매일 0~23시 시간대별 인구를 상권 내 모든 블록에 걸쳐 "
            "더한 '인원×시간' 합계로, 실제 방문자 수(명)와 다르며 달의 일수에 따라 커지거나 작아집니다.")

app = Flask(__name__)
app.json.ensure_ascii = False

# ---------------------------------------------------------------------------
# 접근 제한 (Basic 인증)
#   Vercel → Settings → Environment Variables 에
#   BASIC_AUTH_USER / BASIC_AUTH_PASSWORD 를 등록하면 모든 화면·API에 로그인 창이 뜸.
#   환경변수가 없으면(로컬 실행 등) 인증 없이 열림.
# ---------------------------------------------------------------------------
AUTH_USER = os.environ.get("BASIC_AUTH_USER", "")
AUTH_PASS = os.environ.get("BASIC_AUTH_PASSWORD", "")


@app.before_request
def require_login():
    if not AUTH_USER:
        return None
    a = request.authorization
    if a and a.type == "basic" \
            and hmac.compare_digest((a.username or "").encode(), AUTH_USER.encode()) \
            and hmac.compare_digest((a.password or "").encode(), AUTH_PASS.encode()):
        return None
    return Response("접근 권한이 없습니다. 아이디와 비밀번호를 입력해 주세요.", 401,
                    {"WWW-Authenticate": 'Basic realm="Daegu Market Sales", charset="UTF-8"',
                     "Content-Type": "text/plain; charset=utf-8"})


# sales: market, month, gubun, category, amount   /  pop: market, month, gubun, 주거인구, 직장인구, 방문인구
STATE: dict = {"sales": None, "pop": None, "sources": {}, "is_sample": False, "cache": {}}


# ---------------------------------------------------------------------------
# 파일 읽기·정규화
# ---------------------------------------------------------------------------
def _find_col(columns, candidates):
    norm = {str(c).strip().lower().replace(" ", ""): c for c in columns}
    for cand in candidates:
        key = cand.lower().replace(" ", "")
        if key in norm:
            return norm[key]
    return None


def _to_month(series: pd.Series) -> pd.Series:
    """202501, '2025-01', '2025.1', '2025년 1월', 날짜 등 → 'YYYY-MM'"""
    def conv(v):
        if pd.isna(v):
            return None
        if isinstance(v, (pd.Timestamp, np.datetime64)):
            return pd.Timestamp(v).strftime("%Y-%m")
        s = str(v).strip()
        if re.fullmatch(r"\d{6}(\.0)?", s):
            return f"{s[:4]}-{s[4:6]}"
        if re.fullmatch(r"\d{8}(\.0)?", s):
            return f"{s[:4]}-{s[4:6]}"
        m = re.match(r"(\d{4})\D+(\d{1,2})", s)
        if m:
            return f"{m.group(1)}-{int(m.group(2)):02d}"
        try:
            return pd.Timestamp(s).strftime("%Y-%m")
        except Exception:
            return None
    return series.map(conv)


def _to_number(series: pd.Series) -> pd.Series:
    if series.dtype == object:
        series = series.astype(str).str.replace(r"[,\s원명]", "", regex=True)
    return pd.to_numeric(series, errors="coerce")


def read_any(file_bytes: bytes, filename: str) -> pd.DataFrame:
    if filename.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(file_bytes))
    for enc in ("utf-8-sig", "cp949", "euc-kr"):
        try:
            return pd.read_csv(io.BytesIO(file_bytes), encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError("CSV 인코딩을 읽지 못했습니다(UTF-8 또는 CP949로 저장해 주세요).")


def _base_cols(raw: pd.DataFrame):
    raw = raw.copy()
    raw.columns = [str(c).strip() for c in raw.columns]
    market_col = _find_col(raw.columns, MARKET_COLS) or raw.columns[0]
    month_col = _find_col(raw.columns, MONTH_COLS)
    gubun_col = _find_col(raw.columns, GUBUN_COLS)
    return raw, market_col, month_col, gubun_col


def _finish(df: pd.DataFrame, value_cols) -> pd.DataFrame:
    df["market"] = df["market"].astype(str).str.strip()
    df["gubun"] = df["gubun"].fillna(UNCLASSIFIED).astype(str).str.strip().replace("", UNCLASSIFIED)
    df["month"] = _to_month(df["month"])
    for c in value_cols:
        df[c] = _to_number(df[c])
    df = df.dropna(subset=["market", "month"])
    df = df[df["market"].ne("") & df["market"].ne("nan")]
    if df.empty:
        raise ValueError("유효한 행이 없습니다. 월·값 형식을 확인해 주세요.")
    # 상권별 구분은 하나로 통일(가장 많이 나온 값)
    g = df.groupby("market")["gubun"].agg(lambda s: s.mode().iat[0])
    df["gubun"] = df["market"].map(g)
    if EXCLUDE_GUBUN:                      # 골목상권 제외 → 전통시장(+미분류)만 남김
        df = df[~df["gubun"].isin(EXCLUDE_GUBUN)]
        if df.empty:
            raise ValueError(f"{', '.join(sorted(EXCLUDE_GUBUN))} 을(를) 제외하니 남는 행이 없습니다.")
    return df


def normalize_sales(raw: pd.DataFrame) -> pd.DataFrame:
    """카드매출 → market, month, gubun, category, amount"""
    raw, market_col, month_col, gubun_col = _base_cols(raw)
    cat_col = _find_col(raw.columns, CATEGORY_COLS)
    amount_col = _find_col(raw.columns, AMOUNT_COLS)

    if month_col is not None and amount_col is not None:
        df = pd.DataFrame({
            "market": raw[market_col], "month": raw[month_col],
            "gubun": raw[gubun_col] if gubun_col else UNCLASSIFIED,
            "category": raw[cat_col].astype(str).str.strip() if cat_col else "합계",
            "amount": raw[amount_col],
        })
    else:
        month_like = [c for c in raw.columns
                      if c not in (market_col, gubun_col) and re.match(r"^\d{4}\D?\d{1,2}", str(c))]
        if not month_like:
            raise ValueError(
                "열을 인식하지 못했습니다. '상권명, 기준년월, 매출금액' 열을 포함하거나 "
                "월(예: 2025-01)이 열 이름인 표로 올려주세요. "
                f"(현재 열: {', '.join(map(str, raw.columns[:10]))})")
        ids = [market_col] + ([gubun_col] if gubun_col else [])
        m = raw.melt(id_vars=ids, value_vars=month_like, var_name="month", value_name="amount")
        df = pd.DataFrame({"market": m[market_col], "month": m["month"],
                           "gubun": m[gubun_col] if gubun_col else UNCLASSIFIED,
                           "category": "합계", "amount": m["amount"]})

    df = _finish(df, ["amount"]).dropna(subset=["amount"])
    df = df.groupby(["market", "month", "gubun", "category"], as_index=False)["amount"].sum()
    return df.sort_values(["market", "month"]).reset_index(drop=True)


def normalize_pop(raw: pd.DataFrame) -> pd.DataFrame:
    """유동인구 → market, month, gubun, 주거인구, 직장인구, 방문인구"""
    raw, market_col, month_col, gubun_col = _base_cols(raw)
    if month_col is None:
        raise ValueError("유동인구 파일에서 기준년월 열을 찾지 못했습니다.")
    df = pd.DataFrame({"market": raw[market_col], "month": raw[month_col],
                       "gubun": raw[gubun_col] if gubun_col else UNCLASSIFIED})
    for t in POP_TYPES:
        df[t] = raw[t]
    df = _finish(df, POP_TYPES)
    df[POP_TYPES] = df[POP_TYPES].fillna(0)
    df = df.groupby(["market", "month", "gubun"], as_index=False)[POP_TYPES].sum()
    return df.sort_values(["market", "month"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 샘플 데이터 (실제 파일이 없을 때만)
# ---------------------------------------------------------------------------
def make_sample():
    rng = np.random.default_rng(42)
    markets = {
        "서문시장": ("전통시장", 9.5e9), "칠성시장": ("전통시장", 4.2e9), "관문시장": ("전통시장", 3.1e9),
        "동구시장": ("전통시장", 2.4e9), "방천시장": ("전통시장", 1.1e9), "팔달신시장": ("전통시장", 2.8e9),
        "김광석길": ("골목상권", 1.9e9), "들안길": ("골목상권", 2.6e9), "앞산카페거리": ("골목상권", 1.4e9),
        "동성로골목": ("골목상권", 3.4e9),
    }
    cats = {"음식": 0.38, "소매": 0.27, "생활서비스": 0.14, "의료": 0.11, "교육": 0.06, "숙박": 0.04}
    months = pd.period_range("2024-01", "2026-06", freq="M")
    season = {1: 1.18, 2: 1.12, 3: 0.95, 4: 0.97, 5: 1.02, 6: 0.96,
              7: 0.93, 8: 0.98, 9: 1.15, 10: 1.03, 11: 0.99, 12: 1.08}
    s_rows, p_rows = [], []
    for mkt, (gb, base) in markets.items():
        trend = rng.normal(0.002, 0.004)
        mix = {c: w * rng.uniform(0.7, 1.3) for c, w in cats.items()}
        tot_w = sum(mix.values())
        pop_base = base / 2.2e3
        shares = rng.dirichlet([3, 4, 5]) if gb == "전통시장" else rng.dirichlet([4, 3, 6])
        for i, p in enumerate(months):
            v = base * season[p.month] * (1 + trend) ** i * rng.normal(1, 0.04)
            for c, w in mix.items():
                s_rows.append({"상권명": mkt, "기준년월": str(p), "구분": gb, "업종카테고리": c,
                               "매출금액": round(v * w / tot_w * rng.normal(1, 0.05), -3)})
            pv = pop_base * (1 + trend * 0.6) ** i * rng.normal(1, 0.03)
            p_rows.append({"상권명": mkt, "기준년월": str(p), "구분": gb,
                           "주거인구": round(pv * shares[0], 2), "직장인구": round(pv * shares[1], 2),
                           "방문인구": round(pv * shares[2] * season[p.month], 2)})
    return pd.DataFrame(s_rows), pd.DataFrame(p_rows)


def _read_path(path):
    with open(path, "rb") as f:
        return read_any(f.read(), path)


def load_initial():
    sales = pop = None
    sources = {}
    for name in ("sales_by_category.csv", "sales_by_category.xlsx", "sales.csv", "sales.xlsx"):
        path = os.path.join(DATA_DIR, name)
        if os.path.exists(path):
            sales, sources["sales"] = normalize_sales(_read_path(path)), name
            break
    for name in ("population.csv", "population.xlsx"):
        path = os.path.join(DATA_DIR, name)
        if os.path.exists(path):
            pop, sources["pop"] = normalize_pop(_read_path(path)), name
            break

    is_sample = sales is None and pop is None
    if is_sample:
        s_raw, p_raw = make_sample()
        sales, pop = normalize_sales(s_raw), normalize_pop(p_raw)
        sources = {"sales": "샘플 데이터(가상)", "pop": "샘플 데이터(가상)"}
    STATE.update(sales=sales, pop=pop, sources=sources, is_sample=is_sample, cache={})


# ---------------------------------------------------------------------------
# 지표별 기본 표: market, month, gubun, amount
# ---------------------------------------------------------------------------
def available_metrics():
    out = []
    for key, m in METRICS.items():
        if STATE[m["family"]] is not None:
            out.append({"key": key, "label": m["label"], "unit": m["unit"], "family": m["family"],
                        "primary": bool(m.get("primary"))})
    return out


def metric_of(key):
    key = key if key in METRICS else "sales"
    if STATE[METRICS[key]["family"]] is None:
        avail = available_metrics()
        key = avail[0]["key"] if avail else "sales"
    return key


def base_df(metric: str, gubun: str) -> pd.DataFrame:
    ck = (metric, gubun)
    if ck in STATE["cache"]:
        return STATE["cache"][ck]
    m = METRICS[metric]
    src = STATE[m["family"]]
    if m["family"] == "sales":
        df = src.groupby(["market", "month", "gubun"], as_index=False)["amount"].sum()
    else:
        df = src[["market", "month", "gubun"]].copy()
        df["amount"] = src[POP_TYPES].sum(axis=1) if m["col"] == "합계" else src[m["col"]]
    if gubun and gubun != "all":
        df = df[df["gubun"] == gubun]
    df = df.reset_index(drop=True)
    STATE["cache"][ck] = df
    return df


def args():
    """공통 요청 인자"""
    a = request.args
    metric = metric_of(a.get("metric", "sales"))
    return {
        "metric": metric,
        "gubun": a.get("gubun", "all"),
        "start": a.get("start") or None,
        "end": a.get("end") or None,
        "markets": [x for x in a.get("markets", "").split("|") if x],
    }


def pop_types(a, markets=None, by=None):
    """유동인구 유형별(주거·직장·방문) 기간 합계. by='market'|'gubun' 이면 그룹별"""
    src = STATE["pop"]
    if src is None:
        return None
    if a["gubun"] != "all":
        src = src[src["gubun"] == a["gubun"]]
    src = in_period(src, a["start"], a["end"])
    if markets:
        src = src[src["market"].isin(markets)]
    if by:
        g = src.groupby(by)[POP_TYPES].sum()
        return {k: {t: float(v[t]) for t in POP_TYPES} for k, v in g.iterrows()}
    return {t: float(src[t].sum()) for t in POP_TYPES}


def in_period(df, start, end):
    if start:
        df = df[df["month"] >= start]
    if end:
        df = df[df["month"] <= end]
    return df


def _pct(cur, prev):
    if prev is None or cur is None or pd.isna(prev) or pd.isna(cur) or prev == 0:
        return None
    return round((cur - prev) / prev * 100, 2)


def _prev_month(m: str, k: int = 1) -> str:
    return str(pd.Period(m, freq="M") - k)


def _clean(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return None if np.isnan(v) else float(v)
    return v


# ---------------------------------------------------------------------------
# 화면
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
@app.get("/api/meta")
def api_meta():
    a = args()
    df = base_df(a["metric"], a["gubun"])
    totals = df.groupby("market")["amount"].sum().sort_values(ascending=False)
    gubuns = set()
    for fam in ("sales", "pop"):
        if STATE[fam] is not None:
            gubuns |= set(STATE[fam]["gubun"].unique())
    order = ["전통시장", "골목상권"]
    gubuns = [g for g in order if g in gubuns] + sorted(g for g in gubuns if g not in order)
    m = METRICS[a["metric"]]
    return jsonify(
        metric=a["metric"], label=m["label"], unit=m["unit"], family=m["family"],
        pop_note=POP_NOTE,
        metrics=available_metrics(), gubuns=gubuns, gubun=a["gubun"],
        sources=STATE["sources"], is_sample=STATE["is_sample"],
        markets=totals.index.tolist(),
        market_gubun=df.groupby("market")["gubun"].first().to_dict(),
        months=sorted(df["month"].unique().tolist()),
        rows=int(len(df)),
    )


@app.get("/api/trend")
def api_trend():
    a = args()
    df = in_period(base_df(a["metric"], a["gubun"]), a["start"], a["end"])
    months = sorted(df["month"].unique().tolist())
    pivot = df.pivot_table(index="market", columns="month", values="amount", aggfunc="sum").reindex(columns=months)
    series = [{"market": m, "values": [_clean(v) for v in pivot.loc[m].tolist()]}
              for m in a["markets"] if m in pivot.index]
    total = df.groupby("month")["amount"].sum().reindex(months)
    return jsonify(months=months, series=series, total=[_clean(v) for v in total.tolist()])


def compute_kpi(a, markets=None):
    full = base_df(a["metric"], a["gubun"])
    df = in_period(full, a["start"], a["end"])
    if df.empty:
        return None
    months = sorted(df["month"].unique().tolist())
    latest = months[-1]
    prev, yoy = _prev_month(latest, 1), _prev_month(latest, 12)
    all_total = float(df["amount"].sum())
    if markets:
        df = df[df["market"].isin(markets)]
        full = full[full["market"].isin(markets)]
    tot = full.groupby("month")["amount"].sum()
    period_total = float(df["amount"].sum())
    latest_total = tot.get(latest)
    return {
        "scope": "selected" if markets else "all",
        "period_total": period_total,
        "period_share": round(period_total / all_total * 100, 2) if all_total else None,
        "period_label": f"{months[0]} ~ {latest}",
        "month_count": len(months),
        "latest_month": latest,
        "latest_total": _clean(latest_total),
        "mom": _pct(latest_total, tot.get(prev)),
        "yoy": _pct(latest_total, tot.get(yoy)),
        "market_count": int(df["market"].nunique()),
        "monthly_avg": period_total / len(months),
    }


@app.get("/api/kpi")
def api_kpi():
    a = args()
    k = compute_kpi(a, a["markets"])
    if k and METRICS[a["metric"]]["family"] == "pop":
        k["types"] = pop_types(a, a["markets"])
    return jsonify(kpi=k)


@app.get("/api/summary")
def api_summary():
    """순위표 + 전월대비 히트맵 (+ 전체 기준 KPI)"""
    a = args()
    full = base_df(a["metric"], a["gubun"])
    df = in_period(full, a["start"], a["end"])
    if df.empty:
        return jsonify(kpi=None, ranking=[], heatmap={"months": [], "rows": []})
    months = sorted(df["month"].unique().tolist())
    latest = months[-1]
    prev, yoy = _prev_month(latest, 1), _prev_month(latest, 12)
    pv = full.pivot_table(index="market", columns="month", values="amount", aggfunc="sum")
    gb = full.groupby("market")["gubun"].first()

    def get(mkt, mon):
        try:
            v = pv.at[mkt, mon]
            return None if pd.isna(v) else v
        except KeyError:
            return None

    period_total = float(df["amount"].sum())
    by_mkt = df.groupby("market")["amount"].agg(["sum", "mean"]).sort_values("sum", ascending=False)
    ranking, heat = [], []
    for rank, (mkt, r) in enumerate(by_mkt.iterrows(), start=1):
        cur = get(mkt, latest)
        ranking.append({
            "rank": rank, "market": mkt, "gubun": gb.get(mkt, UNCLASSIFIED),
            "total": _clean(r["sum"]),
            "share": round(r["sum"] / period_total * 100, 2) if period_total else None,
            "avg": _clean(r["mean"]), "latest": _clean(cur),
            "mom": _pct(cur, get(mkt, prev)), "yoy": _pct(cur, get(mkt, yoy)),
            "spark": [_clean(get(mkt, m)) for m in months],
        })
        heat.append({"market": mkt,
                     "values": [_pct(get(mkt, m), get(mkt, _prev_month(m))) for m in months],
                     "amounts": [_clean(get(mkt, m)) for m in months]})
    if METRICS[a["metric"]]["family"] == "pop":
        by_type = pop_types(a, by="market") or {}
        for r in ranking:
            r.update(by_type.get(r["market"], {}))
    return jsonify(kpi=compute_kpi(a), ranking=ranking, heatmap={"months": months, "rows": heat})


@app.get("/api/composition")
def api_composition():
    """구성: 카드매출 → 업종 카테고리별, 유동인구 → 주거·직장·방문 (월별)"""
    a = args()
    fam = METRICS[a["metric"]]["family"]
    src = STATE[fam]
    if a["gubun"] != "all":
        src = src[src["gubun"] == a["gubun"]]
    src = in_period(src, a["start"], a["end"])
    if a["markets"]:
        src = src[src["market"].isin(a["markets"])]
    months = sorted(src["month"].unique().tolist())

    if fam == "sales":
        # 범주 순서는 전체 데이터 기준(필터가 바뀌어도 색이 유지되도록)
        order = STATE["sales"].groupby("category")["amount"].sum().sort_values(ascending=False).index.tolist()
        keep = order if len(order) <= MAX_COMPONENTS else order[:MAX_COMPONENTS - 1]
        s = src.copy()
        s["category"] = s["category"].where(s["category"].isin(keep), "기타")
        names = [c for c in keep] + (["기타"] if len(order) > len(keep) else [])
        pv = s.pivot_table(index="month", columns="category", values="amount", aggfunc="sum")
        pv = pv.reindex(index=months, columns=names).fillna(0)
        has_detail = not (len(order) == 1 and order[0] == "합계")
    else:
        names = POP_TYPES
        pv = src.groupby("month")[POP_TYPES].sum().reindex(months).fillna(0)
        has_detail = True

    comps = [{"name": n, "values": [float(v) for v in pv[n].tolist()], "total": float(pv[n].sum())}
             for n in names]
    return jsonify(family=fam, months=months, components=comps, has_detail=has_detail,
                   scope="selected" if a["markets"] else "all")


@app.get("/api/matrix")
def api_matrix():
    """시장×월 표: 구분 내 모든 상권의 기간 월별 값 + 전월대비·전년동월대비(%)"""
    a = args()
    full = base_df(a["metric"], a["gubun"])
    df = in_period(full, a["start"], a["end"])
    if df.empty:
        return jsonify(months=[], rows=[])
    months = sorted(df["month"].unique().tolist())
    pv = full.pivot_table(index="market", columns="month", values="amount", aggfunc="sum")
    gb = full.groupby("market")["gubun"].first()
    order = df.groupby("market")["amount"].sum().sort_values(ascending=False)

    def get(mkt, mon):
        try:
            v = pv.at[mkt, mon]
            return None if pd.isna(v) else float(v)
        except KeyError:
            return None

    rows = []
    for mkt, total in order.items():
        vals = [get(mkt, m) for m in months]
        rows.append({
            "market": mkt, "gubun": gb.get(mkt, UNCLASSIFIED), "total": float(total),
            "values": vals,
            "mom": [_pct(v, get(mkt, _prev_month(m, 1))) for v, m in zip(vals, months)],
            "yoy": [_pct(v, get(mkt, _prev_month(m, 12))) for v, m in zip(vals, months)],
        })
    return jsonify(months=months, rows=rows)


@app.get("/api/download")
def api_download():
    a = args()
    df = in_period(base_df(a["metric"], a["gubun"]), a["start"], a["end"])
    if a["markets"]:
        df = df[df["market"].isin(a["markets"])]
    label = METRICS[a["metric"]]["label"]
    out = df.rename(columns={"market": "시장명", "month": "기준년월", "gubun": "구분", "amount": label})
    csv = "﻿" + out[["시장명", "기준년월", "구분", label]].to_csv(index=False)
    return Response(csv, mimetype="text/csv; charset=utf-8",
                    headers={"Content-Disposition": f"attachment; filename=dashboard_{a['metric']}.csv"})


load_initial()

if __name__ == "__main__":
    # 내부망의 다른 PC에서도 접속하려면 host="0.0.0.0"
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=True)
