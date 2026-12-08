"""
전통시장 월별 매출 시각화 웹앱 (Flask)

실행:  python app.py  →  http://127.0.0.1:5000

데이터:
  - 기본 경로: data/sales.csv  (환경변수 SALES_DATA 로 변경 가능, .csv/.xlsx 지원)
  - 파일이 없으면 샘플 데이터를 자동 생성해 보여줍니다(화면에 '샘플 데이터' 표시).
  - 화면에서 CSV/XLSX 를 업로드하면 즉시 교체됩니다.

지원 형식
  1) 긴 형식(long):  시장명 | 기준년월 | 매출금액
  2) 넓은 형식(wide): 시장명 | 2025-01 | 2025-02 | ...  (월이 열로 펼쳐진 표)
  열 이름은 아래 후보 중 하나면 자동 인식합니다.
"""

from __future__ import annotations

import hmac
import io
import os
import re
import threading

import numpy as np
import pandas as pd
from flask import Flask, Response, jsonify, render_template, request, send_from_directory

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.environ.get("SALES_DATA", os.path.join(BASE_DIR, "data", "sales.csv"))
# 상권 구역 지도 파일(prepare_geo.py 로 생성). Vercel 에서는 public/ 폴더를 CDN 이 직접 제공
GEO_DIR = os.path.join(BASE_DIR, "public", "geo")

MARKET_COLS = ["시장명", "시장", "전통시장", "상권명", "market", "market_name"]
MONTH_COLS = ["기준년월", "년월", "연월", "기준월", "월", "month", "ym", "date", "기준일자"]
AMOUNT_COLS = ["매출금액", "매출액", "카드매출", "카드매출금액", "매출", "금액", "amount", "sales"]

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 업로드 50MB 제한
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

_lock = threading.Lock()
STATE: dict = {"df": None, "source": "", "is_sample": False}


# ---------------------------------------------------------------------------
# 데이터 적재·정규화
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
        if re.fullmatch(r"\d{6}(\.0)?", s):           # 202501
            return f"{s[:4]}-{s[4:6]}"
        if re.fullmatch(r"\d{8}(\.0)?", s):           # 20250131
            return f"{s[:4]}-{s[4:6]}"
        m = re.match(r"(\d{4})\D+(\d{1,2})", s)       # 2025-01 / 2025.1 / 2025년 1월
        if m:
            return f"{m.group(1)}-{int(m.group(2)):02d}"
        try:
            return pd.Timestamp(s).strftime("%Y-%m")
        except Exception:
            return None
    return series.map(conv)


def _to_number(series: pd.Series) -> pd.Series:
    if series.dtype == object:
        series = series.astype(str).str.replace(r"[,\s원]", "", regex=True)
    return pd.to_numeric(series, errors="coerce")


def normalize(raw: pd.DataFrame) -> pd.DataFrame:
    """어떤 형식이든 market / month / amount 3개 열의 긴 형식으로 변환"""
    raw = raw.copy()
    raw.columns = [str(c).strip() for c in raw.columns]

    market_col = _find_col(raw.columns, MARKET_COLS) or raw.columns[0]
    month_col = _find_col(raw.columns, MONTH_COLS)
    amount_col = _find_col(raw.columns, AMOUNT_COLS)

    if month_col is not None and amount_col is not None:
        df = raw[[market_col, month_col, amount_col]].copy()
        df.columns = ["market", "month", "amount"]
    else:
        # 넓은 형식: 월처럼 보이는 열을 찾아 녹임(melt)
        month_like = [c for c in raw.columns
                      if c != market_col and re.match(r"^\d{4}\D?\d{1,2}", str(c))]
        if not month_like:
            raise ValueError(
                "열을 인식하지 못했습니다. '시장명, 기준년월, 매출금액' 열을 포함하거나 "
                "월(예: 2025-01)이 열 이름인 표로 올려주세요. "
                f"(현재 열: {', '.join(map(str, raw.columns[:10]))})"
            )
        df = raw.melt(id_vars=[market_col], value_vars=month_like,
                      var_name="month", value_name="amount")
        df.columns = ["market", "month", "amount"]

    df["market"] = df["market"].astype(str).str.strip()
    df["month"] = _to_month(df["month"])
    df["amount"] = _to_number(df["amount"])
    df = df.dropna(subset=["market", "month", "amount"])
    df = df[df["market"].ne("") & df["market"].ne("nan")]
    if df.empty:
        raise ValueError("유효한 행이 없습니다. 월·금액 값 형식을 확인해 주세요.")

    # 같은 시장·월이 여러 행이면 합산(업종별·일별 데이터도 처리)
    df = df.groupby(["market", "month"], as_index=False)["amount"].sum()
    return df.sort_values(["market", "month"]).reset_index(drop=True)


def read_any(file_bytes: bytes, filename: str) -> pd.DataFrame:
    name = filename.lower()
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(file_bytes))
    for enc in ("utf-8-sig", "cp949", "euc-kr"):
        try:
            return pd.read_csv(io.BytesIO(file_bytes), encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError("CSV 인코딩을 읽지 못했습니다(UTF-8 또는 CP949로 저장해 주세요).")


def make_sample() -> pd.DataFrame:
    """실제 데이터가 없을 때 쓰는 샘플(가상) 데이터 — 24개월 × 10개 시장"""
    rng = np.random.default_rng(42)
    markets = {
        "서문시장": 9.5e9, "칠성시장": 4.2e9, "관문시장": 3.1e9, "동구시장": 2.4e9,
        "방천시장": 1.1e9, "와룡시장": 1.6e9, "팔달신시장": 2.8e9, "현풍시장": 0.9e9,
        "불로시장": 1.3e9, "번개시장": 0.7e9,
    }
    months = pd.period_range("2024-12", "2026-11", freq="M")
    season = {1: 1.18, 2: 1.12, 3: 0.95, 4: 0.97, 5: 1.02, 6: 0.96,
              7: 0.93, 8: 0.98, 9: 1.15, 10: 1.03, 11: 0.99, 12: 1.08}
    rows = []
    for mkt, base in markets.items():
        trend = rng.normal(0.002, 0.004)
        for i, p in enumerate(months):
            v = base * season[p.month] * (1 + trend) ** i * rng.normal(1, 0.04)
            rows.append({"시장명": mkt, "기준년월": str(p), "매출금액": round(v, -3)})
    return pd.DataFrame(rows)


def load_initial():
    if os.path.exists(DATA_PATH):
        with open(DATA_PATH, "rb") as f:
            df = normalize(read_any(f.read(), DATA_PATH))
        STATE.update(df=df, source=os.path.basename(DATA_PATH), is_sample=False)
    else:
        STATE.update(df=normalize(make_sample()), source="샘플 데이터(가상)", is_sample=True)


# ---------------------------------------------------------------------------
# 계산 도우미
# ---------------------------------------------------------------------------
def _pct(cur, prev):
    if prev is None or cur is None or pd.isna(prev) or pd.isna(cur) or prev == 0:
        return None
    return round((cur - prev) / prev * 100, 2)


def _prev_month(m: str, k: int = 1) -> str:
    return str(pd.Period(m, freq="M") - k)


def filtered(start: str | None, end: str | None) -> pd.DataFrame:
    df = STATE["df"]
    if start:
        df = df[df["month"] >= start]
    if end:
        df = df[df["month"] <= end]
    return df


def _clean(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    return v


# ---------------------------------------------------------------------------
# 화면
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.get("/geo/<path:fname>")
def geo_file(fname):
    """로컬 실행용: public/geo 의 지도 파일 제공 (Vercel 에서는 CDN 이 먼저 응답)"""
    return send_from_directory(GEO_DIR, fname, mimetype="application/geo+json")


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
@app.get("/api/meta")
def api_meta():
    df = STATE["df"]
    totals = df.groupby("market")["amount"].sum().sort_values(ascending=False)
    return jsonify(
        source=STATE["source"],
        is_sample=STATE["is_sample"],
        markets=totals.index.tolist(),          # 전체 기간 매출 큰 순
        months=sorted(df["month"].unique().tolist()),
        rows=int(len(df)),
    )


@app.get("/api/trend")
def api_trend():
    """선택 시장의 월별 매출 + 전체 합계"""
    start, end = request.args.get("start"), request.args.get("end")
    markets = [m for m in request.args.get("markets", "").split("|") if m]
    df = filtered(start, end)
    months = sorted(df["month"].unique().tolist())

    pivot = df.pivot_table(index="market", columns="month", values="amount", aggfunc="sum")
    pivot = pivot.reindex(columns=months)
    series = []
    for m in markets:
        if m in pivot.index:
            series.append({"market": m,
                           "values": [_clean(v) for v in pivot.loc[m].tolist()]})

    total = df.groupby("month")["amount"].sum().reindex(months)
    return jsonify(months=months, series=series,
                   total=[_clean(v) for v in total.tolist()])


@app.get("/api/summary")
def api_summary():
    """KPI + 시장별 순위표 + 전월대비 증감률 히트맵"""
    start, end = request.args.get("start"), request.args.get("end")
    full = STATE["df"]
    df = filtered(start, end)
    if df.empty:
        return jsonify(kpi=None, ranking=[], heatmap={"months": [], "rows": []})

    months = sorted(df["month"].unique().tolist())
    latest = months[-1]
    prev, yoy = _prev_month(latest, 1), _prev_month(latest, 12)

    # 전체 데이터 기준 월×시장 표 (기간 밖 전월·전년동월 값도 참조하기 위해)
    pv = full.pivot_table(index="market", columns="month", values="amount", aggfunc="sum")
    tot = full.groupby("month")["amount"].sum()

    def get(pvt, mkt, mon):
        try:
            return pvt.at[mkt, mon]
        except KeyError:
            return None

    period_total = float(df["amount"].sum())
    latest_total = float(tot.get(latest, np.nan))
    kpi = {
        "period_total": period_total,
        "period_label": f"{months[0]} ~ {latest}",
        "month_count": len(months),
        "latest_month": latest,
        "latest_total": latest_total,
        "mom": _pct(latest_total, tot.get(prev)),
        "yoy": _pct(latest_total, tot.get(yoy)),
        "market_count": int(df["market"].nunique()),
        "monthly_avg": period_total / len(months),
    }

    by_mkt = df.groupby("market")["amount"].agg(["sum", "mean"]).sort_values("sum", ascending=False)
    ranking = []
    for rank, (mkt, r) in enumerate(by_mkt.iterrows(), start=1):
        cur = get(pv, mkt, latest)
        ranking.append({
            "rank": rank,
            "market": mkt,
            "total": _clean(r["sum"]),
            "share": round(r["sum"] / period_total * 100, 2) if period_total else None,
            "avg": _clean(r["mean"]),
            "latest": _clean(cur),
            "mom": _pct(cur, get(pv, mkt, prev)),
            "yoy": _pct(cur, get(pv, mkt, yoy)),
            "spark": [_clean(get(pv, mkt, m)) for m in months],
        })

    heat_rows = []
    for mkt in by_mkt.index:
        heat_rows.append({
            "market": mkt,
            "values": [_pct(get(pv, mkt, m), get(pv, mkt, _prev_month(m))) for m in months],
            "amounts": [_clean(get(pv, mkt, m)) for m in months],
        })

    return jsonify(kpi=kpi, ranking=ranking,
                   heatmap={"months": months, "rows": heat_rows})


@app.get("/api/download")
def api_download():
    """현재 기간·시장 필터의 원자료(긴 형식)를 CSV로 내려받기"""
    start, end = request.args.get("start"), request.args.get("end")
    markets = [m for m in request.args.get("markets", "").split("|") if m]
    df = filtered(start, end)
    if markets:
        df = df[df["market"].isin(markets)]
    out = df.rename(columns={"market": "시장명", "month": "기준년월", "amount": "매출금액"})
    csv = "﻿" + out.to_csv(index=False)  # BOM: 엑셀에서 한글 깨짐 방지
    return Response(
        csv,
        mimetype="text/csv; charset=utf-8",
        headers={"Content-Disposition": "attachment; filename=market_sales_filtered.csv"},
    )


@app.post("/api/upload")
def api_upload():
    f = request.files.get("file")
    if not f or not f.filename:
        return jsonify(ok=False, error="파일을 선택해 주세요."), 400
    if not f.filename.lower().endswith((".csv", ".xlsx", ".xls")):
        return jsonify(ok=False, error="CSV 또는 XLSX 파일만 올릴 수 있습니다."), 400
    try:
        df = normalize(read_any(f.read(), f.filename))
    except Exception as e:  # noqa: BLE001
        return jsonify(ok=False, error=str(e)), 400
    with _lock:
        STATE.update(df=df, source=f.filename, is_sample=False)
    return jsonify(ok=True, rows=int(len(df)), markets=int(df["market"].nunique()))


@app.post("/api/reset")
def api_reset():
    with _lock:
        load_initial()
    return jsonify(ok=True)


load_initial()

if __name__ == "__main__":
    # 내부망의 다른 PC에서도 접속하려면 host="0.0.0.0"
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=True)
