"""
双色球 13 大模型预测引擎

玩法规则：
- 红球：01~33 选 6 个（无序、不重复）
- 蓝球：01~16 选 1 个
- 每周二、四、日 21:15 开奖
- 奖级：一等(6+1 估算500万) / 二等(6+0 估算10万) / 三等(5+1 3000) /
        四等(5+0/4+1 200) / 五等(4+0/3+1 10) / 六等(2+1/1+1/0+1 5)

13 大模型：
1. 随机基线 (random)
2. 频率统计 (frequency)
3. 贝叶斯 (bayesian) —— 按期号动态种子，无死锁
4. 马尔可夫链 (markov)
5. 遗漏回归 (gap)
6. 共现矩阵 (cooccur)
7. 逻辑加权 (logreg)
8. 遗传算法 (genetic)
9. XGBoost (xgboost) —— 由 ml_models.py 提供
10. LSTM (lstm) —— 由 ml_models.py 提供
11. Transformer (transformer) —— 由 ml_models.py 提供
12. 集成投票 (ensemble)
13. 动态加权 (hedge) —— 限幅指数加权在线学习
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
import ssl
import urllib.request
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
HISTORY_PATH = DATA_DIR / "history.json"
PREDICTIONS_PATH = DATA_DIR / "predictions.json"
STATS_PATH = DATA_DIR / "stats.json"

RED_N = 33
BLUE_N = 16

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/html, */*",
    "Accept-Language": "zh-CN,zh;q=0.9",
}

MODEL_META = [
    ("random", "随机基线", "#64748b"),
    ("frequency", "频率统计", "#3b82f6"),
    ("bayesian", "贝叶斯", "#06b6d4"),
    ("markov", "马尔可夫链", "#a855f7"),
    ("gap", "遗漏回归", "#84cc16"),
    ("cooccur", "共现矩阵", "#ec4899"),
    ("logreg", "逻辑加权", "#f97316"),
    ("genetic", "遗传算法", "#10b981"),
    ("xgboost", "XGBoost", "#14b8a6"),
    ("lstm", "LSTM", "#6366f1"),
    ("transformer", "Transformer", "#f43f5e"),
    ("ensemble", "集成投票", "#eab308"),
    ("hedge", "动态加权", "#fbbf24"),
]


# ---------------------------------------------------------------------------
# 数据抓取（500.com /ssq/ 优先，CWL 官方接口兜底）
# ---------------------------------------------------------------------------
def _http_get(url: str, referer: str = "", timeout: int = 45) -> bytes:
    req = urllib.request.Request(
        url, headers={**HEADERS, **({"Referer": referer} if referer else {})}
    )
    ctx = ssl.create_default_context()
    with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
        return resp.read()


def fetch_from_500(full: bool = False, diag: Optional[List[str]] = None) -> List[Dict]:
    urls = [
        "https://datachart.500.com/ssq/history/newinc/history.php?start=03001&end=99999"
        if full
        else "https://datachart.500.com/ssq/history/newinc/history.php?limit=100",
        "https://datachart.500.com/ssq/history/inc/history.php?limit=20000"
        if full
        else "https://datachart.500.com/ssq/history/inc/history.php?limit=100",
    ]
    comment_re = re.compile(r"<!--.*?-->", re.DOTALL)
    row_re = re.compile(r'<tr[^>]*class="[^"]*t_tr1[^"]*"[^>]*>(.*?)</tr>', re.DOTALL | re.IGNORECASE)
    td_re = re.compile(r"<td[^>]*>(.*?)</td>", re.DOTALL | re.IGNORECASE)
    tag_re = re.compile(r"<[^>]+>")

    for url in urls:
        try:
            raw = _http_get(url, referer="https://datachart.500.com/", timeout=45)
        except Exception as exc:
            if diag is not None:
                diag.append(f"500 url={url} error={type(exc).__name__}: {exc}")
            continue
        html = raw.decode("gb18030", errors="replace")
        if diag is not None:
            diag.append(f"500 url={url} bytes={len(raw)} len={len(html)}")

        records: List[Dict] = []
        for rm in row_re.finditer(html):
            row_html = comment_re.sub("", rm.group(1))
            cells = [
                tag_re.sub("", c).replace("&nbsp;", " ").strip()
                for c in td_re.findall(row_html)
            ]
            if len(cells) < 8:
                continue
            issue = cells[0].strip()
            if not re.fullmatch(r"\d{5}", issue):
                continue
            try:
                reds = sorted(int(cells[i]) for i in range(1, 7))
                blue = int(cells[7])
            except ValueError:
                continue
            if len(set(reds)) != 6 or not all(1 <= x <= RED_N for x in reds) or not (1 <= blue <= BLUE_N):
                continue
            date = ""
            for c in reversed(cells[8:]):
                if re.fullmatch(r"\d{4}-\d{2}-\d{2}", c):
                    date = c
                    break
            records.append({"issue": issue, "date": date, "red": reds, "blue": blue})
        if records:
            return records
        if diag is not None:
            m = row_re.search(html)
            sample = (m.group(0)[:500] if m else html[:500]).replace("\n", " ")
            diag.append(f"500 parsed 0 rows; sample={sample}")
    return []


def fetch_from_cwl(count: int = 100, diag: Optional[List[str]] = None) -> List[Dict]:
    url = (
        f"https://www.cwl.gov.cn/cwl_admin/front/cwlkj/search/kjxx/findDrawNotice"
        f"?name=ssq&issueCount={count}&pageNo=1&pageSize={count}&systemType=PC"
    )
    raw = _http_get(url, referer="https://www.cwl.gov.cn/", timeout=30)
    payload = json.loads(raw.decode("utf-8"))
    items = payload.get("result") or []
    records: List[Dict] = []
    for it in items:
        try:
            code = str(it["code"]).strip()
            issue = code[-5:] if len(code) >= 5 else code
            reds = sorted(int(x) for x in str(it["red"]).split(","))
            blue = int(it["blue"])
            date = str(it.get("date", ""))[:10]
            if len(reds) == 6 and len(set(reds)) == 6 and 1 <= blue <= BLUE_N:
                records.append({"issue": issue, "date": date, "red": reds, "blue": blue})
        except (KeyError, ValueError):
            continue
    if diag is not None:
        diag.append(f"cwl count={len(records)}")
    return records


def load_history() -> List[Dict]:
    if not HISTORY_PATH.exists():
        return []
    with open(HISTORY_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    data.sort(key=lambda r: r["issue"])
    return data


def save_history(records: List[Dict]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    merged = {r["issue"]: r for r in records}
    out = sorted(merged.values(), key=lambda r: r["issue"])
    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


def update_history(full: bool = False) -> List[Dict]:
    existing = load_history()
    by_issue = {r["issue"]: r for r in existing}
    need_full = full or len(existing) < 2500
    diag: List[str] = [
        f"time_utc={datetime.now(timezone.utc).isoformat()}",
        f"existing={len(existing)} full={full} need_full={need_full}",
    ]

    fetched: List[Dict] = []
    try:
        print(f"从 500 彩票网抓取双色球（full={need_full}）...")
        fetched = fetch_from_500(full=need_full, diag=diag)
        print(f"500 彩票网返回 {len(fetched)} 条")
        diag.append(f"500 count={len(fetched)}")
    except Exception as exc:
        print(f"500 彩票网失败：{exc}，降级到福彩官网...")
        diag.append(f"500 outer_error={type(exc).__name__}: {exc}")

    if not fetched:
        try:
            fetched = fetch_from_cwl(count=100, diag=diag)
            print(f"福彩官网返回 {len(fetched)} 条")
        except Exception as exc2:
            print(f"福彩官网也失败：{exc2}")
            diag.append(f"cwl error={type(exc2).__name__}: {exc2}")

    added = 0
    for r in fetched:
        if r["issue"] not in by_issue:
            added += 1
        by_issue[r["issue"]] = r
    out = sorted(by_issue.values(), key=lambda r: r["issue"])
    debug_path = DATA_DIR / "fetch_debug.txt"
    if out:
        save_history(out)
        if debug_path.exists():
            debug_path.unlink()
        print(f"历史库共 {len(out)} 期（本次新增 {added} 期，最新 {out[-1]['issue']}）")
    else:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        debug_path.write_text("\n".join(diag) + "\n", encoding="utf-8")
        print("诊断信息已写入 data/fetch_debug.txt")
    return out


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------
def _issue_seed(model_name: str, target_issue: str, salt: int = 0) -> int:
    digest = hashlib.sha256(f"ssq:{model_name}:{target_issue}:{salt}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def _weighted_sample_distinct(scores: List[float], k: int, rng: random.Random) -> List[int]:
    """按正权重无放回抽取 k 个球号（返回 1-indexed 排序列表）。"""
    n = len(scores)
    pool = list(range(n))
    weights = [max(1e-6, float(scores[i])) for i in pool]
    chosen: List[int] = []
    for _ in range(k):
        total = sum(weights)
        r = rng.random() * total
        acc = 0.0
        pick_idx = len(pool) - 1
        for i, w in enumerate(weights):
            acc += w
            if r <= acc:
                pick_idx = i
                break
        chosen.append(pool.pop(pick_idx) + 1)
        weights.pop(pick_idx)
    return sorted(chosen)


def _top_k(scores: List[float], k: int) -> List[int]:
    idxs = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    return sorted(i + 1 for i in idxs[:k])


def _red_blue_freq(history: List[Dict], window: Optional[int] = None) -> Tuple[List[float], List[float]]:
    sub = history[-window:] if window else history
    rc = [0.0] * RED_N
    bc = [0.0] * BLUE_N
    for r in sub:
        for x in r["red"]:
            rc[x - 1] += 1.0
        bc[r["blue"] - 1] += 1.0
    return rc, bc


def _red_blue_gaps(history: List[Dict]) -> Tuple[List[int], List[int]]:
    rg = [len(history)] * RED_N
    bg = [len(history)] * BLUE_N
    for idx in range(len(history) - 1, -1, -1):
        age = len(history) - 1 - idx
        for x in history[idx]["red"]:
            if rg[x - 1] == len(history):
                rg[x - 1] = age
        b = history[idx]["blue"]
        if bg[b - 1] == len(history):
            bg[b - 1] = age
    return rg, bg


def _ssq_prize(rh: int, bh: int) -> Tuple[str, int]:
    if rh == 6 and bh == 1:
        return "一等奖", 5000000
    if rh == 6 and bh == 0:
        return "二等奖", 100000
    if rh == 5 and bh == 1:
        return "三等奖", 3000
    if (rh == 5 and bh == 0) or (rh == 4 and bh == 1):
        return "四等奖", 200
    if (rh == 4 and bh == 0) or (rh == 3 and bh == 1):
        return "五等奖", 10
    if bh == 1:
        return "六等奖", 5
    return "未中", 0


def _next_issue(issue: str) -> str:
    yr = int(issue[:2])
    seq = int(issue[2:])
    return f"{yr:02d}{seq + 1:03d}"


def _next_ssq_date(date_str: str) -> str:
    """双色球开奖日：周二(1)、周四(3)、周日(6)。"""
    try:
        dt = datetime.strptime(date_str[:10], "%Y-%m-%d")
    except Exception:
        dt = datetime.now(timezone(timedelta(hours=8)))
    for delta in range(1, 5):
        cand = dt + timedelta(days=delta)
        if cand.weekday() in (1, 3, 6):
            return cand.strftime("%Y-%m-%d")
    return (dt + timedelta(days=2)).strftime("%Y-%m-%d")


# ---------------------------------------------------------------------------
# 8 个基础统计/演化模型 + 集成 + 动态加权
# ---------------------------------------------------------------------------
def predict_random(history: List[Dict], target_issue: str) -> Tuple[List[int], int]:
    rng = random.Random(_issue_seed("random", target_issue))
    return sorted(rng.sample(range(1, RED_N + 1), 6)), rng.randint(1, BLUE_N)


def predict_frequency(history: List[Dict], target_issue: str) -> Tuple[List[int], int]:
    r_all, b_all = _red_blue_freq(history)
    r_50, b_50 = _red_blue_freq(history, 50)
    r_15, b_15 = _red_blue_freq(history, 15)
    n = max(1, len(history))
    n50 = max(1, min(50, n))
    n15 = max(1, min(15, n))
    rs = [0.25 * r_all[i] / n + 0.45 * r_50[i] / n50 + 0.30 * r_15[i] / n15 for i in range(RED_N)]
    bs = [0.25 * b_all[i] / n + 0.45 * b_50[i] / n50 + 0.30 * b_15[i] / n15 for i in range(BLUE_N)]
    return _top_k(rs, 6), _top_k(bs, 1)[0]


def predict_bayesian(history: List[Dict], target_issue: str) -> Tuple[List[int], int]:
    """按期号动态种子的 Dirichlet/Beta 后验采样，杜绝死锁。"""
    rng = random.Random(_issue_seed("bayesian", target_issue))
    r_60, b_60 = _red_blue_freq(history, 60)
    r_all, b_all = _red_blue_freq(history)
    alpha_r = [1.0 + r_60[i] + 0.05 * r_all[i] for i in range(RED_N)]
    alpha_b = [1.0 + b_60[i] + 0.05 * b_all[i] for i in range(BLUE_N)]
    rs = [rng.gammavariate(a, 1.0) for a in alpha_r]
    bs = [rng.gammavariate(a, 1.0) for a in alpha_b]
    return _top_k(rs, 6), _top_k(bs, 1)[0]


def predict_markov(history: List[Dict], target_issue: str) -> Tuple[List[int], int]:
    sub = history[-600:]
    r_trans = [[0.2] * RED_N for _ in range(RED_N)]
    b_trans = [[0.2] * BLUE_N for _ in range(BLUE_N)]
    for i in range(len(sub) - 1):
        prev_r = sub[i]["red"]
        next_r = sub[i + 1]["red"]
        for x in prev_r:
            for y in next_r:
                r_trans[x - 1][y - 1] += 1.0
        b_trans[sub[i]["blue"] - 1][sub[i + 1]["blue"] - 1] += 1.0
    last_r = sub[-1]["red"]
    last_b = sub[-1]["blue"] - 1
    rs = [sum(r_trans[x - 1][y] for x in last_r) for y in range(RED_N)]
    bs = b_trans[last_b]
    return _top_k(rs, 6), _top_k(bs, 1)[0]


def predict_gap(history: List[Dict], target_issue: str) -> Tuple[List[int], int]:
    rg, bg = _red_blue_gaps(history)
    r_all, b_all = _red_blue_freq(history, 120)
    # 遗漏回归：越接近/超过平均遗漏（红 5.5，蓝 16）得分越高
    rs = [rg[i] / 5.5 + 0.1 * (r_all[i] / max(1, min(120, len(history)))) for i in range(RED_N)]
    bs = [bg[i] / 16.0 + 0.1 * (b_all[i] / max(1, min(120, len(history)))) for i in range(BLUE_N)]
    return _top_k(rs, 6), _top_k(bs, 1)[0]


def predict_cooccur(history: List[Dict], target_issue: str) -> Tuple[List[int], int]:
    """红球共现矩阵 + 蓝球最近20期冷热加权。"""
    sub = history[-500:]
    co = [[0.1] * RED_N for _ in range(RED_N)]
    for r in sub:
        reds = r["red"]
        for i in range(len(reds)):
            for j in range(len(reds)):
                if i != j:
                    co[reds[i] - 1][reds[j] - 1] += 1.0
    last_r = sub[-1]["red"]
    rs = [sum(co[x - 1][y] for x in last_r) for y in range(RED_N)]
    _, bf = _red_blue_freq(history, 40)
    _, bg = _red_blue_gaps(history)
    bs = [0.55 * (bf[i] / max(1.0, sum(bf)) * BLUE_N) + 0.45 * (bg[i] / 16.0) for i in range(BLUE_N)]
    return _top_k(rs, 6), _top_k(bs, 1)[0]


def predict_logreg(history: List[Dict], target_issue: str) -> Tuple[List[int], int]:
    r_30, b_30 = _red_blue_freq(history, 30)
    r_100, b_100 = _red_blue_freq(history, 100)
    rg, bg = _red_blue_gaps(history)
    last_r = set(history[-1]["red"])
    n30 = max(1, min(30, len(history)))
    n100 = max(1, min(100, len(history)))

    rs = []
    for i in range(RED_N):
        z = (
            1.4 * (r_30[i] / n30)
            + 0.9 * (r_100[i] / n100)
            + 0.35 * min(rg[i], 20) / 20.0
            - 0.15 * (1.0 if (i + 1) in last_r else 0.0)
        )
        rs.append(1.0 / (1.0 + math.exp(-z)))

    bs = []
    for i in range(BLUE_N):
        z = 1.2 * (b_30[i] / n30) + 0.9 * (b_100[i] / n100) + 0.4 * min(bg[i], 35) / 35.0
        bs.append(1.0 / (1.0 + math.exp(-z)))
    return _top_k(rs, 6), _top_k(bs, 1)[0]


def predict_genetic(history: List[Dict], target_issue: str) -> Tuple[List[int], int]:
    rng = random.Random(_issue_seed("genetic", target_issue))
    r_60, b_60 = _red_blue_freq(history, 60)
    rg, bg = _red_blue_gaps(history)
    r_score = [(r_60[i] + 1.0) * (1.0 + min(rg[i], 18) / 36.0) for i in range(RED_N)]
    b_score = [(b_60[i] + 1.0) * (1.0 + min(bg[i], 32) / 64.0) for i in range(BLUE_N)]

    def fitness(cand: List[int]) -> float:
        s = sum(r_score[x - 1] for x in cand)
        odds = sum(x % 2 for x in cand)
        if odds in (0, 6):
            s *= 0.7
        tot = sum(cand)
        if not (70 <= tot <= 135):
            s *= 0.85
        return s

    pop = [_weighted_sample_distinct(r_score, 6, rng) for _ in range(36)]
    for _ in range(18):
        pop.sort(key=fitness, reverse=True)
        next_pop = pop[:10]
        while len(next_pop) < 36:
            p1, p2 = rng.choice(pop[:16]), rng.choice(pop[:16])
            merged = list(dict.fromkeys(p1 + p2))
            rng.shuffle(merged)
            child = sorted(merged[:6])
            while len(child) < 6:
                x = rng.randint(1, RED_N)
                if x not in child:
                    child.append(x)
            child.sort()
            if rng.random() < 0.3:
                rep = rng.randint(1, RED_N)
                if rep not in child:
                    child[rng.randint(0, 5)] = rep
                    child.sort()
            next_pop.append(child)
        pop = next_pop
    pop.sort(key=fitness, reverse=True)
    blue = _weighted_sample_distinct(b_score, 1, rng)[0]
    return pop[0], blue


def predict_ensemble(
    preds: Dict[str, Tuple[List[int], int]],
    target_issue: str,
) -> Tuple[List[int], int]:
    rng = random.Random(_issue_seed("ensemble", target_issue))
    rc = Counter()
    bc = Counter()
    for name, (r, b) in preds.items():
        if name in ("ensemble", "hedge"):
            continue
        for x in r:
            rc[x] += 1
        bc[b] += 1
    r_scores = [rc[x] + rng.random() * 0.01 for x in range(1, RED_N + 1)]
    b_scores = [bc[b] + rng.random() * 0.01 for b in range(1, BLUE_N + 1)]
    return _top_k(r_scores, 6), _top_k(b_scores, 1)[0]


def predict_hedge(
    preds: Dict[str, Tuple[List[int], int]],
    weights: Dict[str, float],
    target_issue: str,
) -> Tuple[List[int], int]:
    rng = random.Random(_issue_seed("hedge", target_issue))
    r_scores = [0.0] * RED_N
    b_scores = [0.0] * BLUE_N
    for name, (r, b) in preds.items():
        if name in ("ensemble", "hedge"):
            continue
        w = weights.get(name, 1.0)
        for x in r:
            r_scores[x - 1] += w
        b_scores[b - 1] += w
    r_scores = [v + rng.random() * 1e-4 for v in r_scores]
    b_scores = [v + rng.random() * 1e-4 for v in b_scores]
    return _top_k(r_scores, 6), _top_k(b_scores, 1)[0]


def predict_all(
    history: List[Dict],
    target_issue: str,
    ml_bundle: Optional[Dict[str, object]] = None,
    hedge_weights: Optional[Dict[str, float]] = None,
) -> Dict[str, Tuple[List[int], int]]:
    base_funcs = {
        "random": predict_random,
        "frequency": predict_frequency,
        "bayesian": predict_bayesian,
        "markov": predict_markov,
        "gap": predict_gap,
        "cooccur": predict_cooccur,
        "logreg": predict_logreg,
        "genetic": predict_genetic,
    }
    preds = {name: fn(history, target_issue) for name, fn in base_funcs.items()}
    if ml_bundle:
        for name, obj in ml_bundle.items():
            preds[name] = obj.predict(history)
    preds["ensemble"] = predict_ensemble(preds, target_issue)
    if hedge_weights is not None:
        preds["hedge"] = predict_hedge(preds, hedge_weights, target_issue)
    return preds


# ---------------------------------------------------------------------------
# 回测与导出
# ---------------------------------------------------------------------------
def _votes_summary(preds: Dict[str, Tuple[List[int], int]]) -> Dict:
    rc = Counter()
    bc = Counter()
    for _, (r, b) in preds.items():
        for x in r:
            rc[x] += 1
        bc[b] += 1
    return {
        "red": [rc[x] for x in range(1, RED_N + 1)],
        "blue": [bc[b] for b in range(1, BLUE_N + 1)],
    }


def build_predictions(history: List[Dict], backtest_n: int = 100) -> Tuple[List[Dict], Dict]:
    if len(history) < 30:
        raise RuntimeError(f"历史数据不足（仅 {len(history)} 期）")

    try:
        from ml_models import fit_ml_bundle
    except ImportError:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        try:
            from ml_models import fit_ml_bundle
        except ImportError:
            fit_ml_bundle = None

    start_idx = max(20, len(history) - backtest_n)
    backtest_ml = fit_ml_bundle(history[:start_idx]) if fit_ml_bundle else {}
    active_meta = [
        m for m in MODEL_META
        if m[0] not in ("xgboost", "lstm", "transformer") or m[0] in backtest_ml
    ]

    base_keys = [k for k, _, _ in active_meta if k not in ("ensemble", "hedge")]
    hedge_weights: Dict[str, float] = {k: 1.0 for k in base_keys}
    eta = 0.08

    records: List[Dict] = []
    for i in range(start_idx, len(history)):
        target = history[i]
        past = history[:i]
        preds = predict_all(past, target["issue"], ml_bundle=backtest_ml, hedge_weights=hedge_weights)
        real_r = set(target["red"])
        real_b = int(target["blue"])
        models_out = []
        for key, label, color in active_meta:
            pr, pb = preds[key]
            rh = len(set(pr) & real_r)
            bh = 1 if pb == real_b else 0
            lv, prize = _ssq_prize(rh, bh)
            models_out.append({
                "model": key,
                "label": label,
                "color": color,
                "red": pr,
                "blue": pb,
                "red_hits": rh,
                "blue_hit": bh,
                "level": lv,
                "prize": prize,
            })
        records.append({
            "issue": target["issue"],
            "date": target["date"],
            "real": {"red": target["red"], "blue": real_b},
            "votes": _votes_summary(preds),
            "models": models_out,
        })
        # 更新限幅动态权重
        for m in models_out:
            k = m["model"]
            if k in hedge_weights:
                score = m["red_hits"] + 0.8 * m["blue_hit"]
                w = hedge_weights[k] * math.exp(eta * (score - 1.15))
                hedge_weights[k] = 0.95 * w + 0.05
        tot_w = sum(hedge_weights.values()) or 1.0
        nw = len(hedge_weights)
        for k in hedge_weights:
            hedge_weights[k] = min(2.2, max(0.3, hedge_weights[k] / tot_w * nw))

    # 最新待开奖期（ML 用全部历史重训）
    live_ml = fit_ml_bundle(history) if fit_ml_bundle else {}
    latest = history[-1]
    next_issue = _next_issue(latest["issue"])
    next_date = _next_ssq_date(latest["date"])
    next_preds = predict_all(history, next_issue, ml_bundle=live_ml, hedge_weights=hedge_weights)
    next_models = [
        {
            "model": key,
            "label": label,
            "color": color,
            "red": next_preds[key][0],
            "blue": next_preds[key][1],
            "red_hits": None,
            "blue_hit": None,
            "level": None,
            "prize": None,
        }
        for key, label, color in active_meta
    ]
    records.append({
        "issue": next_issue,
        "date": next_date,
        "real": None,
        "votes": _votes_summary(next_preds),
        "models": next_models,
    })

    records.reverse()
    settled = [r for r in records if r["real"] is not None]

    # 汇总排行
    model_stats = []
    for key, label, color in active_meta:
        rh_all = []
        bh_all = []
        wins = 0
        prize_sum = 0
        for rec in settled:
            m = next(x for x in rec["models"] if x["model"] == key)
            rh_all.append(m["red_hits"])
            bh_all.append(m["blue_hit"])
            if m["prize"] > 0:
                wins += 1
            prize_sum += m["prize"]
        n = max(1, len(settled))
        model_stats.append({
            "model": key,
            "label": label,
            "color": color,
            "issues": len(settled),
            "avg_red_hit": round(sum(rh_all) / n, 3),
            "blue_hit_pct": round(sum(bh_all) / n * 100, 2),
            "win_count": wins,
            "prize_total": prize_sum,
        })
    model_stats.sort(key=lambda x: (-x["avg_red_hit"], -x["blue_hit_pct"], -x["win_count"]))

    # 红球 / 蓝球 票数梯队命中率
    r_tot: Dict[str, int] = Counter()
    r_hit: Dict[str, int] = Counter()
    b_tot: Dict[str, int] = Counter()
    b_hit: Dict[str, int] = Counter()
    for rec in settled:
        real_r = set(rec["real"]["red"])
        real_b = rec["real"]["blue"]
        rv = rec["votes"]["red"]
        bv = rec["votes"]["blue"]
        for i, v in enumerate(rv):
            bkt = "≥4票" if v >= 4 else f"{v}票"
            r_tot[bkt] += 1
            if (i + 1) in real_r:
                r_hit[bkt] += 1
        for i, v in enumerate(bv):
            bkt = "≥3票" if v >= 3 else f"{v}票"
            b_tot[bkt] += 1
            if (i + 1) == real_b:
                b_hit[bkt] += 1

    red_tiers = [
        {"tier": t, "hits": r_hit[t], "total": r_tot[t], "rate_pct": round(r_hit[t] / r_tot[t] * 100, 2) if r_tot[t] else 0.0}
        for t in ["≥4票", "3票", "2票", "1票", "0票"]
    ]
    blue_tiers = [
        {"tier": t, "hits": b_hit[t], "total": b_tot[t], "rate_pct": round(b_hit[t] / b_tot[t] * 100, 2) if b_tot[t] else 0.0}
        for t in ["≥3票", "2票", "1票", "0票"]
    ]

    stats = {
        "updated_at": datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S CST"),
        "latest_draw_issue": latest["issue"],
        "latest_draw_date": latest["date"],
        "latest_draw_red": latest["red"],
        "latest_draw_blue": latest["blue"],
        "next_issue": next_issue,
        "next_date": next_date,
        "history_count": len(history),
        "settled_backtest_count": len(settled),
        "random_red_avg": round(6 * 6 / 33, 3),
        "random_blue_pct": round(1 / 16 * 100, 2),
        "model_stats": model_stats,
        "red_tiers": red_tiers,
        "blue_tiers": blue_tiers,
    }
    return records, stats


def run(full: bool = False, offline: bool = False, backtest_n: int = 100) -> None:
    if offline:
        history = load_history()
        print(f"离线模式：读取本地 {len(history)} 期历史")
    else:
        history = update_history(full=full)
    if not history:
        raise RuntimeError("没有可用的历史开奖数据")

    records, stats = build_predictions(history, backtest_n=backtest_n)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(PREDICTIONS_PATH, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    with open(STATS_PATH, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    top = stats["model_stats"][0]
    print(
        f"导出完成：预测 {len(records)} 期（待开奖 {stats['next_issue']}），"
        f"回测 {stats['settled_backtest_count']} 期，红球榜首 {top['label']}（场均 {top['avg_red_hit']} 球）"
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="双色球 13 大模型更新与预测")
    parser.add_argument("--full", action="store_true", help="强制全量抓取历史")
    parser.add_argument("--offline", action="store_true", help="仅使用本地 history.json")
    parser.add_argument("--backtest", type=int, default=100, help="回测期数（默认 100）")
    args = parser.parse_args()
    run(full=args.full, offline=args.offline, backtest_n=args.backtest)
