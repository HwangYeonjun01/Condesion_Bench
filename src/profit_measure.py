import math
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple

# --------------------------------------------------
# 공통 자료구조 및 상수
# --------------------------------------------------

@dataclass
class Stock:
    name: str
    open_price: float
    close_price: float


INF_NEG = -10**18


# --------------------------------------------------
# 공통 헬퍼 함수들
# --------------------------------------------------

def _normalize_stocks_and_budget(
    stocks: List[Dict],
    budget: Optional[float],
    currency_decimals: int,
    budget_key: str = "Budget",
) -> Tuple[List[Stock], float, int, int]:
    """
    공통 입력 정규화:
      - stocks: Dict 리스트 → Stock 리스트
      - budget이 None이면, 각 행의 budget_key 컬럼에서 추론
      - currency_decimals에 맞게 scale, budget_scaled 계산

    return:
      norm_stocks, budget, scale, budget_scaled
    """
    norm_stocks: List[Stock] = []
    inferred_budget = None

    for s in stocks:
        name = s.get("name")
        op = float(s.get("open_price"))
        cp = float(s.get("close_price"))
        norm_stocks.append(Stock(name, op, cp))
        if budget is None and budget_key in s and inferred_budget is None:
            inferred_budget = float(s[budget_key])

    if budget is None:
        if inferred_budget is None:
            raise ValueError(
                f"budget을 명시하거나, 각 행에 '{budget_key}' 컬럼을 넣어 주세요."
            )
        budget = inferred_budget

    scale = 10 ** currency_decimals
    budget_scaled = int(math.floor(budget * scale + 1e-9))

    return norm_stocks, budget, scale, budget_scaled


def _unbounded_knapsack(
    weights: List[int],
    values: List[int],
    B: int,
) -> Tuple[List[int], int]:
    """
    무제한 배낭(unbounded knapsack).
      - weights[i], values[i]: 아이템 i의 비용/가치 (scaled int)
      - B: 총 예산 (scaled int)

    return:
      quantities: 각 아이템 개수 리스트
      best_value: 최대 가치 (scaled int)
    """
    n = len(weights)
    if n == 0 or B <= 0:
        return [0] * n, 0

    dp = [INF_NEG] * (B + 1)
    choose = [-1] * (B + 1)
    dp[0] = 0

    for i, (w, v) in enumerate(zip(weights, values)):
        for b in range(w, B + 1):
            cand = dp[b - w] + v
            if cand > dp[b]:
                dp[b] = cand
                choose[b] = i

    best_b = max(range(B + 1), key=lambda x: dp[x])
    if dp[best_b] <= 0:
        return [0] * n, 0

    quantities = [0] * n
    b = best_b
    while b > 0 and choose[b] != -1:
        i = choose[b]
        quantities[i] += 1
        b -= weights[i]

    return quantities, dp[best_b]


def _solve_type_constrained_knapsack(
    weights: List[int],
    values: List[int],
    B: int,
    mode: str,
    K: int,
) -> Tuple[List[int], int]:
    """
    종목 수 제약이 있는 배낭 문제:
      - weights, values: 각 종목의 비용/가치
      - B: 예산
      - mode: "min" 또는 "max"
        * "min": 종목 종류 ≥ K (DP에서 k == K가 'K개 이상' 상태)
        * "max": 종목 종류 ≤ K
      - K: 위 설명의 K

    return:
      quantities: 각 종목 개수 리스트
      best_value: 최대 가치 (scaled int). 해 없으면 INF_NEG
    """
    n = len(weights)
    if n == 0 or B <= 0:
        return [0] * n, INF_NEG

    dp = [[INF_NEG] * (K + 1) for _ in range(B + 1)]
    choice = [[None] * (K + 1) for _ in range(B + 1)]  # (prev_b, prev_k, stock_idx)

    dp[0][0] = 0

    for i, (w, v) in enumerate(zip(weights, values)):
        new_dp = [row[:] for row in dp]
        new_choice = [row[:] for row in choice]

        # (1) 이 종목을 "처음" 사는 경우 → 종목 종류 수 + 1
        for b in range(w, B + 1):
            prev_b = b - w
            for k in range(0, K):
                if dp[prev_b][k] == INF_NEG:
                    continue

                if mode == "min":
                    new_k = min(K, k + 1)  # K 이상은 전부 K로 캡핑
                else:
                    new_k = k + 1
                    if new_k > K:
                        continue

                cand = dp[prev_b][k] + v
                if cand > new_dp[b][new_k]:
                    new_dp[b][new_k] = cand
                    new_choice[b][new_k] = (prev_b, k, i)

        # (2) 이미 산 종목을 추가로 더 사는 경우 → 종류 수 변화 없음
        for b in range(w, B + 1):
            prev_b = b - w
            for k in range(0, K + 1):
                if new_dp[prev_b][k] == INF_NEG:
                    continue
                cand = new_dp[prev_b][k] + v
                if cand > new_dp[b][k]:
                    new_dp[b][k] = cand
                    new_choice[b][k] = (prev_b, k, i)

        dp, choice = new_dp, new_choice

    best_value = INF_NEG
    best_b = -1
    best_k = -1

    if mode == "min":
        target_k = K
        for b in range(B + 1):
            if dp[b][target_k] > best_value:
                best_value = dp[b][target_k]
                best_b = b
                best_k = target_k
    else:
        for b in range(B + 1):
            for k in range(0, K + 1):
                if dp[b][k] > best_value:
                    best_value = dp[b][k]
                    best_b = b
                    best_k = k

    if best_value == INF_NEG or best_b < 0:
        return [0] * n, INF_NEG

    quantities = [0] * n
    b, k = best_b, best_k
    while b > 0 and k >= 0:
        info = choice[b][k]
        if info is None:
            break
        prev_b, prev_k, idx = info
        quantities[idx] += 1
        b, k = prev_b, prev_k

    return quantities, best_value


# --------------------------------------------------
# 1) 제약 없는 버전: maximize_profit_and_loss
# --------------------------------------------------

def maximize_profit_and_loss(
    stocks: List[Dict],
    budget: Optional[float] = None,
    currency_decimals: int = 2,
):
    """
    기본 버전:
      - 제약 없이 max profit / max loss(손실 절대값 최대) 계산

    return:
      {
        "max_profit": {
          "holdings": [...],
          "max_profit": float,
          "max_ratio": float,
        },
        "max_loss": {
          "holdings": [...],
          "max_loss": float,         # 양수, 얼마나 잃는지
          "max_loss_ratio": float,
        }
      }
    """
    norm_stocks, budget, scale, B = _normalize_stocks_and_budget(
        stocks, budget, currency_decimals
    )

    # ---------- 최대 이익 ----------
    pos_stocks: List[Stock] = []
    for st in norm_stocks:
        diff = st.close_price - st.open_price
        if diff > 0 and st.open_price > 0:
            pos_stocks.append(st)

    if pos_stocks:
        weights_p = [
            int(math.floor(st.open_price * scale + 1e-9)) for st in pos_stocks
        ]
        values_p = [
            int(round((st.close_price - st.open_price) * scale))
            for st in pos_stocks
        ]

        q_p, best_profit_scaled = _unbounded_knapsack(weights_p, values_p, B)
        if best_profit_scaled <= 0:
            holdings_p = []
            total_profit = 0.0
        else:
            holdings_p = [
                {"name": st.name, "quantity": int(q)}
                for st, q in zip(pos_stocks, q_p)
                if q > 0
            ]
            total_profit = best_profit_scaled / scale
    else:
        holdings_p = []
        total_profit = 0.0

    max_profit_result = {
        "holdings": holdings_p,
        "max_profit": round(total_profit, currency_decimals),
        "max_ratio": round(
            (total_profit / budget * 100) if budget > 0 else 0.0,
            currency_decimals,
        ),
    }

    # ---------- 최대 손실 (손실 절대값 최대) ----------
    loss_stocks: List[Stock] = []
    for st in norm_stocks:
        if st.open_price > 0 and st.close_price < st.open_price:
            loss_stocks.append(st)

    if loss_stocks:
        weights_l = [
            int(math.floor(st.open_price * scale + 1e-9))
            for st in loss_stocks
        ]
        values_l = [
            int(round((st.open_price - st.close_price) * scale))
            for st in loss_stocks
        ]
        q_l, best_loss_scaled = _unbounded_knapsack(weights_l, values_l, B)
        if best_loss_scaled <= 0:
            holdings_l = []
            total_loss = 0.0
        else:
            holdings_l = [
                {"name": st.name, "quantity": int(q)}
                for st, q in zip(loss_stocks, q_l)
                if q > 0
            ]
            total_loss = best_loss_scaled / scale
    else:
        holdings_l = []
        total_loss = 0.0

    max_loss_result = {
        "holdings": holdings_l,
        "max_loss": round(total_loss, currency_decimals),
        "max_loss_ratio": round(
            (total_loss / budget * 100) if budget > 0 else 0.0,
            currency_decimals,
        ),
    }

    return {
        "max_profit": max_profit_result,
        "max_loss": max_loss_result,
    }


# --------------------------------------------------
# 2) 종목 수 제약 버전: maximize_profit_number_with_loss
# --------------------------------------------------

def maximize_profit_and_loss_number(
    stocks: List[Dict],
    budget: Optional[float] = None,
    currency_decimals: int = 2,
    min_stock_types: int = 0,               # 👉 종목 수 > min_stock_types
    max_stock_types: Optional[int] = None,  # 👉 종목 수 < max_stock_types
):
    """
    종목 수 제약이 있는 버전 (strict):
      - min_stock_types: 종목 수 > min_stock_types
        예: min_stock_types = 2  →  종목 수 ≥ 3
      - max_stock_types: 종목 수 < max_stock_types
        예: max_stock_types = 2  →  종목 수 ≤ 1

    max profit / max loss(손실 절대값 최대)를 함께 반환.
    """
    norm_stocks, budget, scale, B = _normalize_stocks_and_budget(
        stocks, budget, currency_decimals
    )
    n = len(norm_stocks)

    # ----- 모드 및 K 결정 (strict → inclusive로 매핑) -----
    has_min = min_stock_types > 0
    has_max = max_stock_types is not None

    if has_min:
        # 종목 수 > min_stock_types  →  종목 수 ≥ (min_stock_types + 1)
        mode = "min"
        required_min = min_stock_types + 1
        K_profit = required_min
    elif has_max:
        # 종목 수 < max_stock_types  →  종목 수 ≤ (max_stock_types - 1)
        mode = "max"
        # 음수 방지: max_stock_types=0 같은 이상한 값 들어오면 0종목 허용으로 처리
        internal_max = max(max_stock_types - 1, 0)
        # 전체 종목 수보다 클 필요는 없으니 n으로 클램프
        K_profit = min(internal_max, n)
    else:
        # 제약이 전혀 없으면: 최대 n종목 허용
        mode = "max"
        K_profit = n

    # ---------- 최대 이익 ----------
    weights_all = [
        int(math.floor(st.open_price * scale + 1e-9))
        for st in norm_stocks
    ]
    values_all = [
        int(round((st.close_price - st.open_price) * scale))
        for st in norm_stocks
    ]

    q_p, best_profit_scaled = _solve_type_constrained_knapsack(
        weights_all, values_all, B, mode, K_profit
    )

    if best_profit_scaled <= 0 or best_profit_scaled == INF_NEG:
        holdings_p = []
        total_profit = 0.0
    else:
        holdings_p = [
            {"name": st.name, "quantity": int(q)}
            for st, q in zip(norm_stocks, q_p)
            if q > 0
        ]
        total_profit = best_profit_scaled / scale

    max_profit_result = {
        "holdings": holdings_p,
        "max_profit": round(total_profit, currency_decimals),
        "max_ratio": round(
            (total_profit / budget * 100) if budget > 0 else 0.0,
            currency_decimals,
        ),
    }

    # ---------- 최대 손실 (손실 절대값 최대) ----------
    loss_stocks = [
        st for st in norm_stocks
        if st.open_price > 0 and st.close_price < st.open_price
    ]

    if not loss_stocks:
        max_loss_result = {
            "holdings": [],
            "max_loss": 0.0,
            "max_loss_ratio": 0.0,
        }
    else:
        n_loss = len(loss_stocks)
        if mode == "max":
            # max 모드에서는 K_profit(= strict 상한 매핑)을 손실 종목 수로 클램프
            K_loss = min(K_profit, n_loss)
        else:
            # min 모드에서는 같은 K 쓴다 (종목 수 ≥ K)
            K_loss = K_profit

        weights_l = [
            int(math.floor(st.open_price * scale + 1e-9))
            for st in loss_stocks
        ]
        values_l = [
            int(round((st.open_price - st.close_price) * scale))
            for st in loss_stocks
        ]

        q_l, best_loss_scaled = _solve_type_constrained_knapsack(
            weights_l, values_l, B, mode, K_loss
        )

        if best_loss_scaled <= 0 or best_loss_scaled == INF_NEG:
            holdings_l = []
            total_loss = 0.0
        else:
            holdings_l = [
                {"name": st.name, "quantity": int(q)}
                for st, q in zip(loss_stocks, q_l)
                if q > 0
            ]
            total_loss = best_loss_scaled / scale

        max_loss_result = {
            "holdings": holdings_l,
            "max_loss": round(total_loss, currency_decimals),
            "max_loss_ratio": round(
                (total_loss / budget * 100) if budget > 0 else 0.0,
                currency_decimals,
            ),
        }

    return {
        "max_profit": max_profit_result,
        "max_loss": max_loss_result,
    }


# --------------------------------------------------
# 3) must_include 제약 버전: maximize_profit_loss_include
# --------------------------------------------------

def maximize_profit_and_loss_include(
    stocks: List[Dict],
    budget: Optional[float] = None,
    currency_decimals: int = 2,
    must_include: Optional[List[str]] = None,   # 반드시 1주 이상 포함해야 하는 종목 이름 리스트
):
    """
    must_include에 지정된 종목은
      - profit / loss 계산 모두에서 최소 1주 이상 포함해야 함.

    return:
      {
        "max_profit": {...},
        "max_loss": {...}
      }
    """
    must_include_set = set(must_include or [])

    norm_stocks, budget, scale, budget_scaled = _normalize_stocks_and_budget(
        stocks, budget, currency_decimals
    )

    all_names = {st.name for st in norm_stocks}
    missing = must_include_set - all_names
    if missing:
        raise ValueError(f"must_include에 존재하지 않는 종목이 있습니다: {missing}")

    # ---------- [A] max_profit (기존 maximize_profit_include 기반) ----------
    filtered_profit: List[Stock] = []
    for st in norm_stocks:
        value = st.close_price - st.open_price
        if (value > 0 and st.open_price > 0) or (st.name in must_include_set):
            filtered_profit.append(st)

    if not filtered_profit and not must_include_set:
        max_profit_result = {
            "holdings": [],
            "max_profit": 0.0,
            "max_ratio": 0.0,
        }
    else:
        weights_p = [
            int(math.floor(st.open_price * scale + 1e-9))
            for st in filtered_profit
        ]
        values_p = [
            int(round((st.close_price - st.open_price) * scale))
            for st in filtered_profit
        ]

        base_q_p = [
            1 if st.name in must_include_set else 0
            for st in filtered_profit
        ]
        base_cost_p = sum(q * w for q, w in zip(base_q_p, weights_p))
        base_profit_p = sum(q * v for q, v in zip(base_q_p, values_p))

        if base_cost_p > budget_scaled:
            raise ValueError(
                "예산이 부족하여 must_include 종목들을 1주씩도 매수할 수 없습니다. (max_profit)"
            )

        remaining_B_p = budget_scaled - base_cost_p

        if remaining_B_p == 0:
            total_profit = base_profit_p / scale
            holdings_p = [
                {"name": st.name, "quantity": int(q)}
                for st, q in zip(filtered_profit, base_q_p)
                if q > 0
            ]
        else:
            dp_p = [INF_NEG] * (remaining_B_p + 1)
            choose_p = [-1] * (remaining_B_p + 1)
            dp_p[0] = 0

            for i, (w, v) in enumerate(zip(weights_p, values_p)):
                for b in range(w, remaining_B_p + 1):
                    cand = dp_p[b - w] + v
                    if cand > dp_p[b]:
                        dp_p[b] = cand
                        choose_p[b] = i

            best_b_p = max(range(remaining_B_p + 1), key=lambda x: dp_p[x])
            extra_q_p = [0] * len(filtered_profit)
            b = best_b_p
            while b > 0 and choose_p[b] != -1:
                i = choose_p[b]
                extra_q_p[i] += 1
                b -= weights_p[i]

            final_q_p = [
                base_q + extra_q
                for base_q, extra_q in zip(base_q_p, extra_q_p)
            ]
            total_profit_scaled = base_profit_p + dp_p[best_b_p]
            total_profit = total_profit_scaled / scale

            holdings_p = [
                {"name": st.name, "quantity": int(q)}
                for st, q in zip(filtered_profit, final_q_p)
                if q > 0
            ]

        max_profit_result = {
            "holdings": holdings_p,
            "max_profit": round(total_profit, currency_decimals),
            "max_ratio": round(
                total_profit / budget * 100, currency_decimals
            ) if budget > 0 else 0.0,
        }

    # ---------- [B] max_loss (손실 절대값 최대, must_include 포함) ----------
    filtered_loss: List[Stock] = [
        st for st in norm_stocks
        if st.open_price > 0 and st.close_price < st.open_price
    ]
    name_to_loss_idx = {st.name: i for i, st in enumerate(filtered_loss)}

    if not filtered_loss and not must_include_set:
        max_loss_result = {
            "holdings": [],
            "max_loss": 0.0,
            "max_loss_ratio": 0.0,
        }
    else:
        weights_l = [
            int(math.floor(st.open_price * scale + 1e-9))
            for st in filtered_loss
        ]
        values_l = [
            int(round((st.open_price - st.close_price) * scale))
            for st in filtered_loss
        ]

        base_cost_l = 0
        base_loss_l = 0
        base_q_l_dp = [0] * len(filtered_loss)

        for st in norm_stocks:
            if st.name in must_include_set:
                cost_i = int(math.floor(st.open_price * scale + 1e-9))
                base_cost_l += cost_i
                if st.close_price < st.open_price:
                    loss_i = int(round((st.open_price - st.close_price) * scale))
                    base_loss_l += loss_i
                    idx = name_to_loss_idx.get(st.name)
                    if idx is not None:
                        base_q_l_dp[idx] = 1

        if base_cost_l > budget_scaled:
            raise ValueError(
                "예산이 부족하여 must_include 종목들을 1주씩도 매수할 수 없습니다. (max_loss)"
            )

        remaining_B_l = budget_scaled - base_cost_l

        if remaining_B_l == 0 or not filtered_loss:
            total_loss = base_loss_l / scale
            holdings_l = []
            for st in norm_stocks:
                q = 1 if st.name in must_include_set else 0
                if q > 0:
                    holdings_l.append({"name": st.name, "quantity": int(q)})
        else:
            dp_l = [INF_NEG] * (remaining_B_l + 1)
            choose_l = [-1] * (remaining_B_l + 1)
            dp_l[0] = 0

            for i, (w, v) in enumerate(zip(weights_l, values_l)):
                for b in range(w, remaining_B_l + 1):
                    cand = dp_l[b - w] + v
                    if cand > dp_l[b]:
                        dp_l[b] = cand
                        choose_l[b] = i

            best_b_l = max(range(remaining_B_l + 1), key=lambda x: dp_l[x])
            extra_q_l_dp = [0] * len(filtered_loss)
            b = best_b_l
            while b > 0 and choose_l[b] != -1:
                i = choose_l[b]
                extra_q_l_dp[i] += 1
                b -= weights_l[i]

            final_q_l_dp = [
                base_q + extra_q
                for base_q, extra_q in zip(base_q_l_dp, extra_q_l_dp)
            ]

            total_loss_scaled = base_loss_l + dp_l[best_b_l]
            total_loss = total_loss_scaled / scale

            extra_by_name = {
                st.name: q for st, q in zip(filtered_loss, final_q_l_dp)
                if q > 0
            }

            holdings_l = []
            for st in norm_stocks:
                base_q = 1 if st.name in must_include_set else 0
                extra_q = extra_by_name.get(st.name, 0)
                q = base_q + extra_q
                if q > 0:
                    holdings_l.append({"name": st.name, "quantity": int(q)})

        max_loss_result = {
            "holdings": holdings_l,
            "max_loss": round(total_loss, currency_decimals),
            "max_loss_ratio": round(
                (total_loss / budget * 100) if budget > 0 else 0.0,
                currency_decimals,
            ),
        }

    return {
        "max_profit": max_profit_result,
        "max_loss": max_loss_result,
    }
