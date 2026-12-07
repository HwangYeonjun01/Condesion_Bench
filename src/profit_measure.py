import math
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple


@dataclass
class Stock:
    name: str
    open_price: float
    close_price: float


INF_NEG = -10**18


def _normalize_stocks_and_budget(
    stocks: List[Dict],
    budget: Optional[float],
    currency_decimals: int,
    budget_key: str = "Budget",
) -> Tuple[List[Stock], float, int, int]:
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
                f"Specify the budget or add the '{budget_key}' column to each row."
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
    n = len(weights)
    if n == 0 or B <= 0:
        return [0] * n, INF_NEG

    dp = [[INF_NEG] * (K + 1) for _ in range(B + 1)]
    choice = [[None] * (K + 1) for _ in range(B + 1)]

    dp[0][0] = 0

    for i, (w, v) in enumerate(zip(weights, values)):
        new_dp = [row[:] for row in dp]
        new_choice = [row[:] for row in choice]
        used = [[False] * (K + 1) for _ in range(B + 1)]

        for b in range(w, B + 1):
            prev_b = b - w
            for k in range(0, K):
                if dp[prev_b][k] == INF_NEG:
                    continue

                if mode == "min":
                    new_k = min(K, k + 1) 
                else:
                    new_k = k + 1
                    if new_k > K:
                        continue

                cand = dp[prev_b][k] + v
                if cand > new_dp[b][new_k]:
                    new_dp[b][new_k] = cand
                    new_choice[b][new_k] = (prev_b, k, i)
                    used[b][new_k] = True   

        for b in range(w, B + 1):
            prev_b = b - w
            for k in range(0, K + 1):
                if not used[prev_b][k]:
                    continue
                if new_dp[prev_b][k] == INF_NEG:
                    continue

                cand = new_dp[prev_b][k] + v
                if cand > new_dp[b][k]:
                    new_dp[b][k] = cand
                    new_choice[b][k] = (prev_b, k, i)
                    used[b][k] = True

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


def maximize_profit_and_loss(
    stocks: List[Dict],
    budget: Optional[float] = None,
    currency_decimals: int = 2,
):
    norm_stocks, budget, scale, B = _normalize_stocks_and_budget(
        stocks, budget, currency_decimals
    )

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


def maximize_profit_and_loss_number(
    stocks: List[Dict],
    budget: Optional[float] = None,
    currency_decimals: int = 2,
    min_stock_types: int = 0,             
    max_stock_types: Optional[int] = None,  
):
    norm_stocks, budget, scale, B = _normalize_stocks_and_budget(
        stocks, budget, currency_decimals
    )
    n = len(norm_stocks)

    has_min = min_stock_types > 0
    has_max = max_stock_types is not None

    if has_min:
        mode = "min"
        required_min = min_stock_types + 1
        K_profit = required_min
    elif has_max:
        mode = "max"
        internal_max = max(max_stock_types - 1, 0)
        K_profit = min(internal_max, n)
    else:
        mode = "max"
        K_profit = n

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
            K_loss = min(K_profit, n_loss)
        else:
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



def maximize_profit_and_loss_include(
    stocks: List[Dict],
    budget: Optional[float] = None,
    currency_decimals: int = 2,
    must_include: Optional[List[str]] = None,  
):
    """
    Stocks specified in must_include must
      - profit / loss calculation must include at least 1 share.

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
        raise ValueError(f"Stocks specified in must_include do not exist: {missing}")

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
                "The budget is insufficient to purchase at least 1 share of the must_include stocks. (max_profit)"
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
                "The budget is insufficient to purchase at least 1 share of the must_include stocks. (max_loss)"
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