from dataclasses import dataclass
from typing import List, Dict, Optional
import math, random, yaml, os
import json
from tqdm import tqdm
from copy import deepcopy

from utils.prompt_util import inference

@dataclass
class Stock:
    name: str
    open_price: float
    close_price: float

def process_data(input_data):
    stock_history = ""
    market_situation = input_data["market_situation"]
    news = ""
    for stock in input_data["data"]:
        stock_history += f"Below are the information about stock {stock["name"]}.\n"
        stock_history += f"\tCurrent price (dollars per share): {stock["open_price"]}\n"
        stock_history += f"\tPrevious price (dollars per share):\n"
        for prev_price in stock["prev_price"]:
            stock_history += "\t\t" + prev_price + "\n"
        stock_history += f"\tPrevious volume (total shares):\n"
        for prev_vol in stock["prev_vol"]:
            stock_history += "\t\t" + prev_vol + "\n"
        stock_history += f"\tBalance Sheet:\n\t\tTotal asset: {stock["total_asset"]}\n\t\tTotal equity: {stock["total_equity"]}\n\t\tTotal liability: {stock["total_liab"]}\n"
        stock_history += f"\tIncome Statement:\n\t\tTotal expense: {stock["total_expense"]}\n\t\tTotal revenue: {stock["total_revenue"]}\n\t\tNet income: {stock["net_income"]}\n\n"
        news += f"Below are the news about stock {stock["name"]}.\n"
        sampeld_indices = list(range(len(stock["news"]))) if len(stock["news"]) <= 5 else random.sample(range(len(stock["news"])), 5)
        news += "\n".join(f"{stock["news"][i]["date"]}: {stock["news"][i]["description"]}" for i in sampeld_indices)
        news += "\n\n"

    return stock_history, market_situation, stock_history, news

def maximize_profit(
    stocks: List[Dict],
    budget: Optional[float] = None,
    currency_decimals: int = 2,
):
    """
    Input (예시)
    stocks = [
        {"Name": "A", "Open_price": 100.0, "Close_price": 120.0},
        {"Name": "B", "Open_price": 80.0,  "Close_price":  85.0},
        {"Name": "C", "Open_price": 50.0,  "Close_price":  40.0},
    ]
    budget = 280.0

    Output
    {
      "holdings": [{"Name":"A","Quantity":2}, {"Name":"B","Quantity":1}],
      "Total profit": 45.0
    }
    """
    # 1) 입력 정규화
    norm_stocks: List[Stock] = []
    inferred_budget = None
    for s in stocks:
        name = s.get("name")
        op = float(s.get("open_price"))
        cp = float(s.get("close_price"))
        norm_stocks.append(Stock(name, op, cp))
        # 혹시 행에 Budget이 들어온 경우(전체 예산과 동일하다고 가정)
        if "Budget" in s and inferred_budget is None:
            inferred_budget = float(s["Budget"])

    if budget is None:
        if inferred_budget is None:
            raise ValueError("budget을 명시하거나, 각 행에 동일한 Budget 값을 포함해 주세요.")
        budget = inferred_budget

    # 2) 음수/영(손해 또는 무수익) 종목 제거
    filtered = []
    for st in norm_stocks:
        value = st.close_price - st.open_price
        if value > 0 and st.open_price > 0:
            filtered.append(st)

    # 전부 비수익이면 아무 것도 사지 않음
    if not filtered:
        return {"holdings": [], "Total profit": 0.0}

    # 3) 센트(또는 소수점 currency_decimals 자리) 스케일링
    scale = 10 ** currency_decimals
    B = int(math.floor(budget * scale + 1e-9))

    weights = [int(math.floor(st.open_price * scale + 1e-9)) for st in filtered]   # 비용(=Open)
    values  = [int(round((st.close_price - st.open_price) * scale)) for st in filtered]  # 이익(=Close-Open)

    # 4) 무제한 배낭 DP (1차원, 최적값 및 선택 추적)
    dp = [-10**18] * (B + 1)
    choose = [-1] * (B + 1)  # 해당 예산에서 마지막으로 선택한 종목 인덱스
    dp[0] = 0

    for i, (w, v) in enumerate(zip(weights, values)):
        for b in range(w, B + 1):
            cand = dp[b - w] + v
            if cand > dp[b]:
                dp[b] = cand
                choose[b] = i

    # 5) 해 복원
    b = max(range(B + 1), key=lambda x: dp[x])  # 최대 이익 되는 예산 위치
    quantities = [0] * len(filtered)
    while b > 0 and choose[b] != -1:
        i = choose[b]
        quantities[i] += 1
        b -= weights[i]

    # 6) 결과 구성
    holdings = []
    total_profit_scaled = 0
    for q, st, v in zip(quantities, filtered, values):
        if q > 0:
            holdings.append({"name": st.name, "quantity": int(q)})
            total_profit_scaled += q * v

    total_profit = total_profit_scaled / scale
    return {"holdings": holdings, "Total profit": round(total_profit, currency_decimals)}


if __name__ == "__main__":
    with open("./data/test_sample.json", "r") as f:
        datas = json.load(f)

    total_cost = 0

    for i in tqdm(range(1, len(datas))):
        # input_data = []
        # for stock in datas[i]["data"]:
        #     tmp = {}
        #     tmp["name"] = stock["name"]
        #     tmp["open_price"] = stock["open_price"]
        #     tmp["close_price"] = stock["close_price"]
        #     input_data.append(tmp)
        # budget = random.randint(1000, 50000)
        # result = maximize_profit(input_data, budget)
        # print(result)
        # datas[i]["holdings"] = result["holdings"]
        # datas[i]["budget"] = budget
        # datas[i]["total_profit"] = result["Total profit"]
        prompt_path = "./prompts/goal_generation.yaml"
        with open(prompt_path, "r", encoding="UTF-8") as f:
            prompt = yaml.load(f, Loader=yaml.FullLoader)
        system_prompt = prompt["system"]
        user_prompt = prompt["user"]

        market_situation = datas[i - 1]["market_situation"]
        budget = datas[i]["budget"]

        user_prompt = user_prompt.format(**{
            "target_date": datas[i]["target_date"],  "market_situation": market_situation, "budget": budget, "max_percentage": (datas[i]["total_profit"] / budget * 100, 2), "max_profit": datas[i]["total_profit"]
        })

        goal, cost = inference(system_prompt, user_prompt, "gpt-4o", temperature=0.7)
        total_cost += cost
        goal = goal.split(":")[-1].strip()
        datas[i]["user_goal"] = goal
        holdings = [d["name"] for d in datas[i]["holdings"]]
        data = deepcopy(datas[i]["data"])
        for index in range(len(data)):
            if data[index]["name"] in holdings:
                tmp = [news for news in data[index]["news"] if news["sentiment"] == "positive" or news["sentiment"] == "neutral"]
            else:
                tmp = [news for news in data[index]["news"] if news["sentiment"] == "negative" or news["sentiment"] == "neutral"]
            data[index]["news"] = tmp
        datas[i]["data"] = data
        with open(f"./data/test_data.json", "w") as f:
            json.dump(datas[1:], f, indent = 4, ensure_ascii=False)
        print("Total cost: ", total_cost)