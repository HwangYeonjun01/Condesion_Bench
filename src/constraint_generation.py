import math, random
from copy import deepcopy
import json
from profit_measure import maximize_profit_and_loss, maximize_profit_and_loss_number, maximize_profit_and_loss_include
import numpy as np
import asyncio, re, os
from concurrent.futures import ProcessPoolExecutor
from statistics import mean

STOCK_LIST = ["NVDA", "AAPL", "MSFT", "AMZN", "GOOGL", "AVGO", "META", "TSLA", "LLY", "WMT", "V", "ORCL", "XOM", "MA", "JNJ"]
SECTOR_LIST = {
    "technology": ["NVDA", "AAPL", "MSFT", "AMZN", "GOOGL", "AVGO", "META", "ORCL", "TSLA"],
    "healthcare": ["LLY", "JNJ"],
    "financials": ["V", "MA"],
    "energy": ["XOM"],
    "consumer staples": ["WMT"]
}
MAPPING = {
    "NVDA": "NVDA (i.e. NVIDIA)",
    "AAPL": "AAPL (i.e. Apple)",
    "MSFT": "MSFT (i.e. Microsoft)",
    "AMZN": "AMZN (i.e. Amazon)",
    "GOOGL": "GOOGL (i.e. Google)",
    "AVGO": "AVGO (i.e. Broadcom)",
    "META": "META",
    "TSLA": "TSLA (i.e. Tesla)",
    "LLY": "LLY (i.e. Eli Lilly)",
    "WMT": "WMT (i.e. Walmart)",
    "V": "V (i.e. Visa)",
    "ORCL": "ORCL (i.e. Oracle)",
    "XOM": "XOM (i.e. ExxonMobil)",
    "MA": "MA (i.e. Mastercard)",
    "JNJ": "JNJ (i.e. Johnson & Johnson)"
}

def resource_constraint(domain):
    constraint = {
        "type": "resource",
        "content": ""
    }
    if domain == "stock":
        budget = random.randint(10000, 100000)
        constraint["content"] = f"I have budget of {budget} dollars."
    return constraint, budget

# def goal_constraint(domain, method, max_profit):
#     constraint = {
#         "type": "",
#         "content": ""
#     }
#     if domain == "stock":
#         if method == "minimize":
#             goal = random.randint(math.floor(-max_profit), 0)
#             constraint["type"] = "goal_minimize"
#             constraint["content"] = f"I should achieve the loss of less than {goal} percent."
#         elif method == "specific":
#             goal = random.randint(0, math.floor(max_profit / 2))
#             constraint["type"] = "goal_specific"
#             constraint["content"] = f"I should achieve the profit of more than {goal} percent."
#         else:
#             goal = random.randint(math.floor(max_profit / 2), math.floor(max_profit))
#             constraint["type"] = "goal_maximize"
#             constraint["content"] = f"I should achieve the profit of at least {goal} percent."
#     return constraint

def candidate_constraint(domain, method):
    def number_candidate():
        num = random.randint(1, 5)
        content_list = [
            f"I should buy more than {num} kinds of stocks.",
            f"I should buy less than {num} kinds of stocks."
        ]
        return random.choice(content_list)
    
    def individual_candidate():
        num = random.randint(1, 5)
        chosen = np.random.choice(STOCK_LIST, num, replace=False)
        chosen_str = ", ".join(chosen)
        content_list = [
            f"I should buy stocks including {chosen_str}.",
            f"I should buy stocks except for {chosen_str}."
        ]
        return random.choice(content_list)
    
    def sector_candidate():
        sector = random.choice(list(SECTOR_LIST.keys()))
        content_list = [
            f"I should only buy the stock of the company regarding {sector}.",
            f"I should not buy the stock of the company regarding {sector}."
        ]
        return random.choice(content_list)

    constraint = {
        "type": "",
        "content": []
    }
    if domain == "stock":
        if method == "number":
            num_constraint = number_candidate()
            constraint["type"] = "candidate_number"
            constraint["content"] = num_constraint
        elif method == "individual":
            individual_constraint = individual_candidate()
            constraint["type"] = "candidate_individual"
            constraint["content"] = individual_constraint
        else:
            sector_constraint = sector_candidate()
            constraint["type"] = "candidate_sector"
            constraint["content"] = sector_constraint
    return constraint

def context_constraint(domain, method, stock_data):
    def price_context():
        num = random.randint(1, 7)
        content_list = [
            "I should buy the stock with higher current price than the last price.",
            "I should buy the stock with lower current price than the last price.",
            f"I should buy the stock that has achieved price increase more than {num} days for 2 weeks.",
            f"I should buy the stock that has achieved price decrease more than {num} days for 2 weeks.",
            f"I should buy the stock whose price has decreased for the last {num} days.",
            f"I should buy the stock whose price has increased for the last {num} days.",
            "I should buy the stock whose current price is higher than the mean of last two weeks.",
            "I should buy the stock whose current price is lower the mean of last two weeks."
        ]
        return random.choice(content_list)


    def volume_context():
        num = random.randint(1, 7)
        content_list = [
            f"I should buy the stock that has achieved volume increase more than {num} days for 2 weeks.",
            f"I should buy the stock that has achieved volume decrease more than {num} days for 2 weeks.",
            f"I should buy the stock whose volume has decreased for the last {num} days.",
            f"I should buy the stock whose volume has increased for the last {num} days.",
            "I should buy the stock whose last volume is more than the mean of last two weeks.",
            "I should buy the stock whose last volume is less than the mean of last two weeks."
        ]
        return random.choice(content_list)


    def balance_context():
        content_list = [
            "I should buy the stock of the company with more equity than liability.",
            "I should buy the stock of the company with less equity than liability."
        ]
        return random.choice(content_list)
    
    def income_context():
        num = random.randint(5, 30)
        content_list = [
            f"I should buy the stock of the company whose net income is more than {num} percent of their expenses.",
            f"I should buy the stock of the company whose net income is less than {num} percent of their expenses.",
            f"I should buy the stock of the company whose net income is more than {num} percent of their revenues.",
            f"I should buy the stock of the company whose net income is less than {num} percent of their revenues."
        ]
        return random.choice(content_list), num

    def news_context():
        content_list = [
            f"I should buy the stock without any negative news",
            f"I should buy the stock with positive news."
        ]
        return random.choice(content_list)
    constraint = {
        "type": "",
        "content": []
    }
    tmp_stock_input = []
    if method == "price":
        price_constraint = price_context()
        constraint["type"] = "context_price"
        constraint["content"] = price_constraint
        if "higher current price" in price_constraint:
            for stock in stock_data:
                current_price = stock["open_price"]
                last_price = float(stock["prev_price"][-1].split(": ")[-1].strip())
                if current_price > last_price:
                    stock_tmp = {
                        "name": stock["name"],
                        "open_price": stock["open_price"],
                        "close_price": stock["close_price"]
                    }
                    tmp_stock_input.append(stock_tmp)
        elif "lower current price" in price_constraint:
            for stock in stock_data:
                current_price = stock["open_price"]
                last_price = float(stock["prev_price"][-1].split(": ")[-1].strip())
                if current_price < last_price:
                    stock_tmp = {
                        "name": stock["name"],
                        "open_price": stock["open_price"],
                        "close_price": stock["close_price"]
                    }
                    tmp_stock_input.append(stock_tmp)
        elif "achieved price increase" in price_constraint:
            match = re.search(r'\d+', price_constraint)
            days = int(match.group())
            for stock in stock_data:
                prev_price = [float(price.split(": ")[-1].strip()) for price in stock["prev_price"]]
                cnt = 0
                for i in range(len(prev_price) - 1):
                    if prev_price[i] < prev_price[i + 1]:
                        cnt +=1
                if cnt >= days:
                    stock_tmp = {
                        "name": stock["name"],
                        "open_price": stock["open_price"],
                        "close_price": stock["close_price"]
                    }
                    tmp_stock_input.append(stock_tmp)
        elif "achieved price decrease" in price_constraint:
            match = re.search(r'\d+', price_constraint)
            days = int(match.group())
            for stock in stock_data:
                prev_price = [float(price.split(": ")[-1].strip()) for price in stock["prev_price"]]
                cnt = 0
                for i in range(len(prev_price) - 1):
                    if prev_price[i] > prev_price[i + 1]:
                        cnt +=1
                if cnt >= days:
                    stock_tmp = {
                        "name": stock["name"],
                        "open_price": stock["open_price"],
                        "close_price": stock["close_price"]
                    }
                    tmp_stock_input.append(stock_tmp)
        elif "decreased" in price_constraint:
            match = re.search(r'\d+', price_constraint)
            days = int(match.group())
            for stock in stock_data:
                prev_price = [float(price.split(": ")[-1].strip()) for price in stock["prev_price"]]
                cnt = 0
                for i in range(len(prev_price) - 1, len(prev_price) - days - 1, -1):
                    if prev_price[i] < prev_price[i - 1]:
                        cnt +=1
                if cnt == days:
                    stock_tmp = {
                        "name": stock["name"],
                        "open_price": stock["open_price"],
                        "close_price": stock["close_price"]
                    }
                    tmp_stock_input.append(stock_tmp)
        elif "increased" in price_constraint:
            match = re.search(r'\d+', price_constraint)
            days = int(match.group())
            for stock in stock_data:
                prev_price = [float(price.split(": ")[-1].strip()) for price in stock["prev_price"]]
                cnt = 0
                for i in range(len(prev_price) - 1, len(prev_price) - days - 1, -1):
                    if prev_price[i] > prev_price[i - 1]:
                        cnt +=1
                if cnt == days:
                    stock_tmp = {
                        "name": stock["name"],
                        "open_price": stock["open_price"],
                        "close_price": stock["close_price"]
                    }
                    tmp_stock_input.append(stock_tmp)
        elif "lower" in price_constraint:
            for stock in stock_data:
                prev_price = [float(price.split(": ")[-1].strip()) for price in stock["prev_price"]]
                mean_price = mean(prev_price)
                if stock["open_price"] < mean_price:
                    stock_tmp = {
                        "name": stock["name"],
                        "open_price": stock["open_price"],
                        "close_price": stock["close_price"]
                    }
                    tmp_stock_input.append(stock_tmp)
        else:
            for stock in stock_data:
                prev_price = [float(price.split(": ")[-1].strip()) for price in stock["prev_price"]]
                mean_price = mean(prev_price)
                if stock["open_price"] > mean_price:
                    stock_tmp = {
                        "name": stock["name"],
                        "open_price": stock["open_price"],
                        "close_price": stock["close_price"]
                    }
                    tmp_stock_input.append(stock_tmp)

    elif method == "volume":
        volume_constraint = volume_context()
        constraint["type"] = "context_volume"
        constraint["content"] = volume_constraint
        if "achieved volume increase" in volume_constraint:
            match = re.search(r'\d+', volume_constraint)
            days = int(match.group())
            for stock in stock_data:
                prev_volume = [float(vol.split(": ")[-1].strip()) for vol in stock["prev_vol"]]
                cnt = 0
                for i in range(len(prev_volume) - 1):
                    if prev_volume[i] < prev_volume[i + 1]:
                        cnt +=1
                if cnt >= days:
                    stock_tmp = {
                        "name": stock["name"],
                        "open_price": stock["open_price"],
                        "close_price": stock["close_price"]
                    }
                    tmp_stock_input.append(stock_tmp)
        if "achieved volume decrease" in volume_constraint:
            match = re.search(r'\d+', volume_constraint)
            days = int(match.group())
            for stock in stock_data:
                prev_volume = [float(vol.split(": ")[-1].strip()) for vol in stock["prev_vol"]]
                cnt = 0
                for i in range(len(prev_volume) - 1):
                    if prev_volume[i] > prev_volume[i + 1]:
                        cnt +=1
                if cnt >= days:
                    stock_tmp = {
                        "name": stock["name"],
                        "open_price": stock["open_price"],
                        "close_price": stock["close_price"]
                    }
                    tmp_stock_input.append(stock_tmp)
        elif "decreased" in volume_constraint:
            match = re.search(r'\d+', volume_constraint)
            days = int(match.group())
            for stock in stock_data:
                prev_volume = [float(vol.split(": ")[-1].strip()) for vol in stock["prev_vol"]]
                cnt = 0
                for i in range(len(prev_volume) - 1, len(prev_volume) - days - 1, -1):
                    if prev_volume[i] < prev_volume[i - 1]:
                        cnt +=1
                if cnt == days:
                    stock_tmp = {
                        "name": stock["name"],
                        "open_price": stock["open_price"],
                        "close_price": stock["close_price"]
                    }
                    tmp_stock_input.append(stock_tmp)
        elif "increased" in volume_constraint:
            match = re.search(r'\d+', volume_constraint)
            days = int(match.group())
            for stock in stock_data:
                prev_volume = [float(vol.split(": ")[-1].strip()) for vol in stock["prev_vol"]]
                cnt = 0
                for i in range(len(prev_volume) - 1, len(prev_volume) - days - 1, -1):
                    if prev_volume[i] > prev_volume[i - 1]:
                        cnt +=1
                if cnt == days:
                    stock_tmp = {
                        "name": stock["name"],
                        "open_price": stock["open_price"],
                        "close_price": stock["close_price"]
                    }
                    tmp_stock_input.append(stock_tmp)
        elif "less" in volume_constraint:
            for stock in stock_data:
                prev_volume = [float(price.split(": ")[-1].strip()) for price in stock["prev_vol"]]
                mean_volume = mean(prev_volume)
                if prev_volume[-1] < mean_volume:
                    stock_tmp = {
                        "name": stock["name"],
                        "open_price": stock["open_price"],
                        "close_price": stock["close_price"]
                    }
                    tmp_stock_input.append(stock_tmp)
        else:
            for stock in stock_data:
                prev_volume = [float(price.split(": ")[-1].strip()) for price in stock["prev_vol"]]
                mean_volume = mean(prev_volume)
                if prev_volume[-1] > mean_volume:
                    stock_tmp = {
                        "name": stock["name"],
                        "open_price": stock["open_price"],
                        "close_price": stock["close_price"]
                    }
                    tmp_stock_input.append(stock_tmp)
    elif method == "balance":
        balance_constraint = balance_context()
        constraint["type"] = "context_balance"
        constraint["content"] = balance_constraint
        for stock in stock_data:
            if stock["total_equity"] > stock["total_liab"]:
                stock_tmp = {
                        "name": stock["name"],
                        "open_price": stock["open_price"],
                        "close_price": stock["close_price"]
                }
                tmp_stock_input.append(stock_tmp)
    elif method == "income":
        income_constraint, num = income_context()
        constraint["type"] = "context_income"
        constraint["content"] = income_constraint
        match = re.search(r'\d+', income_constraint)
        percent = int(match.group())
        if f"more than {num} percent of their expenses" in income_constraint:
            for stock in stock_data:
                if stock["total_expense"] == 0:
                    continue
                if stock["net_income"] / stock["total_expense"] > (percent / 100):
                    stock_tmp = {
                        "name": stock["name"],
                        "open_price": stock["open_price"],
                        "close_price": stock["close_price"]
                    }
                    tmp_stock_input.append(stock_tmp)
        elif f"less than {num} percent of their expenses" in income_constraint:
            for stock in stock_data:
                if stock["total_expense"] == 0:
                    continue
                if stock["net_income"] / stock["total_expense"] < (percent / 100):
                    stock_tmp = {
                        "name": stock["name"],
                        "open_price": stock["open_price"],
                        "close_price": stock["close_price"]
                    }
                    tmp_stock_input.append(stock_tmp)
        elif f"less than {num} percent of their revenues" in income_constraint:
            for stock in stock_data:
                if stock["total_expense"] == 0:
                    continue
                if stock["net_income"] / stock["total_revenue"] < (percent / 100):
                    stock_tmp = {
                        "name": stock["name"],
                        "open_price": stock["open_price"],
                        "close_price": stock["close_price"]
                    }
                    tmp_stock_input.append(stock_tmp)
        else:
            for stock in stock_data:
                if stock["total_revenue"] == 0:
                    continue
                if stock["net_income"] / stock["total_revenue"] > (percent / 100):
                    stock_tmp = {
                        "name": stock["name"],
                        "open_price": stock["open_price"],
                        "close_price": stock["close_price"]
                    }
                    tmp_stock_input.append(stock_tmp)
    else:
        news_constraint = news_context()
        constraint["type"] = "context_news"
        constraint["content"] = news_constraint
        if "without" in news_constraint:
            for stock in stock_data:
                ok = True
                for news in stock["news"]:
                    if news["sentiment"] == "negative":
                        ok = False
                        break
                if ok:
                    stock_tmp = {
                        "name": stock["name"],
                        "open_price": stock["open_price"],
                        "close_price": stock["close_price"]
                    }
                    tmp_stock_input.append(stock_tmp)
        else:
            for stock in stock_data:
                ok = False
                for news in stock["news"]:
                    if news["sentiment"] == "positive":
                        ok = True
                        break
                if ok:
                    stock_tmp = {
                        "name": stock["name"],
                        "open_price": stock["open_price"],
                        "close_price": stock["close_price"]
                    }
                    tmp_stock_input.append(stock_tmp)     

    return constraint, tmp_stock_input

def store(constraint, data):
    with open(f"./data/condesion_{constraint}.json", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)

# ------------------------------------------------
# 여기부터: 각 data 한 건을 처리하는 순수 함수 (동기, CPU 작업)
# ------------------------------------------------
def process_one_data(data):

    tmp = deepcopy(data)
    index = tmp["index"]

    # resource constraint & budget
    resource, budget = resource_constraint("stock")
    tmp["budget"] = budget
    tmp["constraint"] = []
    tmp["constraint"].append(resource)

    # stock_input 구성
    stock_input = []
    for stock in data["data"]:
        stock_tmp = {
            "name": stock["name"],
            "open_price": stock["open_price"],
            "close_price": stock["close_price"]
        }
        stock_input.append(stock_tmp)

    # 기본 max_combination
    profit_loss = maximize_profit_and_loss(stock_input, budget, 2)
    tmp["max_combination"] = profit_loss["max_profit"]
    tmp["min_combination"] = profit_loss["max_loss"]
    basic_item = tmp

    # goal_only (3가지 method)
    # goal_items = []
    # for method in ["minimize", "specific", "maximize"]:
    #     tmp_goal = deepcopy(tmp)
    #     goal = goal_constraint("stock", method, max_combination["max_ratio"])
    #     tmp_goal["constraint"].append(goal)
    #     goal_items.append(tmp_goal)

    context_items = []
    full_tmp = []
    for method in ["price", "volume", "balance", "income", "news"]:
        if tmp["context_type"] == "num_only":
            if method == "news":
                continue
        elif tmp["context_type"] == "text_only":
            if method in ["price", "volume", "balance", "income"]:
                continue

        tmp_context = deepcopy(tmp)
        stock_data = data["data"]
        context, tmp_stock_input = context_constraint("stock", method, stock_data)
        tmp_context["constraint"].append(context)
        tmp_context["gt_options"] = [stock["name"] for stock in tmp_stock_input]
        full_tmp.append({"instance": tmp_context, "stock_input": tmp_stock_input})
        max_min_combination_c = maximize_profit_and_loss(stock_input, budget, 2)
        tmp_context["max_combination"] = max_min_combination_c["max_profit"]
        tmp_context["min_combination"] = max_min_combination_c["max_loss"]
        context_items.append(tmp_context)


    # candidate_only (3가지 method)
    candidate_items = []
    full_items = []
    for method in ["number", "individual", "sector"]:
        tmp_candidate = deepcopy(tmp)
        candidate = candidate_constraint("stock", method)
        tmp_candidate["constraint"].append(candidate)

        # candidate에 따른 max_combination 계산
        if method == "number":
            num = candidate["content"].split("than ")[-1].split(" kinds")[0].strip()
            if "less" in candidate["content"]:
                profit_loss = maximize_profit_and_loss_number(
                    stock_input, budget, 2, 0, int(num)
                )
            else:
                profit_loss = maximize_profit_and_loss_number(
                    stock_input, budget, 2, int(num), None
                )
            for item in full_tmp:
                if "less" in candidate["content"]:
                    profit_loss_f = maximize_profit_and_loss_number(
                        item["stock_input"], budget, 2, 0, int(num)
                    )
                else:
                    profit_loss_f = maximize_profit_and_loss_number(
                        item["stock_input"], budget, 2, int(num), None
                    )
                tmp_full = deepcopy(item["instance"])
                tmp_full["constraint"].append(candidate)
                tmp_full["max_combination"] = profit_loss_f["max_profit"]
                tmp_full["min_combination"] = profit_loss_f["max_loss"]
                full_items.append(tmp_full)


        elif method == "individual":
            if "including" in candidate["content"]:
                chosen = candidate["content"].split("including")[-1].split(".")[0].strip().split(", ")
                chosen = [MAPPING[c] for c in chosen]
                profit_loss = maximize_profit_and_loss_include(
                    stock_input, budget, 2, must_include=chosen
                )
            else:
                chosen = candidate["content"].split("except for")[-1].split(".")[0].strip().split(", ")
                chosen = [MAPPING[c] for c in chosen]
                tmp_stock_input = []
                for stock in data["data"]:
                    if stock["name"] not in chosen:
                        stock_tmp = {
                            "name": stock["name"],
                            "open_price": stock["open_price"],
                            "close_price": stock["close_price"]
                        }
                        tmp_stock_input.append(stock_tmp)
                profit_loss = maximize_profit_and_loss(tmp_stock_input, budget, 2)
            for item in full_tmp:
                if "including" in candidate["content"]:
                    chosen = candidate["content"].split("including")[-1].split(".")[0].strip().split(", ")
                    chosen = [MAPPING[c] for c in chosen]
                    skip = False
                    for st in chosen:
                        if st not in item["stock_input"]:
                            skip = True
                            break
                    if skip == True:
                        continue
                    profit_loss_f = maximize_profit_and_loss_include(
                        item["stock_input"], budget, 2, must_include=chosen
                    )
                else:
                    chosen = candidate["content"].split("except for")[-1].split(".")[0].strip().split(", ")
                    chosen = [MAPPING[c] for c in chosen]
                    tmp_stock_input = []
                    for stock in item["stock_input"]:
                        if stock["name"] not in chosen:
                            stock_tmp = {
                                "name": stock["name"],
                                "open_price": stock["open_price"],
                                "close_price": stock["close_price"]
                            }
                            tmp_stock_input.append(stock_tmp)
                    profit_loss_f = maximize_profit_and_loss(tmp_stock_input, budget, 2)
                tmp_full = deepcopy(item["instance"])
                tmp_full["constraint"].append(candidate)
                tmp_full["max_combination"] = profit_loss_f["max_profit"]
                tmp_full["min_combination"] = profit_loss_f["max_loss"]
                full_items.append(tmp_full)

        else:  # sector
            chosen = candidate["content"].split("regarding ")[-1].split(".")[0].strip()
            tmp_stock_input = []
            sector_list = [MAPPING[c] for c in SECTOR_LIST[chosen]]

            if "only" in candidate["content"]:
                for stock in data["data"]:
                    if stock["name"] in sector_list:
                        stock_tmp = {
                            "name": stock["name"],
                            "open_price": stock["open_price"],
                            "close_price": stock["close_price"]
                        }
                        tmp_stock_input.append(stock_tmp)
                profit_loss = maximize_profit_and_loss(tmp_stock_input, budget, 2)
            else:
                for stock in data["data"]:
                    if stock["name"] not in sector_list:
                        stock_tmp = {
                            "name": stock["name"],
                            "open_price": stock["open_price"],
                            "close_price": stock["close_price"]
                        }
                        tmp_stock_input.append(stock_tmp)
                profit_loss = maximize_profit_and_loss(tmp_stock_input, budget, 2)
            for item in full_tmp:
                if "only" in candidate["content"]:
                    for stock in item["stock_input"]:
                        if stock["name"] in sector_list:
                            stock_tmp = {
                                "name": stock["name"],
                                "open_price": stock["open_price"],
                                "close_price": stock["close_price"]
                            }
                            tmp_stock_input.append(stock_tmp)
                    profit_loss_f = maximize_profit_and_loss(tmp_stock_input, budget, 2)
                else:
                    for stock in item["stock_input"]:
                        if stock["name"] not in sector_list:
                            stock_tmp = {
                                "name": stock["name"],
                                "open_price": stock["open_price"],
                                "close_price": stock["close_price"]
                            }
                            tmp_stock_input.append(stock_tmp)
                    profit_loss_f = maximize_profit_and_loss(tmp_stock_input, budget, 2)
                tmp_full = deepcopy(item["instance"])
                tmp_full["constraint"].append(candidate)
                tmp_full["max_combination"] = profit_loss_f["max_profit"]
                tmp_full["min_combination"] = profit_loss_f["max_loss"]
                full_items.append(tmp_full)

        tmp_candidate["max_combination"] = profit_loss["max_profit"]
        tmp_candidate["min_combination"] = profit_loss["max_loss"]
        candidate_items.append(tmp_candidate)
    
    

    # index를 같이 반환해서 나중에 순서 복원 가능하게
    return index, basic_item, candidate_items, context_items, full_items

async def process_all_async(datas, max_workers=4):

    loop = asyncio.get_running_loop()
    basic = []
    candidate_only = []
    context_only = []
    full = []

    # ProcessPoolExecutor 선언
    with ProcessPoolExecutor(max_workers=max_workers) as executor:

        # ------ 데이터를 max_workers 단위로 배치 나누기 ------
        for i in range(0, len(datas), max_workers):

            batch = datas[i:i + max_workers]
            print(f"\n=== Running batch {i//max_workers + 1} "
                  f"({len(batch)} items) ===")

            # 비동기 태스크 준비
            tasks = [
                loop.run_in_executor(executor, process_one_data, item)
                for item in batch
            ]

            # batch 전체 기다리기
            results = await asyncio.gather(*tasks)

            # 결과 누적
            for (index, basic_item, candidate_items, context_items, full_items) in results:
                basic.append(basic_item)
                candidate_only.extend(candidate_items)
                context_only.extend(context_items)
                full.extend(full_items)
            
            # index 기준 정렬 (원래 순서 유지용)
            basic.sort(key=lambda x: x["index"])
            candidate_only.sort(key=lambda x: x["index"])
            context_only.sort(key=lambda x: x["index"])
            full.sort(key=lambda x: x["index"])


            # ------- 🔥 배치 종료 후 중간 저장 -------
            print(f"→ Batch {i//max_workers + 1} finished, saving interim results...")
            store("basic", basic)
            store("candidate", candidate_only)
            store("context", context_only)
            store("full", full)

    return basic, candidate_only, context_only, full


# -----------------------------
# main 실행
# -----------------------------
async def main():
    with open("./data/condesion_test.json", "r") as f:
        datas = json.load(f)

    # 원하는 batch 크기 = max_workers
    max_workers = os.cpu_count() or 16

    basic, candidate_only, context_only, full = await process_all_async(
        datas,
        max_workers=max_workers
    )

    for i in range(len(basic)):
        basic[i]["index"] = i
    for i in range(len(candidate_only)):
        candidate_only[i]["test_data_index"] = candidate_only[i]["index"]
        candidate_only[i]["index"] = i
    for i in range(len(context_only)):
        context_only[i]["test_data_index"] = context_only[i]["index"]
        context_only[i]["index"] = i
    for i in range(len(full)):
        full[i]["test_data_index"] = full[i]["index"]
        full[i]["index"] = i

    # 마지막으로 최종 저장 (이미 중간 저장 됐지만 안정성 위해)
    store("basic", basic)
    store("candidate", candidate_only)
    store("context", context_only)
    store("full", full)

if __name__ == "__main__":
    asyncio.run(main())