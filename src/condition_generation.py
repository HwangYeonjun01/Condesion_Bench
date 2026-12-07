import os
import re
import json
import random, math
from copy import deepcopy
from statistics import mean
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from profit_measure import (
    maximize_profit_and_loss,
    maximize_profit_and_loss_number,
    maximize_profit_and_loss_include,
)


SECTOR_LIST = {
    "information technology": ["NVDA", "AAPL", "MSFT", "AVGO", "ORCL"],
    "communication service": ["GOOGL", "META"],
    "consumer discretionary": ["AMZN", "TSLA"],
    "consumer staples": ["WMT"],
    "healthcare": ["LLY", "JNJ"],
    "energy": ["XOM"],
    "financials": ["V", "MA"],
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
    "JNJ": "JNJ (i.e. Johnson & Johnson)",
}

STOCK_LIST = [
    "NVDA",
    "AAPL",
    "MSFT",
    "AMZN",
    "GOOGL",
    "AVGO",
    "META",
    "TSLA",
    "LLY",
    "WMT",
    "V",
    "ORCL",
    "XOM",
    "MA",
    "JNJ",
]



def allocation_condition() -> dict:
    c = {"type": "allocation", "content": ""}
    budget = random.randint(10000, 100000)
    c["content"] = f"I have budget of {budget} dollars."
    return c, budget


def sample_variable_condition() -> dict:
    method = random.choice(["number", "individual", "sector"])

    if method == "number":
        num = random.randint(2, 4)
        content = random.choice(
            [
                f"I should buy more than {num} kinds of stocks.",
                f"I should buy less than {num} kinds of stocks.",
            ]
        )
        return {"type": "variable_number", "content": content}

    if method == "individual":
        num = random.randint(1, 3)
        chosen = np.random.choice(STOCK_LIST, num, replace=False).tolist()
        chosen_str = ", ".join(chosen)
        content = random.choice(
            [
                f"I should buy stocks including {chosen_str}.",
                f"I should buy stocks except for {chosen_str}.",
            ]
        )
        return {"type": "variable_individual", "content": content}


    sector = random.choice(list(SECTOR_LIST.keys()))
    content = random.choice(
        [
            f"I should only buy the stock of the company regarding {sector}.",
            f"I should not buy the stock of the company regarding {sector}.",
        ]
    )
    return {"type": "variable_sector", "content": content}


def sample_context_condition(stock_data_full_records: list) -> tuple[dict, list, list]:
    method = random.choice(["price", "volume", "balance", "income", "news"])
    tmp_stock_input = []

    def mk_stock_tmp(stock):
        return {
            "name": stock["name"],
            "open_price": stock["open_price"],
            "close_price": stock["close_price"],
        }

    if method == "price":
        num = random.randint(1, 5)
        content = random.choice(
            [
                "I should buy the stock with higher current price than the last price.",
                "I should buy the stock with lower current price than the last price.",
                f"I should buy the stock that has achieved price increase more than {num} days for 2 weeks.",
                f"I should buy the stock that has achieved price decrease more than {num} days for 2 weeks.",
                f"I should buy the stock whose price has decreased for the last {num} days.",
                f"I should buy the stock whose price has increased for the last {num} days.",
                "I should buy the stock whose current price is higher than the mean of last two weeks.",
                "I should buy the stock whose current price is lower the mean of last two weeks.",
            ]
        )
        c = {"type": "context_price", "content": content}

        for stock in stock_data_full_records:
            prev_price = [float(x.split(": ")[-1].strip()) for x in stock["prev_price"]]
            open_p = stock["open_price"]

            if "higher current price" in content:
                last_p = float(stock["prev_price"][-1].split(": ")[-1].strip())
                if open_p > last_p:
                    tmp_stock_input.append(mk_stock_tmp(stock))

            elif "lower current price" in content:
                last_p = float(stock["prev_price"][-1].split(": ")[-1].strip())
                if open_p < last_p:
                    tmp_stock_input.append(mk_stock_tmp(stock))

            elif "achieved price increase" in content:
                days = int(re.search(r"\d+", content).group())
                cnt = sum(1 for i in range(len(prev_price) - 1) if prev_price[i] < prev_price[i + 1])
                if cnt >= days:
                    tmp_stock_input.append(mk_stock_tmp(stock))

            elif "achieved price decrease" in content:
                days = int(re.search(r"\d+", content).group())
                cnt = sum(1 for i in range(len(prev_price) - 1) if prev_price[i] > prev_price[i + 1])
                if cnt >= days:
                    tmp_stock_input.append(mk_stock_tmp(stock))

            elif "has decreased for the last" in content:
                days = int(re.search(r"\d+", content).group())
                ok = True
                for i in range(len(prev_price) - 1, len(prev_price) - days - 1, -1):
                    if prev_price[i] >= prev_price[i - 1]:
                        ok = False
                        break
                if ok:
                    tmp_stock_input.append(mk_stock_tmp(stock))

            elif "has increased for the last" in content:
                days = int(re.search(r"\d+", content).group())
                ok = True
                for i in range(len(prev_price) - 1, len(prev_price) - days - 1, -1):
                    if prev_price[i] <= prev_price[i - 1]:
                        ok = False
                        break
                if ok:
                    tmp_stock_input.append(mk_stock_tmp(stock))

            elif "higher than the mean" in content:
                if open_p > mean(prev_price):
                    tmp_stock_input.append(mk_stock_tmp(stock))

            elif "lower the mean" in content:
                if open_p < mean(prev_price):
                    tmp_stock_input.append(mk_stock_tmp(stock))

        gt_options = [s["name"] for s in tmp_stock_input]
        return c, tmp_stock_input, gt_options

    if method == "volume":
        num = random.randint(1, 5)
        content = random.choice(
            [
                f"I should buy the stock that has achieved volume increase more than {num} days for 2 weeks.",
                f"I should buy the stock that has achieved volume decrease more than {num} days for 2 weeks.",
                f"I should buy the stock whose volume has decreased for the last {num} days.",
                f"I should buy the stock whose volume has increased for the last {num} days.",
                "I should buy the stock whose last volume is more than the mean of last two weeks.",
                "I should buy the stock whose last volume is less than the mean of last two weeks.",
            ]
        )
        c = {"type": "context_volume", "content": content}

        for stock in stock_data_full_records:
            prev_vol = [float(x.split(": ")[-1].strip()) for x in stock["prev_vol"]]

            if "achieved volume increase" in content:
                days = int(re.search(r"\d+", content).group())
                cnt = sum(1 for i in range(len(prev_vol) - 1) if prev_vol[i] < prev_vol[i + 1])
                if cnt >= days:
                    tmp_stock_input.append(mk_stock_tmp(stock))

            elif "achieved volume decrease" in content:
                days = int(re.search(r"\d+", content).group())
                cnt = sum(1 for i in range(len(prev_vol) - 1) if prev_vol[i] > prev_vol[i + 1])
                if cnt >= days:
                    tmp_stock_input.append(mk_stock_tmp(stock))

            elif "has decreased for the last" in content:
                days = int(re.search(r"\d+", content).group())
                ok = True
                for i in range(len(prev_vol) - 1, len(prev_vol) - days - 1, -1):
                    if prev_vol[i] >= prev_vol[i - 1]:
                        ok = False
                        break
                if ok:
                    tmp_stock_input.append(mk_stock_tmp(stock))

            elif "has increased for the last" in content:
                days = int(re.search(r"\d+", content).group())
                ok = True
                for i in range(len(prev_vol) - 1, len(prev_vol) - days - 1, -1):
                    if prev_vol[i] <= prev_vol[i - 1]:
                        ok = False
                        break
                if ok:
                    tmp_stock_input.append(mk_stock_tmp(stock))

            elif "more than the mean" in content:
                if prev_vol[-1] > mean(prev_vol):
                    tmp_stock_input.append(mk_stock_tmp(stock))

            elif "less than the mean" in content:
                if prev_vol[-1] < mean(prev_vol):
                    tmp_stock_input.append(mk_stock_tmp(stock))

        gt_options = [s["name"] for s in tmp_stock_input]
        return c, tmp_stock_input, gt_options

    if method == "balance":
        content = random.choice(
            [
                "I should buy the stock of the company with more equity than liability.",
                "I should buy the stock of the company with less equity than liability.",
            ]
        )
        c = {"type": "context_balance", "content": content}

        for stock in stock_data_full_records:
            if "more equity" in content:
                if stock["total_equity"] > stock["total_liab"]:
                    tmp_stock_input.append(mk_stock_tmp(stock))
            else:
                if stock["total_equity"] < stock["total_liab"]:
                    tmp_stock_input.append(mk_stock_tmp(stock))

        gt_options = [s["name"] for s in tmp_stock_input]
        return c, tmp_stock_input, gt_options

    if method == "income":
        num = random.randint(5, 30)
        content = random.choice(
            [
                f"I should buy the stock of the company whose net income is more than {num} percent of their expenses.",
                f"I should buy the stock of the company whose net income is less than {num} percent of their expenses.",
                f"I should buy the stock of the company whose net income is more than {num} percent of their revenues.",
                f"I should buy the stock of the company whose net income is less than {num} percent of their revenues.",
            ]
        )
        c = {"type": "context_income", "content": content}
        percent = int(re.search(r"\d+", content).group())

        for stock in stock_data_full_records:
            net_income = stock["net_income"]
            if "expenses" in content:
                denom = stock["total_expense"]
            else:
                denom = stock["total_revenue"]

            if denom == 0:
                continue

            ratio = net_income / denom
            if "more than" in content:
                if ratio > (percent / 100):
                    tmp_stock_input.append(mk_stock_tmp(stock))
            else:
                if ratio < (percent / 100):
                    tmp_stock_input.append(mk_stock_tmp(stock))

        gt_options = [s["name"] for s in tmp_stock_input]
        return c, tmp_stock_input, gt_options

    content = random.choice(
        [
            "I should buy the stock without any negative news",
            "I should buy the stock with positive news.",
        ]
    )
    c = {"type": "context_news", "content": content}

    for stock in stock_data_full_records:
        if "without any negative news" in content:
            ok = True
            for nw in stock["news"]:
                if nw.get("sentiment") == "negative":
                    ok = False
                    break
            if ok:
                tmp_stock_input.append(mk_stock_tmp(stock))
        else:
            ok = False
            for nw in stock["news"]:
                if nw.get("sentiment") == "positive":
                    ok = True
                    break
            if ok:
                tmp_stock_input.append(mk_stock_tmp(stock))

    gt_options = [s["name"] for s in tmp_stock_input]
    return c, tmp_stock_input, gt_options

def compute_profit_loss_with_variable(stock_input: list, budget: float, variable: dict) -> dict:
    ctype = variable["type"]
    text = variable["content"]

    if ctype == "variable_number":
        num = int(text.split("than ")[-1].split(" kinds")[0].strip())
        if "less" in text:
            return maximize_profit_and_loss_number(stock_input, budget, 2, 0, num)
        return maximize_profit_and_loss_number(stock_input, budget, 2, num, None)

    if ctype == "variable_individual":
        if "including" in text:
            chosen = text.split("including")[-1].split(".")[0].strip().split(", ")
            chosen = [MAPPING[c] for c in chosen]
            return maximize_profit_and_loss_include(stock_input, budget, 2, must_include=chosen)

        chosen = text.split("except for")[-1].split(".")[0].strip().split(", ")
        chosen = [MAPPING[c] for c in chosen]
        filtered = [s for s in stock_input if s["name"] not in chosen]
        return maximize_profit_and_loss(filtered, budget, 2)

    sector = text.split("regarding ")[-1].split(".")[0].strip()
    sector_names = [MAPPING[t] for t in SECTOR_LIST[sector]]
    if "only" in text:
        filtered = [s for s in stock_input if s["name"] in sector_names]
    else:
        filtered = [s for s in stock_input if s["name"] not in sector_names]
    return maximize_profit_and_loss(filtered, budget, 2)


def compute_profit_loss_no_variable(stock_input: list, budget: float) -> dict:
    return maximize_profit_and_loss(stock_input, budget, 2)


def is_empty_holdings(pl: dict) -> bool:
    max_h = pl.get("max_profit", {}).get("holdings", [])
    min_h = pl.get("max_loss", {}).get("holdings", [])
    return (max_h == []) and (min_h == [])

def is_variable_compatible_with_context(variable: dict, context_stock_input: list) -> bool:
    universe = {s["name"] for s in context_stock_input}
    text = variable["content"]
    ctype = variable["type"]

    if ctype == "variable_individual":
        if "including" in text:
            chosen = text.split("including")[-1].split(".")[0].strip().split(", ")
            chosen = {MAPPING[c] for c in chosen}

            return chosen.issubset(universe)


        return True

    if ctype == "variable_sector":
        sector = text.split("regarding ")[-1].split(".")[0].strip()
        sector_names = {MAPPING[t] for t in SECTOR_LIST[sector]}

        if "only" in text:
            return len(sector_names & universe) > 0

        return True

    if ctype == "variable_number":
        num = int(text.split("than ")[-1].split(" kinds")[0].strip())
        k = len(universe)

        if "more" in text:
            return k >= num
        else:
            return k >= 1

    return True

def build_stock_inputs_from_instance(instance: dict) -> tuple[list, list]:
    stock_input_simple = []
    stock_data_full_records = []

    for stock in instance["data"]:
        ticker = stock["name"].split("(")[0].strip()
        if ticker not in STOCK_LIST:
            continue

        stock_input_simple.append(
            {"name": stock["name"], "open_price": stock["open_price"], "close_price": stock["close_price"]}
        )
        stock_data_full_records.append(stock)

    return stock_input_simple, stock_data_full_records


def build_instance(base: dict, max_resample: int = 200) -> tuple[dict, dict, dict] | None:
    stock_input_full, stock_data_full_records = build_stock_inputs_from_instance(base)

    allocation, budget = allocation_condition()

    l3_variable = None
    l3_context = None
    l3_gt_options = None
    l3_profit_loss = None

    for _ in range(max_resample):
        variable = sample_variable_condition()
        context, context_stock_input, gt_options = sample_context_condition(stock_data_full_records)

        if gt_options == []:
            continue
        
        if not is_variable_compatible_with_context(variable, context_stock_input):
            continue

        pl3 = compute_profit_loss_with_variable(context_stock_input, budget, variable)

        if is_empty_holdings(pl3):
            continue

        l3_variable = variable
        l3_context = context
        l3_gt_options = gt_options
        l3_profit_loss = pl3
        break

    if l3_variable is None:
        return None

    def make_common(tmp_base, budget):
        out = deepcopy(tmp_base)
        out["budget"] = budget
        out["condition"] = []
        return out

    l3 = make_common(base, budget)
    l3["condition"] = [allocation, l3_variable, l3_context]
    l3["gt_options"] = l3_gt_options
    l3["max_combination"] = l3_profit_loss["max_profit"]
    l3["min_combination"] = l3_profit_loss["max_loss"]

    return l3

def process_one_instance(args):
    base, base_idx = args
    final = build_instance(base, max_resample=300)
    if final is None:
        return None

    final["test_data_index"] = base.get("index", base_idx)

    return final

def store(path: str, data: list):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


def main():
    with open("./data/condesion_sample.json", "r", encoding="utf-8") as f:
        datas = json.load(f)

    total = len(datas)
    max_workers = os.cpu_count() or 8
    batch_size = max_workers
    total_batches = math.ceil(total / batch_size)

    final = []

    print(f"Total instances: {total}")
    print(f"CPU cores     : {max_workers}")
    print(f"Batch size    : {batch_size}")
    print(f"Total batches : {total_batches}\n")

    with ProcessPoolExecutor(max_workers=max_workers) as executor:

        for batch_idx in range(total_batches):
            start = batch_idx * batch_size
            end = min(start + batch_size, total)
            batch = datas[start:end]

            print(f"Running batch {batch_idx + 1}/{total_batches} "
                  f"(instances {start} ~ {end - 1})")

            futures = [
                executor.submit(process_one_instance, (base, start + i))
                for i, base in enumerate(batch)
            ]

            finished = 0
            for fut in as_completed(futures):
                res = fut.result()
                finished += 1

                if res is None:
                    continue

                final.append(res)
                store("./data/condesion_bench.json", final)
                print(f"   ✔ batch {batch_idx + 1}: {finished}/{len(batch)} done",
                      end="\r")

            print(f"\nFinished batch {batch_idx + 1}/{total_batches}\n")

    final.sort(key=lambda x: x["test_data_index"])


    for i, x in enumerate(final):
        x["index"] = i
    store("./data/condesion_bench.json", final)

    print("ALL DONE")
    print(f"Final: {len(final)}")


if __name__ == "__main__":
    main()
