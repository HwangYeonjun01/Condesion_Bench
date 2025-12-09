import json
from copy import deepcopy

final = []
index = 0

with open("./data/condesion_test_prev.json", "r") as f:
    datas = json.load(f)

for data in datas:
    tmp_full = {
        "index": index,
        "context_type": "full",
        "target_date": data["target_date"],
        "market_situation": data["market_situation"],
        "data": []
    }
    index += 1
    tmp_num = {
        "index": index,
        "context_type": "num_only",
        "target_date": data["target_date"],
        "data": []
    }
    index += 1
    tmp_text = {
        "index": index,
        "context_type": "text_only",
        "target_date": data["target_date"],
        "market_situation": data["market_situation"],
        "data": []
    }
    index += 1
    num_key = ["name", "prev_price", "prev_vol", "total_asset", "total_equity", "total_liab", "total_expense", "total_revenue", "net_income", "open_price", "close_price"]
    for stock in data["data"]:
        tmp_full["data"].append(deepcopy(stock))
        tmp_num["data"].append({k: stock[k] for k in num_key})
        tmp_text["data"].append({
            "name": stock["name"],
            "open_price": stock["open_price"],
            "close_price": stock["close_price"],
            "news": stock["news"]
        })
    final.append(tmp_full)
    final.append(tmp_num)
    final.append(tmp_text)
    
with open("./data/condesion_test.json", "w") as f:
    json.dump(final, f, indent=4)
