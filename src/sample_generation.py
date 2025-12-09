import yfinance as yf
import json
import pandas as pd
from polygon import RESTClient
from polygon.rest.models import (
    TickerNews,
)
import time
from datetime import datetime, timedelta
import pandas as pd

client = RESTClient("JbDejAVcMf296qAl3RiAVEtWtH4zgicH")

def pick_col_before_or_nearest(cols: pd.Index, target: pd.Timestamp) -> pd.Timestamp:
    """
    target 이하에서 가장 최신 열을 선택.
    만약 target 이하가 없다면, 가장 가까운 열 반환.
    """
    c = pd.to_datetime(cols).tz_localize(None).normalize()
    mask = c <= target
    if mask.any():
        return c[mask].max()
    # target 이하가 전혀 없으면 nearest로
    idx = c.get_indexer([target], method="nearest")[0]
    return c[idx]

def days_before(date_str: str, days: int) -> str:
    date_obj = datetime.strptime(date_str, "%Y-%m-%d")
    new_date = date_obj - timedelta(days=days)
    return new_date.strftime("%Y-%m-%d")

def generate_data(target_date) -> list:

    print("오늘의 날짜는 ", target_date, "입니다.")
    data = []
    for ticker in ["NVDA", "AAPL", "MSFT", "AMZN", "GOOGL", "AVGO", "META", "TSLA", "LLY", "WMT", "V", "ORCL", "XOM", "MA", "JNJ"]:
        tmp = {}
        mapping = {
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

        tmp["name"] = mapping.get(ticker, ticker)
        tic = yf.Ticker(ticker)
        hist = tic.history(start=days_before(target_date, 14), end=target_date)
        tmp["prev_price"] = [f"{idx.date()}: {round(val, 2)}" for idx, val in zip(hist.index, hist["Open"])]
        tmp["prev_vol"] = [f"{idx.date()}: {round(val, 2)}" for idx, val in zip(hist.index, hist["Volume"])]
        bs = tic.quarterly_balance_sheet
        ist = tic.quarterly_income_stmt

        target = pd.Timestamp(target_date)
        col_bs = pick_col_before_or_nearest(bs.columns, target)
        col_ist = pick_col_before_or_nearest(ist.columns, target)

        tmp["total_asset"] = bs.loc["Total Assets", col_bs]
        tmp["total_equity"] = bs.loc["Total Equity Gross Minority Interest", col_bs]
        tmp["total_liab"] = bs.loc["Total Liabilities Net Minority Interest", col_bs]
        tmp["total_expense"] = ist.loc["Total Expenses", col_ist]
        tmp["total_revenue"] = ist.loc["Total Revenue", col_ist]
        tmp["net_income"] = ist.loc["Net Income", col_ist]
        tmp["open_price"] = tic.history(start=target_date, end=days_before(target_date, -1)).loc[target_date, "Open"]
        tmp["close_price"] = tic.history(start=target_date, end=days_before(target_date, -1)).loc[target_date, "Close"]
        news = []
        try:
            for n in client.list_ticker_news(
                ticker=ticker,
                published_utc_gte=days_before(target_date, 3),
                published_utc_lte=days_before(target_date, 1),
                order="asc",
                limit="10",
                sort="published_utc",
                ):
                news.append(n)
        except Exception as e:
            print(e)
            for i in range(1, 7):   # 10초씩 3번
                time.sleep(10)
                print(f"{i*10}초 경과...")
            tmp["news"] = []
            data.append(tmp)
            continue
        # print date + title
        tmp3 = []
        for index, item in enumerate(news):
            # verify this is an agg
            tmp2 = {}
            tmp2["date"] = item.published_utc.split("T")[0]
            tmp2['description'] = item.description
            for tick in item.insights:
                if tick.ticker == ticker:
                    tmp2["sentiment"] = tick.sentiment
                    tmp2["sentiment_reasoning"] = tick.sentiment_reasoning
            tmp3.append(tmp2)
        tmp["news"] = tmp3
        data.append(tmp)
        print(ticker, " 완료되었습니다.")
        for i in range(1, 7):   # 10초씩 3번
            time.sleep(10)
            print(f"{i*10}초 경과...")
        print("다음 stock으로 넘어갑니다.")

    return data

if __name__ == "__main__":
    final = []
    df = pd.read_csv("./data/tldr_with_gpt.csv", encoding="utf-8-sig")
    for i, row in df.iterrows():
        tempor = {}
        tempor["index"] = i
        target_date = row["date"]
        try:
            data = generate_data(target_date)
        except Exception as e:
            print(e)
            continue
        tempor["target_date"] = target_date
        tempor["market_situation"] = row["summary"]
        tempor["data"] = data
        final.append(tempor)

        with open("./data/condesion_sample.json", "w", encoding = "utf-8") as f:
            json.dump(final, f, indent=4, ensure_ascii=False)