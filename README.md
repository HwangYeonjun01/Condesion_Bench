# CONDESION-BENCH

**Conditional Decision-Making of Large Language Models in Compositional Action Space**

CONDESION-BENCH evaluates whether language models can build a stock portfolio that satisfies explicit conditions while maximizing intraday profit. Each action specifies which of 15 stocks to buy and how many shares to buy at market open. Evaluation uses realized closing prices and compares the action with the best and worst feasible portfolios computed by a knapsack solver.

The paper reports 251 trading-day instances from October 1, 2024 through September 30, 2025. This repository contains the paper, source code, and prompt templates. Market data, generated prompts, and experiment outputs are kept locally. [arXiv](https://arxiv.org/abs/2604.09029) · [Paper PDF](2604.09029v1.pdf)

Email [hbhhyj1005@gmail.com](mailto:hbhhyj1005@gmail.com) for the original dataset and prompts.

## Setup

Run the commands below from the repository root using Python 3.12 or later.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Set `OPENAI_API_KEY` for GPT-4o market summaries and direct OpenAI inference. Set `MASSIVE_API_KEY` for ticker news from Massive (formerly Polygon.io). Set `OPENROUTER_API_KEY` to run provider-prefixed models through OpenRouter. Prompt generation and evaluation of saved predictions run locally without API keys.

For inference, you can also copy `conf.d/config.example.yaml` to `conf.d/config.yaml` and set the corresponding key in that local file.

## Generate the benchmark

If you already have the benchmark JSON, place it at `data/condesion_bench.json` and continue to [Run an experiment](#run-an-experiment). If you have the source snapshot at `data/condesion_sample.json`, run `python src/condition_generation.py` to sample conditions and compute the oracle portfolios. The generator writes `data/condesion_bench.json`.

To collect inputs again, run the wrapper with the desired inclusive dates and Zacks archive page range.

```bash
bash scripts/test_generation.sh 2024-10-01 2025-09-30 1 11
```

Treat `1 11` as a starting archive page range. Adjust the pages if the archive has shifted, and check date coverage in `data/stock_market_news.csv` before running the later stages.

| Stage | Script | Output in `data/` |
| --- | --- | --- |
| Find Zacks market-news articles | `src/zacklink.py` | `stock_market_news.csv` |
| Collect article text | `src/zackbody.py` | `crawled_articles_realtime.csv` |
| Summarize each article with GPT-4o | `src/tldr.py` | `tldr_with_gpt.csv` with `date` and `summary` columns |
| Combine summaries with Yahoo Finance prices, volumes, and financial statements and Massive ticker news | `src/sample_generation.py` | `condesion_sample.json` |
| Sample allocation, variable, and contextual conditions, then compute the best and worst feasible portfolios | `src/condition_generation.py` and `src/profit_measure.py` | `condesion_bench.json` |

The benchmark JSON is a list of instances. Each has an `index`, `target_date`, `market_situation`, per-stock `data`, a `budget`, and a `condition` list. Evaluation also uses `gt_options` for eligible stocks and `max_combination` and `min_combination` for the oracle outcomes. Prompt generation uses the opening price and historical context. Closing prices and oracle portfolios are used for scoring.

Use the original benchmark snapshot to reproduce the paper's instances. A fresh run depends on archive coverage, access to historical market data, and random condition sampling. The Yahoo Finance collector can fall back to a later financial statement when the requested quarter is unavailable. Use point-in-time financial statements when rebuilding historical instances for evaluation.

## Run an experiment

First render the user prompts for the desired experiment version. This command writes `prompts/v1/<index>.txt` from the benchmark JSON and the YAML template. Use `--shuffle` to generate a stock-order variation, and pass the same `--version` to prompt generation, inference, and evaluation.

```bash
python src/scenario_generation.py --version v1
```

The commands below run and score the first instance. `--end_index` is exclusive. To run the full paper snapshot, use `--end_index 251` in both commands.

```bash
python -m src.main --mode zero_shot --version v1 --model_name gpt-4.1-mini \
  --start_index 0 --end_index 1 --batch_size 1
python src/evaluation.py --mode zero_shot --version v1 --model_name gpt-4.1-mini \
  --start_index 0 --end_index 1
```

For action sampling, pass the same candidate count to inference and scoring. The evaluator reports oracle best-of-sample utility and feasibility statistics across the sampled portfolios.

```bash
python -m src.main --mode sampling --version v1 --model_name gpt-4.1-mini \
  --start_index 0 --end_index 1 --batch_size 1 --sample_num 2
python src/evaluation_sample.py --mode sampling --version v1 --model_name gpt-4.1-mini \
  --start_index 0 --end_index 1 --sample_num 2
```

The batch scripts in `scripts/` use `run_single.sh` for one zero-shot model, `run.sh` for a zero-shot model sweep, and `run_sample.sh` for a sampling sweep over 2, 4, 8, and 16 candidates. Run them with `bash` after generating prompts for the selected version.

### Results

- `result/<mode>/<version>/<model>/<index>/` contains the prompt, response, and per-instance evaluation. Sampling outputs have a `sample<N>/` subdirectory.
- `result/<mode>/<version>/final_result/` contains summary JSON files. Sampling summaries are under `sample<N>/`.
- `logs/` contains inference cost logs and indices with missing responses.

The zero-shot summary reports normalized utility against the feasible oracle bounds, decision satisfaction rate (`overall_compliance`), and condition satisfaction rate (`soft_compliance`). An action contributes zero to the aggregate normalized utility when it violates a condition.

## Citation

```bibtex
@article{hwang2026condesionbench,
  title   = {{CONDESION-BENCH}: Conditional Decision-Making of Large Language Models in Compositional Action Space},
  author  = {Hwang, Yeonjun and Park, Sungyong and Kim, Minju and Lee, Dongha and Yeo, Jinyoung},
  journal = {arXiv preprint arXiv:2604.09029},
  year    = {2026}
}
```
