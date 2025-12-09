'''
python tldr.py \
  --input crawled_articles_realtime.csv \
  --output articles_with_summary.csv \
  --api-key YOUR_OPENAI_API_KEY
'''
import argparse
import csv
import os
import time
from openai import OpenAI
from typing import List, Dict, Optional

def setup_openai(api_key: str):
    """Setup OpenAI API client"""
    from openai import OpenAI
    return OpenAI(api_key=api_key)

def summarize_with_gpt4o(text: str, api_key: str, max_lines: int = 4) -> Optional[Dict]:
    """Summarize text using GPT-4o and return summary with token usage info"""
    
    if not text or len(text.strip()) < 50:
        return None
    
    prompt = f"""
                You are a veteran quantitative analyst with over 20 years of experience on Wall Street. Your mission is to extract only the most critical information from daily stock market news, based solely on data and facts. You must strip away all emotional language, subjective opinions, and **irrelevant noise** to report to institutional investors.

                Summarize the provided [News Article Text] into exactly **four (4) sentences** for an institutional investor report, following the guidelines below.

                Before generating the summary, internally identify the following four key elements in order and use them to construct your sentences.
                1.  **Market Overview**: Mention the overall market performance, including the closing percentage change of major indices such as the S&P 500, Nasdaq, and Dow Jones.
                2.  **Key Driver**: Clearly explain the most significant reason for the market's movement on that day (e.g., a Fed announcement, CPI data, specific corporate earnings, geopolitical issues).
                3.  **Leading Sectors/Stocks**: Mention the sectors or major individual stocks that led the market's movement or showed particularly notable performance.
                4.  **Other Key Indicators**: Briefly include changes in other important indicators that reflect the market's state (e.g., Treasury yields, oil prices, the Volatility Index (VIX)).


                * The summary must consist of exactly four sentences.
                * Use only objective facts and data, avoiding speculation or opinions (e.g., "it seems that," "is expected to").
                * **Filter and Ignore Noise**: Actively filter out and ignore non-essential information ("noise") from the article. This includes speculative commentary, individual analyst opinions, minor stock fluctuations that didn't influence the broader market, or redundant details. Focus strictly on the primary drivers and outcomes.
                * Use a concise, professional, and report-like tone, not a conversational one.

                Now, strictly following all the instructions and the style from the example, generate a 4-sentence summary for the [News Article Text] below.

                [News Article Text]:
                {text}
                """
    
    try:
        client = setup_openai(api_key)
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": "You are an AI assistant specialized in summarizing stock market news. Please provide concise and clear summaries of key information."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=500,
            temperature=0.3
        )
        
        summary = response.choices[0].message.content.strip()
        
        # Extract token usage information
        usage = response.usage
        return {
            'summary': summary,
            'tokens_used': usage.total_tokens,
            'prompt_tokens': usage.prompt_tokens,
            'completion_tokens': usage.completion_tokens
        }
        
    except Exception as e:
        print(f"  [ERROR] GPT-4o summarization failed: {e}")
        return None

def process_csv(input_file: str, output_file: str, api_key: str, delay: float = 1.0):
    """Process CSV file and append summaries in real-time"""
    
    # OpenAI client will be created for each request
    
    # Read input file
    rows = []
    with open(input_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    
    print(f"Total {len(rows)} articles to process...")
    
    # Initialize output file with header
    fieldnames = list(rows[0].keys()) + ['summary', 'tokens_used', 'processing_time']
    
    # Create output file and write header
    with open(output_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
    
    # Processing statistics
    success_count = 0
    fail_count = 0
    total_tokens = 0
    total_cost = 0.0
    
    # Process each row and append to output file immediately
    for i, row in enumerate(rows, 1):
        print(f"\n[{i}/{len(rows)}] Processing: {row.get('title', 'No Title')[:50]}...")
        
        body = row.get('body', '')
        if not body or len(body.strip()) < 50:
            print(f"  [SKIP] Body too short or empty")
            row['summary'] = ''
            row['tokens_used'] = 0
            row['processing_time'] = 0
            # Append to output file immediately
            with open(output_file, 'a', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writerow(row)
            continue
        
        # Start timing
        start_time = time.time()
        
        # GPT-4o summarization
        summary_result = summarize_with_gpt4o(body, api_key)
        
        # Calculate processing time
        processing_time = time.time() - start_time
        
        if summary_result and 'summary' in summary_result:
            row['summary'] = summary_result['summary']
            row['tokens_used'] = summary_result.get('tokens_used', 0)
            row['processing_time'] = round(processing_time, 2)
            
            # Update token usage statistics
            tokens_used = summary_result.get('tokens_used', 0)
            total_tokens += tokens_used
            
            # Calculate cost (GPT-4o pricing: $5.00 per 1M input tokens, $15.00 per 1M output tokens)
            input_cost = (summary_result.get('prompt_tokens', 0) / 1000000) * 5.00
            output_cost = (summary_result.get('completion_tokens', 0) / 1000000) * 15.00
            total_cost += input_cost + output_cost
            
            success_count += 1
            print(f"  [SUCCESS] Summary completed ({len(summary_result['summary'])} chars)")
            print(f"  [TOKENS] Used: {tokens_used}, Cost: ${input_cost + output_cost:.4f}")
        else:
            row['summary'] = ''
            row['tokens_used'] = 0
            row['processing_time'] = round(processing_time, 2)
            fail_count += 1
            print(f"  [FAILED] Summary failed")
        
        # Append to output file immediately
        with open(output_file, 'a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writerow(row)
        
        # Display real-time statistics
        print(f"  [STATS] Success: {success_count}, Failed: {fail_count}")
        print(f"  [COST] Total: ${total_cost:.4f}, Tokens: {total_tokens}")
        
        # API call delay
        if i < len(rows):
            print(f"  [WAIT] Waiting {delay} seconds...")
            time.sleep(delay)
    
    print(f"\nProcessing completed!")
    print(f"- Success: {success_count}")
    print(f"- Failed: {fail_count}")
    print(f"- Total tokens used: {total_tokens}")
    print(f"- Estimated total cost: ${total_cost:.4f}")
    print(f"- Output file: {output_file}")

def main():
    parser = argparse.ArgumentParser(description="Summarize article bodies in 4 lines using GPT-4o")
    parser.add_argument("--input", required=True, help="Input CSV file path")
    parser.add_argument("--output", default="articles_with_summary.csv", help="Output CSV file path")
    parser.add_argument("--api-key", required=True, help="OpenAI API key")
    parser.add_argument("--delay", type=float, default=1.0, help="Delay between API calls (seconds)")
    
    args = parser.parse_args()
    
    # Check if input file exists
    if not os.path.exists(args.input):
        print(f"Error: Input file '{args.input}' not found.")
        return
    
    # Check API key
    if not args.api_key or args.api_key == "YOUR_OPENAI_API_KEY":
        print("Error: Please provide a valid OpenAI API key.")
        print("Usage: python summarize_articles.py --input file.csv --api-key YOUR_API_KEY")
        return
    
    try:
        process_csv(args.input, args.output, args.api_key, args.delay)
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    except Exception as e:
        print(f"Error occurred: {e}")

if __name__ == "__main__":
    main()
