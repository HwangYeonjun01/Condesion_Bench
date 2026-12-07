'''
python zackbody.py
zacklink generated file name to {input_filename} (line 37)
'''
import argparse
import csv
import requests
from bs4 import BeautifulSoup
import time

def crawl_article_body(url, headers):
    """
    Function to extract article body from given URL.
    Assume the body is in the div tag with id 'comtext'.
    """
    try:
        response = requests.get(url, headers=headers, timeout=10)
        if response.status_code == 200:
            soup = BeautifulSoup(response.text, 'html.parser')
            article_body = soup.find('div', id='comtext')
            if article_body:
                return article_body.get_text(strip=True)
            else:
                print(f"  [Warning] Body (id='comtext') not found: {url}")
                return "" # Return empty string if error occurs
        else:
            print(f"  [Failure] URL access failed (status code: {response.status_code}): {url}")
            return ""
            
    except requests.exceptions.RequestException as e:
        print(f"  [Error] Exception occurred during request: {e}")
        return ""

def main():
    """
    Main function to read CSV file line by line, and add real-time crawling results to another CSV file.
    """
    parser = argparse.ArgumentParser(description="Crawl article bodies from URLs in CSV file")
    parser.add_argument("--input", default="stock_market_news.csv", help="Input CSV file path")
    parser.add_argument("--output", default="crawled_articles_realtime.csv", help="Output CSV file path")
    args = parser.parse_args()
    
    input_filename = args.input
    output_filename = args.output

    try:
        # Open input file in read mode
        with open(input_filename, mode='r', encoding='utf-8') as infile:
            reader = csv.reader(infile)
            
            # Open output file in write(append) mode
            # newline='' option prevents unnecessary empty lines in CSV file
            with open(output_filename, mode='w', encoding='utf-8-sig', newline='') as outfile:
                writer = csv.writer(outfile)
                
                # Read header (first line) from original file
                header = next(reader)
                # Add new 'body' column to header and write to file
                writer.writerow(header + ['body'])
                print(f"'{output_filename}' header written to file.")

                # Iterate through remaining lines in original file and work
                for index, row in enumerate(reader):
                    # URL is usually in the last column, but find the index of the url column for accuracy
                    try:
                        url_index = header.index('url')
                        url = row[url_index]
                    except (ValueError, IndexError):
                        print(f"[Error] 'url' column not found in line {index+2}. Skipping.")
                        continue
                        
                    print(f"({index + 1}) Crawling: {url}")
                    
                    # Set header
                    headers = {
                        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
                    }
                    
                    # Crawl body
                    body = crawl_article_body(url, headers)
                    
                    # Add crawled body to existing row data and write to file immediately
                    writer.writerow(row + [body])
                    
                    # Wait for 1 second to avoid overloading the server
                    time.sleep(1)

    except FileNotFoundError:
        print(f"[Error] Input file '{input_filename}' not found.")
        return

    print(f"\nAll work completed! Results are saved in '{output_filename}' file.")


if __name__ == '__main__':
    main()