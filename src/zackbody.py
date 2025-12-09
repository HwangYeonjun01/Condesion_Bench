'''
python zackbody.py
zacklink로 생성된 파일명을 {input_filename}에 입력 (코드 37번째 줄)
'''
import csv
import requests
from bs4 import BeautifulSoup
import time

def crawl_article_body(url, headers):
    """
    주어진 URL에 접속하여 기사 본문을 추출하는 함수.
    본문은 id가 'comtext'인 div 태그 안에 있는 것으로 가정.
    """
    try:
        response = requests.get(url, headers=headers, timeout=10)
        if response.status_code == 200:
            soup = BeautifulSoup(response.text, 'html.parser')
            article_body = soup.find('div', id='comtext')
            if article_body:
                return article_body.get_text(strip=True)
            else:
                print(f"  [경고] 본문(id='comtext')을 찾을 수 없음: {url}")
                return "" # 에러 발생 시 빈 문자열 반환
        else:
            print(f"  [실패] URL 접근 실패 (상태 코드: {response.status_code}): {url}")
            return ""
            
    except requests.exceptions.RequestException as e:
        print(f"  [에러] 요청 중 예외 발생: {e}")
        return ""

def main():
    """
    CSV 파일을 한 줄씩 읽고, 크롤링 결과를 다른 CSV 파일에 실시간으로 추가하는 메인 함수.
    """
    input_filename = 'stock_market_news_20241001_20250825.csv'
    output_filename = 'crawled_articles_realtime.csv'

    try:
        # 입력 파일을 읽기 모드로 엶
        with open(input_filename, mode='r', encoding='utf-8') as infile:
            reader = csv.reader(infile)
            
            # 출력 파일을 쓰기(append) 모드로 엶
            # newline='' 옵션은 CSV 파일에 불필요한 빈 줄이 생기는 것을 방지
            with open(output_filename, mode='w', encoding='utf-8-sig', newline='') as outfile:
                writer = csv.writer(outfile)
                
                # 원본 파일의 헤더(첫 줄)를 읽음
                header = next(reader)
                # 새로운 'body' 열을 헤더에 추가하고 파일에 씀
                writer.writerow(header + ['body'])
                print(f"'{output_filename}' 파일에 헤더를 기록했습니다.")

                # 원본 파일의 나머지 줄들을 순회하며 작업
                for index, row in enumerate(reader):
                    # URL은 보통 마지막 열에 있지만, 정확성을 위해 url 열의 인덱스를 찾음
                    try:
                        url_index = header.index('url')
                        url = row[url_index]
                    except (ValueError, IndexError):
                        print(f"[오류] {index+2}번째 줄에 'url' 열을 찾을 수 없습니다. 건너뜁니다.")
                        continue
                        
                    print(f"({index + 1}) 크롤링 중: {url}")
                    
                    # 헤더 설정
                    headers = {
                        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
                    }
                    
                    # 본문 크롤링
                    body = crawl_article_body(url, headers)
                    
                    # 기존 행 데이터에 크롤링한 본문을 추가하여 파일에 즉시 기록
                    writer.writerow(row + [body])
                    
                    # 서버에 부담을 주지 않기 위해 1초 대기
                    time.sleep(1)

    except FileNotFoundError:
        print(f"[오류] 입력 파일 '{input_filename}'을 찾을 수 없습니다.")
        return

    print(f"\n모든 작업 완료! 결과는 '{output_filename}' 파일에 저장되었습니다.")


if __name__ == '__main__':
    main()