import csv
import re
import os
import time
import pandas as pd
from datetime import datetime,timedelta
from bs4 import BeautifulSoup
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options

# Get the current script's directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAVE_DIR = os.path.join(BASE_DIR, "csv_database")

# Explicit paths for ChromeDriver
# Update with your ChromeDriver path
CHROME_DRIVER_PATH = "C:/Coding/chromedriver-win64/chromedriver.exe" 

# Automatically calculate dates
end_date = datetime.today().strftime('%Y-%m-%d')  # Present date
start_date = (datetime.today() - timedelta(days=5*365)).strftime('%Y-%m-%d')  # 5 years ago

# Function to convert a date string to Unix timestamp
def date_to_timestamp(date_str):
    date_obj = datetime.strptime(date_str, '%Y-%m-%d')
    return int(time.mktime(date_obj.timetuple()))

# Function to generate the Yahoo Finance link based on start and end dates
def generate_yahoo_finance_link(stock_code, start_date, end_date):
    start_timestamp = date_to_timestamp(start_date)
    end_timestamp = date_to_timestamp(end_date)
    url = f"https://finance.yahoo.com/quote/{stock_code}/history/?period1={start_timestamp}&period2={end_timestamp}"
    print(url)
    return url

# Function to save the HTML of a page
def save_page_html(stock_code, start_date, end_date, save_dir):
    url = generate_yahoo_finance_link(stock_code, start_date, end_date)
    chrome_options = Options()
    chrome_options.add_argument("--headless")  # Run headlessly
    service = Service(CHROME_DRIVER_PATH)
    driver = webdriver.Chrome(service=service, options=chrome_options)
    driver.get(url)
    driver.implicitly_wait(5)  # Wait for the page to load
    html_content = driver.page_source
    file_path = os.path.join(save_dir, f"{stock_code}.html")
    with open(file_path, "w", encoding="utf-8") as file:
        file.write(html_content)
    driver.quit()
    return file_path

# Function to wait for the specific HTML file to appear
def wait_for_file(filename):
    while not os.path.exists(filename):
        time.sleep(1)
    print(f"File {filename} found!")
    return filename

# Function to convert HTML to text
def html_to_text(html_file):
    with open(html_file, "r", encoding="utf-8") as f:
        soup = BeautifulSoup(f, "html.parser")
    text_content = soup.get_text("\n", strip=True)
    txt_filename = os.path.splitext(html_file)[0] + ".txt"
    with open(txt_filename, "w", encoding="utf-8") as txt_file:
        txt_file.write(text_content)
    return txt_filename

# Function to extract stock data to a predefined explicit CSV file path
def extract_stock_data_to_csv(file_path, output_csv_path):
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            content = file.read()
    except UnicodeDecodeError:
        print("Failed to read the file using UTF-8 encoding. Trying 'ISO-8859-1' encoding...")
        with open(file_path, 'r', encoding='ISO-8859-1') as file:
            content = file.read()

    # Regex pattern to extract stock data
    pattern = re.compile(
        r'(\w{3} \d{1,2}, \d{4})\s+([\d.,]+)\s+([\d.,]+)\s+([\d.,]+)\s+([\d.,]+)\s+([\d.,]+)\s+([\d,]+)'
    )
    matches = pattern.findall(content)
    if not matches:
        print("No stock data found in the file.")
        return

    headers = ["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"]
    rows = [
        [date, open_, high, low, close, adj_close, volume.replace(',', '')] 
        for date, open_, high, low, close, adj_close, volume in matches
    ]

    # Save stock data to the explicitly defined CSV file
    with open(output_csv_path, 'w', newline='', encoding='utf-8') as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(headers)  # Write headers
        writer.writerows(rows)  # Write the stock data

    print(f"Stock data has been saved to {output_csv_path}")
    
    # Optionally delete the original HTML and text files
    html_file = os.path.splitext(file_path)[0] + ".html"  # Assuming `file_path` is the HTML file
    txt_file = os.path.splitext(file_path)[0] + ".txt"  # The corresponding TXT file
    
    # Delete files only if they exist
    if os.path.exists(html_file):
        os.remove(html_file)
        print(f"Deleted file: {html_file}")
    if os.path.exists(txt_file):
        os.remove(txt_file)
        print(f"Deleted file: {txt_file}")

# Function to merge new data with an existing CSV
def merge_and_save_csv(new_csv_path, existing_csv_path):
    """
    Merges new data with existing data in a CSV file, ensuring no duplicate rows.
    Saves the merged data back to the same file.

    :param new_csv_path: Path to the new CSV data to be added.
    :param existing_csv_path: Path to the existing CSV file.
    """
    # Load the new data
    new_data = pd.read_csv(new_csv_path)

    if os.path.exists(existing_csv_path):
        # Load existing data
        existing_data = pd.read_csv(existing_csv_path)

        # Merge new data with existing data, dropping duplicates
        merged_data = pd.concat([existing_data, new_data]).drop_duplicates()

        # Save the merged data back to the same CSV file
        merged_data.to_csv(existing_csv_path, index=False)
    else:
        # Save new data as the main file if no existing CSV is found
        new_data.to_csv(existing_csv_path, index=False)

    print(f"Data merged and saved to {existing_csv_path}")

# Main function with explicit path handling
def automate_yahoo_finance_scraping(stock_code):
    if not os.path.exists(SAVE_DIR):
        os.makedirs(SAVE_DIR)  # Create directory if it doesn't exist

    # Automatically calculate dates
    end_date = datetime.today().strftime('%Y-%m-%d')  # Present date
    start_date = (datetime.today() - timedelta(days=5*365)).strftime('%Y-%m-%d')  # 5 years ago
    
    # Save HTML to a file
    html_file = save_page_html(stock_code, start_date, end_date, SAVE_DIR)
    wait_for_file(html_file)
    
    # Define the explicit path for the CSV file
    output_csv_path = os.path.join(SAVE_DIR, f"{stock_code}_{start_date}_to_{end_date}.csv")

    # Convert HTML to text and then extract stock data to a temporary CSV file
    text_file = html_to_text(html_file)
    temp_csv_path = os.path.join(SAVE_DIR, f"{stock_code}_temp.csv")
    extract_stock_data_to_csv(text_file, temp_csv_path)

    # Merge the new data with the existing CSV
    merge_and_save_csv(temp_csv_path, output_csv_path)

    # Clean up the temporary CSV file
    if os.path.exists(temp_csv_path):
        os.remove(temp_csv_path)
        print(f"Deleted temporary CSV: {temp_csv_path}")
        
# Example usage
stock_code = "TSLA"
automate_yahoo_finance_scraping(stock_code)