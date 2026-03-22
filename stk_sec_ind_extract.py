import os
import time
from bs4 import BeautifulSoup
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options

# Explicit path for ChromeDriver (update as needed)
CHROME_DRIVER_PATH = "C:/Coding/chromedriver-win64/chromedriver.exe"

def get_sector_and_industry(stock_code):
    url = f"https://finance.yahoo.com/quote/{stock_code}/"
    
    chrome_options = Options()
    chrome_options.add_argument("--headless")  # Run headlessly
    service = Service(CHROME_DRIVER_PATH)
    driver = webdriver.Chrome(service=service, options=chrome_options)
    driver.get(url)
    driver.implicitly_wait(5)  # Wait for the page to load
    
    soup = BeautifulSoup(driver.page_source, "html.parser")
    driver.quit()
    
    # Find sector and industry
    element = soup.find("span", class_="titleInfo yf-1d08kze")
    if element:
        sector_industry = element.text.strip().split(" / ")
        if len(sector_industry) == 2:
            return sector_industry  # Returns [sector, industry]
    
    return [None, None]  # Return None values if not found

# Example usage
stock_code = "MSFT"
print(get_sector_and_industry(stock_code))