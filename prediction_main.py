import os
import csv
import re
import pandas as pd
import time
from datetime import datetime,timedelta
from bs4 import BeautifulSoup
from selenium import webdriver
import matplotlib.pyplot as plt
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options

import csv_downloader
import stk_sec_ind_extract
import sec_code
import lstm_prediction
import ann_prediction
import rf_prediction

# Set options
option = option_given_by_website  # 1 for LSTM, 2 for ANN, 3 for RF
stk_code =  stock_symbol_entered_by_user

# Create "Previous_Graphs" directory if not already exists
base_dir = os.path.dirname(os.path.abspath(__file__))
graphs_dir = os.path.join(base_dir, "Previous_Graphs")
os.makedirs(graphs_dir, exist_ok=True)

# Generate graph filename based on options and stock code
today_date = datetime.today().strftime('%Y-%m-%d')
model_map = {1: "lstm", 2: "ann", 3: "rf"}
model_name = model_map.get(option, "unknown_model")
graph_filename = f"{model_name}_{stk_code}_{today_date}.png"
graph_path = os.path.join(graphs_dir, graph_filename)


# Check if the graph already exists
if os.path.exists(graph_path):
    print(f"Graph already exists: {graph_path}")
else:
    # Automate Yahoo Finance scraping
    csv_downloader.automate_yahoo_finance_scraping(stk_code)

    # Extract sector and industry
    sector_industry = stk_sec_ind_extract.get_sector_and_industry(stk_code)

    # Get the industry code
    code = sec_code.extract_code_for_industry(sector_industry)

    # Construct the relative path to the CSV file
    csv_path = os.path.join(base_dir, 'csv_database', f"{stk_code}.csv")
    
    # Read the CSV file into a DataFrame
    df = pd.read_csv(csv_path)
    # Drop duplicate rows based on the specified column
    df_cleaned = df.drop_duplicates(subset=['Date'], keep='first').reset_index(drop=True)
    # Save the cleaned DataFrame to a new CSV file
    df_cleaned.to_csv(csv_path, index=False)
        
    if(option==1):
        # Construct the relative path to the model file
        save_model_path = os.path.join(base_dir, 'models', 'lstm_model.h5')
        input_length = 30
        epochs = 1000
        batch_size = 16
        predict_days = 7
        graph = lstm_prediction.train_lstm_model_with_evaluation(csv_path, code,save_model_path,input_length,epochs,batch_size,predict_days)
        graph.savefig(graph_path)
    elif(option==2):
        # Construct the relative path to the model file
        save_model_path = os.path.join(base_dir, 'models', 'ann_model.h5')
        input_length = 30
        epochs = 1000
        batch_size = 16
        predict_days = 7
        graph =  ann_prediction.train_ann_model_with_evaluation(csv_path, code,save_model_path,input_length,epochs,batch_size,predict_days)
        graph.savefig(graph_path)
    elif(option==3):
        # Construct the relative path to the model file
        save_model_path = os.path.join(base_dir, 'models', 'random_forest_model.pkl')
        input_length = 30
        n_estimators = 20
        max_depth = 20
        graph = rf_prediction.train_random_forest_model_with_evaluation(csv_path,code,save_model_path,input_length,n_estimators,max_depth)
        graph.savefig(graph_path)
    
graph_to_website = plt.imread(graph_path)    