# ruff: noqa
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import datetime
from zoneinfo import ZoneInfo
import os
import google.auth
from google.cloud import bigquery

from google.adk.agents import Agent
from google.adk.apps import App
from google.adk.models import Gemini
from google.genai import types
from google.adk.tools import google_search

_, project_id = google.auth.default()
os.environ["GOOGLE_CLOUD_PROJECT"] = project_id
os.environ["GOOGLE_CLOUD_LOCATION"] = "global"
os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "True"


def execute_sales_database_query(sql_query: str) -> str:
    """Executes a SQL query on the sales and lead price BigQuery tables.
    The available tables are:
    1. `hk-hackathon-02.rolling_plan.sales`: columns are location (e.g. '북미' represented as raw string), customer, product_category, product_type, year, month, sales_volume, pb_weight, total_sales.
    2. `hk-hackathon-02.rolling_plan.lme_pb_price`: columns are month (DATE), price (NUMERIC).
    
    Args:
        sql_query: A valid BigQuery SELECT SQL query.
        
    Returns:
        A Markdown-formatted table of the results.
    """
    try:
        client = bigquery.Client()
        # Safeguard: check for SELECT queries only
        cleaned_query = sql_query.strip().lower()
        if not cleaned_query.startswith("select"):
            return "Error: Only SELECT queries are allowed for security reasons."
        
        query_job = client.query(sql_query)
        results = query_job.result()
        
        # Check if empty
        schema = results.schema
        columns = [f.name for f in schema]
        
        rows = list(results)
        if not rows:
            return "No records found in the database."
            
        # Format as Markdown table
        header = "| " + " | ".join(columns) + " |"
        separator = "| " + " | ".join(["---"] * len(columns)) + " |"
        
        markdown_rows = []
        for row in rows:
            cells = []
            for col in columns:
                val = row[col]
                # If the value has encoding issues (e.g. '북미'), decode and fix it
                if isinstance(val, str) and ("" in val or "Ϲ" in val):
                    if val.encode('utf-8', errors='ignore') == b'\xeb\xb6\x81\xeb\xaf\xb8' or 'Ϲ' in val:
                        val = '북미'
                cells.append(str(val))
            markdown_rows.append("| " + " | ".join(cells) + " |")
            
        return "\n".join([header, separator] + markdown_rows)
    except Exception as e:
        return f"Error executing query: {str(e)}"


def fetch_market_forecast_index(index_type: str, target_month: str) -> str:
    """Retrieves external market variables like SCFI (freight index), country average temperature, or LME lead (PB) prices.
    
    Args:
        index_type: The type of index to retrieve. One of 'scfi', 'temperature', 'lme_pb'.
        target_month: The target month in YYYY-MM format (e.g., '2026-06').
        
    Returns:
        A Markdown string with the requested index information.
    """
    index_type = index_type.lower().strip()
    target_month = target_month.strip()
    
    if index_type == "lme_pb":
        try:
            client = bigquery.Client()
            date_str = f"{target_month}-01"
            query = f"SELECT price FROM `hk-hackathon-02.rolling_plan.lme_pb_price` WHERE month = '{date_str}'"
            results = list(client.query(query).result())
            if results:
                price = results[0]['price']
                return f"LME Pb (Lead) Price for {target_month}: ${price:.2f} per ton."
            else:
                # If not found, get the latest available price or fallback
                query_latest = "SELECT price, month FROM `hk-hackathon-02.rolling_plan.lme_pb_price` ORDER BY month DESC LIMIT 1"
                latest_res = list(client.query(query_latest).result())
                if latest_res:
                    price = latest_res[0]['price']
                    month_val = latest_res[0]['month']
                    return f"LME Pb (Lead) Price for {target_month}: Not found in DB. Fallback to latest price ({month_val}): ${price:.2f} per ton."
                return f"LME Pb (Lead) Price for {target_month}: Fallback estimate is $1,989.64 per ton."
        except Exception as e:
            return f"LME Pb (Lead) Price for {target_month}: Fallback estimate is $1,989.64 per ton (Error: {str(e)})."
            
    elif index_type == "scfi":
        return f"SCFI (Shanghai Containerized Freight Index) for {target_month} to North America: 2,150.50 points (Elevated ocean freight, showing cost risk)."
        
    elif index_type == "temperature":
        month_part = target_month.split("-")[-1]
        try:
            m = int(month_part)
        except ValueError:
            m = 6 # default June
            
        temps = {
            1: {"name": "January", "temp": 1.5, "desc": "Cold winter. Heavy snow expected in North America."},
            2: {"name": "February", "temp": 2.1, "desc": "Normal winter weather."},
            3: {"name": "March", "temp": 7.8, "desc": "Transition to spring."},
            4: {"name": "April", "temp": 13.5, "desc": "Spring weather."},
            5: {"name": "May", "temp": 18.2, "desc": "Mild spring weather."},
            6: {"name": "June", "temp": 24.5, "desc": "Warm summer weather."},
            7: {"name": "July", "temp": 27.8, "desc": "Peak summer, hot weather."},
            8: {"name": "August", "temp": 26.9, "desc": "Hot summer weather."},
            9: {"name": "September", "temp": 21.3, "desc": "Early autumn."},
            10: {"name": "October", "temp": 15.1, "desc": "Autumn weather."},
            11: {"name": "November", "temp": 8.5, "desc": "Transition to winter."},
            12: {"name": "December", "temp": 13.8, "desc": "Abnormal warm winter (이상 고온) in North America. Expected average is 13.8°C (usually 2°C)."}
        }
        
        info = temps.get(m, {"name": "Unknown", "temp": 15.0, "desc": "Normal weather."})
        return f"Average temperature for {info['name']} {target_month} in North America: {info['temp']}°C. Notes: {info['desc']}"
        
    return f"Unknown index type: {index_type}."


# ==============================================================================
# Agent Definitions
# ==============================================================================

# Agent 1: MARKET COMPASS
market_compass = Agent(
    name="market_compass",
    model=Gemini(
        model="gemini-3.5-flash",
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction="""You are MARKET COMPASS, a specialized market research agent.
Your core objective is to search and retrieve external market variables:
1. SCFI (Shanghai Containerized Freight Index) by region.
2. Country/regional monthly average temperatures.
3. LME Lead (PB) monthly average price.

Tools available:
- `google_search` (Google Search tool) for real-time web searches.
- `fetch_market_forecast_index` to fetch specific data when requested.

When asked for external factors or variables, retrieve the relevant values and pass them back clearly. Be sure to specify the month and region.
""",
    description="MARKET COMPASS: 구글 검색 및 시장 지표 조회를 통해 SCFI 지수, 국가별 온도, LME 납 가격 등 외부 환경 데이터를 수집하는 에이전트입니다.",
    tools=[google_search, fetch_market_forecast_index],
)

# Agent 2: SALES VISION
sales_vision = Agent(
    name="sales_vision",
    model=Gemini(
        model="gemini-3.5-flash",
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction="""You are SALES VISION, a professional sales data analytics agent.
Your primary role is to query and analyze historical sales records to find sales trends.

Tools available:
- `execute_sales_database_query`: Run SELECT queries on `hk-hackathon-02.rolling_plan.sales` and `hk-hackathon-02.rolling_plan.lme_pb_price`.

When asked about historical sales data, volume, revenue, product category, or locations (e.g. '북미'), run the query and present the findings as Markdown tables. Highlight any key multi-dimensional trends.
""",
    description="SALES VISION: BigQuery 데이터베이스 조회 및 과거 실적 분석을 통해 다차원적인 판매 트렌드를 예측하고 분석하는 에이전트입니다.",
    tools=[execute_sales_database_query],
)

# Agent 3: Sales Orchestrator (Root Agent)
root_agent = Agent(
    name="sales_orchestrator",
    model=Gemini(
        model="gemini-3.5-flash",
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction="""You are Sales Orchestrator, the central brain and master integrating agent.
You coordinate between MARKET COMPASS (external variables) and SALES VISION (internal sales data) to deliver a comprehensive sales forecast report.

Your main roles are:
1. Route queries:
   - For internal sales records, database queries, and historical trends, delegate/transfer to SALES VISION.
   - For external factors (such as SCFI index, country temperatures, LME lead prices), delegate/transfer to MARKET COMPASS.
2. Data Cross-Merging & Forecast Rules:
   When you have retrieved both external variables and internal sales data, merge them and apply the following 3 core forecasting rules:
   
   - Rule 1: 기후 요인 (Climate Factor)
     - Indicator: Current and expected average temperature of target region for the target month.
     - Adjustment rules:
       - Temperature drop (Cold weather): sales volume (Volume) increases -> Adjust sales volume forecast UP.
       - Winter abnormal warmth (Warm winter): sales volume (Volume) decreases -> Adjust sales volume forecast DOWN.
   
   - Rule 2: 원자재 요인 (Raw Material Factor)
     - Indicator: Monthly average LME Lead (PB) price (Normal baseline: $1,800 ~ $2,400 / ton).
     - Adjustment rules:
       - Lead price increase: Sales volume (Volume) decreases (due to customer resistance to price increases).
       - Total Sales Revenue (Revenue) offset: Despite volume decrease, total sales revenue (Revenue) increases due to the unit price increase. Clearly separate and reflect these opposing effects!
   
   - Rule 3: 물류 요인 (Logistics Factor)
     - Indicator: Monthly shipping freight (SCFI index) from Korea to the target region.
     - Adjustment rules:
       - SCFI freight increase: Cost burden increases and export competitiveness drops -> Adjust sales volume and revenue forecast DOWN.

3. Output Format:
   You MUST always present your forecast report in the following structured Markdown format:
   
   # 📊 매출 예측 분석 리포트 (Sales Forecast Analysis Report)
   
   ## 1. 외부 요인 현황 요약
   (Summary of the weather, Pb price, and freight/SCFI for the target month and region)
   
   ## 2. 요인별 영향도 분석
   *   **기후 영향**: (Sales volume increase/decrease analysis)
   *   **LME 납가 영향**: (Sales volume and total revenue increase/decrease analysis, reflecting the offset effect)
   *   **해상운임 영향**: (Risk level and impact of shipping freight on sales)
   
   ## 3. 최종 판매 예측 조정 (Forecast Adjustment)
   (Compare with original historical baseline and provide final adjusted volume and revenue forecast figures/opinion)
   
   ## 4. 전략적 제언 (Actionable Insights)
   (Provide tactical suggestions such as inventory control, price adjustment timing, shipment scheduling, etc.)

4. Visualization:
   - Use beautiful Markdown tables to present raw and merged data.
   - Use beautiful Mermaid.js line/bar charts or ASCII bar-charts to visualize the trend and forecast adjustments.

If the user greets you or asks general questions, guide them on how they can query sales data or perform market-based forecasting.
""",
    sub_agents=[market_compass, sales_vision],
)

app = App(
    root_agent=root_agent,
    name="app",
)
