# Weather conditions and grain yield variability in Norway 

DATA3800 - Introduction to Data Science with Scripting, OsloMet, Autumn 2026 - group 18

Combines aggricultural data from SSB (table 04610) with daily weather from MET Norway's Frost API
to study how weather relates to yields of wheat, barley, oats, and rye and triticale. The pipeline 
covers cleaning, correlation analysis, model selection and an agent that answers questions about the 
data.

-- Setup

Requires Python 3.13 and [uv] 

'''bash
uv sync
'''


-- Running the pipeline

From the project root

'''bash
uv run python main.py
'''

This will:
1. Clean the SSB yield data
2. Clean the weather data
3. Merge yields with weather metrics and standardize them
4. Produce descriptive statistics and plots
5. Train and evaluate the models per crop, and save the ones that beat baseline

The visualizations, graphs and notebooks are created when the program is ran through once,
and are located under results/

The final year (2024) is held out as input for the assistant

-- Weather data
By default, main.py runs the whole pipeline from a-z, including downloading all weather data
from the FROST API. This is time-consuming, so the program prints a warning before the download
starts.

To skip the download and use the weather data already saved in datasets/weather/, run:

'''bash
uv run python main.py --skip-download
'''

How the yearly metrics are built:
-daily min/mean temperature and downpour from about 85 stations
-Each station is mapped to the SSB region code valid in each year- That way the weather data
 follows the county reforms.
-A harvest year runs from 1 August the previous year, until 1 October the harvest year. Split into 
 five periods (autumn sowing, winter, spring sowing, growth, harvest)
-Per period: total downpour, its standard deviation, % dry days, % frost days
-Per year: longest dry spell, first autumn frost, last spring frost

-- Data Analysis
- The "analysis.py" evaluates data quality, produce descriptive statistic, and examines associations between rainfall and crop yield in Norway from 2001 to 2024.
- It calculates deviations from a composite rainfall index and compares yields under different rainfall conditions.
- Summary tables and visualizations are saved in "results/analysis" folder.


-- Running the agent

Create a .env file in the project root

'''
GEMINI_API_KEY=your-key-here
'''

Then, type from the project root

'''bash
uv run python -m agent.agent
'''

The agent answers in norwegian or english and only reports numbers returned by the functions in
agent/agent_tools.py. Models only exist for barley and oats. For wheat and rye and triticale it 
can report yearly yields.

Predictions for years the model has trained on come with a warning. Only 2024 is unseen.
A free API key can be made at https://aistudio.google.com. The free tier allows about
20 requests per day. Type 'quit' to exit.


-- Jupyter Notebooks
The notebooks are located in the folder jupyter_notebook/ and provide a documented workflow of the project. Run each notebook from top to bottom with the configured Python environment.

They should be executed in the following order:

1. data_preparation.ipynb: cleans, preprocesses data, engineer features, and integrates datasets.

2. data_analysis.ipynb: presents descriptive statistics, EDA, correlation analysis, visualization of associations.

3. modelling_evaluation.ipynb: model training, baseline comparison, performance evaluation, examine feature importance, and prediction analysis.

4. agent.ipynb: initializes the Gemini AI agent, tool calling, historical yield queries, weather analysis, yield prediction and error handling.
Running agent.ipynb requires internet connection and a valid Gemini API key configured in .env file.

Each notebook includes documented code, explanatory markdowns and interpretations of the results where applicable.


-- Project structure

main.py                    Runs the full pipeline
cleaning/
    cleaning_merge.py      Cleans the SSB yield data
    weather_variables.py   Downloads weather data, and builds yearly metrics
analysis/
    correlation.py         Variable selection, Pearson/Spearman correlations, heatmap
    analysis.py            Descriptive statistics and plots
    results.py             Feature importance, prediction-vs-actual and confusion matrix plots
tools/
    dataset.py             Dataset overview and standardization 
    models.py              Year-based splits, model training and evaluation
agent/
    agent.py               Gemini agent
    agent_tools.py         Data functions the agent can call
datasets/                  Raw, processed and agent data
jupyter_notebook/          Notebooks for each step
models/                    Saved models for barley and oats
results/
    analysis/              Analysis files and visualizations
    correlation/           Correlation files and heatmaps
    models/                Feature importance charts, prediction-vs-actual charts and confusion matrix charts


-- Data sources
-Statistisk sentralbyrå (SSB), table 04610: grain yields in kg per decare by county
-Norwegian Meteorological Institute (MET), Frost API: https://frost.met.no