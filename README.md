# Travel AI Assistant 🤖

## Overview
The **Travel AI Assistant** is a Python-based system designed to help users plan their trips. It provides detailed insights into travel costs, trip recommendations, and popular destinations. By integrating advanced AI models like OpenAI’s GPT-4 and Hugging Face’s Question-Answering model, the assistant dynamically responds to user queries and offers actionable travel suggestions.

This project processes a dataset containing trip details such as destination, accommodation type, transportation cost, and more. It can:
- Answer user queries.
- Offer travel recommendations.
- Predict trip costs.
- Calculate total trip expenses.

---
### Please refer the Travel AI Assistant for the Project Documentation ### 🌟

`Travel AI Assistant.pdf`

### Please refer the Jupiter notebook for already executed code and outputs ### 🌟

`Project.ipynb`

## How to Run the Project ⚙️

### Step 1: Install Dependencies📜
Before running the script, install the necessary dependencies using the `requirements.txt` file.

pip install -r requirements.txt

### Step 2: Modify File Paths📜

Open the Python file `project.py` and change the path where the dataset file is stored. Ensure that the correct CSV file path is used for reading data.
For example, modify this line to reflect the correct path to your dataset:

df = pd.read_csv("path/to/your/travel_dataset.csv")

Also change the path for fetching th openai key which you have,

key_file_path = "/content/drive/MyDrive/Upgrad-course/Code/openai_key.txt"

### Step 3: Run the Python Script📜

Once the dependencies are installed and the file paths are set correctly, you can run the script:

python project.py

