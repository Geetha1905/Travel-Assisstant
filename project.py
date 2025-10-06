import pandas as pd
import openai
from transformers import pipeline
import warnings

# Ignore UserWarnings
warnings.filterwarnings("ignore", category=UserWarning, message="Boolean Series key will be reindexed")

# Load the dataset
df = pd.read_csv("/content/drive/MyDrive/Upgrad-course/Code/travel_dataset.csv")

# OpenAI API key setup
key_file_path = "/content/drive/MyDrive/Upgrad-course/Code/openai_key.txt"
with open(key_file_path, "r") as key_file:
        openai.api_key = key_file.read().strip()

#Loading Question-Answering pipeline
qa_pipeline = pipeline("question-answering", model="distilbert-base-cased-distilled-squad")

# Function to clean and convert cost values to float
def clean_and_convert_cost(cost):
    if isinstance(cost, str):
        # Remove dollar sign or "USD" and any other non-numeric characters
        cost = ''.join(filter(lambda x: x.isdigit() or x == '.', cost))
    return float(cost)

# Data cleaning and conversion
df["Duration (days)"] = pd.to_numeric(df["Duration (days)"], errors='coerce').fillna(0).astype(int)
df["Traveler age"] = pd.to_numeric(df["Traveler age"], errors='coerce').fillna(0).astype(int)
df['Accommodation cost'] = df['Accommodation cost'].apply(clean_and_convert_cost)
df['Transportation cost'] = df['Transportation cost'].apply(clean_and_convert_cost)

# Display the columns of the dataset
print(df.columns)

# Function to handle question-answering
def answer_query(question, context):
    response = qa_pipeline(question=question, context=context)
    print("\n",response)
    return response["answer"]

# Enhanced trip details function with LLM support
def find_trip_details(destination=None, traveler_name=None, duration=None, accommodation_type=None, transportation_type=None):
    """
    Fetch trip details based on destination, traveler name, duration, accommodation, and transportation type.
    Uses LLM for enhanced query resolution.
    """
    results = df.copy()

    # Filter based on the provided criteria
    if destination:
        results = results[results["Destination"].str.contains(destination, case=False, na=False)]
    if traveler_name:
        results = results[results["Traveler name"].str.contains(traveler_name, case=False, na=False)]
    if duration:
        results = results[results["Duration (days)"].between(duration-1, duration+1, inclusive='both')]
    if accommodation_type:
        results = results[results["Accommodation type"].str.contains(accommodation_type, case=False, na=False)]
    if transportation_type:
        results = results[results["Transportation type"].str.contains(transportation_type, case=False, na=False)]

    # Reset index and return the results
    results.reset_index(drop=True, inplace=True)

    if results.empty:
        return "No matching trips found. Would you like suggestions based on similar criteria?",0
    return results.to_dict(orient="records"),1

# Enhanced cost calculation with LLM
def calculate_total_cost(destination=None, traveler_name=None, accommodation_type=None, transportation_type=None):
    """
    Calculate the total cost (accommodation + transportation) for trips matching criteria.
    Uses LLM to explain or recommend alternatives if no exact matches found.
    """
    results,_ = find_trip_details(destination=destination, traveler_name=traveler_name, accommodation_type=accommodation_type, transportation_type=transportation_type)
    if isinstance(results, str):  # No matching trips
        return results,0

    total_cost = sum(item["Accommodation cost"] + item["Transportation cost"] for item in results)
    return (f"Total cost for trips: ${total_cost}") , 1

# Define a more advanced function to fetch top N expensive trips
def find_top_expensive_trips(destination=None, duration=None, accommodation_type=None, top_n=3):
    """
    Find the top N most expensive trips based on destination, duration, and accommodation type.
    Results are sorted by total cost (Accommodation + Transportation).
    """
    results = df.copy()

    # Apply filters
    if destination:
        results = results[results["Destination"].str.contains(destination, case=False, na=False)]
    if duration:
        results = results[results["Duration (days)"].between(duration-1, duration+1, inclusive='both')]
    if accommodation_type:
        results = results[results["Accommodation type"].str.contains(accommodation_type, case=False, na=False)]

    # Sort by total cost (Accommodation + Transportation) in descending order
    results['Total Cost'] = results['Accommodation cost'] + results['Transportation cost']
    sorted_results = results.sort_values(by='Total Cost', ascending=False)

    # Select top N expensive trips
    top_results = sorted_results.head(top_n)

    if top_results.empty:
        return "No matching trips found. Would you like suggestions based on similar criteria?",0

    return top_results.to_dict(orient="records"),1

# Define a function to predict trip cost based on multiple factors
def predict_trip_cost(destination=None, duration=None, accommodation_type=None, transportation_type=None):
    """
    Predict the total cost for a trip based on destination, duration, accommodation type, and transportation type.
    It estimates based on existing patterns and cost averages.
    """
    results = df.copy()

    # Filter by criteria
    if destination:
        results = results[results["Destination"].str.contains(destination, case=False, na=False)]
    if duration:
        results = results[results["Duration (days)"].between(duration-1, duration+1, inclusive='both')]
    if accommodation_type:
        results = results[results["Accommodation type"].str.contains(accommodation_type, case=False, na=False)]
    if transportation_type:
        results = results[results["Transportation type"].str.contains(transportation_type, case=False, na=False)]

    # If no results are found, return a prediction based on averages
    if results.empty:
        return (f"Estimated cost for a {duration}-day trip to {destination} with {accommodation_type} and {transportation_type} is approximately $2000.") , 1

    # Calculate predicted cost by averaging similar trip costs
    avg_accommodation_cost = results["Accommodation cost"].mean()
    avg_transportation_cost = results["Transportation cost"].mean()

    predicted_cost = (avg_accommodation_cost + avg_transportation_cost) * duration
    return (f"Predicted cost for a {duration}-day trip to {destination} staying in {accommodation_type} and using {transportation_type} is approximately ${predicted_cost:.2f}.") , 1

# Define a function to filter trips based on budget and popularity
def find_popular_destinations(max_budget):
    """
    Find the most popular trip destinations within a budget of max_budget.
    """
    results = df.copy()

    # Calculate total cost
    results['Total Cost'] = results['Accommodation cost'] + results['Transportation cost']

    # Filter by budget constraint
    results = results[results['Total Cost'] <= max_budget]

    # If no results, return message
    if results.empty:
        return (f"No destinations found under a budget of ${max_budget}.") , 0

    # Group by destination and count occurrences (popularity)
    popular_destinations = results.groupby("Destination").size().reset_index(name='Count')

    # Sort by popularity (highest to lowest)
    popular_destinations_sorted = popular_destinations.sort_values(by='Count', ascending=False)

    return popular_destinations_sorted.head(5).to_dict(orient="records"),1

# AI Handler using OpenAI's function calling for dynamic query processing
def handle_user_query(user_query):
    """
    Use OpenAI's function calling API to process user queries and suggest alternatives when no exact match is found.
    """
    response = openai.ChatCompletion.create(
        model="gpt-4-0613",
        messages=[
            {"role": "system", "content": "You are a travel assistant. Answer queries based on travel data, and offer alternatives if no exact match is found."},
            {"role": "user", "content": user_query},
        ],
        functions=[
            {
                "name": "find_trip_details",
                "description": "Find trip details based on various criteria.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "destination": {"type": "string", "description": "Travel destination."},
                        "traveler_name": {"type": "string", "description": "Traveler's name."},
                        "duration": {"type": "integer", "description": "Duration of the trip in days."},
                        "accommodation_type": {"type": "string", "description": "Type of accommodation."},
                        "transportation_type": {"type": "string", "description": "Type of transportation."},
                    },
                },
            },
            {
                "name": "calculate_total_cost",
                "description": "Calculate the total cost of trips matching certain criteria.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "destination": {"type": "string", "description": "Travel destination."},
                        "traveler_name": {"type": "string", "description": "Traveler's name."},
                        "accommodation_type": {"type": "string", "description": "Type of accommodation."},
                        "transportation_type": {"type": "string", "description": "Type of transportation."},
                    },
                },
            },
            {
                "name": "find_top_expensive_trips",
                "description": "Find the top N most expensive trips based on destination, duration, and accommodation type.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "destination": {"type": "string", "description": "Destination of the trip."},
                        "duration": {"type": "integer", "description": "Duration of the trip in days."},
                        "accommodation_type": {"type": "string", "description": "Type of accommodation (e.g., 'Hotel', 'Resort')."},
                        "top_n": {"type": "integer", "description": "Number of top trips to return."}
                    },
                    "required": ["top_n"]
                },
            },
            {
                "name": "predict_trip_cost",
                "description": "Predict the total cost for a trip based on destination, duration, accommodation type, and transportation type.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "destination": {"type": "string","description": "Destination of the trip (e.g., 'Paris', 'Tokyo')."},
                        "duration": { "type": "integer","description": "Duration of the trip in days."},
                        "accommodation_type": { "type": "string","description": "Type of accommodation (e.g., 'Hotel', 'Hostel')."},
                        "transportation_type": {"type": "string","description": "Type of transportation (e.g., 'Plane', 'Train')."}
                    },
                    "required": ["destination", "duration", "accommodation_type", "transportation_type"]
                }
            },
            {
                "name": "find_popular_destinations",
                "description": "Find the most popular trip destinations within a budget of max_budget.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "max_budget": {"type": "integer","description": "The maximum budget available for the trip."
                        }
                    },
                    "required": ["max_budget"]
                }
            },
        ],
    )

    message = response["choices"][0]["message"]
    if "function_call" in message:
        func_name = message["function_call"]["name"]
        func_args = eval(message["function_call"]["arguments"])
        if func_name == "find_trip_details":
            chat_reponse,code = find_trip_details(**func_args)
        elif func_name == "calculate_total_cost":
            chat_reponse,code = calculate_total_cost(**func_args)
        elif func_name == "find_top_expensive_trips":
            chat_reponse,code = find_top_expensive_trips(**func_args)
        elif func_name == "predict_trip_cost":
            chat_reponse,code = predict_trip_cost(**func_args)
        elif func_name == "find_popular_destinations":
            chat_reponse,code = find_popular_destinations(**func_args)
        else:
            context = df.to_string(index=False, justify="left")
            return answer_query(question=user_query, context=context)
    else:
      context = df.to_string(index=False, justify="left")
      return answer_query(question=user_query, context=context)

    if code == 0 :
        context = df.to_string(index=False, justify="left")
        return answer_query(question=user_query, context=context)
    return chat_reponse

if __name__ == "__main__":

    print("Queries and its answer generates by the chatbox")

    # Example query 1: User queries for trips to Tokyo lasting 6 days
    user_query_1 = "What are the trip details for Tokyo lasting 6 days?"
    response_1 = handle_user_query(user_query_1)
    print("Query-1")
    print(user_query_1)
    for index, item in enumerate(response_1, 1):
        print(f"{index}. {item}")


    # Example query 2: User wants to know total cost for trips to Paris with accommodation type 'Hotel'
    user_query_2 = "What is the total cost for trips to Paris with hotel accommodation?"
    response_2 = handle_user_query(user_query_2)
    print("Query-2")
    print(user_query_2)
    print(response_2)

    # Example query 3: User wants to know the top 3 most expensive trips to Paris with a 7-day duration and hotel
    user_query_3 = "Give me the top 3 most expensive trips to Paris with a 7-day duration and hotel."
    response_3 = handle_user_query(user_query_3)
    print("Query-3")
    print(user_query_3)
    for index, item in enumerate(response_3, 1):
        print(f"{index}. {item}")

    # Example query 4: User wants to predict the cost for a 7-day trip to Tokyo with luxury hotel and first-class flights
    user_query_4 = "What is the predicted cost for a 7-day trip to Tokyo if I stay in a luxury hotel and use first-class flights?"
    response_4 = handle_user_query(user_query_4)
    print("Query-4")
    print(user_query_4)
    print(response_4)

    # Example query 5: User wants to know the most popular trip destinations among travelers with a budget under $1500
    user_query_5 = "What are the most popular trip destinations among travelers with a budget under $1500?"
    response_5 = handle_user_query(user_query_5)
    print("Query-5")
    print(user_query_5)
    for index, item in enumerate(response_5, 1):
        print(f"{index}. {item}")

    # Example query 6: User wants to know the most used transportation type for Paris trip
    user_query_6 = "What is the most used transportation type for Paris trip?"
    response_6 = handle_user_query(user_query_6)
    print("Query-6")
    print(user_query_6)
    print(response_6)