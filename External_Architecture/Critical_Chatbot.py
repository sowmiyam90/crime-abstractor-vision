import os
import streamlit as st
import google.generativeai as genai
import requests
import wikipedia

# ==========================================
# Tool Functions
# ==========================================
def fetch_weather(city: str) -> str:
    """Fetch weather information for a given city using OpenWeatherMap API."""
    # Note: Using the original API key string from chatbot.py. 
    # If this is invalid, it returns the error gracefully.
    api_key = os.getenv("OPENWEATHER_API_KEY", "")
    url = f'http://api.openweathermap.org/data/2.5/weather?q={city}&appid={api_key}&units=metric'
    try:
        response = requests.get(url)
        if response.status_code == 200:
            data = response.json()
            weather = data['weather'][0]['description']
            temp = data['main']['temp']
            return f"The weather in {city} is currently {weather} with a temperature of {temp} degrees Celsius."
        else:
            return f"Sorry, couldn't fetch weather right now (Status code: {response.status_code})"
    except Exception as e:
        return f"Weather Network Error: {e}"

def fetch_random_fact() -> str:
    """Fetch a random useless fact from the API."""
    try:
        response = requests.get('https://uselessfacts.jsph.pl/random.json?language=en')
        if response.status_code == 200:
            return response.json().get('text', "No text found")
        else:
            return f"Couldn't fetch a fact right now (Status code: {response.status_code})"
    except Exception as e:
        return f"Fact Network Error: {e}"

def fetch_wikipedia_summary(query: str) -> str:
    """Fetch a summary from Wikipedia for a given search query."""
    try:
        return wikipedia.summary(query, sentences=2)
    except wikipedia.exceptions.DisambiguationError:
        return f"Multiple results found for '{query}'. Be more specific."
    except wikipedia.exceptions.PageError:
        return f"No Wikipedia results found for '{query}'."
    except Exception as e:
        return f"Wikipedia Query Error: {e}"

# ==========================================
# Streamlit & Gemini Setup
# ==========================================
st.set_page_config(page_title="Critical Helper AI", page_icon="🛡️", layout="centered")

st.title("🛡️ Crime Abstractor: Critical Helper AI")
st.markdown("Powered by **Gemini**. I can answer general questions, check weather, give facts, and search Wikipedia!")

# Configure Gemini
api_key = os.getenv("GEMINI_API_KEY", "")
genai.configure(api_key=api_key)

# The tools we provide to Gemini so it can fetch specific real-world data
tool_functions = [fetch_weather, fetch_random_fact, fetch_wikipedia_summary]

# Define the system prompt
system_instruction = (
    "You are the Critical Helper chatbot for the Crime Abstractor project. "
    "You act as a vigilant safety and information assistant. "
    "You can invoke the provided tools to answer user queries about Wikipedia, the Weather, or random trivia."
)

# Initialize Session State
if "chat_session" not in st.session_state:
    model = genai.GenerativeModel(
        model_name="gemini-flash-latest",
        tools=tool_functions,
        system_instruction=system_instruction
    )
    # Start chat with automatic function calling enabled!
    st.session_state.chat_session = model.start_chat(enable_automatic_function_calling=True)
    
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat Input & Response Handling
if prompt := st.chat_input("Ask the Critical Helper a question or command..."):
    # Render user prompt
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Render Assistant Response
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        # Ensure we capture loading states if it queries tools
        with st.spinner("Analyzing and checking systems..."):
            try:
                response = st.session_state.chat_session.send_message(prompt)
                ai_text = response.text
            except Exception as e:
                ai_text = f"🚨 **Error:** Unable to process request. ({str(e)})"
            
        message_placeholder.markdown(ai_text)
        
    st.session_state.messages.append({"role": "assistant", "content": ai_text})
