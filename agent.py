import os
import json
from dotenv import load_dotenv
from openai import OpenAI

# Load the API key from .env file
load_dotenv()

class LLMAgent:
    def __init__(self):
        # Initialising OpenAI client with the API key from environment variables
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        
        # self.system_prompt is the initial instruction we give to the LLM to set up the scenario and rules of the environment.
        self.system_prompt = """
        You are an intelligent agent trapped in a 2D grid world. 
        Your goal is to find and grab the Target (Key).
        
        You will be given an observation of your surroundings. 
        You must choose one of the following actions:
        - move_north
        - move_south
        - move_east
        - move_west
        - grab
        
        You MUST respond in strict JSON format with a single key "action" and a brief "reasoning".
        Example:
        {
            "reasoning": "The target is to the East, but there is a wall. I will move North to go around it.",
            "action": "move_north"
        }
        """
        
        # We store the history so the agent remembers what it just did
        self.history = [
            {"role": "system", "content": self.system_prompt}
        ]

    def get_action(self, observation: str) -> str:
        """
        Takes the environment text, passes it to the LLM, and extracts the action.
        """
        # Adding new observation to the history so the LLM has full context of what's currently happening
        self.history.append({"role": "user", "content": f"Observation:\n{observation}"})
        
        try:
            # Calling Open AI API
            response = self.client.chat.completions.create(
                model="gpt-4o-mini", 
                messages=self.history,
                # Pure JSON output with no extra text
                response_format={"type": "json_object"}, 
                # Low temeperature to keep the responses as logical as possible to reduce hallucinations
                temperature=0.2 
            )
            
            # Extracting the text and parsing the JSON content
            reply_text = response.choices[0].message.content
            
            # Store the assistant's reply in history so it remembers its own past thoughts
            self.history.append({"role": "assistant", "content": reply_text})
            
            parsed_json = json.loads(reply_text)
            
            # Printing the reasoning to the terminal
            print(f"\nAgent Thinking: {parsed_json.get('reasoning', 'No reasoning provided.')}")
            
            return parsed_json.get("action", "unknown_action")
            
        except Exception as e:
            print(f"Error calling LLM: {e}")
            # If the API fails, we return an invalid action so the loop doesn't crash
            return "error"