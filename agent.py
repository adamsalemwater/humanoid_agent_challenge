import os
import json
from dotenv import load_dotenv
import google.generativeai as genai

# Load the API key from your .env file
load_dotenv()

class LLMAgent:
    def __init__(self):
        # Configuring the Gemini API
        genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
        
        # The System Instruction acts as the rulebook
        system_instruction = """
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
        
        # Initialising the model 
        self.model = genai.GenerativeModel(
            model_name="gemini-2.5-flash",
            system_instruction=system_instruction
        )
        
        # Start a chat session so the agent remembers its past steps
        self.chat = self.model.start_chat(history=[])

    def get_action(self, observation: str) -> str:
        """
        Takes the environment text, passes it to Gemini, and extracts the action.
        """
        prompt = f"Observation:\n{observation}"
        
        try:
            # Call Gemini, enforcing JSON output
            response = self.chat.send_message(
                prompt,
                generation_config=genai.GenerationConfig(
                    response_mime_type="application/json", 
                    temperature=0.2 
                )
            )
            
            # Parse the JSON response
            reply_text = response.text
            parsed_json = json.loads(reply_text)
            
            print(f"\nAgent Thinking: {parsed_json.get('reasoning', 'No reasoning provided.')}")
            
            return parsed_json.get("action", "unknown_action")
            
        except Exception as e:
            print(f"Error calling LLM: {e}")
            return "error"