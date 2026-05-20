import time
from environment import GridWorld
from agent import LLMAgent

def main():
    print("Initialising the Grid World Environment...")
    env = GridWorld()
    
    print("Initialising the LLM Agent...")
    agent = LLMAgent()
    
    print("Starting the simulation...")

    # Get the starting state
    obs = env.reset()
    
    # Safety feature: Prevent infinite loops and API bankruptcy
    max_steps = 20
    step_count = 0
    is_done = False
    
    while not is_done and step_count < max_steps:
        step_count += 1
        print(f"\n--- [Step {step_count}] ---")
        print(f" Observation:{obs}")
        
        # Agent processes the observation and picks an action
        action = agent.get_action(obs)
        print(f"Action Executed: {action}")
        
        # Environment processes the action and updates the state
        obs, is_done = env.step(action)
        
        # Pausing briefly so we can read the output step by step
        time.sleep(1.5)
        
    print("\nSimulation ended.")
    
    # Check why the loop ended
    if is_done:
        print("Result: SUCCESS! The agent reached the target.")
        # Print the final success observation
        print(f"Final State: {obs}")
    else:
        print(f"Result: TIMEOUT! Agent failed to complete the goal within {max_steps} steps.")

if __name__ == "__main__":
    main()