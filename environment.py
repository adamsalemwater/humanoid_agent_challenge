from typing import Tuple, Dict, Any

class GridWorld:
    def __init__(self, width: int = 5, height: int = 5):
        self.width = width
        self.height = height
        # (x, y) coordinates. (0,0) is top-left.
        self.target_pos = (4, 4)
        # Adding a simple wall in the middle to test navigation
        self.walls = {(2, 2), (2, 3), (3, 2)} 
        self.agent_pos = (0, 0)
        self.is_done = False

    def reset(self) -> str:
        """Resets the environment and returns the initial observation."""
        self.agent_pos = (0, 0)
        self.is_done = False
        return self._get_observation()

    def _get_observation(self, feedback: str = "") -> str:
        """Translates the grid state into a text prompt for the LLM."""
        x, y = self.agent_pos
        
        # Determine what is adjacent to the agent
        surroundings = []
        directions = {
            "North": (x, y - 1),
            "South": (x, y + 1),
            "East": (x + 1, y),
            "West": (x - 1, y)
        }

        for dir_name, (nx, ny) in directions.items():
            if nx < 0 or nx >= self.width or ny < 0 or ny >= self.height:
                surroundings.append(f"{dir_name}: Boundary Wall")
            elif (nx, ny) in self.walls:
                surroundings.append(f"{dir_name}: Wall")
            elif (nx, ny) == self.target_pos:
                surroundings.append(f"{dir_name}: Target (Key)")
            else:
                surroundings.append(f"{dir_name}: Empty path")

        obs = f"Current Position: {self.agent_pos}. Grid size: {self.width}x{self.height}.\n"
        obs += "Surroundings:\n- " + "\n- ".join(surroundings)
        
        # Include feedback if an action failed
        if feedback:
            obs = f"System Feedback: {feedback}\n\n" + obs
            
        return obs

    def step(self, action: str) -> Tuple[str, bool]:
        """
        Executes the action. 
        Returns: (observation_string, is_done_boolean)
        """
        if self.is_done:
            return "The task is already completed.", True

        action = action.lower().strip()
        x, y = self.agent_pos
        feedback = ""

        # Map actions to coordinate changes
        moves = {
            "move_north": (x, y - 1),
            "move_south": (x, y + 1),
            "move_east": (x + 1, y),
            "move_west": (x - 1, y)
        }

        if action in moves:
            nx, ny = moves[action]
            # Check collisions
            if nx < 0 or nx >= self.width or ny < 0 or ny >= self.height:
                feedback = "Action failed. You bumped into the boundary."
            elif (nx, ny) in self.walls:
                feedback = "Action failed. You bumped into a wall."
            else:
                # Valid move
                self.agent_pos = (nx, ny)
                feedback = f"Successfully moved to {self.agent_pos}."
        elif action == "grab":
            if self.agent_pos == self.target_pos:
                self.is_done = True
                return "Success! You grabbed the target. Goal completed.", True
            else:
                feedback = "Action failed. Nothing to grab here."
        else:
            feedback = f"Invalid action '{action}'. Valid actions are: move_north, move_south, move_east, move_west, grab."

        # Return the new state
        return self._get_observation(feedback), self.is_done