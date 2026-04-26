import multiprocessing
from typing import List, Tuple, Callable

class WarehouseEnv:
    """
    A 2D Grid Environment representing a warehouse.
    0 = Empty aisle
    1 = Shelf (Obstacle)
    """
    def __init__(self):
        # 8x8 grid
        self.grid = [
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 1, 0, 1, 1, 1, 0],
            [0, 1, 1, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 1, 1, 1, 0],
            [0, 1, 1, 0, 1, 0, 0, 0],
            [0, 1, 1, 0, 1, 0, 1, 0],
            [0, 0, 0, 0, 1, 0, 1, 0],
            [0, 0, 1, 0, 0, 0, 1, 0]
        ]
        self.start = (0, 0)
        self.target = (7, 7)

    def validate_path(self, path: List[Tuple[int, int]]) -> Tuple[bool, str, int]:
        """
        Validates if the provided path is safe and reaches the target.
        Returns: (Success Boolean, Feedback String, Number of Valid Steps)
        """
        if not path or len(path) == 0:
            return False, "The path is empty.", 0
            
        if path[0] != self.start:
            return False, f"The path must start at {self.start}, but it started at {path[0]}.", 0
            
        valid_steps = 0
        
        for i in range(len(path)):
            r, c = path[i]
            
            # 1. Bounds check
            if r < 0 or r >= 8 or c < 0 or c >= 8:
                return False, f"Robot fell off the map at step {i} coordinate ({r}, {c}). Keep row and col between 0 and 7.", valid_steps
                
            # 2. Obstacle check
            if self.grid[r][c] == 1:
                return False, f"CRASH! Robot hit a shelf at step {i} coordinate ({r}, {c}). Check the grid for 1s.", valid_steps
                
            # 3. Continuity check (Manhattan distance must be exactly 1)
            if i > 0:
                prev_r, prev_c = path[i-1]
                dist = abs(r - prev_r) + abs(c - prev_c)
                if dist != 1:
                    return False, f"Robot teleported or stayed still from ({prev_r}, {prev_c}) to ({r}, {c}). It can only move exactly 1 step up, down, left, or right.", valid_steps
                    
            valid_steps += 1
            
            # Check target reached
            if (r, c) == self.target:
                return True, f"Target reached in {valid_steps} steps!", valid_steps
                
        return False, f"Path ended at {path[-1]} without reaching target {self.target}.", valid_steps

    def pretty_print(self, path=None):
        """Prints the grid for visualization."""
        path_set = set(path) if path else set()
        output = ""
        for r in range(8):
            row_str = ""
            for c in range(8):
                if (r, c) == self.start:
                    row_str += "S "
                elif (r, c) == self.target:
                    row_str += "T "
                elif (r, c) in path_set:
                    row_str += "• "
                elif self.grid[r][c] == 1:
                    row_str += "█ "
                else:
                    row_str += ". "
            output += row_str.strip() + "\n"
        return output

def _strategy_runner(strategy, grid, start, target, return_dict):
    try:
        res = strategy(grid, start, target)
        return_dict['result'] = res
    except Exception as e:
        return_dict['error'] = str(e)

def execute_strategy(strategy: Callable, env: WarehouseEnv, timeout: int = 10) -> Tuple[bool, str, int, List[Tuple[int, int]]]:
    """Execute strategy with multiprocessing timeout."""
    manager = multiprocessing.Manager()
    return_dict = manager.dict()
    p = multiprocessing.Process(target=_strategy_runner, args=(strategy, env.grid, env.start, env.target, return_dict))
    
    p.start()
    p.join(timeout)
    
    if p.is_alive():
        p.terminate()
        p.join()
        return False, "Timeout: The pathfinding algorithm took longer than 10 seconds (infinite loop?).", 0, []

    if 'error' in return_dict:
        return False, f"Runtime Error: {return_dict['error']}", 0, []
        
    if 'result' not in return_dict:
        return False, "Function did not return a result.", 0, []
        
    path = return_dict['result']
    
    if not isinstance(path, list):
        return False, f"Function returned {type(path)} instead of a list of tuples.", 0, []
        
    success, feedback, steps = env.validate_path(path)
    return success, feedback, steps, path
