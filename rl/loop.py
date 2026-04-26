import ast
from env.warehouse import WarehouseEnv, execute_strategy
from agent.gemma_agent import GemmaAgent, extract_function

def check_python_modules(code_string: str) -> tuple[bool, str]:
    try:
        tree = ast.parse(code_string)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                return False, "Importing external modules is not allowed."
        return True, "Safe."
    except SyntaxError as e:
        return False, f"Syntax Error: {str(e)}"

def create_locked_down_function(code_string: str):
    local_env = {}
    exec(code_string, {"__builtins__": __builtins__}, local_env)
    if "navigate" not in local_env:
        raise ValueError("Function 'navigate' not found in generated code.")
    return local_env["navigate"]

def in_context_rl_loop(agent: GemmaAgent, iterations: int = 10):
    env = WarehouseEnv()
    
    base_prompt = f"""
You are a motion planner for a warehouse robot. Write a Python function to navigate a 2D grid from a start coordinate to a target coordinate.
You cannot import any libraries (no numpy, no heapq). Write the algorithm from scratch (e.g. Breadth-First Search or A*).

You are given:
- grid: a list of lists of integers (0 = empty aisle, 1 = solid shelf/obstacle)
- start: a tuple (row, col) indicating your starting position
- target: a tuple (row, col) indicating the goal position

Return a list of tuples representing the path. The first tuple must be `start` and the last must be `target`.
Every step in the path must move exactly 1 block horizontally or vertically (no diagonals).
Do not step on any `1`s (obstacles) or go outside the grid boundaries (0 to 7).

Output your function in backticks like this:
```python
def navigate(grid, start, target):
    # Your pathfinding logic here
    # Example hardcoded path format: return [(0,0), (0,1), (0,2)...]
    return path
```
"""

    current_prompt = base_prompt.strip()
    best_steps = -1
    best_strategy = ""

    for i in range(iterations):
        print(f"\n========== ITERATION {i+1} ==========")
        print("Agent is computing pathfinding algorithm...")
        
        response_text = agent.generate_strategy(current_prompt, max_tokens=800)
        function_code = extract_function(response_text)
        
        if not function_code:
            feedback = "Feedback: Failed to extract python code. Ensure you provide it inside ```python blocks."
            print("Failed to extract function.")
            current_prompt += f"\n\n{feedback}"
            continue
            
        print("Generated Navigation Logic:\n" + "-"*40)
        print(function_code)
        print("-" * 40)
        
        is_safe, error_msg = check_python_modules(function_code)
        if not is_safe:
            feedback = f"Feedback: Syntax/Safety error. {error_msg}"
            print(f"Safety/Syntax check failed: {error_msg}")
            current_prompt += f"\n\n{feedback}"
            continue
            
        try:
            strategy_fn = create_locked_down_function(function_code)
        except Exception as e:
            feedback = f"Feedback: Compilation error: {str(e)}"
            print(f"Compilation error: {e}")
            current_prompt += f"\n\n{feedback}"
            continue
            
        print("Executing trajectory in Warehouse Sim...")
        success, feedback, steps, path = execute_strategy(strategy_fn, env, timeout=5)
        
        print(f"Result - Success: {success}, Valid Steps Taken: {steps}")
        print(f"Feedback provided to model: {feedback}")
        
        if path:
            print("\nVisualizing trajectory:")
            print(env.pretty_print(path))
            
        if steps > best_steps:
            best_steps = steps
            best_strategy = function_code

        if success:
            print("🎉 SUCCESS! The robot found a safe path to the target! 🎉")
            break
            
        current_prompt = base_prompt.strip() + f"\n\nPrevious Attempt:\n```python\n{function_code}\n```\n{feedback}\n\nPlease try again and fix the issues in your logic."

    print("\n========== RL LOOP FINISHED ==========")
    print(f"Most valid steps taken: {best_steps}")
    if best_strategy:
        print("Best Strategy found:\n", best_strategy)
