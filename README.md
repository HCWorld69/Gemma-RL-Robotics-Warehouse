# 🤖 Gemma RL Robotics: Warehouse Pathfinding

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://python.org)
[![llama.cpp](https://img.shields.io/badge/llama.cpp-Backend-orange?logo=c%2B%2B&logoColor=white)](https://github.com/ggerganov/llama.cpp)
[![Model](https://img.shields.io/badge/Model-Gemma--4--26B-green?logo=google&logoColor=white)](https://ai.google.dev/gemma)

This project demonstrates how to use **In-Context Reinforcement Learning** to teach a local LLM (Google's Gemma) how to act as a **Motion Planner** for a 2D warehouse robot.

Instead of heavy neural network weight updates, the model is prompted with a 2D grid containing obstacles (shelves) and must write a raw Python pathfinding algorithm (like A* or BFS) from scratch to navigate from a start coordinate to a target coordinate.

The custom physics environment executes the code securely, visualizes the trajectory, and provides text-based feedback (e.g., "CRASH! Robot hit a shelf at step 4") to the model so it can improve its logic in the next iteration.

## 🚀 Getting Started

1. **Clone the repository:**
   ```bash
   git clone https://github.com/HCWorld69/Gemma-RL-Robotics-Warehouse.git
   cd Gemma-RL-Robotics-Warehouse
   ```

2. **Run the simulation:**
   ```bash
   ./run.sh --iterations 5
   ```
   *(Ensure you have a quantized Gemma `.gguf` model downloaded and update the path in `main.py` if needed).*

## 🧩 Architecture
- **`env/warehouse.py`**: The 2D grid physics engine and trajectory validator.
- **`agent/gemma_agent.py`**: The local `llama-cpp-python` inference engine.
- **`rl/loop.py`**: The reinforcement learning loop that handles prompting, execution, and feedback generation.