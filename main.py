import argparse
import sys
from agent.gemma_agent import GemmaAgent
from rl.loop import in_context_rl_loop

def main():
    parser = argparse.ArgumentParser(description="Warehouse Robot Pathfinding RL")
    parser.add_argument(
        "--model_path", 
        type=str, 
        default="/home/harshchandra/Documents/OpenSourceModels/Ollama_gemmaQ5_K_M/models/gguf/google_gemma-4-26B-A4B-it-Q5_K_M.gguf",
        help="Path to the .gguf model file"
    )
    parser.add_argument("--iterations", type=int, default=5, help="Number of RL iterations")
    args = parser.parse_args()

    print(f"Initializing Warehouse Simulator using model: {args.model_path}")
    
    try:
        agent = GemmaAgent(model_path=args.model_path, n_ctx=4096, n_gpu_layers=-1)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        sys.exit(1)
        
    print("\nStarting In-Context RL Motion Planning Loop...")
    in_context_rl_loop(agent, iterations=args.iterations)

if __name__ == "__main__":
    main()

