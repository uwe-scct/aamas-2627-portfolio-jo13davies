from aamaslib.ca.rendering import GridRenderer
from aamaslib.ca.utils import setup_logger
from aamaslib.ca.algos import RULE_REGISTRY
from envs.cellular_env import CellularEnvironment 
from algos.conway import ConwayRule
import logging 


logger = setup_logger("__main__", level=logging.INFO)

if __name__ == "__main__":


    # Create renderer for visualisation, mode can be "display" or "gif"
    # renderer = GridRenderer(mode="gif", fps=5)
    # renderer = GridRenderer(mode="display", pause_ms=100)
    renderer = GridRenderer(mode="gif", pause_ms=1000)

    #name of the environment shape defined in the yaml file
    env_shape = "grid"

    # Create environment from config file
    env = CellularEnvironment.from_yaml('config/cellular_env.yaml',env_shape=env_shape, 
    render_mode="human", renderer=renderer)

    # Run simulation
    # 1. Reset environment to initial state
    env.reset()
    # 2. Render initial state
    env.render()

    # 3. Step through the environment for a number of iterations 
    # rules = {"conway":ConwayRule()}

    # TODO 1: Register Conway rule in RULE_REGISTRY
    
    RULE_REGISTRY['Conway_B3_S23'] = ConwayRule()

    rules = list(RULE_REGISTRY.values())  # Convert to list

    n = 30 # Total number of iterations
    d = 10  # Change rule every d iterations/steps

    current_rule_idx = -1

    for step in range(n):

        
        
        # Calculate which rule to use based on current step, a logic to "switch" rules periodically

        rule_idx = (step // d) % len(rules)

        # Change rule every d iterations
        if rule_idx != current_rule_idx:
            env.set_rule(rules[rule_idx])
            current_rule_idx = rule_idx

        # Take a step in the environment
        # The step function returns the new grid state, whether the simulation is terminated or truncated, and additional info
        grid, terminated, truncated, info = env.step()

        # Render the new state
        env.render()

        # TODO 2: Extract and log simulation metrics
        
        iteration = info['iteration']
        live_cells = info['live_cells']
        logger.info(f"Step {step}: Iteration {iteration}, Live cells: {live_cells}")

        logger.debug(f"Current rule: {info.get('rule_name', 'unknown')}")


        if terminated or truncated:
            break


    env.renderer.save_gif("simulation.gif")
    env.close()
