"""Utility functions for workflow formatting and display"""

from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.text import Text
from pathlib import Path
import yaml
import os

# Initialize Rich console
console = Console()


def load_config(config_name: str = "oracle_config.yaml"):
    """Load configuration from YAML file
    
    Args:
        config_name: Name of the config file in the config directory
        
    Returns:
        Configuration dictionary
    """
    config_path = Path(__file__).parent.parent / "config" / config_name
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def read_docs(docs_path: str):
    """Read all markdown files from docs folder
    
    Args:
        docs_path: Path to the documents folder
        
    Returns:
        List of tuples (filename, content)
    """    
    docs = []
    for file in os.listdir(docs_path):
        if file.endswith('.md'):
            with open(os.path.join(docs_path, file)) as f:
                docs.append((file, f.read()))
    return docs


def get_format(config: dict, format_key: str) -> dict:
    """Get format configuration by key
    
    Args:
        config: Configuration dictionary
        format_key: Key to retrieve from chat_format section
        
    Returns:
        Format configuration dictionary
    """
    return config['chat_format'][format_key]


def print_panel(content, config: dict, format_key: str, use_markdown: bool = False):
    """Print a formatted panel using config format
    
    Args:
        content: Content to display in the panel
        config: Configuration dictionary
        format_key: Key to retrieve format from config
        use_markdown: Whether to render content as markdown
    """
    fmt = get_format(config, format_key)
    icon = f"{fmt['icon']} " if 'icon' in fmt else ""
    
    display_content = Markdown(content) if use_markdown else Text(content, style=fmt.get('style', ''))
    
    console.print(Panel(
        display_content,
        title=f"[bold {fmt['color']}]{icon}{fmt['title']}[/bold {fmt['color']}]",
        border_style=fmt['color']
    ))


def print_rule(title: str, color: str):
    """Print a formatted rule separator
    
    Args:
        title: Title text for the rule
        color: Color style for the rule
    """
    console.print("\n")
    console.rule(f"[bold {color}]{title}[/bold {color}]", style=color)
    console.print()


def save_png(workflow, filename: str = "workflow.png", output_dir: str = "outputs"):
    """Save workflow graph as PNG image
    
    Args:
        workflow: Compiled workflow graph
        filename: Name of the output PNG file
        output_dir: Directory to save the file (relative to current working directory)
    """
    try:
        png_data = workflow.get_graph().draw_mermaid_png()
        output_path = Path.cwd() / output_dir / filename
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'wb') as f:
            f.write(png_data)
        
        console.print(f"\n[green]✓[/green] Workflow diagram saved to: {output_path}")
    except Exception as e:
        console.print(f"\n[yellow]⚠[/yellow] Could not save workflow diagram: {e}")


def run_wf(workflow, config: dict, example_config: dict, context_text: str = None, context_setter=None):
    """Run a single workflow example
    
    Args:
        workflow: Compiled workflow to execute
        config: Configuration dictionary
        example_config: Example configuration with title, color, and question
        context_text: Optional context text for evaluation (None or empty string means no context)
        context_setter: Optional callable to set context in the main module
        
    Returns:
        Final state after workflow execution
    """
    print_rule(example_config['title'], example_config['color'])
    
    # Always set context (either to provided text or empty string)
    if context_setter:
        context_setter(context_text if context_text else "")
    
    # Display context if provided
    if context_text:
        print_panel(f"Context: {context_text}", config, 'context_info')
        console.print()
    
    # Run workflow
    messages = [("human", example_config['question'])]
    state = workflow.invoke({"question": messages})
    
    # Display final result
    console.print("\n")
    fmt = get_format(config, 'workflow_complete')
    console.print(Panel(
        Text(f"Final Answer: {state['output']}", style=fmt.get('style', '')),
        title=f"[bold]{fmt['title']}[/bold]",
        border_style=example_config['color']
    ))
    
    return state
