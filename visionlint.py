#!/usr/bin/env python3
"""visionlint - Screenshot-based UI reviewer using Ollama vision models."""

import argparse
import base64
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import requests
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.markdown import Markdown

__version__ = "0.1.0"

console = Console()

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
SUPPORTED_FORMATS = {".png", ".jpg", ".jpeg", ".webp"}
KNOWN_VISION_MODELS = [
    "llava",
    "llava-llama3",
    "bakllava",
    "moondream",
    "minicpm-v",
    "qwen2-vl",
    "qwen2.5-vl",
]

SYSTEM_PROMPT_CHECK = """You are an expert UI/UX reviewer analyzing a screenshot of a user interface.
Identify specific issues in these categories:

1. LAYOUT: Check alignment, spacing consistency, visual balance, overflow
2. TYPOGRAPHY: Font consistency, readability, text hierarchy, truncation
3. COLOR: Contrast ratios, accessibility (WCAG), color consistency
4. COMPONENTS: Button clarity, form labels, navigation, visual hierarchy
5. GENERAL: Overall impression, most critical issue, quick wins

For each issue found:
- Describe WHERE it is (top-left, center, etc.)
- Describe WHAT the issue is
- Rate severity: HIGH / MEDIUM / LOW
- Suggest a FIX

If the UI looks good, say so and note what works well.
Be specific and actionable. Reference positions in the image."""

SYSTEM_PROMPT_CHECK_FOCUSED = """You are an expert UI/UX reviewer analyzing a screenshot of a user interface.
Focus ONLY on the {category} category:

{description}

For each issue found:
- Describe WHERE it is (top-left, center, etc.)
- Describe WHAT the issue is
- Rate severity: HIGH / MEDIUM / LOW
- Suggest a FIX

If this aspect of the UI looks good, say so and note what works well.
Be specific and actionable. Reference positions in the image."""

FOCUS_DESCRIPTIONS = {
    "layout": "LAYOUT: Check alignment, spacing consistency, visual balance, overflow, margins, padding, grid alignment, element positioning",
    "typography": "TYPOGRAPHY: Font consistency, readability, text hierarchy, truncation, font sizes, line height, letter spacing, font weight usage",
    "color": "COLOR & CONTRAST: Contrast ratios, accessibility (WCAG AA/AAA), color consistency, palette harmony, text readability against backgrounds",
    "components": "COMPONENTS: Button clarity, form labels, navigation patterns, visual hierarchy, interactive element states, CTAs, icons, cards",
}

SYSTEM_PROMPT_COMPARE = """You are comparing two UI screenshots. Analyze the differences:
1. What changed between the two versions?
2. Which version is better and why?
3. Are there any regressions (things that got worse)?
4. What improvements were made?
Be specific about positions and elements."""


def get_ollama_host(host_override: str | None = None) -> str:
    """Return the Ollama API base URL."""
    if host_override:
        return host_override.rstrip("/")
    return OLLAMA_HOST.rstrip("/")


def get_installed_models(host: str) -> list[dict]:
    """Fetch the list of installed Ollama models."""
    try:
        resp = requests.get(f"{host}/api/tags", timeout=10)
        resp.raise_for_status()
        return resp.json().get("models", [])
    except requests.ConnectionError:
        console.print(
            f"[red]Cannot connect to Ollama at {host}[/red]\n"
            "Make sure Ollama is running: [bold]ollama serve[/bold]"
        )
        sys.exit(1)
    except Exception as e:
        console.print(f"[red]Error fetching models: {e}[/red]")
        sys.exit(1)


def find_vision_model(host: str) -> str | None:
    """Auto-detect an installed vision-capable model."""
    models = get_installed_models(host)
    model_names = [m.get("name", "") for m in models]

    # Check each known vision model family against installed models
    for vision_prefix in KNOWN_VISION_MODELS:
        for name in model_names:
            # Match "llava", "llava:latest", "llava:13b", "llava-llama3:latest" etc.
            base = name.split(":")[0]
            if base == vision_prefix or base.startswith(vision_prefix):
                return name

    return None


def list_vision_models(host: str) -> list[str]:
    """List all installed models that are likely vision-capable."""
    models = get_installed_models(host)
    vision = []
    for m in models:
        name = m.get("name", "")
        base = name.split(":")[0]
        for prefix in KNOWN_VISION_MODELS:
            if base == prefix or base.startswith(prefix):
                vision.append(name)
                break
    return vision


def resolve_model(model_override: str | None, host: str) -> str:
    """Resolve which vision model to use."""
    if model_override:
        return model_override

    model = find_vision_model(host)
    if not model:
        console.print(
            "[red]No vision model found.[/red]\n"
            "Install one with: [bold]ollama pull llava[/bold]\n\n"
            "Known vision models: "
            + ", ".join(KNOWN_VISION_MODELS)
        )
        sys.exit(1)
    return model


def load_image(path: str) -> tuple[str, int, str]:
    """Load an image file and return (base64_data, file_size_bytes, dimensions_str)."""
    p = Path(path)
    if not p.exists():
        console.print(f"[red]File not found: {path}[/red]")
        sys.exit(1)

    suffix = p.suffix.lower()
    if suffix not in SUPPORTED_FORMATS:
        console.print(
            f"[red]Unsupported format: {suffix}[/red]\n"
            f"Supported: {', '.join(sorted(SUPPORTED_FORMATS))}"
        )
        sys.exit(1)

    data = p.read_bytes()
    b64 = base64.b64encode(data).decode("utf-8")
    size = len(data)

    # Try to get dimensions via Pillow
    dims = get_image_dimensions(p)

    return b64, size, dims


def get_image_dimensions(path: Path) -> str:
    """Try to get image dimensions. Returns a string like '1920x1080' or file size."""
    try:
        from PIL import Image

        with Image.open(path) as img:
            w, h = img.size
            return f"{w}x{h}"
    except ImportError:
        pass
    except Exception:
        pass

    # Fallback: just report file size
    size = path.stat().st_size
    return format_file_size(size)


def format_file_size(size_bytes: int) -> str:
    """Format bytes to human-readable size."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    else:
        return f"{size_bytes / (1024 * 1024):.1f} MB"


def chat_with_vision(
    host: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    images: list[str],
    stream: bool = True,
) -> str:
    """Send a vision request to Ollama's /api/chat endpoint."""
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt, "images": images},
        ],
        "stream": stream,
    }

    url = f"{host}/api/chat"

    if not stream:
        try:
            resp = requests.post(url, json=payload, timeout=300)
            resp.raise_for_status()
            return resp.json().get("message", {}).get("content", "")
        except requests.ConnectionError:
            console.print(f"[red]Cannot connect to Ollama at {host}[/red]")
            sys.exit(1)
        except Exception as e:
            console.print(f"[red]Error from Ollama: {e}[/red]")
            sys.exit(1)

    # Streaming mode
    full_response = []
    try:
        resp = requests.post(url, json=payload, timeout=300, stream=True)
        resp.raise_for_status()

        accumulated = ""
        with Live(Text("Analyzing..."), console=console, refresh_per_second=8) as live:
            for line in resp.iter_lines():
                if not line:
                    continue
                chunk = json.loads(line)
                token = chunk.get("message", {}).get("content", "")
                if token:
                    accumulated += token
                    live.update(Text(accumulated, style="dim"))
                if chunk.get("done", False):
                    break

        return accumulated

    except requests.ConnectionError:
        console.print(f"[red]Cannot connect to Ollama at {host}[/red]")
        sys.exit(1)
    except Exception as e:
        console.print(f"[red]Error from Ollama: {e}[/red]")
        sys.exit(1)


def format_review_output(
    response: str,
    image_path: str,
    dims: str,
    model: str,
    as_json: bool = False,
) -> None:
    """Format and display the review output using Rich."""
    if as_json:
        output = {
            "image": image_path,
            "dimensions": dims,
            "model": model,
            "review": response,
        }
        console.print_json(json.dumps(output, indent=2))
        return

    # Header panel
    header = Text()
    header.append(f"Image: ", style="bold")
    header.append(f"{Path(image_path).name}", style="cyan")
    header.append(f" ({dims})\n", style="dim")
    header.append(f"Model: ", style="bold")
    header.append(f"{model}", style="green")

    console.print()
    console.print(
        Panel(
            header,
            title="[bold magenta]visionlint: UI Review[/bold magenta]",
            border_style="magenta",
        )
    )
    console.print()

    # Render the model response with color coding
    render_review(response)


def render_review(response: str) -> None:
    """Render the review text with severity coloring."""
    lines = response.split("\n")
    for line in lines:
        stripped = line.strip()
        upper = stripped.upper()

        if "HIGH" in upper and (":" in stripped or "-" in stripped or "*" in stripped):
            console.print(f"  [red bold]{stripped}[/red bold]")
        elif "MEDIUM" in upper or "MED" in upper:
            if ":" in stripped or "-" in stripped or "*" in stripped:
                console.print(f"  [yellow]{stripped}[/yellow]")
            else:
                console.print(f"  {stripped}")
        elif "LOW" in upper and (":" in stripped or "-" in stripped or "*" in stripped):
            console.print(f"  [dim]{stripped}[/dim]")
        elif stripped.startswith("#") or stripped.startswith("**"):
            console.print(f"  [bold cyan]{stripped}[/bold cyan]")
        elif "no issues" in stripped.lower() or "looks good" in stripped.lower():
            console.print(f"  [green]{stripped}[/green]")
        else:
            console.print(f"  {stripped}")

    console.print()


def format_compare_output(
    response: str,
    image1: str,
    image2: str,
    dims1: str,
    dims2: str,
    model: str,
    as_json: bool = False,
) -> None:
    """Format and display the compare output."""
    if as_json:
        output = {
            "image1": image1,
            "image1_dimensions": dims1,
            "image2": image2,
            "image2_dimensions": dims2,
            "model": model,
            "comparison": response,
        }
        console.print_json(json.dumps(output, indent=2))
        return

    header = Text()
    header.append(f"Image 1: ", style="bold")
    header.append(f"{Path(image1).name}", style="cyan")
    header.append(f" ({dims1})\n", style="dim")
    header.append(f"Image 2: ", style="bold")
    header.append(f"{Path(image2).name}", style="cyan")
    header.append(f" ({dims2})\n", style="dim")
    header.append(f"Model: ", style="bold")
    header.append(f"{model}", style="green")

    console.print()
    console.print(
        Panel(
            header,
            title="[bold magenta]visionlint: UI Comparison[/bold magenta]",
            border_style="magenta",
        )
    )
    console.print()

    render_review(response)


# ── Commands ──────────────────────────────────────────────────────────────────


def cmd_check(args: argparse.Namespace) -> None:
    """Analyze a screenshot for UI issues."""
    host = get_ollama_host(args.host)
    model = resolve_model(args.model, host)

    b64, size, dims = load_image(args.image)

    console.print(f"[dim]Analyzing {Path(args.image).name} with {model}...[/dim]\n")

    # Build the system prompt
    if args.focus:
        category = args.focus.lower()
        if category not in FOCUS_DESCRIPTIONS:
            console.print(
                f"[red]Unknown focus category: {args.focus}[/red]\n"
                f"Available: {', '.join(FOCUS_DESCRIPTIONS.keys())}"
            )
            sys.exit(1)
        system_prompt = SYSTEM_PROMPT_CHECK_FOCUSED.format(
            category=category.upper(),
            description=FOCUS_DESCRIPTIONS[category],
        )
    else:
        system_prompt = SYSTEM_PROMPT_CHECK

    user_prompt = (
        "Please review this UI screenshot and provide a detailed analysis "
        "of any design issues you find."
    )

    response = chat_with_vision(host, model, system_prompt, user_prompt, [b64])

    format_review_output(response, args.image, dims, model, as_json=args.json)


def cmd_compare(args: argparse.Namespace) -> None:
    """Compare two screenshots."""
    host = get_ollama_host(args.host)
    model = resolve_model(args.model, host)

    b64_1, size_1, dims_1 = load_image(args.image1)
    b64_2, size_2, dims_2 = load_image(args.image2)

    console.print(
        f"[dim]Comparing {Path(args.image1).name} vs {Path(args.image2).name} "
        f"with {model}...[/dim]\n"
    )

    user_prompt = (
        "Please compare these two UI screenshots. "
        "The first image is version A, the second is version B. "
        "Analyze the differences and which version is better."
    )

    response = chat_with_vision(
        host, model, SYSTEM_PROMPT_COMPARE, user_prompt, [b64_1, b64_2]
    )

    format_compare_output(
        response, args.image1, args.image2, dims_1, dims_2, model, as_json=args.json
    )


def cmd_capture(args: argparse.Namespace) -> None:
    """Capture a screenshot and analyze it."""
    if sys.platform != "darwin":
        console.print("[red]Screen capture is only supported on macOS.[/red]")
        sys.exit(1)

    host = get_ollama_host(args.host)
    model = resolve_model(args.model, host)

    # Create temp file for capture
    capture_path = os.path.join(tempfile.gettempdir(), "visionlint_capture.png")

    console.print("[bold]Select an area to capture...[/bold]")
    console.print("[dim](Press Escape to cancel, or drag to select)[/dim]\n")

    result = subprocess.run(
        ["screencapture", "-i", capture_path],
        capture_output=True,
    )

    if result.returncode != 0:
        console.print("[red]Screen capture failed or was cancelled.[/red]")
        sys.exit(1)

    if not Path(capture_path).exists():
        console.print("[yellow]Capture cancelled.[/yellow]")
        sys.exit(0)

    console.print(f"[green]Captured to {capture_path}[/green]\n")

    # Now analyze the capture
    b64, size, dims = load_image(capture_path)

    console.print(f"[dim]Analyzing capture with {model}...[/dim]\n")

    if args.focus:
        category = args.focus.lower()
        if category not in FOCUS_DESCRIPTIONS:
            console.print(
                f"[red]Unknown focus category: {args.focus}[/red]\n"
                f"Available: {', '.join(FOCUS_DESCRIPTIONS.keys())}"
            )
            sys.exit(1)
        system_prompt = SYSTEM_PROMPT_CHECK_FOCUSED.format(
            category=category.upper(),
            description=FOCUS_DESCRIPTIONS[category],
        )
    else:
        system_prompt = SYSTEM_PROMPT_CHECK

    user_prompt = (
        "Please review this UI screenshot and provide a detailed analysis "
        "of any design issues you find."
    )

    response = chat_with_vision(host, model, system_prompt, user_prompt, [b64])

    format_review_output(response, capture_path, dims, model, as_json=args.json)


def cmd_models(args: argparse.Namespace) -> None:
    """List available vision-capable models."""
    host = get_ollama_host(args.host)
    vision = list_vision_models(host)
    all_models = get_installed_models(host)

    if not vision:
        console.print("[yellow]No vision models found.[/yellow]\n")
        console.print("Install a vision model:")
        console.print("  [bold]ollama pull llava[/bold]")
        console.print("  [bold]ollama pull moondream[/bold]")
        console.print("  [bold]ollama pull minicpm-v[/bold]")
        console.print("  [bold]ollama pull qwen2.5-vl[/bold]")
        console.print()
        console.print(
            f"[dim]{len(all_models)} model(s) installed, "
            f"but none are known vision models.[/dim]"
        )
        return

    table = Table(title="Vision Models", border_style="magenta")
    table.add_column("Model", style="cyan", no_wrap=True)
    table.add_column("Size", style="dim", justify="right")
    table.add_column("Status", style="green")

    # Find the auto-detected default
    default_model = find_vision_model(host)

    for name in vision:
        # Find model info
        info = next((m for m in all_models if m.get("name") == name), {})
        size_bytes = info.get("size", 0)
        size_str = format_file_size(size_bytes) if size_bytes else "?"

        status = "default" if name == default_model else ""
        table.add_row(name, size_str, status)

    console.print()
    console.print(table)
    console.print(
        f"\n[dim]Known vision model families: {', '.join(KNOWN_VISION_MODELS)}[/dim]"
    )


# ── CLI ───────────────────────────────────────────────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser."""
    parser = argparse.ArgumentParser(
        prog="visionlint",
        description="Screenshot-based UI reviewer using Ollama vision models.",
    )
    parser.add_argument(
        "--version", action="version", version=f"visionlint {__version__}"
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # ── check ──
    check_parser = subparsers.add_parser(
        "check", help="Analyze a screenshot for UI issues"
    )
    check_parser.add_argument("image", help="Path to screenshot (PNG, JPG, WEBP)")
    check_parser.add_argument(
        "--model", "-m", help="Vision model to use (default: auto-detect)"
    )
    check_parser.add_argument(
        "--host", help="Ollama host URL (default: OLLAMA_HOST env or localhost:11434)"
    )
    check_parser.add_argument(
        "--json", action="store_true", help="Output as structured JSON"
    )
    check_parser.add_argument(
        "--focus",
        "-f",
        choices=["layout", "typography", "color", "components"],
        help="Focus on a specific category",
    )

    # ── compare ──
    compare_parser = subparsers.add_parser(
        "compare", help="Compare two screenshots for UI differences"
    )
    compare_parser.add_argument("image1", help="First screenshot (version A)")
    compare_parser.add_argument("image2", help="Second screenshot (version B)")
    compare_parser.add_argument("--model", "-m", help="Vision model to use")
    compare_parser.add_argument("--host", help="Ollama host URL")
    compare_parser.add_argument(
        "--json", action="store_true", help="Output as structured JSON"
    )

    # ── capture ──
    capture_parser = subparsers.add_parser(
        "capture", help="Capture a screen area and analyze it (macOS)"
    )
    capture_parser.add_argument("--model", "-m", help="Vision model to use")
    capture_parser.add_argument("--host", help="Ollama host URL")
    capture_parser.add_argument(
        "--json", action="store_true", help="Output as structured JSON"
    )
    capture_parser.add_argument(
        "--focus",
        "-f",
        choices=["layout", "typography", "color", "components"],
        help="Focus on a specific category",
    )

    # ── models ──
    models_parser = subparsers.add_parser(
        "models", help="List available vision-capable models"
    )
    models_parser.add_argument("--host", help="Ollama host URL")

    return parser


def main() -> None:
    """Entry point."""
    parser = build_parser()
    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(0)

    commands = {
        "check": cmd_check,
        "compare": cmd_compare,
        "capture": cmd_capture,
        "models": cmd_models,
    }

    commands[args.command](args)


if __name__ == "__main__":
    main()
