# visionlint

Screenshot-based UI reviewer using Ollama vision models. Point it at a screenshot and get actionable UI/UX feedback.

## Requirements

- Python 3.11+
- [Ollama](https://ollama.com) running locally
- A vision model installed (e.g., `ollama pull llava`)

## Install

```bash
cd ~/visionlint
pip install -e .
```

Optional — install Pillow for image dimension detection:

```bash
pip install -e ".[dims]"
```

## Usage

### Analyze a screenshot

```bash
visionlint check screenshot.png
```

Focus on a specific category:

```bash
visionlint check screenshot.png --focus layout
visionlint check screenshot.png --focus typography
visionlint check screenshot.png --focus color
visionlint check screenshot.png --focus components
```

### Compare two screenshots

```bash
visionlint compare before.png after.png
```

### Capture and analyze (macOS)

```bash
visionlint capture
```

This opens an interactive selection tool. Drag to select a screen area, then the capture is analyzed automatically.

### List vision models

```bash
visionlint models
```

## Options

| Flag | Description |
|------|-------------|
| `--model`, `-m` | Override the vision model (default: auto-detect) |
| `--host` | Custom Ollama host URL (default: `OLLAMA_HOST` env or `http://localhost:11434`) |
| `--json` | Output the review as structured JSON |
| `--focus`, `-f` | Focus on a category: `layout`, `typography`, `color`, `components` |

## Review Categories

- **Layout** — Alignment, spacing, visual balance, overflow
- **Typography** — Font consistency, readability, text hierarchy, truncation
- **Color & Contrast** — Contrast ratios, WCAG accessibility, palette consistency
- **Components** — Button clarity, form labels, navigation, visual hierarchy
- **General** — Overall impression, critical issues, quick wins

## Supported Vision Models

visionlint auto-detects these model families:

- `llava`
- `llava-llama3`
- `bakllava`
- `moondream`
- `minicpm-v`
- `qwen2-vl`
- `qwen2.5-vl`

## Environment Variables

- `OLLAMA_HOST` — Ollama API base URL (default: `http://localhost:11434`)
