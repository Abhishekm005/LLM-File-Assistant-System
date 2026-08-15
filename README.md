# LLM File Assistant — Resume Tool Calling Assignment

A Python implementation of the assignment's two parts:

- **Part A:** PDF/TXT/DOCX file-system tools
- **Part B:** LLM integration with structured tool/function calling

The project uses the OpenAI Python SDK's tool-calling interface and is
configured by default for OpenRouter. It can also be pointed at OpenAI or
another OpenAI-compatible endpoint.

## Project structure

```text
llm_file_assistant_assignment/
├── fs_tools.py
├── llm_file_assistant.py
├── requirements.txt
├── .env.example
├── README.md
├── demo_video_script.md
└── resumes/
    ├── resume_john_doe.txt
    ├── resume_jane_smith.txt
    ├── resume_robert_brown.docx
    ├── resume_emily_johnson.pdf
    ├── resume_michael_wilson.docx
    └── resume_sophia_martin.txt
```

## 1. Requirements

- Python 3.10+
- An API key for OpenRouter or OpenAI
- Internet access for the LLM API call

## 2. Installation

Create and activate a virtual environment:

```bash
python -m venv .venv

# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# macOS/Linux
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 3. Configure the LLM

Copy `.env.example` to `.env` if you want a reference file, then set the
environment variable in your shell.

### OpenRouter

Windows PowerShell:

```powershell
$env:OPENROUTER_API_KEY="your_key_here"
$env:LLM_MODEL="openai/gpt-4.1-mini"
```

macOS/Linux:

```bash
export OPENROUTER_API_KEY="your_key_here"
export LLM_MODEL="openai/gpt-4.1-mini"
```

### OpenAI

Windows PowerShell:

```powershell
$env:OPENAI_API_KEY="your_key_here"
$env:LLM_BASE_URL="https://api.openai.com/v1"
$env:LLM_MODEL="gpt-4.1-mini"
```

## 4. Run the assistant

From the project directory:

```bash
python llm_file_assistant.py
```

Then try:

```text
Read all resumes in the resumes folder
```

or:

```text
Find resumes mentioning Python experience
```

or:

```text
Create a summary file for resumes/resume_john_doe.txt
```

Type `exit` to stop.

## 5. How tool calling works

The architecture is:

```text
User query
   |
   v
LLM
   |
   | decides which tool is needed
   v
Tool schema
   |
   v
Python tool function
   |
   v
Tool result
   |
   v
LLM receives tool result
   |
   v
Final natural-language answer
```

For example, with:

> Find resumes mentioning Python experience

the model can:

1. Call `list_files("resumes")`.
2. Identify the PDF/TXT/DOCX resume files.
3. Call `search_in_file(...)` for each resume.
4. Receive structured match results.
5. Produce a final answer listing matching resumes.

For:

> Create a summary file for resume_john_doe.txt

the model can:

1. Call `read_file(...)`.
2. Extract the resume text.
3. Generate a concise summary.
4. Call `write_file(...)`.
5. Confirm the output path after the tool reports success.

## 6. Part A — Core file-system tools

### `read_file(filepath)`

Supports:

- `.pdf`
- `.txt`
- `.docx`

Returns:

- `success`
- `content`
- `metadata`
- `error`

### `list_files(directory, extension=None)`

Returns metadata including:

- file name
- full/relative path
- extension
- size in bytes
- modified date

The extension can be supplied as `.pdf` or `pdf`.

### `write_file(filepath, content)`

Creates parent directories automatically and writes UTF-8 text.

### `search_in_file(filepath, keyword)`

Searches case-insensitively and returns:

- match count
- line number
- matching line
- one surrounding line before/after

## 7. Error handling

The tools do not crash the whole assistant for ordinary file errors.
Examples include:

- file not found
- directory not found
- permission denied
- unsupported extension
- empty search keyword
- PDF/DOCX extraction errors

Errors are returned as structured dictionaries so the LLM can explain
the failure to the user.

## 8. Structured tool interface

Each tool is exposed to the LLM with a JSON Schema.

Example:

```python
{
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a PDF, TXT, or DOCX file...",
        "parameters": {
            "type": "object",
            "properties": {
                "filepath": {"type": "string"}
            },
            "required": ["filepath"],
            "additionalProperties": False
        }
    }
}
```

The LLM returns a tool call with JSON arguments. Python parses those
arguments, executes the matching function, and sends the result back as
a `tool` message.

## 9. Important implementation concepts

### Tool schema vs tool implementation

The schema tells the LLM:

> "This capability exists and these arguments are required."

The Python function performs the actual operation.

### Tool registry

`TOOL_FUNCTIONS` maps model-selected tool names to Python functions:

```python
TOOL_FUNCTIONS = {
    "read_file": read_file,
    "list_files": list_files,
    "write_file": write_file,
    "search_in_file": search_in_file,
}
```

This avoids unsafe dynamic execution such as `eval()`.

### Tool-calling loop

The assistant repeats:

```text
LLM -> tool call -> Python execution -> tool result -> LLM
```

until the model returns a normal final message.

A maximum of 10 rounds is used as a guard against accidental infinite
tool-call loops.

## 10. Demo checklist

Record a 2–3 minute screen recording showing:

1. Project structure.
2. `fs_tools.py`.
3. `llm_file_assistant.py`.
4. Start the assistant.
5. Run "Read all resumes in the resumes folder".
6. Run "Find resumes mentioning Python experience".
7. Run "Create a summary file for resume_john_doe.txt".
8. Open the generated summary file.
9. Briefly point out the tool-call logs printed by the application.

A ready-to-follow narration is included in `demo_video_script.md`.

## 11. Limitations and possible extensions

This assignment intentionally keeps the system simple. Production
extensions could include:

- recursive directory traversal
- file-size limits
- path allowlists/sandboxing
- OCR for scanned PDFs
- richer DOCX parsing for tables and headings
- asynchronous tool execution
- persistent document indexing/vector search
- authentication and authorization
- audit logging
- unit/integration tests
- streaming model responses
