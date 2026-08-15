"""
LLM-powered file assistant using OpenAI-compatible tool/function calling.

Default configuration works with OpenRouter:
    OPENROUTER_API_KEY=...
    LLM_MODEL=openai/gpt-4.1-mini

It also works with OpenAI by setting:
    OPENAI_API_KEY=...
    LLM_BASE_URL=https://api.openai.com/v1
    LLM_MODEL=gpt-4.1-mini
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable

from openai import OpenAI

from fs_tools import (
    list_files as fs_list_files,
    read_file as fs_read_file,
    search_in_file as fs_search_in_file,
    write_file as fs_write_file,
)

PROJECT_DIR = Path(__file__).resolve().parent
RESUMES_DIR = PROJECT_DIR / "resumes"

SYSTEM_PROMPT = """You are a file-system assistant for resume documents.

IMPORTANT FILE PATH RULES:
- The project contains a directory named "resumes".
- All resume files are inside the "resumes" directory.
- When the user asks about resumes, ALWAYS use the directory "resumes".
- NEVER use "./" as the directory when searching for resumes.
- NEVER search the project root for resumes unless the user explicitly asks
  you to search the project root.
- For example, for "Find resumes mentioning Python experience", first call:
  list_files(directory="resumes")
- After discovering the files, use their returned paths when calling
  read_file or search_in_file.

You have four tools:

1. list_files
   - Discover files and metadata.
   - Use "resumes" when working with resume documents.

2. read_file
   - Extract text from PDF, TXT, or DOCX files.

3. search_in_file
   - Search a document case-insensitively and return matching lines with
     surrounding context.

4. write_file
   - Create or overwrite a text file.

Rules:
- Use tools instead of pretending you know local file contents.
- For "read all resumes", first call list_files(directory="resumes"),
  then read each resume file.
- For keyword searches across resumes, first call
  list_files(directory="resumes"), then search each relevant resume.
- For summary requests, read the source document before writing the summary.
- When writing a summary, use concise headings and preserve important facts.
- Never claim a file was read or written unless the tool returned success.
- If a path does not exist, explain the tool error clearly.
"""


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "Read a PDF, TXT, or DOCX file and extract its text and "
                "metadata."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "filepath": {
                        "type": "string",
                        "description": "Path to the file to read.",
                    }
                },
                "required": ["filepath"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
           "description": (    
               "List files in a directory with name, path, extension, size, "
               "and modified date. For resume-related requests, ALWAYS use "
               "directory='resumes'. Do not use './' for resume searches."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "directory": {
                        "type": "string",
                        "description": "Directory to inspect.",
                    },
                    "extension": {
                        "type": ["string", "null"],
                        "description": (
                            "Optional extension such as '.pdf', '.txt', "
                            "or '.docx'."
                        ),
                    },
                },
                "required": ["directory"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": (
                "Write text content to a file. Parent directories are "
                "created automatically."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "filepath": {
                        "type": "string",
                        "description": "Destination path.",
                    },
                    "content": {
                        "type": "string",
                        "description": "Text content to write.",
                    },
                },
                "required": ["filepath", "content"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_in_file",
            "description": (
                "Search for a keyword in a PDF, TXT, or DOCX file "
                "case-insensitively and return matching lines with "
                "surrounding context."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "filepath": {
                        "type": "string",
                        "description": "Path to the file to search.",
                    },
                    "keyword": {
                        "type": "string",
                        "description": "Keyword or phrase to find.",
                    },
                },
                "required": ["filepath", "keyword"],
                "additionalProperties": False,
            },
        },
    },
]

def resolve_path(filepath: str) -> str:
    path = Path(filepath)

    if path.is_absolute():
        return str(path)

    return str(PROJECT_DIR / path)


def assistant_list_files(
    directory: str,
    extension: str | None = None,
) -> Any:
    if directory == "resumes":
        directory = str(RESUMES_DIR)
    else:
        directory = resolve_path(directory)

    return fs_list_files(
        directory=directory,
        extension=extension,
    )


def assistant_read_file(filepath: str) -> Any:
    return fs_read_file(resolve_path(filepath))


def assistant_search_in_file(
    filepath: str,
    keyword: str,
) -> Any:
    return fs_search_in_file(
        filepath=resolve_path(filepath),
        keyword=keyword,
    )


def assistant_write_file(
    filepath: str,
    content: str,
) -> Any:
    return fs_write_file(
        filepath=resolve_path(filepath),
        content=content,
    )


TOOL_FUNCTIONS: dict[str, Callable[..., Any]] = {
    "read_file": assistant_read_file,
    "list_files": assistant_list_files,
    "write_file": assistant_write_file,
    "search_in_file": assistant_search_in_file,
}


def create_client() -> OpenAI:
    """Create an OpenAI-compatible client from environment variables."""
    api_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Set OPENROUTER_API_KEY or OPENAI_API_KEY before running."
        )

    base_url = os.getenv("LLM_BASE_URL")
    if not base_url and os.getenv("OPENROUTER_API_KEY"):
        base_url = "https://openrouter.ai/api/v1"

    kwargs = {"api_key": api_key}
    if base_url:
        kwargs["base_url"] = base_url

    return OpenAI(**kwargs)


def run_assistant(
    user_query: str,
    client: OpenAI | None = None,
    model: str | None = None,
    verbose: bool = True,
) -> str:
    """
    Run the assistant and execute tool calls until the model produces a
    final answer.
    """
    client = client or create_client()
    model = model or os.getenv("LLM_MODEL", "openai/gpt-4.1-mini")

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_query},
    ]

    for _ in range(10):
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            max_tokens=4096,
        )

        assistant_message = response.choices[0].message
        messages.append(assistant_message.model_dump(exclude_none=True))

        tool_calls = assistant_message.tool_calls or []
        if not tool_calls:
            return assistant_message.content or "The model returned no text."

        for tool_call in tool_calls:
            function_name = tool_call.function.name
            raw_arguments = tool_call.function.arguments

            try:
                arguments = json.loads(raw_arguments)
                function = TOOL_FUNCTIONS[function_name]
                result = function(**arguments)
            except Exception as exc:
                result = {
                    "success": False,
                    "error": f"Tool execution error: {type(exc).__name__}: {exc}",
                }

            if verbose:
                print(
                    f"\n[TOOL] {function_name}"
                    f"\n[ARGS] {json.dumps(arguments, ensure_ascii=False)}"
                    f"\n[RESULT] {json.dumps(result, ensure_ascii=False)[:1500]}"
                )

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )

    return "The assistant stopped after reaching the maximum tool-call limit."


def main() -> None:
    print("LLM File Assistant")
    print("Type 'exit' to quit.\n")

    while True:
        query = input("You: ").strip()
        if query.lower() in {"exit", "quit"}:
            break
        if not query:
            continue

        try:
            answer = run_assistant(query)
            print(f"\nAssistant: {answer}\n")
        except Exception as exc:
            print(f"\nError: {type(exc).__name__}: {exc}\n")


if __name__ == "__main__":
    main()
