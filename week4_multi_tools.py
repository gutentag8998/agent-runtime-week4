# Adapted from Fuyuan Cheng (@gloomcheng)
# Agent Runtime Lab - Week 4
# https://gloomcheng.github.io/115-backend/agent-runtime/

import json
import os
from pathlib import Path

import requests

API_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
MODEL = "minimaxai/minimax-m3.1-flash"
MAX_STEPS = 6


def make_schema(name, description, parameter):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {
                    parameter: {"type": "string"}
                },
                "required": [parameter]
            }
        }
    }


HTTP_GET_SCHEMA = make_schema(
    "http_get",
    "Fetch a URL and return its status code and short body summary.",
    "url"
)

READ_FILE_SCHEMA = make_schema(
    "read_file",
    "Read notes.txt from the working directory.",
    "path"
)


def http_get(url):
    resp = requests.get(url, timeout=10)

    return {
        "status_code": resp.status_code,
        "body_summary": resp.text[:120]
    }


def read_file(path):
    file = Path(path)

    if path != "notes.txt" or file.is_symlink():
        raise PermissionError("Only notes.txt is allowed")

    with file.open(encoding="utf-8") as handle:
        return {
            "path": path,
            "text": handle.read(200)
        }


TOOLS = {
    "http_get": {
        "schema": HTTP_GET_SCHEMA,
        "handler": http_get
    },
    "read_file": {
        "schema": READ_FILE_SCHEMA,
        "handler": read_file
    }
}

TOOL_SCHEMAS = [
    tool["schema"] for tool in TOOLS.values()
]


def ok(tool, result):
    return {
        "ok": True,
        "tool": tool,
        "result": result
    }


def fail(tool, error_type, message, **extra):
    return {
        "ok": False,
        "tool": tool,
        "error": {
            "type": error_type,
            "message": message,
            **extra
        }
    }


def dispatch(name, arguments):
    if name not in TOOLS:
        return fail(
            name,
            "unknown_tool",
            f"No tool named {name}",
            available=sorted(TOOLS)
        )

    tool = TOOLS[name]

    try:
        args = json.loads(arguments)
    except (ValueError, TypeError):
        return fail(
            name,
            "bad_arguments_json",
            "Invalid JSON arguments"
        )

    if not isinstance(args, dict):
        return fail(
            name,
            "bad_arguments_json",
            "Arguments must be a JSON object"
        )

    required = tool["schema"]["function"]["parameters"]["required"]
    missing = [key for key in required if key not in args]

    if missing:
        return fail(
            name,
            "missing_argument",
            f"Missing: {', '.join(missing)}",
            expected=required
        )

    try:
        result = tool["handler"](**args)
        return ok(name, result)

    except FileNotFoundError:
        return fail(
            name,
            "file_not_found",
            "The requested file does not exist",
            path=args.get("path")
        )

    except requests.Timeout:
        return fail(
            name,
            "timeout",
            "Server response timed out"
        )

    except requests.RequestException as exc:
        return fail(
            name,
            "connection_error",
            str(exc)
        )

    except Exception as exc:
        return fail(
            name,
            "tool_crashed",
            f"{type(exc).__name__}: {exc}"
        )


def call_model(messages):
    resp = requests.post(
        API_URL,
        headers={
            "Authorization": f"Bearer {os.environ['NVIDIA_API_KEY']}",
            "Content-Type": "application/json"
        },
        json={
            "model": MODEL,
            "messages": messages,
            "tools": TOOL_SCHEMAS,
            "max_tokens": 512,
            "temperature": 1,
            "top_p": 0.95
        },
        timeout=180
    )

    print("status:", resp.status_code)

    data = resp.json()

    if not resp.ok:
        print("error:", data.get("error", data))
        raise SystemExit(1)

    return data["choices"][0]["message"]


def run(task):
    messages = [
        {"role": "user", "content": task}
    ]

    for step in range(1, MAX_STEPS + 1):
        before = len(messages)

        message = call_model(messages)
        calls = message.get("tool_calls") or []

        if not calls:
            print(
                f"step {step} final  messages {before}"
                "  stop: no tool_calls"
            )
            print("reply:", message.get("content"))
            return message.get("content")

        messages.append(message)

        for call in calls:
            function = call["function"]

            result = dispatch(
                function["name"],
                function["arguments"]
            )

            messages.append({
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps(
                    result, ensure_ascii=False
                )
            })

            print(
                f"step {step} tool_call  {result['tool']}"
                f"  ok {result['ok']}"
                f"  messages {before} -> {len(messages)}"
            )

            print(
                "tool_result:",
                json.dumps(result, ensure_ascii=False)
            )

            if not result["ok"]:
                print("error.type:", result["error"]["type"])

    print(
        f"max_steps {MAX_STEPS} reached"
        f"  messages {len(messages)}"
    )
    return None


if __name__ == "__main__":
    run(
        "先使用 read_file 讀取 notes.txt；"
        "如果讀取失敗，再使用 http_get 抓取 "
        "https://example.com。"
        "請依序執行工具，並在最後說明工具結果。"
        "如果發生錯誤，請說明錯誤類型。"
    )
