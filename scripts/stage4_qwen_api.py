"""Run the pinned local Qwen AgentBench server with support for parallel tool replies."""
from functools import wraps
from importlib.metadata import version
from itertools import groupby


def qwen_tool_turns(messages):
    """Encode adjacent tool/user replies so strict odd/even u/a/u/a servers never reject valid multi-step turns."""
    from llamafactory.api.protocol import ChatMessage, Role

    rest = list(messages)
    prefix = []
    while rest and rest[0].role == Role.SYSTEM:
        prefix.append(rest.pop(0))

    body = []
    for input_side, items in groupby(rest, key=lambda m: m.role in (Role.USER, Role.TOOL)):
        group = list(items)
        # Other callers and non-text inputs keep the upstream validation rules.
        if not all(isinstance(m.content, str) or m.content is None for m in group):
            body.extend(group)
            continue
        if not input_side:
            if len(group) == 1:
                body.extend(group)
            else:
                merged_text = "\n\n".join(m.content or "" for m in group if m.content)
                last_tcs = next((m.tool_calls for m in reversed(group) if getattr(m, "tool_calls", None)), None)
                body.append(ChatMessage(role=Role.ASSISTANT, content=merged_text, tool_calls=last_tcs))
            continue
        if len(group) < 2:
            body.extend(group)
            continue

        parts = []
        previous_role = None
        for message in group:
            if previous_role is not None:
                # Qwen groups parallel observations in one user turn. A following user
                # instruction (e.g. final synthesis) starts its own turn on the wire.
                same_turn = previous_role == message.role == Role.TOOL
                parts.append("\n" if same_turn else "<|im_end|>\n<|im_start|>user\n")
            if message.role == Role.TOOL:
                parts.append(f"<tool_response>\n{message.content or ''}\n</tool_response>")
            else:
                parts.append(message.content or "")
            previous_role = message.role
        body.append(ChatMessage(role=Role.USER, content="".join(parts)))

    if body and body[0].role not in (Role.USER, Role.TOOL):
        body.insert(0, ChatMessage(role=Role.USER, content="请结合系统提示继续。"))
    if body and body[-1].role not in (Role.USER, Role.TOOL):
        body.append(ChatMessage(role=Role.USER, content="请基于上文继续并给出带引用的最终中文回答。"))
    return prefix + body


def with_qwen_tool_turns(process_request):
    from fastapi import HTTPException

    @wraps(process_request)
    def process(request):
        # The upstream parser pops the system message. Keep the original for a retry.
        orig_messages = list(request.messages)
        try:
            return process_request(request.model_copy(update={"messages": list(orig_messages)}))
        except HTTPException as exc:
            if exc.status_code != 400 or exc.detail not in ("Only supports u/a/u/a/u...", "Invalid role"):
                raise
            messages = qwen_tool_turns(orig_messages)
            if messages == orig_messages:
                raise
        print("AgentBench: formatting consecutive tool/user observations for Qwen", flush=True)
        return process_request(request.model_copy(update={"messages": messages}))

    return process


if __name__ == "__main__":
    if version("llamafactory") != "0.9.4":
        raise RuntimeError("This Stage 4 server requires LLaMA-Factory 0.9.4")
    from llamafactory.api import chat
    from llamafactory.api.app import run_api

    chat._process_request = with_qwen_tool_turns(chat._process_request)
    run_api()
