"""Local Transformers chatbot. Run `python chat_hf.py --web` or use the CLI.

Based on chat-hf-template.py. No model is downloaded or loaded on import.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import re
import secrets
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional
from urllib.parse import urlsplit
import uuid


MODEL = "Qwen/Qwen3-0.6B"
SYSTEM_PROMPT = (
    "You are a helpful, friendly assistant. Answer clearly and concisely. "
    "Use the conversation to remember the user's details. "
    "If you do not know something, say so."
)
HELP = """Commands
  /help              Show this list
  /context           Show exact prompt tokens and remaining space
  /context show      Show the messages currently sent to the model
  /compact           Shorten older context, keeping the latest turn if it fits
  /reset             Clear the current chat
  /new [name]        Start a separate chat
  /sessions          List chats and their IDs
  /switch <id>       Switch to another chat (an ID prefix works)
  /save              Save all chats locally
  /quit              Save and exit
"""


class ContextError(ValueError):
    """The requested prompt cannot fit without losing the current user input."""


class HFBackend:
    """Load one model shared by all sessions; count exactly what generate receives."""

    def __init__(self, model_id=MODEL, device="auto", local_files_only=False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

        class WordWrapStreamer(TextStreamer):
            """The template's streaming helper, with prompt tokens hidden."""

            def __init__(self, tokenizer, width=80):
                super().__init__(tokenizer, skip_prompt=True, skip_special_tokens=True)
                self.width, self.col = width, 0

            def on_finalized_text(self, text, stream_end=False):
                for part in re.split(r"(\s+)", text):
                    if not part:
                        continue
                    if "\n" in part:
                        sys.stdout.write(part)
                        self.col = len(part.rsplit("\n", 1)[-1])
                    elif self.col and self.col + len(part) > self.width:
                        sys.stdout.write("\n" + ("" if part.isspace() else part))
                        self.col = 0 if part.isspace() else len(part)
                    else:
                        sys.stdout.write(part)
                        self.col += len(part)
                if stream_end:
                    sys.stdout.write("\n")
                    self.col = 0
                sys.stdout.flush()

        self.model_id = model_id
        self.torch = torch
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else (
                "mps" if torch.backends.mps.is_available() else "cpu"
            )
        self.device = device
        source = model_id
        if local_files_only and not Path(model_id).is_dir():
            # Resolve to a directory first: some tokenizer compatibility checks
            # otherwise contact the Hub even with local_files_only=True.
            from huggingface_hub import snapshot_download
            source = snapshot_download(model_id, local_files_only=True)
        self.tokenizer = AutoTokenizer.from_pretrained(
            source, local_files_only=local_files_only
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            source,
            dtype=torch.float32 if device == "cpu" else torch.float16,
            local_files_only=local_files_only,
        ).to(device).eval()
        limits = [
            getattr(self.tokenizer, "model_max_length", None),
            getattr(self.model.config, "max_position_embeddings", None),
        ]
        limits = [int(n) for n in limits if isinstance(n, (int, float)) and 0 < n < 10**7]
        if not limits:
            raise ValueError("This model has no known context limit. Choose a supported chat model.")
        self.context_limit = min(limits)
        if not self.tokenizer.chat_template:
            raise ValueError("Choose an instruction model with a tokenizer chat template.")
        self.streamer = WordWrapStreamer(self.tokenizer)

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=True)

    def count(self, messages):
        # This includes role delimiters, the system prompt, and assistant prefix.
        return len(self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
        ))

    def generate(self, messages, max_new_tokens, temperature=0.0, stream=False):
        batch = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt", enable_thinking=False,
        ).to(self.device)
        options = {
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0,
            "pad_token_id": (self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None
                             else self.tokenizer.eos_token_id),
            "repetition_penalty": 1.08,
        }
        if temperature > 0:
            options.update(temperature=temperature, top_p=0.9)
        else:
            # Neutralize model-specific sampling defaults for greedy decoding.
            options.update(temperature=1.0, top_p=1.0, top_k=50)
        if stream:
            options["streamer"] = self.streamer
        with self.torch.inference_mode():
            output = self.model.generate(**batch, **options)
        return self.decode(output[0, batch["input_ids"].shape[1]:]).strip()


class ChatSession:
    """Model context and full display transcript are deliberately separate."""

    def __init__(self, backend, max_context=4096, max_new_tokens=160,
                 system_prompt=SYSTEM_PROMPT, name="New chat", temperature=0.0):
        if not isinstance(max_context, int) or max_context <= 0:
            raise ValueError("max_context must be a positive integer.")
        if not isinstance(max_new_tokens, int) or not 0 < max_new_tokens < max_context:
            raise ValueError("max_new_tokens must be positive and smaller than max_context.")
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be a finite, nonnegative number.")
        self.backend = backend
        self.max_context = min(max_context, backend.context_limit)
        self.max_new_tokens = max_new_tokens
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.id = uuid.uuid4().hex[:12]
        self.name = name
        self.messages = [{"role": "system", "content": system_prompt}]
        self.transcript = []
        self.last_compaction = None
        self.last_generation = None
        if self.context_size() + max_new_tokens >= self.max_context:
            raise ContextError("The system prompt and output reserve leave no room for a message.")

    @property
    def prompt_budget(self):
        return self.max_context - self.max_new_tokens

    def context_size(self):
        return self.backend.count(self.messages)

    def context(self):
        tokens = self.context_size()
        return {
            "tokens": tokens, "limit": self.max_context,
            "output_reserve": self.max_new_tokens, "prompt_budget": self.prompt_budget,
            "available": max(0, self.prompt_budget - tokens),
            "messages": len(self.messages), "transcript_messages": len(self.transcript),
            "last_compaction": self.last_compaction,
            "last_generation": self.last_generation,
        }

    def _excerpt(self, old_messages, budget):
        """Extract verbatim sentences: prioritize user facts, then assistant replies.

        This intentionally avoids asking a tiny model to invent a memory summary.
        The budget covers the text, not chat-template overhead; the caller checks
        the full formatted prompt separately. Labels keep speaker provenance.
        """
        candidates = []
        for index, message in enumerate(old_messages):
            sentences = re.split(r"(?<=[.!?])\s+|\n+", message["content"])
            for order, sentence in enumerate(sentences):
                sentence = sentence.strip()
                if sentence:
                    priority = 0 if message["role"] == "user" else 1
                    candidates.append((priority, index, order, message["role"], sentence))
        chosen = []
        for _, index, order, role, sentence in sorted(candidates):
            line = f"{role}: {sentence}"
            trial = sorted(chosen + [(index, order, line)])
            if len(self.backend.encode("\n".join(row[2] for row in trial))) <= budget:
                chosen = trial
            elif not chosen and budget > 16:
                # An unusually long first sentence still gets a bounded excerpt.
                excerpt = self.backend.decode(self.backend.encode(line)[:budget - 8])
                chosen = [(index, order, excerpt + " [excerpt]")]
        return "\n".join(row[2] for row in chosen)

    def compact(self, target_tokens: Optional[int] = None):
        before = self.context_size()
        target = min(target_tokens if target_tokens is not None else before // 2, before - 1)
        system = copy.deepcopy(self.messages[:1])
        # Keep the most recent complete user/assistant exchange when it fits.
        recent = self.messages[-2:] if len(self.messages) >= 3 else []
        if recent and [m["role"] for m in recent] != ["user", "assistant"]:
            recent = []
        # Leave room for a small excerpt of the older conversation as well.
        if recent and self.backend.count(system + recent) + 64 > target:
            recent = []
        older = self.messages[1:-len(recent)] if recent else self.messages[1:]
        if not older or target <= self.backend.count(system):
            return {"changed": False, "before": before, "after": before,
                    "saved": 0, "reason": "There is no older context to shorten yet."}
        budget = min(192, max(0, target - self.backend.count(system + recent) - 40))
        notes = self._excerpt(older, budget)
        candidate = system + copy.deepcopy(recent)
        if notes:
            memory = [
                {"role": "user", "content": "Excerpts from our earlier conversation "
                 "(incomplete quoted history):\n" + notes},
                {"role": "assistant", "content": "I will use these excerpts as background."},
            ]
            with_notes = system + memory + copy.deepcopy(recent)
            if self.backend.count(with_notes) <= target:
                candidate = with_notes
        after = self.backend.count(candidate)
        if len(candidate) == 1:
            return {"changed": False, "before": before, "after": before,
                    "saved": 0, "reason": "There is not enough context to compact while "
                    "keeping useful history. Add a few more messages first."}
        if after >= before or after > target:
            return {"changed": False, "before": before, "after": before,
                    "saved": 0, "reason": "Context is already too small to compact further."}
        result = {
            "changed": True, "before": before, "after": after, "saved": before - after,
            "percent": round(100 * (before - after) / before, 1),
            "recent_turn_kept": bool(recent),
            "memory_kept": len(candidate) > 1 + len(recent),
        }
        self.messages = candidate
        self.last_compaction = result
        return result

    def chat(self, user_input, stream=False):
        user_input = user_input.strip()
        if not user_input:
            raise ValueError("Write a message first.")
        user = {"role": "user", "content": user_input}
        if self.backend.count(self.messages[:1] + [user]) > self.prompt_budget:
            raise ContextError("That message is too long. Shorten it or increase --max-context.")
        previous, previous_compaction = copy.deepcopy(self.messages), self.last_compaction
        auto_compaction = None
        try:
            if self.backend.count(self.messages + [user]) > self.prompt_budget:
                user_cost = self.backend.count(self.messages[:1] + [user])
                system_cost = self.backend.count(self.messages[:1])
                target = self.prompt_budget - (user_cost - system_cost) - 8
                auto_compaction = self.compact(target)
            pending = self.messages + [user]
            prompt_tokens = self.backend.count(pending)
            if prompt_tokens > self.prompt_budget:
                raise ContextError("Not enough room for this message. Start a new chat or shorten it.")
            started = time.perf_counter()
            answer = self.backend.generate(
                pending, self.max_new_tokens, self.temperature, stream=stream
            )
            if not answer:
                raise RuntimeError("The model returned an empty reply. Try rephrasing your message.")
            assistant = {"role": "assistant", "content": answer}
            self.messages = pending + [assistant]
            self.transcript.extend([copy.deepcopy(user), copy.deepcopy(assistant)])
            if len(self.transcript) == 2 and self.name == "New chat":
                self.name = user_input[:36] + ("…" if len(user_input) > 36 else "")
            self.last_generation = {
                "prompt_tokens": prompt_tokens,
                "reply_tokens": len(self.backend.encode(answer)),
                "seconds": round(time.perf_counter() - started, 2),
            }
            return {"reply": answer, "auto_compaction": auto_compaction,
                    "context": self.context()}
        except BaseException:
            # A failed generation must not leave an orphaned user turn or lost context.
            self.messages, self.last_compaction = previous, previous_compaction
            raise

    def reset(self):
        self.messages = [{"role": "system", "content": self.system_prompt}]
        self.transcript = []
        self.last_compaction = self.last_generation = None


class ChatManager:
    def __init__(self, backend, sessions_file, **settings):
        self.backend, self.path, self.settings = backend, Path(sessions_file), settings
        self.sessions = {}
        self.active_id = ""
        self.lock = threading.RLock()
        if self.path.exists():
            self.load()
        else:
            self.new()

    @property
    def active(self):
        return self.sessions[self.active_id]

    def new(self, name="New chat"):
        session = ChatSession(self.backend, name=name, **self.settings)
        self.sessions[session.id] = session
        self.active_id = session.id
        return session

    def switch(self, prefix):
        matches = [key for key in self.sessions if key.startswith(prefix)]
        if len(matches) != 1:
            raise ValueError("Use a unique chat ID from /sessions.")
        self.active_id = matches[0]

    def save(self):
        data = {
            "version": 1, "model": self.backend.model_id, "active_id": self.active_id,
            "sessions": [
                {"id": s.id, "name": s.name, "messages": s.messages,
                 "transcript": s.transcript, "last_compaction": s.last_compaction}
                for s in self.sessions.values()
            ],
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(self.path.name + ".tmp")
        temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(self.path)

    def load(self):
        if self.path.stat().st_size > 10 * 1024 * 1024:
            raise ValueError("Session file exceeds 10 MB. Choose a new --sessions-file.")
        data = json.loads(self.path.read_text(encoding="utf-8"))
        if data.get("version") != 1 or data.get("model") != self.backend.model_id:
            raise ValueError("Session file version or model differs. Choose a new --sessions-file.")
        sessions = {}
        for row in data.get("sessions", []):
            if not re.fullmatch(r"[a-f0-9]{12}", row.get("id", "")):
                raise ValueError("Invalid saved chat ID.")
            if not isinstance(row.get("name"), str) or len(row["name"]) > 200:
                raise ValueError("Invalid saved chat name.")
            session = ChatSession(self.backend, name=row["name"], **self.settings)
            messages, transcript = row.get("messages"), row.get("transcript")
            for items, has_system in [(messages, True), (transcript, False)]:
                if not isinstance(items, list) or (has_system and not items):
                    raise ValueError("Invalid saved chat messages.")
                for i, message in enumerate(items):
                    expected = "system" if has_system and i == 0 else (
                        "user" if (i - int(has_system)) % 2 == 0 else "assistant"
                    )
                    if (not isinstance(message, dict) or message.get("role") != expected
                            or not isinstance(message.get("content"), str)):
                        raise ValueError("Invalid saved message or role order.")
                if (len(items) - int(has_system)) % 2:
                    raise ValueError("Saved chats must contain complete turns.")
            # Current CLI configuration owns the system prompt; stored text cannot replace it.
            session.messages = [{"role": "system", "content": session.system_prompt}] + messages[1:]
            session.transcript = transcript
            session.id = row["id"]
            prior = row.get("last_compaction")
            if (isinstance(prior, dict) and prior.get("changed") is True
                    and all(isinstance(prior.get(key), int) for key in ("before", "after", "saved"))
                    and prior["before"] > prior["after"] >= 0
                    and prior["saved"] == prior["before"] - prior["after"]):
                session.last_compaction = {
                    **prior, "percent": round(100 * prior["saved"] / prior["before"], 1)
                }
            if session.context_size() > session.max_context:
                session.compact(session.prompt_budget)
            if session.context_size() > session.max_context:
                raise ContextError("Saved context exceeds the selected context limit.")
            sessions[session.id] = session
        if not sessions or data.get("active_id") not in sessions:
            raise ValueError("Session file has no valid active chat.")
        self.sessions, self.active_id = sessions, data["active_id"]

    def state(self):
        return {
            "model": self.backend.model_id, "device": self.backend.device,
            "active_id": self.active_id,
            "sessions": [{"id": s.id, "name": s.name, "turns": len(s.transcript) // 2}
                         for s in self.sessions.values()],
            "transcript": self.active.transcript, "context": self.active.context(),
            "messages": self.active.messages,
        }


def run_web(manager, port=7860, open_browser=False):
    """A local-only, dependency-free web UI. Model calls run under one lock."""
    page = Path(__file__).with_name("web.html").read_text(encoding="utf-8")
    token = secrets.token_urlsafe(32)
    page = page.replace("__API_TOKEN__", token).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send(self, status, body, content_type="application/json"):
            payload = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(payload)

        def authenticated(self):
            return secrets.compare_digest(self.headers.get("X-Chat-Token", ""), token)

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/":
                self.send(200, page, "text/html; charset=utf-8")
            elif path == "/api/state" and self.authenticated():
                with manager.lock:
                    self.send(200, manager.state())
            elif path == "/favicon.ico":
                self.send(204, b"")
            else:
                self.send(404, {"error": "Page not found."})

        def do_POST(self):
            if not self.authenticated():
                self.send(403, {"error": "Refresh this page and try again."})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 1_000_000:
                    raise ValueError("Request is empty or too large.")
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError("Invalid request.")
                with manager.lock:
                    path = urlsplit(self.path).path
                    result = None
                    if path == "/api/chat":
                        message = body.get("message", "")
                        if not isinstance(message, str):
                            raise ValueError("Message must be text.")
                        result = manager.active.chat(message)
                    elif path == "/api/compact":
                        result = manager.active.compact()
                    elif path == "/api/new":
                        manager.new()
                    elif path == "/api/switch":
                        prefix = body.get("id")
                        if not isinstance(prefix, str):
                            raise ValueError("Choose a chat first.")
                        manager.switch(prefix)
                    elif path == "/api/reset":
                        manager.active.reset()
                    else:
                        self.send(404, {"error": "Action not found."})
                        return
                    # Saving failures do not conceal a successful model reply.
                    warning = None
                    try:
                        manager.save()
                    except OSError as exc:
                        warning = f"Chat updated, but could not save locally: {exc}"
                    self.send(200, {"state": manager.state(), "result": result, "warning": warning})
            except (ValueError, ContextError) as exc:
                self.send(400, {"error": str(exc)})
            except Exception as exc:
                print(f"Request failed: {exc}", file=sys.stderr)
                self.send(500, {"error": "The reply could not be completed. Check the terminal and try again."})

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{server.server_port}"
    print(f"\nOpen {url}\nPress Ctrl+C here to stop. Chats save to {manager.path}.")
    if open_browser:
        import webbrowser
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


def run_cli(manager, stream=True):
    print("\nChat ready. Type /help for commands.\n")
    while True:
        try:
            text = input(f"You [{manager.active.id[:4]}]: ").strip()
            if not text:
                continue
            command, _, argument = text.partition(" ")
            if command in ("/quit", "/exit"):
                manager.save()
                print("Chats saved. Goodbye.")
                return
            if command == "/help":
                print(HELP)
            elif command == "/context":
                info = manager.active.context()
                print(f"Context: {info['tokens']:,} / {info['limit']:,} tokens "
                      f"(includes system, roles, and assistant prefix).\n"
                      f"Output reserve: {info['output_reserve']:,}; "
                      f"room before the next reply: {info['available']:,} tokens.")
                if argument == "show":
                    print(json.dumps(manager.active.messages, ensure_ascii=False, indent=2))
            elif command == "/compact":
                result = manager.active.compact()
                if result["changed"]:
                    print(f"Compacted: {result['before']} → {result['after']} tokens "
                          f"({result['percent']}% smaller). Older details may be omitted.")
                else:
                    print(result["reason"])
                manager.save()
            elif command == "/reset":
                manager.active.reset()
                manager.save()
                print("Current chat cleared.")
            elif command == "/new":
                manager.new(argument[:200] or "New chat")
                manager.save()
                print(f"Started chat {manager.active.id}.")
            elif command == "/sessions":
                for session in manager.sessions.values():
                    marker = "*" if session.id == manager.active_id else " "
                    print(f"{marker} {session.id}  {session.name} ({len(session.transcript)//2} turns)")
            elif command == "/switch":
                manager.switch(argument)
                manager.save()
                print(f"Switched to {manager.active.name}.")
            elif command == "/save":
                manager.save()
                print(f"Saved to {manager.path}.")
            elif text.startswith("/"):
                print("Unknown command. Type /help.")
            else:
                print("Agent: ", end="", flush=True)
                result = manager.active.chat(text, stream=stream)
                if not stream:
                    print(result["reply"])
                if result["auto_compaction"] and result["auto_compaction"]["changed"]:
                    change = result["auto_compaction"]
                    print(f"[Older context shortened: {change['before']} → {change['after']} tokens]")
                manager.save()
        except (EOFError, KeyboardInterrupt):
            manager.save()
            print("\nChats saved. Goodbye.")
            return
        except Exception as exc:
            print(f"\n{exc}", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--max-context", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="0 uses deterministic greedy decoding")
    parser.add_argument("--system-prompt", default=SYSTEM_PROMPT)
    parser.add_argument("--sessions-file", type=Path,
                        default=Path(__file__).with_name("sessions.json"))
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--web", action="store_true", help="launch the local web interface")
    parser.add_argument("--open-browser", action="store_true")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-stream", action="store_true", help="disable CLI streaming")
    args = parser.parse_args()
    if args.max_context <= 0 or not 0 < args.max_new_tokens < args.max_context:
        parser.error("--max-new-tokens must be positive and smaller than --max-context")
    if not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("--temperature must be a finite, nonnegative number")
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")
    print(f"Loading {args.model}…", flush=True)
    try:
        backend = HFBackend(args.model, args.device, args.local_files_only)
        print(f"Ready on {backend.device}. Model context limit: {backend.context_limit:,} tokens.")
        manager = ChatManager(
            backend, args.sessions_file, max_context=args.max_context,
            max_new_tokens=args.max_new_tokens, system_prompt=args.system_prompt,
            temperature=args.temperature,
        )
        if args.web:
            run_web(manager, args.port, args.open_browser)
        else:
            run_cli(manager, stream=not args.no_stream)
        return 0
    except Exception as exc:
        print(f"Could not start: {exc}\nCheck the README for setup and model-download help.",
              file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
