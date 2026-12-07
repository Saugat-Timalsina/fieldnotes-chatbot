# Fieldnotes

A local chatbot built with Hugging Face Transformers. It has a web interface, a streaming terminal mode, separate chat sessions, and tools to inspect and compact conversation context.

![Fieldnotes web interface](docs/interface.png)

[Watch the public demo](https://drive.google.com/file/d/1N24BtEUkTbuXBD7pfANSFXsvmgk7FYYi/view). The 41-second recording shows real model replies, context shrinking from **287 to 135 tokens**, a follow-up question, and switching between chats. It is an automated walkthrough of the running app.

## Run locally

Python 3.11 or 3.12 is recommended for a new environment. The app was tested on macOS with Python 3.9.6, Transformers 4.57.6, and PyTorch 2.8.0.

```bash
git clone https://github.com/Saugat-Timalsina/fieldnotes-chatbot.git
cd fieldnotes-chatbot
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python chat-hf.py --web --open-browser
```

On Windows, use `python -m venv .venv` and `.venv\Scripts\activate` to create and activate the environment.

Open [http://127.0.0.1:7860](http://127.0.0.1:7860) if the browser does not open. The first run downloads the model; later runs use its cache. No API key is needed. Press Ctrl+C in the terminal to stop the server.

The web interface runs on the computer that starts the Python program. GitHub stores the code; it does not host a live model or chatbot.

For terminal chat:

```bash
python chat-hf.py
```

## Features

- System prompt and conversation history across replies.
- Live token counts, reply-space reservation, and a prompt inspector.
- Manual compaction with before-and-after counts, plus automatic compaction when context fills up.
- Separate conversations with switching and local save/restore.
- Responsive web interface with keyboard shortcuts and code formatting.
- Streaming replies in the terminal.

The default model is **Qwen/Qwen3-0.6B**, with thinking disabled. Use `--device cpu` to force CPU inference, `--local-files-only` to use an already downloaded model without network access, or `--port 7861` if the default port is busy.

The smaller model from the starter template also works:

```bash
python chat-hf.py --model HuggingFaceTB/SmolLM2-135M-Instruct --sessions-file smol-chats.json --web
```

Use a separate sessions file when changing models. Chats save to `sessions.json` beside the program unless `--sessions-file` specifies another path.

## Context and compaction

The token count uses the same tokenizer and chat template as generation. It includes the system prompt, role formatting, and the next assistant prefix. Your next message adds more tokens; the available-space figure also subtracts the reply reserve.

Compaction keeps selected excerpts from older messages, prioritizing user messages. The latest complete exchange stays if there is also room for older excerpts. The system prompt stays intact, and the full display transcript remains saved separately. Very short conversations may not have enough context to compact usefully.

Compaction can omit details, and the small model can still give incorrect answers. Browser tabs share one active conversation; this is a single-user local app.

## Terminal commands

| Command | Action |
| --- | --- |
| `/help` | List commands |
| `/context` | Show token counts, context limit, and reply reserve |
| `/context show` | Also print current model messages |
| `/compact` | Shorten context and report tokens saved |
| `/reset` | Clear the current chat |
| `/new [name]` | Create a separate conversation |
| `/sessions` | List conversation IDs |
| `/switch <id>` | Switch chats; a unique ID prefix works |
| `/save` | Save all conversations |
| `/quit` | Save and exit |

## Checks

The 15 core tests need no model download or third-party packages:

```bash
python -m unittest -v test_chat_hf
```

They check history retention, compaction, context limits, failure recovery, session isolation, and saved-data validation. CPU and Apple MPS inference, streaming, and the desktop and phone layouts were also exercised locally. See [VALIDATION.txt](VALIDATION.txt) for the checks and their limits.

Optional browser checks use Playwright. Start the web app in another terminal, then run:

```bash
npm install playwright
npx playwright install chromium
node browser_checks.cjs
```

Add `--record` to save a browser recording. Generated files go into the ignored `demo/` directory.

## Files

| File | Purpose |
| --- | --- |
| `chat-hf.py` | Entry point |
| `chat_hf.py` | Model backend, context, sessions, CLI, and local server |
| `web.html` | Web interface |
| `requirements.txt` | Python dependencies |
| `test_chat_hf.py` | Core tests |
| `browser_checks.cjs` | Optional UI checks and recording |

Built from the course's `chat-hf-template.py` starter.

## References

- [Transformers chat templates](https://huggingface.co/docs/transformers/v4.57.6/en/chat_templating)
- [Transformers generation API](https://huggingface.co/docs/transformers/v4.57.6/en/main_classes/text_generation)
- [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)
- [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct)
