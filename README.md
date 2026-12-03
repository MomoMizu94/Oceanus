# Oceanus

Oceanus is a terminal-based AI agent for coding and research. Open it in a project directory and give it a task. It can read the code, make an edit, run a check, and use the result to decide what to do next. You can run the model locally with Ollama or use the OpenAI API.

## A look at Oceanus

<a href="./oceanus.png"><img src="./oceanus.png" width="420" alt="Oceanus welcome screen with its blue-haired mascot"></a>

## Getting started

You'll need Python 3.12 or newer and [uv](https://docs.astral.sh/uv/). On Linux, install your distribution's `bubblewrap` package to let Oceanus run shell commands in its sandbox.

```sh
git clone https://github.com/MomoMizu94/Oceanus.git
cd Oceanus
uv sync
source .venv/bin/activate
```

`uv sync` creates `.venv` and installs the exact package versions recorded in `uv.lock`. A plain `pip install -e .` ignores that file and can install newer releases that haven't been tested with Oceanus.

Choose how you want to run the model before sending your first prompt.

- For **local inference**, start Ollama with a locally installed model that supports tool calls. Oceanus uses the Ollama server at `127.0.0.1:11434` for listing and running models. To use another server, set `OLLAMA_API_BASE` in the shell where you launch Oceanus. A remote endpoint receives the active conversation and tool results, including history restored with `/continue`.
- For **OpenAI**, set `OPENAI_API_KEY` in the shell where you launch Oceanus, then select the OpenAI model. With this option, the conversation and tool results used by the model go to the API.

With the virtual environment still active, change into the directory you want Oceanus to work in. For a first run, you can use an empty folder.

```sh
mkdir -p ~/oceanus-demo
cd ~/oceanus-demo
python -m agent_core.tui
```

Type `/model` to pick your model. For a quick tour of file approvals, open `/permissions`, choose **Read Only**, and try the prompt below.

> Create a file called hello.txt containing the words Hello from Oceanus on one line.

Approve the write, then open `hello.txt` to see the result. Oceanus saves your conversation automatically under `~/.local/share/oceanus/sessions/`. To pick up where you left off, use `/exit`, relaunch Oceanus from the same directory, and type `/continue`.

If autosave fails, Oceanus keeps the conversation in memory. Fix the storage issue and type `/save` to retry. `/exit` also retries and keeps the window open if saving still fails.

## Common commands

Type `/` in the Oceanus prompt to see the full list. Use the arrow keys to pick a command and press Enter.

| Command | What it does |
| --- | --- |
| `/continue` | Pick up a saved conversation in current directory. Press Delete, then `y`, to delete one. |
| `/model` | Choose which model to use. |
| `/reasoning` | Adjust how much the model thinks, if it supports that setting. |
| `/thinking` | Make the model's thinking blocks start open, or folded again. Oceanus remembers your choice. |
| `/permissions` | Choose when Oceanus asks before taking an action. |
| `/skills` | Pick an installed skill to add to your prompt. |
| `/image` | Generate a picture from your own words. The chat model never sees the request. |
| `/imagemodel` | Choose which image profile to generate with. |
| `/cancel` | Stop the current task and keep the conversation open. |
| `/exit` | Quit Oceanus when no task is running. |

## Tune it how you like

For conventions Oceanus should follow on every task in a project, put an `AGENTS.md` in that project's root. For a workflow you want to invoke by name, put a `SKILL.md` under `~/.oceanus/skills/<name>/` with a name and description in its YAML frontmatter. Type `$` in the prompt to see your installed skills.

The first time you use a local model, Oceanus writes a profile for it in `~/.oceanus/model-profiles.json`. The profile holds the context size, the most tokens one reply may use, and a few other settings. For a new model, Oceanus estimates the context size from the free graphics memory, so check the file after the first run and change the numbers if the model runs too slowly or runs out of room. When `OCEANUS_OLLAMA_NUM_CTX` or `OCEANUS_MAX_COMPLETION_TOKENS` is set, it wins over the profile.

Web search uses Tavily and reads `TAVILY_API_KEY` from the environment. It's optional for coding tasks.

## Local images

Oceanus can generate pictures with a ComfyUI server that you run yourself on `127.0.0.1`. It never installs ComfyUI or downloads models. Describe your setup in `~/.oceanus/image-generation.json`:

```json
{
  "comfy_url": "http://127.0.0.1:8189",
  "profile": "z-image-base",
  "prompt_model": "owner/model:tag",
  "profiles": {
    "anime": {
      "graph": "sdxl",
      "label": "Anime",
      "checkpoint": "your-checkpoint.safetensors",
      "prompt_style": "tags"
    }
  }
}
```

The `z-image-base` profile is built in. It needs `z_image_bf16.safetensors`, `qwen_3_4b.safetensors` and `ae.safetensors` in ComfyUI's model folders. Add your own SDXL checkpoints under `profiles`. Your model names stay in that file and never end up in the repository. Type `/imagemodel` to switch profiles. The picker starts from `profile` each time Oceanus launches.

`prompt_model` is optional. It names an Ollama model that writes the final image prompt from your own words. Without it, the chat model writes the prompt and `/image` is unavailable. With it, `/image <description>` sends your words straight to that model, so the chat model never sees them.

Oceanus unloads the chat model before it generates a picture, then frees ComfyUI's GPU memory. Saved PNGs keep the prompt and model details in their metadata, so check them before you share a picture.

## Trying it out

If you try Oceanus on one of your projects, I'd like to hear where it helped and where you had to step in. For a bug, open a GitHub issue with a small made-up prompt or redacted steps that reproduce it. Include the model, permission mode, and what you expected and saw. Keep credentials, customer data, and private code out of the example. Please don't upload raw session JSON or tool output.
