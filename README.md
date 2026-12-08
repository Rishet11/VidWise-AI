---
title: VidWise
emoji: 🎥
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
thumbnail: https://huggingface.co/spaces/Rishet11/vidwise/resolve/main/docs/og_image.png
---

# VidWise

Ask questions across YouTube videos and jump to the transcript moments behind the answer.

[Try the live demo](https://huggingface.co/spaces/Rishet11/vidwise)

The Space sleeps when idle and takes a while to wake. [Space status](https://huggingface.co/api/spaces/Rishet11/vidwise/runtime)

VidWise accepts up to six YouTube links, playlist links, or uploaded subtitle files. It
searches their transcripts, drafts an answer from the retrieved sections, and attaches
clickable timestamp citations. Those citations make the answer easier to inspect. They do
not guarantee that every generated claim is correct.

## What is implemented

- Research across as many as six videos in one session
- Direct links to cited transcript timestamps
- YouTube URLs, public playlists, and SRT, VTT, TXT, or JSON subtitle uploads
- Semantic retrieval with optional query expansion and local cross-encoder reranking
- An MCP server for transcript search from compatible agent clients
- A reproducible evaluation runner with saved run artifacts

## How a question is answered

```mermaid
flowchart TD
    Videos[YouTube links] --> Transcripts["Transcript cache, then Supadata captions"]
    Transcripts -.-> Local["Local caption fallback (evaluation CLI with --allow-local)"]
    Upload[Subtitle upload] --> Chunks[Overlapping chunks with video IDs and timestamps]
    Transcripts --> Chunks --> Index[BGE embeddings in a shared FAISS index]
    Local --> Chunks
    Question --> Mode{Retrieval mode}
    Mode --> Single[Original question]
    Mode --> Multi[Original question plus Gemini query variants]
    Mode -.-> HyDE["HyDE (evaluation CLI with --config hyde)"]
    Single --> Search["BGE query embeddings and FAISS search (up to 12 unique chunks)"]
    Multi --> Search
    HyDE --> Search
    Index --> Search
    Search --> Select[Optional cross-encoder reranking, then keep up to 6 chunks]
    Select --> Answer[Gemini returns JSON with claims and chunk IDs]
    Question --> Answer
    Answer --> Citations[Validate chunk IDs and return timestamp links]
```

In HyDE mode, Gemini writes a hypothetical answer passage. Retrieval searches with that passage and skips the BGE query prefix.

## Run it locally

You need Python 3.11 and a
[Google AI Studio API key](https://aistudio.google.com/). A
[Supadata](https://supadata.ai) key is optional and enables live transcript fetching.

```bash
git clone https://github.com/Rishet11/VidWise-AI
cd VidWise-AI

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# Add GOOGLE_API_KEY. Add SUPADATA_API_KEY only if you need live transcript fetching.

streamlit run app.py
```

Without a Supadata key, the app loads cached captions and skips uncached videos with a warning. You can upload subtitle files directly.

### Docker

```bash
docker build -t vidwise .
docker run --rm -p 7860:7860 --env-file .env vidwise
```

## Connect an MCP client

Install the local dependencies above. Replace the two paths in your client's stdio configuration. `mcp_server.py` starts the server in `vidwise_mcp/server.py`.

```json
{
  "mcpServers": {
    "vidwise": {
      "command": "/absolute/path/VidWise-AI/.venv/bin/python",
      "args": ["/absolute/path/VidWise-AI/mcp_server.py"]
    }
  }
}
```

Use `GOOGLE_API_KEY` for answers, `SUPADATA_API_KEY` for uncached captions, and `YOUTUBE_API_KEY` for topic discovery.

- `ingest_videos` takes up to six YouTube links and returns a `corpus_id` and video IDs.
- `search_corpus` uses that ID in the same server process and returns `answer`, `citations` (timestamp URLs), and `trace`.
- `research_topic` discovers and ingests a corpus, then returns the same answer fields and the discovered `videos`.

## Evaluation status

The committed report is a partial baseline from an older retrieval stack. Claim support and judge agreement still need human review.

The evaluation uses the app's `VIDWISE_MODEL` setting, which defaults to `gemini-3.1-flash-lite`. Pass `--model` to choose a different model for a run.

With the local dependencies installed and `GOOGLE_API_KEY` set, run all configurations with the same command as GitHub Actions.

```bash
python benchmarks/run_eval.py --config all --runs 3 --allow-local --results-md benchmarks/runs/RESULTS.md
```

Run **Evaluation** from the Actions tab with the `GEMINI_API_KEY` repository secret. It uploads `latest.json` and `RESULTS.md`. Add `SUPADATA_API_KEY` to use Supadata. The repository has no transcript cache. YouTube often blocks hosted runner IPs, so run the command on your machine if caption fetching fails in CI. [Transcript library notes](https://github.com/jdepoix/youtube-transcript-api#working-around-ip-bans-requestblocked-or-ipblocked-exception).

See [the archived baseline](benchmarks/RESULTS.md) and
[the evaluation method](docs/METHODOLOGY.md) for the protocol and remaining validation work.

## Privacy and operating limits

- Runtime event logs contain counts, latency, and hashed session identifiers. They do not contain
  questions or raw transcripts.
- Transcripts are cached on the host to reduce repeated provider usage.
- The public deployment limits questions per session and per day to protect shared API quotas.
- Private, restricted, deleted, or uncaptioned YouTube videos can be replaced with uploaded
  subtitle files.

## Project layout

```text
core/          Transcript ingestion, retrieval, and cited answer generation
benchmarks/    Evaluation set, runner, and saved results
docs/          Evaluation and implementation notes
mcp_server.py  MCP entry point
app.py         Streamlit interface
```

## Main dependencies

- [Google Gemini](https://deepmind.google/technologies/gemini/) for answer generation
- [FAISS](https://github.com/facebookresearch/faiss) for vector search
- [Streamlit](https://streamlit.io) for the interface
- [Supadata](https://supadata.ai) for optional YouTube transcript fetching
- [Hugging Face Spaces](https://huggingface.co/spaces) for the public deployment

MIT licensed. Built by [Rishet Mehra](https://github.com/Rishet11).
