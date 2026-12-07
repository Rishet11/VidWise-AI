import asyncio
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from mcp.server.fastmcp.exceptions import ToolError

from core.types import AnswerResult, Chunk


def test_registered_mcp_tools(monkeypatch):
    video_ids = [f"video{i:06d}" for i in range(7)]
    urls = [f"https://youtu.be/{video_id}" for video_id in video_ids]
    video = {"video_id": video_ids[0], "title": "Sample", "url": urls[0]}
    chunk = Chunk("sample:0", video_ids[0], "Sample", "Evidence", 42, 48, urls[0])
    answer = AnswerResult("An answer", [chunk], {"llm_calls": 1})
    build_index = Mock(side_effect=lambda transcripts: tuple(transcripts))
    get_transcript = Mock(side_effect=lambda video_id: video_id)
    run_research = Mock(return_value=answer)
    dependencies = {
        "core.answer": SimpleNamespace(run_research=run_research),
        "core.discovery": SimpleNamespace(search_topic=Mock(return_value=[video])),
        "core.embeddings": SimpleNamespace(build_index=build_index),
        "core.transcript": SimpleNamespace(
            extract_youtube_id=dict(zip(urls, video_ids)).get,
            get_transcript=get_transcript,
        ),
    }
    for name, module in dependencies.items():
        monkeypatch.setitem(sys.modules, name, module)
    path = Path(__file__).resolve().parents[1] / "vidwise_mcp/server.py"
    spec = importlib.util.spec_from_file_location("vidwise_mcp.server", path)
    server = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, server)
    spec.loader.exec_module(server)

    async def call(name, arguments):
        (content,) = await server.mcp.call_tool(name, arguments)
        return json.loads(content.text)

    async def check_tools():
        tools = await server.mcp.list_tools()
        assert {tool.name for tool in tools} == {"ingest_videos", "search_corpus", "research_topic"}
        with pytest.raises(ToolError, match="between one and six URLs"):
            await server.mcp.call_tool("ingest_videos", {"urls": urls})
        get_transcript.assert_not_called()
        build_index.assert_not_called()

        ingested = await call("ingest_videos", {"urls": urls[:6]})
        corpus_id = "-".join(video_ids[:6])
        assert ingested == {"corpus_id": corpus_id, "videos": video_ids[:6]}

        question = "What does the video say?"
        search = await call("search_corpus", {"corpus_id": corpus_id, "question": question})
        assert search == {"answer": answer.answer, "citations": [f"{urls[0]}?t=42s"], "trace": answer.trace}
        run_research.assert_called_once_with(tuple(video_ids[:6]), question)

        research = await call("research_topic", {"topic": "Sample", "question": question})
        assert research == {"videos": [video], **search}
        run_research.assert_called_with((video_ids[0],), question)

    asyncio.run(check_tools())
