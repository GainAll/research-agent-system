from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi import HTTPException

from research_agent.agents import graph
from research_agent.api import server
from research_agent.core import answer, query
from research_agent.core.query import RetrievedChunk


def chunk(source: str, chunk_id: str, text: str = "evidence") -> RetrievedChunk:
    return RetrievedChunk(
        text=text,
        source=source,
        page_number=1,
        chunk_id=chunk_id,
        distance=0.1,
    )


class PromptAndConversationTests(unittest.TestCase):
    def test_build_messages_inserts_history_before_current_question(self) -> None:
        messages = answer.build_messages(
            question="它的实验结果呢？",
            context="[S1]\ntext: result",
            history=[
                {"question": "论文 A 做了什么？", "answer": "论文 A 提出方法 X [S1]"},
            ],
        )

        self.assertEqual([m["role"] for m in messages], ["system", "user", "assistant", "user"])
        self.assertEqual(messages[1]["content"], "论文 A 做了什么？")
        self.assertIn("它的实验结果呢？", messages[-1]["content"])
        self.assertIn("Context:", messages[-1]["content"])

    def test_rewrite_query_uses_llm_and_falls_back_on_error(self) -> None:
        history = [{"question": "A 是什么？", "answer": "A 是一个方法。"}]
        with patch.object(graph, "generate_chat_completion", return_value="A 的实验结果"):
            self.assertEqual(graph.rewrite_query_for_retrieval("它的实验呢？", history), "A 的实验结果")

        with patch.object(graph, "generate_chat_completion", side_effect=RuntimeError("llm down")):
            self.assertEqual(graph.rewrite_query_for_retrieval("它的实验呢？", history), "它的实验呢？")

    def test_completed_run_records_conversation_turn_only_after_completion(self) -> None:
        server.CONVERSATIONS.clear()
        server.THREAD_CONVERSATION_ID.clear()
        server.THREAD_CONVERSATION_ID["thread-1"] = "conversation-1"

        server._record_conversation_turn(
            "thread-1",
            "human_review_required",
            {"question": "Q1", "answer": "draft"},
        )
        self.assertEqual(server.CONVERSATIONS, {})

        server._record_conversation_turn(
            "thread-1",
            "completed",
            {"question": "Q1", "answer": "final"},
        )
        self.assertEqual(server.CONVERSATIONS["conversation-1"], [{"question": "Q1", "answer": "final"}])


class RetrievalFlowTests(unittest.TestCase):
    def test_retrieve_node_rewrites_follow_up_before_hybrid_search(self) -> None:
        with (
            patch.object(graph, "rewrite_query_for_retrieval", return_value="ReAct benchmark results") as rewrite,
            patch.object(graph, "hybrid_search", return_value=[chunk("paper.pdf", "c1")]) as hybrid,
        ):
            result = graph.retrieve_node({
                "question": "它在哪些 benchmark 上实验？",
                "persist_dir": ".chroma",
                "collection_name": "research_chunks",
                "top_k": 3,
                "alpha": 0.25,
                "mode": "qa",
                "conversation_history": [{"question": "ReAct 是什么？", "answer": "ReAct 是 Agent 方法。"}],
                "node_trace": [],
            })

        rewrite.assert_called_once()
        hybrid.assert_called_once()
        self.assertEqual(hybrid.call_args.kwargs["question"], "ReAct benchmark results")
        self.assertEqual(hybrid.call_args.kwargs["alpha"], 0.25)
        self.assertEqual(result["node_trace"], ["retrieve:1"])
        self.assertEqual(result["retrieved_chunks"][0]["source"], "paper.pdf")

    def test_comparison_retrieval_splits_entities_and_deduplicates_chunks(self) -> None:
        def fake_hybrid_search(**kwargs):
            if kwargs["question"] == "A":
                return [chunk("a.pdf", "1"), chunk("shared.pdf", "same")]
            return [chunk("shared.pdf", "same"), chunk("b.pdf", "2")]

        with patch.object(graph, "hybrid_search", side_effect=fake_hybrid_search) as hybrid:
            chunks = graph._retrieve_for_comparison(
                entities=["A", "B"],
                persist_dir=Path(".chroma"),
                model_path=Path("models/bge-m3"),
                collection_name="research_chunks",
                top_k=6,
                alpha=0.4,
            )

        self.assertEqual([call.kwargs["question"] for call in hybrid.call_args_list], ["A", "B"])
        self.assertEqual([(c.source, c.chunk_id) for c in chunks], [
            ("a.pdf", "1"),
            ("shared.pdf", "same"),
            ("b.pdf", "2"),
        ])

    def test_hybrid_search_fuses_vector_and_bm25_rankings(self) -> None:
        fake_collection = Mock()
        fake_collection.count.return_value = 3
        fake_collection.query.return_value = {
            "ids": [["vector-only", "shared"]],
            "documents": [["semantic match", "shared match"]],
            "metadatas": [[
                {"source": "vector.pdf", "page_number": 1, "chunk_id": "v"},
                {"source": "shared.pdf", "page_number": 2, "chunk_id": "s"},
            ]],
            "distances": [[0.2, 0.3]],
        }
        fake_bm25 = Mock()
        fake_bm25.get_scores.return_value = [10.0, 9.0]

        with (
            patch.object(query, "get_existing_collection", return_value=fake_collection),
            patch.object(query, "embed_question", return_value=[0.0] * 1024),
            patch.object(query, "_get_bm25_index", return_value=(
                fake_bm25,
                ["bm25-only", "shared"],
                [
                    {"source": "keyword.pdf", "page_number": 3, "chunk_id": "k"},
                    {"source": "shared.pdf", "page_number": 2, "chunk_id": "s"},
                ],
                ["keyword match", "shared match"],
            )),
            patch.object(query, "_tokenize", return_value=["query"]),
        ):
            results = query.hybrid_search("query", Path(".chroma"), top_k=3, alpha=0.5)

        self.assertEqual(results[0].source, "shared.pdf")
        self.assertEqual({r.source for r in results}, {"shared.pdf", "vector.pdf", "keyword.pdf"})


class EndpointContractTests(unittest.TestCase):
    def test_empty_collection_health_shape_is_stable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = server.get_collection_health("research_chunks", persist_dir=str(Path(tmp) / "missing"))

        self.assertEqual(result["size"]["total_chunks"], 0)
        self.assertIn("coverage", result)
        self.assertIn("quality", result)
        self.assertIn("freshness", result)
        self.assertIn("redundancy", result)

    def test_compare_entities_uses_per_entity_retrieval_and_returns_citations(self) -> None:
        def fake_hybrid_search(**kwargs):
            return [chunk(f"{kwargs['question']}.pdf", f"{kwargs['question']}-1", text=f"{kwargs['question']} evidence")]

        with (
            patch.object(server, "hybrid_search", side_effect=fake_hybrid_search) as hybrid,
            patch.object(server, "generate_chat_completion", return_value="| 维度 | A | B |\n|---|---|---|") as llm,
        ):
            result = server.compare_entities(server.CompareRequest(
                entities=["A", "B"],
                persist_dir=".chroma",
                collection_name="research_chunks",
                top_k_per_entity=2,
            ))

        self.assertEqual([call.kwargs["question"] for call in hybrid.call_args_list], ["A", "B"])
        self.assertEqual(result["entities"], ["A", "B"])
        self.assertEqual([c["entity"] for c in result["citations"]], ["A", "B"])
        self.assertIn("A evidence", llm.call_args.kwargs["messages"][1]["content"])

    def test_compare_entities_raises_404_when_no_evidence_found(self) -> None:
        with patch.object(server, "hybrid_search", return_value=[]):
            with self.assertRaises(HTTPException) as ctx:
                server.compare_entities(server.CompareRequest(
                    entities=["A", "B"],
                    persist_dir=".chroma",
                    collection_name="research_chunks",
                ))

        self.assertEqual(ctx.exception.status_code, 404)


if __name__ == "__main__":
    unittest.main()
