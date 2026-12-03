from __future__ import annotations

import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from uuid import uuid4
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from research_agent.api import server
from research_agent.core.run_registry import RunRegistry
from tests.fixtures.survey_mvp import paper_payload


class SurveyMvpContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(server.api)

    def test_module_dispositions_define_survey_first_surface(self) -> None:
        dispositions = {item["module_name"]: item for item in server.MODULE_DISPOSITIONS}

        self.assertEqual(dispositions["Survey mode"]["disposition"], "keep")
        self.assertEqual(dispositions["Knowledge map"]["disposition"], "remove")
        self.assertEqual(dispositions["Code experiment lab"]["disposition"], "defer")
        self.assertEqual(dispositions["Health dashboard"]["disposition"], "hide")

        response = self.client.get("/modules/dispositions")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.json()["modules"]), len(server.MODULE_DISPOSITIONS))

    def test_survey_presets_endpoint_returns_default_preset(self) -> None:
        response = self.client.get("/survey/presets")

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertGreaterEqual(len(data["presets"]), 1)
        preset = data["presets"][0]
        self.assertIn("preset_id", preset)
        self.assertIn("required_sections", preset)
        self.assertIn("provenance", preset)

    def test_run_request_accepts_preset_id(self) -> None:
        request = server.RunRequest(question="AI Agent 工具调用", mode="survey", preset_id="field_survey")

        self.assertEqual(request.preset_id, "field_survey")

    def test_default_preset_records_original_provenance(self) -> None:
        preset = server.SURVEY_PROMPT_PRESETS[0]

        self.assertEqual(preset["preset_id"], "field_survey")
        self.assertEqual(preset["provenance"], "original")
        self.assertIn("license", preset["license_note"].lower())


class FrontendScopeTests(unittest.TestCase):
    def test_non_mvp_modules_are_not_primary_navigation(self) -> None:
        app_source = Path("frontend/src/App.tsx").read_text(encoding="utf-8")

        self.assertNotIn("KnowledgeMap", app_source)
        self.assertNotIn("ExperimentLab", app_source)
        self.assertNotIn("SkillRunner", app_source)
        self.assertNotIn("HealthDashboard", app_source)
        self.assertNotIn("ComparisonAnalysis", app_source)
        self.assertNotIn('view === "knowledge_map"', app_source)
        self.assertNotIn('setView("experiment_lab")', app_source)

    def test_unused_knowledge_map_api_client_is_removed(self) -> None:
        api_source = Path("frontend/src/api.ts").read_text(encoding="utf-8")

        self.assertNotIn("getKnowledgeGraph", api_source)
        self.assertNotIn("KnowledgeGraphResponse", api_source)

    def test_retained_deferred_backend_endpoints_still_respond(self) -> None:
        client = TestClient(server.api)

        self.assertEqual(client.get("/experiments").status_code, 200)
        self.assertEqual(client.get("/skills").status_code, 200)

    def test_public_build_has_no_experiment_execution_route(self) -> None:
        client = TestClient(server.api)
        self.assertEqual(client.post("/experiments/run", json={"code": "print(1)"}).status_code, 405)


class RunLifecycleTests(unittest.TestCase):
    def test_cancel_run_marks_thinking_run_canceled(self) -> None:
        client = TestClient(server.api)
        thread_id = str(uuid4())
        server.RUN_REGISTRY.register(thread_id, title="cancel me", mode="survey", status="thinking")
        server.RUN_PROGRESS[thread_id] = {"status": "thinking"}

        try:
            response = client.post(f"/runs/{thread_id}/cancel")

            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["status"], "canceled")
            self.assertEqual(server.RUN_REGISTRY.get(thread_id).status, "canceled")
        finally:
            server.RUN_PROGRESS.pop(thread_id, None)
            server.RUN_CANCELLATIONS.discard(thread_id)
            server.RUN_REGISTRY.delete(thread_id)

    def test_registry_marks_restart_orphaned_thinking_runs_interrupted(self) -> None:
        with TemporaryDirectory() as tmpdir:
            registry = RunRegistry(Path(tmpdir) / "runs.sqlite")
            thread_id = str(uuid4())
            registry.register(thread_id, title="orphaned", mode="survey", status="thinking")

            changed = registry.mark_interrupted_thinking_runs()

            record = registry.get(thread_id)
            self.assertEqual(changed, 1)
            self.assertEqual(record.status, "error")
            self.assertIn("server restarted", record.error)

    def test_run_agent_background_passes_collection_name(self) -> None:
        """collection_name 必须从 RunRequest 透传到 run_agent，否则永远用默认库 research_chunks。"""
        thread_id = str(uuid4())
        server.RUN_REGISTRY.register(thread_id, title="t", mode="survey", status="thinking")
        request = server.RunRequest(
            question="surrogate",
            persist_dir=".chroma",
            collection_name="e2e_surrogate",
            mode="survey",
        )
        try:
            with patch.object(server, "run_agent", return_value={}) as mock_run, \
                 patch.object(server, "get_interrupt_payload", return_value=None), \
                 patch.object(server, "_record_conversation_turn"):
                server._run_agent_background(thread_id, request)
        finally:
            server.RUN_PROGRESS.pop(thread_id, None)
            server.RUN_STATES.pop(thread_id, None)
            server.RUN_REGISTRY.delete(thread_id)

        self.assertEqual(mock_run.call_args.kwargs["collection_name"], "e2e_surrogate")


class TrustedDownloadTests(unittest.TestCase):
    def test_trusted_arxiv_url_is_allowed(self) -> None:
        paper = paper_payload(pdf_url="https://arxiv.org/pdf/1706.03762.pdf", source="arxiv")

        result = server.validate_paper_download_candidate(paper)

        self.assertTrue(result.allowed)
        self.assertEqual(result.reason, "")

    def test_arxiv_pdf_url_without_extension_is_allowed(self) -> None:
        # arxiv 的 /pdf/<id>v<N> URL 没有 .pdf 后缀，不能被 Path.suffix 取到的伪后缀误拒
        paper = paper_payload(pdf_url="https://arxiv.org/pdf/2607.09382v1", source="arxiv")

        result = server.validate_paper_download_candidate(paper)

        self.assertTrue(result.allowed)
        self.assertEqual(result.reason, "")

    def test_openreview_pdf_url_is_allowed(self) -> None:
        # openreview 的 /pdf?id=<id> URL 无 .pdf 后缀，路径以 /pdf 结尾应放行（可信主机 + PDF 端点）
        paper = paper_payload(pdf_url="https://openreview.net/pdf?id=abc123", source="openalex")

        result = server.validate_paper_download_candidate(paper)

        self.assertTrue(result.allowed)
        self.assertEqual(result.reason, "")

    def test_untrusted_host_is_rejected(self) -> None:
        paper = paper_payload(pdf_url="https://evil.example/malware.pdf", source="arxiv")

        result = server.validate_paper_download_candidate(paper)

        self.assertFalse(result.allowed)
        self.assertEqual(result.status, "unsafe_download_rejected")
        self.assertIn("untrusted", result.reason.lower())

    def test_non_pdf_extension_is_rejected(self) -> None:
        paper = paper_payload(pdf_url="https://arxiv.org/pdf/1706.03762.exe", source="arxiv")

        result = server.validate_paper_download_candidate(paper)

        self.assertFalse(result.allowed)
        self.assertEqual(result.status, "unsafe_download_rejected")

    def test_download_rejects_non_pdf_bytes_before_writing(self) -> None:
        response = Mock()
        response.headers = {"content-type": "application/pdf"}
        response.content = b"not a pdf"
        response.raise_for_status.return_value = None
        paper = paper_payload()

        with patch.object(server.requests, "get", return_value=response):
            result = server.download_trusted_pdf_bytes(paper)

        self.assertFalse(result.allowed)
        self.assertEqual(result.status, "unsafe_download_rejected")
        self.assertIn("PDF", result.reason)

    def test_download_accepts_pdf_bytes(self) -> None:
        response = Mock()
        response.headers = {"content-type": "application/pdf"}
        response.content = b"%PDF-1.7\ncontent"
        response.raise_for_status.return_value = None
        paper = paper_payload()

        with patch.object(server.requests, "get", return_value=response):
            result = server.download_trusted_pdf_bytes(paper)

        self.assertTrue(result.allowed)
        self.assertEqual(result.content, b"%PDF-1.7\ncontent")


if __name__ == "__main__":
    unittest.main()
