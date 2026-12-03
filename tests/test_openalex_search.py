"""spec-005 OpenAlex 检索契约测试。

mock OpenAlex 响应（不依赖网络），覆盖：字段解析、倒排摘要还原、venue 白名单边界匹配、
两模式 filter 构造、失败 raise（不静默空）、frontier (A) 失败容错。
"""

from __future__ import annotations

import unittest
from unittest.mock import Mock, patch

import requests

from research_agent.search import openalex_search
from research_agent.search.openalex_search import (
    _extract_arxiv_id,
    _parse_work,
    _restore_abstract,
    _venue_matches,
    search_openalex,
)


def _mock_resp(works: list[dict]) -> Mock:
    resp = Mock()
    resp.json.return_value = {"results": works}
    resp.raise_for_status.return_value = None
    return resp


def _work(wid: str, title: str, **kw) -> dict:
    """构造一个最小 OpenAlex work。"""
    base = {
        "id": f"https://openalex.org/{wid}",
        "title": title,
        "publication_year": 2024,
        "cited_by_count": 10,
        "authorships": [],
        "primary_location": {"source": {"display_name": "", "type": ""}},
        "open_access": {"is_oa": False, "oa_url": None},
        "abstract_inverted_index": None,
        "doi": None,
        "locations": [],
    }
    base.update(kw)
    return base


class OpenAlexParseTests(unittest.TestCase):
    def test_restore_abstract_from_inverted_index(self) -> None:
        self.assertEqual(_restore_abstract({"Hello": [0], "world": [1]}), "Hello world")
        self.assertEqual(_restore_abstract(None), "")
        # 乱序的 positions 也能按位置还原
        idx = {"B": [1], "A": [0], "C": [2]}
        self.assertEqual(_restore_abstract(idx), "A B C")

    def test_parse_work_maps_all_fields(self) -> None:
        work = _work(
            "W123", "Test Paper",
            publication_year=2024, cited_by_count=42,
            authorships=[{"author": {"display_name": "Alice"}},
                         {"author": {"display_name": "Bob"}}],
            primary_location={"source": {"display_name": "NeurIPS", "type": "conference"}},
            open_access={"is_oa": True, "oa_url": "https://arxiv.org/pdf/2401.00001.pdf"},
            abstract_inverted_index={"Deep": [0], "learning": [1]},
            doi="10.48550/arxiv.2401.00001",
        )
        p = _parse_work(work, "frontier")
        self.assertEqual(p.title, "Test Paper")
        self.assertEqual(p.year, 2024)
        self.assertEqual(p.citation_count, 42)
        self.assertEqual(p.authors, ["Alice", "Bob"])
        self.assertEqual(p.venue, "NeurIPS")
        self.assertEqual(p.venue_type, "conference")
        self.assertTrue(p.is_oa)
        self.assertEqual(p.pdf_url, "https://arxiv.org/pdf/2401.00001.pdf")
        self.assertEqual(p.mode, "frontier")
        self.assertEqual(p.abstract, "Deep learning")
        self.assertEqual(p.arxiv_id, "2401.00001")
        self.assertEqual(p.source, "openalex")
        self.assertEqual(p.paper_id, "W123")

    def test_extract_arxiv_id_from_doi_or_locations(self) -> None:
        self.assertEqual(_extract_arxiv_id({"doi": "10.48550/arxiv.2301.00002"}), "2301.00002")
        self.assertEqual(
            _extract_arxiv_id({"doi": None, "locations": [{"pdf_url": "https://arxiv.org/pdf/1706.03762v1"}]}),
            "1706.03762v1",
        )
        self.assertIsNone(_extract_arxiv_id({"doi": "10.1000/xyz", "locations": []}))


class VenueWhitelistTests(unittest.TestCase):
    def test_short_word_boundary_matching(self) -> None:
        # 命中
        self.assertTrue(_venue_matches("Conference on Neural Information Processing Systems"))
        self.assertTrue(_venue_matches("NeurIPS 2024"))
        self.assertTrue(_venue_matches("Nature Machine Intelligence"))
        self.assertTrue(_venue_matches("Science"))
        self.assertTrue(_venue_matches("Science Advances"))
        self.assertTrue(_venue_matches("Nature"))
        # 不误命中：Nature 不应命中 Natural，Science 不应命中 Sciences（边界）
        self.assertFalse(_venue_matches("Natural Language Processing"))
        self.assertFalse(_venue_matches("Journal of Sciences"))
        # Science 前缀匹配：不应命中 "Computer Science"、"Materials Science"（它们不以 Science 开头）
        self.assertFalse(_venue_matches("Al-Noor Journal of Engineering Management and Computer Science"))
        self.assertFalse(_venue_matches("Materials Science"))
        # ACL 短词边界：不应命中 oracle
        self.assertFalse(_venue_matches("oracle"))
        # 空值
        self.assertFalse(_venue_matches(""))

    def test_long_word_substring_matching(self) -> None:
        self.assertTrue(_venue_matches("IEEE Transactions on Pattern Analysis and Machine Intelligence"))
        self.assertTrue(_venue_matches("Journal of Machine Learning Research"))
        self.assertFalse(_venue_matches("Some Random Workshop"))


class OpenAlexSearchModeTests(unittest.TestCase):
    @patch("research_agent.search.openalex_search.requests.get")
    def test_corpus_3y_filter_and_citation_sort(self, mock_get: Mock) -> None:
        mock_get.return_value = _mock_resp([_work("W1", "P")])
        results = search_openalex("surrogate", mode="corpus_3y", limit=10)

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].mode, "corpus_3y")
        params = mock_get.call_args.kwargs["params"]
        self.assertIn("title_and_abstract.search:surrogate", params["filter"])
        self.assertIn("publication_year:", params["filter"])
        self.assertIn("type:article", params["filter"])
        self.assertIn("concepts.id:", params["filter"])  # CS 概念过滤，避免多义词命中无关领域
        self.assertEqual(params["sort"], "cited_by_count:desc")

    @patch("research_agent.search.openalex_search.requests.get")
    def test_frontier_combines_recent_topvenue_and_important(self, mock_get: Mock) -> None:
        recent_top = _work("W1", "Recent", publication_year=2026, cited_by_count=1,
                           primary_location={"source": {"display_name": "NeurIPS", "type": "conference"}})
        recent_nontop = _work("W2", "NonTopRecent", publication_year=2026, cited_by_count=1,
                              primary_location={"source": {"display_name": "Random Workshop", "type": "conference"}})
        important = _work("W3", "Important", publication_year=2024, cited_by_count=500,
                          primary_location={"source": {"display_name": "Some Journal", "type": "journal"}})
        # (A) 近6月返回 [recent_top, recent_nontop]，(B) 近3年返回 [important]
        mock_get.side_effect = [
            _mock_resp([recent_top, recent_nontop]),
            _mock_resp([important]),
        ]
        results = search_openalex("surrogate", mode="frontier", limit=5)

        titles = [p.title for p in results]
        self.assertIn("Recent", titles)          # (A) 白名单命中，保留
        self.assertNotIn("NonTopRecent", titles)  # (A) 白名单未命中，过滤掉
        self.assertIn("Important", titles)        # (B) 高被引，保留
        for p in results:
            self.assertEqual(p.mode, "frontier")
        # 两次调用：(A) 用 from_publication_date，(B) 用 publication_year
        filters_a = mock_get.call_args_list[0].kwargs["params"]["filter"]
        filters_b = mock_get.call_args_list[1].kwargs["params"]["filter"]
        self.assertIn("from_publication_date:", filters_a)
        self.assertIn("publication_year:", filters_b)

    @patch("research_agent.search.openalex_search.requests.get")
    def test_corpus_3y_failure_raises_not_silent(self, mock_get: Mock) -> None:
        mock_get.side_effect = requests.RequestException("429 rate limited")
        with self.assertRaises(requests.RequestException):
            search_openalex("surrogate", mode="corpus_3y", limit=5)

    @patch("research_agent.search.openalex_search.requests.get")
    def test_frontier_tolerates_recent_failure_returns_important(self, mock_get: Mock) -> None:
        """(A) 失败、(B) 成功 -> 返回 (B) 结果，不静默空。"""
        important = _work("W3", "Important", cited_by_count=500)
        mock_get.side_effect = [requests.RequestException("fail"), _mock_resp([important])]
        results = search_openalex("surrogate", mode="frontier", limit=5)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].title, "Important")

    @patch("research_agent.search.openalex_search.requests.get")
    def test_frontier_both_fail_raises(self, mock_get: Mock) -> None:
        mock_get.side_effect = requests.RequestException("down")
        with self.assertRaises(requests.RequestException):
            search_openalex("surrogate", mode="frontier", limit=5)


if __name__ == "__main__":
    unittest.main()
