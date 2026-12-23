from src.backend.synthesis import add_citations

SOURCES = [
    {"url": "https://a.org/1", "title": "A", "opened": True},
    {"url": "https://b.org/2", "title": "B", "opened": False},
]


def test_unknown_urls_are_removed_and_reported():
    report, stats = add_citations("True [src: https://a.org/1]. Fake [src: https://no.pe/x].", SOURCES)
    assert "True [^1]. Fake." in report and "no.pe" not in report
    assert stats == {"cited": 1, "opened": 1, "removed_unknown": ["https://no.pe/x"]}


def test_repeat_in_one_paragraph_keeps_the_last_marker():
    body = "One [src: https://a.org/1]. Two [src: https://a.org/1].\nThree [src: https://a.org/1]."
    report, _ = add_citations(body, SOURCES)
    assert report.startswith("One. Two [^1].\nThree [^1].")


def test_marker_with_several_urls():
    report, _ = add_citations("X [src: https://a.org/1; https://b.org/2].", SOURCES)
    assert "X [^1][^2]." in report
    assert report.count("page not read") == 1


def test_model_written_reference_list_is_replaced():
    body = "X [src: https://a.org/1].\n\n## References\n\n1. Made up"
    report, _ = add_citations(body, SOURCES)
    assert "Made up" not in report and report.count("## References") == 1


def test_benchmark_format():
    report, _ = add_citations("X [src: https://b.org/2].", SOURCES, bench_format=True)
    assert "X [1]." in report and "page not read" not in report


def test_url_without_scheme_is_still_cited():
    body = "X [src: a.org/1, src: www.b.org/2]. Y [src: made up]."
    report, stats = add_citations(body, SOURCES)
    assert "X [^1][^2]. Y." in report
    assert stats["removed_unknown"] == ["made up"]
