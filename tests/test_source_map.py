"""Source Map: passages, quote/citation checks and failure cases. Fake client only - no network."""
import anthropic
import httpx2 as httpx
import pytest

from conftest import FakeClient, fake_response, make_pdf
from generator import LessonGenerationError, MissingAPIKeyError
from pdf_extractor import extract_text
from source_map import (
    INFERRED,
    MAX_TOPICS,
    SUPPORTED,
    SourceMapError,
    build_passages,
    generate_source_map,
    match_concept,
    source_map_from_dict,
    split_page,
)

PAGE1 = (
    "Networking Basics\n"
    "A router forwards packets between different networks.\n"
    "Each packet carries a destination IP address that the router reads."
)
PAGE2 = (
    "The Transmission Control Protocol provides reliable, ordered delivery of a byte stream.\n"
    "TCP uses a three-way handshake to open a connection before data is sent."
)
PAGES = [PAGE1, PAGE2]


def passages():
    return build_passages(PAGES, 10_000)[0]


def concept(name, quote, ids, explanation="Explained."):
    return {"name": name, "explanation": explanation, "passage_ids": ids, "evidence_quote": quote}


def reply(*topics, title="Networking"):
    return {"document_title": title, "topics": list(topics)}


def topic(title, quote, ids, concepts=()):
    return {"title": title, "summary": "About it.", "passage_ids": ids, "evidence_quote": quote, "concepts": list(concepts)}


GOOD = reply(
    topic("Routing", "A router forwards packets between different networks", ["p1-1"], [
        concept("Destination IP address", "carries a destination IP address that the router reads", ["p1-1"]),
    ]),
    topic("TCP", "provides reliable, ordered delivery of a byte stream", ["p2-1"], [
        concept("Three-way handshake", "TCP uses a three-way handshake to open a connection", ["p2-1"]),
    ]),
)


# ---------------- passages ----------------
def test_extraction_keeps_text_per_page():
    result = extract_text(make_pdf([PAGE1 * 3, PAGE2 * 3]))
    assert len(result.pages) == result.page_count == 2
    assert "router" in result.pages[0] and "handshake" in result.pages[1]
    assert "router" not in result.pages[1]


def test_passages_carry_page_numbers_and_ids():
    ps = passages()
    assert [(p.id, p.page) for p in ps] == [("p1-1", 1), ("p2-1", 2)]
    assert ps[0].text.startswith("Networking Basics")


def test_long_page_is_split_into_small_passages():
    ps = split_page(3, "\n".join(f"Line number {i} explains one more detail of the system." for i in range(60)), limit=300)
    assert len(ps) > 5 and all(len(p.text) <= 300 for p in ps)
    assert [p.id for p in ps[:2]] == ["p3-1", "p3-2"] and {p.page for p in ps} == {3}


def test_pages_without_text_are_reported_not_mapped():
    ps, notes = build_passages([PAGE1, "", "  ", PAGE2], 10_000)
    assert {p.page for p in ps} == {1, 4}
    assert any("Page(s) 2, 3 have no readable text" in n for n in notes)


def test_too_long_text_is_cut_with_a_note():
    ps, notes = build_passages([PAGE1, PAGE2], len(PAGE1) + 5)
    assert {p.page for p in ps} == {1}
    assert any("too long" in n and "page 1" in n for n in notes)


# ---------------- grounding ----------------
def test_verified_quotes_are_supported_and_linked_to_their_page():
    smap = source_map_from_dict(GOOD, passages())
    assert [t.title for t in smap.topics] == ["Routing", "TCP"]
    nodes = [n for _, n in smap.nodes()]
    assert all(n.status == SUPPORTED for n in nodes)
    handshake = smap.topics[1].children[0]
    assert handshake.pages == [2] and handshake.refs[0].id == "p2-1"
    h = handshake.highlights[0]
    assert handshake.refs[0].text[h.start:h.end] == "TCP uses a three-way handshake to open a connection"
    assert smap.removed == 0 and smap.warnings == []


def test_quote_matching_ignores_case_punctuation_and_line_breaks():
    data = reply(topic("Routing", "a ROUTER forwards packets, between different networks!", ["p1-1"]))
    assert source_map_from_dict(data, passages()).topics[0].status == SUPPORTED


def test_wrong_page_citation_is_corrected_to_where_the_quote_is():
    data = reply(topic("TCP", "provides reliable, ordered delivery of a byte stream", ["p1-1"]))
    node = source_map_from_dict(data, passages()).topics[0]
    assert node.status == SUPPORTED and node.pages == [2]


def test_paraphrased_quote_is_marked_inferred_not_supported():
    data = reply(topic("Routing", "routers move packets across many networks quickly", ["p1-1"]))
    node = source_map_from_dict(data, passages()).topics[0]
    assert node.status == INFERRED and node.highlights == [] and node.pages == [1]


def test_too_short_quote_does_not_count_as_evidence():
    data = reply(topic("Routing", "router", ["p1-1"]))
    assert source_map_from_dict(data, passages()).topics[0].status == INFERRED


def test_invented_passage_ids_and_unfound_quotes_are_removed():
    data = reply(
        topic("Routing", "A router forwards packets between different networks", ["p1-1"], [
            concept("Quantum routing", "qubits are entangled across the router fabric", ["p9-9"]),
            concept("Packets", "Each packet carries a destination IP address", ["p7-1"]),
        ]),
    )
    smap = source_map_from_dict(data, passages())
    children = smap.topics[0].children
    assert [c.title for c in children] == ["Packets"] and children[0].pages == [1]  # real quote: relocated
    assert smap.removed == 1 and any("left out" in w for w in smap.warnings)
    assert all(p.page in (1, 2) for _, n in smap.nodes() for p in n.refs)


def test_topic_without_evidence_is_kept_only_as_a_grouping_of_grounded_concepts():
    data = reply(
        topic("Made-up theme", "nothing like this appears anywhere", [], [
            concept("Handshake", "TCP uses a three-way handshake to open a connection", ["p2-1"]),
        ]),
        topic("Empty invented topic", "not in the text at all here", ["p5-5"]),
    )
    smap = source_map_from_dict(data, passages())
    assert [t.title for t in smap.topics] == ["Made-up theme"]
    t = smap.topics[0]
    assert t.status == INFERRED and t.grouping_only and t.pages == [2]
    assert smap.removed == 1


def test_concept_name_not_in_pdf_is_flagged():
    data = reply(topic("Routing", "A router forwards packets between different networks", ["p1-1"], [
        concept("Destination IP addresses", "carries a destination IP address that the router reads", ["p1-1"]),
        concept("Packet switching", "A router forwards packets between different networks", ["p1-1"]),
    ]))
    first, second = source_map_from_dict(data, passages()).topics[0].children
    assert first.name_in_source and not second.name_in_source


def test_nothing_grounded_raises_instead_of_showing_unverified_content():
    data = reply(topic("Invented", "this sentence is not in the document", ["p42-1"]))
    with pytest.raises(SourceMapError, match="could be linked to the text"):
        source_map_from_dict(data, passages())


@pytest.mark.parametrize("bad", [None, [], "text", {"topics": "x"}, {"document_title": "t"}])
def test_malformed_reply_raises_friendly_error(bad):
    with pytest.raises(SourceMapError):
        source_map_from_dict(bad, passages())


def test_malformed_items_are_skipped_and_topics_are_capped():
    good = topic("Routing", "A router forwards packets between different networks", ["p1-1"])
    data = reply(*([good] * (MAX_TOPICS + 2)), "not a topic", {"title": 5})
    smap = source_map_from_dict(data, passages())
    assert len(smap.topics) == MAX_TOPICS
    assert any(f"first {MAX_TOPICS}" in w for w in smap.warnings)


# ---------------- generation ----------------
def test_generation_sends_tagged_passages_and_caches(settings):
    client = FakeClient(fake_response(GOOD))
    first = generate_source_map(passages(), settings, client=client)
    assert not first.from_cache and client.calls == 1
    sent = client.kwargs["messages"][0]["content"]
    assert "[p1-1]" in sent and "[p2-1]" in sent and "<lesson_text>" in sent
    assert client.kwargs["output_config"]["format"]["type"] == "json_schema"
    again = generate_source_map(passages(), settings, client=client)
    assert again.from_cache and client.calls == 1
    assert [t.title for t in again.source_map.topics] == ["Routing", "TCP"]


def test_cache_only_never_calls_the_api(settings):
    assert generate_source_map(passages(), settings, api_key=None, cache_only=True) is None
    generate_source_map(passages(), settings, client=FakeClient(fake_response(GOOD)))
    assert generate_source_map(passages(), settings, api_key=None, cache_only=True).from_cache


def test_ungrounded_reply_is_not_cached(settings):
    bad = reply(topic("Invented", "this sentence is not in the document", ["p42-1"]))
    client = FakeClient(fake_response(bad))
    with pytest.raises(SourceMapError):
        generate_source_map(passages(), settings, client=client)
    assert generate_source_map(passages(), settings, cache_only=True) is None


def test_missing_key_and_no_text(settings):
    with pytest.raises(MissingAPIKeyError):
        generate_source_map(passages(), settings, api_key=None)
    with pytest.raises(SourceMapError, match="no readable text"):
        generate_source_map([], settings, client=FakeClient(fake_response(GOOD)))


def test_api_error_is_friendly(settings):
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx.Response(429, request=request, json={"error": {"message": "boom"}})
    client = FakeClient(error=anthropic.RateLimitError("boom", response=response, body=None))
    with pytest.raises(LessonGenerationError, match="Source Map failed.*Rate limit"):
        generate_source_map(passages(), settings, client=client)


@pytest.mark.parametrize("payload, stop, match", [
    ("not json at all", "end_turn", "could not be turned"),
    (GOOD, "max_tokens", "cut off"),
    (GOOD, "refusal", "declined"),
])
def test_bad_model_replies_are_friendly(settings, payload, stop, match):
    with pytest.raises(LessonGenerationError, match=match):
        generate_source_map(passages(), settings, client=FakeClient(fake_response(payload, stop)))


def test_match_concept_links_lesson_names_to_verified_concepts_only():
    data = reply(topic("Routing", "A router forwards packets between different networks", ["p1-1"], [
        concept("Destination IP address", "carries a destination IP address that the router reads", ["p1-1"]),
        concept("Next hop", "routers pick the best path using magic", ["p1-1"]),
    ]))
    smap = source_map_from_dict(data, passages())
    assert match_concept(smap, "destination ip-address").pages == [1]  # case and punctuation ignored
    assert match_concept(smap, "Next hop") is None   # inferred: no page link
    assert match_concept(smap, "Routing") is None    # topics are not lesson concepts
    assert match_concept(None, "Next hop") is None and match_concept(smap, "") is None
