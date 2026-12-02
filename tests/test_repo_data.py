"""Checks on data committed to the repo. CI runs these, so a typo in a test case fails the PR."""

from pathlib import Path

import pytest

from deskrag.core.config import SystemConfig
from deskrag.core.corpus import load_corpus
from deskrag.core.dataset import load_cases
from deskrag.evaluation.metrics.answer import score_case
from deskrag.systems import build_system

REPO = Path(__file__).resolve().parents[1]
SAMPLES = REPO / "data" / "samples"
TESTSET = REPO / "data" / "testset"
CORPUS = REPO / "data" / "corpus" / "docs"


def normalize(text: str) -> str:
    return " ".join(text.lower().split())


def assert_gold_docs_exist_and_contain_every_required_fact(cases, docs):
    for case in cases:
        missing = [doc_id for doc_id in case.gold_doc_ids if doc_id not in docs]
        assert not missing, f"{case.case_id}: unknown gold docs {missing}"
        for fact in case.must_include:
            alternatives = [normalize(alt) for alt in fact.split("|")]
            found = any(alt in docs[doc_id] for doc_id in case.gold_doc_ids for alt in alternatives)
            assert found, f"{case.case_id}: {fact!r} does not appear in its gold docs"


def test_sample_gold_docs_exist_and_contain_every_required_fact():
    docs = {doc.doc_id: normalize(doc.text) for doc in load_corpus(SAMPLES / "corpus")}
    assert_gold_docs_exist_and_contain_every_required_fact(
        load_cases(SAMPLES / "cases.jsonl"), docs
    )


@pytest.mark.skipif(not any(TESTSET.glob("*.jsonl")), reason="no test cases committed yet")
def test_committed_test_cases_are_valid():
    assert load_cases(TESTSET)


@pytest.mark.skipif(not any(TESTSET.glob("*.jsonl")), reason="no test cases committed yet")
def test_oracle_passes_every_committed_case():
    # The oracle answers with each case's own reference_answer, so a case it fails is mislabeled.
    cases = load_cases(TESTSET)
    oracle = build_system(SystemConfig(name="oracle", system="oracle"), cases=cases)
    failed = [
        case.case_id
        for case in cases
        if score_case(case, oracle.answer(case.question))["e2e_pass"] != 1.0
    ]
    assert not failed, f"{failed}: reference_answer is missing a must_include fact"


@pytest.mark.skipif(
    not any(TESTSET.glob("*.jsonl")) or not any(CORPUS.glob("*.md")),
    reason="no test cases or no corpus committed yet",
)
def test_committed_gold_docs_exist_and_contain_every_required_fact():
    docs = {doc.doc_id: normalize(doc.text) for doc in load_corpus(CORPUS)}
    assert_gold_docs_exist_and_contain_every_required_fact(load_cases(TESTSET), docs)


@pytest.mark.skipif(not any(CORPUS.glob("*.md")), reason="no corpus committed yet")
def test_committed_corpus_documents_are_valid():
    assert load_corpus(CORPUS)
