"""Offline Jev request contracts and atomic knowledge updates with scripted answers."""
from dataclasses import replace

import pytest

from alphonse.agent_v2.core.memory.contracts import conversation_item
from alphonse.agent_v2.system_one import JevCriterionDecisionProvider, SystemOneSettings
from test_memory_knowledge import candidate, event, save, setup


def provider(answer):
    def transport(url, key, payload, timeout):
        return {"answers": answer(payload["state"], payload["questions"])}

    return JevCriterionDecisionProvider(SystemOneSettings(api_key="fixture"), transport=transport)


def noul(probability):
    return {"type": "noul", "noul": probability}


@pytest.mark.parametrize("reverse", [False, True])
def test_only_supported_suitable_candidate_recalled_in_either_order(setup, reverse):
    conversations, store, memory, outputs, _ = setup
    source = event(conversations)
    valid = candidate()
    unsupported = dict(valid, content="My filter is FX-999.")
    unsuitable = dict(valid, content="Get me a replacement today.")
    batch = [valid, unsupported, unsuitable]
    outputs[source.content] = batch[::-1] if reverse else batch
    seen = []

    def answer(state, questions):
        assert set(state) == {"evidence"}
        assert state["evidence"]["source"]["content"] == source.content
        assert len(questions) == 6
        answers = {}
        for key, question in questions.items():
            kind, index = key.split("_")
            claim = question["instructions"]["candidate"]
            assert claim == dict(outputs[source.content][int(index)], supporting_memory_ids=[])
            seen.append((kind, claim["content"]))
            rejected = {"memory": unsupported, "suitable": unsuitable}[kind]
            answers[key] = noul(.02 if claim["content"] == rejected["content"] else .98)
        return answers

    memory.reviewer = provider(answer).review_memory_candidates
    memory.process_event(source, "alex")
    assert len(set(seen)) == 6
    assert store.processed("alex", "conversation:" + source.event_id)
    assert [r.content for r in memory.recall("alex", historical=True)] == [valid["content"]]


@pytest.mark.parametrize("bad", [None, noul(.5), noul(True), noul(float("nan")), {"type": "choice"}])
def test_incomplete_second_judgment_preserves_retry_even_after_negative_first(setup, bad):
    conversations, store, memory, outputs, _ = setup
    source = event(conversations)
    outputs[source.content] = [candidate(), dict(candidate(), content="Not supported.")]

    def answer(state, questions):
        answers = {"memory_0": noul(.99), "suitable_0": noul(.99), "memory_1": noul(.01)}
        if bad is not None:
            answers["suitable_1"] = bad
        return answers

    memory.reviewer = provider(answer).review_memory_candidates
    with pytest.raises(ValueError, match="memory_candidate_judgment"):
        memory.process_event(source, "alex")
    assert not store.processed("alex", "conversation:" + source.event_id)
    assert memory.recall("alex", historical=True) == []


def test_support_and_comparison_bind_one_record_or_pair_per_question(setup):
    _, part = save(setup)
    other = replace(part, memory_id="memory:other", content="The lounge has blue walls.")
    source = conversation_item(event(setup[0], "Please remember that part number."), "alex")

    def select(state, questions):
        assert state == {"source": source.to_dict()}
        assert questions["support_0"]["instructions"]["prior"] == other.public_dict()
        assert questions["support_1"]["instructions"]["prior"] == part.public_dict()
        return {"support_0": noul(.01), "support_1": noul(.99)}

    assert provider(select).select_memory_support(source, [other, part]) == [part.memory_id]

    def compare(state, questions):
        assert state == {}
        answers = {}
        for index, (record, relation) in enumerate([(other, "compatible"), (part, "equivalent")]):
            key = f"relation_{index}"
            question = questions[key]
            pair = question["instructions"]["pair"]
            assert pair["old"]["content"] == part.content
            assert pair["new"]["content"] == record.content
            assert "sources" not in pair["new"] and "source_snapshot_digests" not in pair["new"]
            answers[key] = {"type": "choice", "choice": relation,
                            "probabilities": {k: float(k == relation) for k in question["criteria"]}}
        return answers

    assert provider(compare).compare_memory_claims([(part, other), (part, part)]) == ["compatible", "equivalent"]


@pytest.mark.parametrize('mode', ['override', 'missing'])
def test_split_review_cannot_accept_an_answer_from_the_wrong_batch(setup, mode):
    conversations, store, memory, outputs, _ = setup
    src = event(conversations, 'The cupboard is cream.' + ' background' * 135)
    outputs[src.content] = [
        dict(candidate(), claim_key=f'paint.{i}', quote=src.content,
             content=f'The cupboard is {i}.' + ' detail' * 210)
        for i in range(8)
    ]
    batches = []

    def answer(state, questions):
        batches.append(set(questions))
        answers = {k: noul(.02 if k.startswith('memory_') else .99) for k in questions}
        if len(batches) == 1 and mode == 'missing':
            del answers['memory_0']
        if len(batches) > 1:
            assert 'memory_0' not in questions
            answers['memory_0'] = noul(.99)
        return answers

    memory.reviewer = provider(answer).review_memory_candidates
    with pytest.raises(ValueError, match='system_one_batch_answers_invalid'):
        memory.process_event(src, 'alex')
    assert len(batches) == (1 if mode == 'missing' else 2)
    assert not store.processed('alex', 'conversation:' + src.event_id)
    assert not memory.recall('alex', historical=True)


@pytest.mark.parametrize('cancel_at', ['extraction', 'first_batch', 'transient_failure'])
def test_memory_cancellation_guards_every_dispatch(setup, monkeypatch, cancel_at):
    from alphonse.agent_v2 import system_one

    conversations, store, memory, outputs, extractions = setup
    src = event(conversations)
    outputs[src.content] = [candidate()]
    # Force separate requests for support and suitability.
    from alphonse.agent_v2 import jev_context
    monkeypatch.setattr(jev_context, 'PER_REQUEST_BYTES', 1)
    monkeypatch.setattr(system_one, 'sleep', lambda _: pytest.fail('cancelled retry slept'))
    calls = []

    def answer(state, questions):
        calls.append(list(questions))
        if cancel_at == 'transient_failure':
            raise RuntimeError('system_one_connection_failed')
        return {key: noul(.99) for key in questions}

    reviewer = provider(answer)
    memory.reviewer = reviewer.review_memory_candidates
    with pytest.raises(RuntimeError, match='knowledge_update_cancelled'):
        memory.process_event(src, 'alex', cancel_checker=lambda: bool(
            extractions if cancel_at == 'extraction' else calls))
    assert len(calls) == (0 if cancel_at == 'extraction' else 1)
    assert not store.processed('alex', 'conversation:' + src.event_id)
    assert not memory.recall('alex', historical=True)
    # A cancelled task cannot poison subsequent reviews on the same thread.
    assert provider(lambda _, qs: {q: noul(.99) for q in qs}).review_memory_candidates({}, [candidate()]) == [True]
