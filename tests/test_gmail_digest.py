import json

import pytest

from alphonse.agent_v2.core.intelligence.simple_loop.gmail_digest import parse_gmail_digest
from alphonse.agent_v2.interfaces.private_provider_a2ui import gmail_summary_surface


def action(sources, detail=''):
    return {'title': 'Synthetic action', 'date': None, 'when': '', 'detail': detail, 'sources': sources}


def test_gmail_digest_binds_larger_citations_to_reviewed_sources():
    reply = json.dumps({
        'summary': '[28](#source-28) [100] [300] [301] [010] [29](#source-30)',
        'actions': [action([28], detail='[99]'), action([301]), action([True])],
    })
    digest = parse_gmail_digest(reply, count=301)
    assert [item.sources for item in digest.actions] == [(28,)]
    assert digest.source_order(301) == (28, 99, 100, 300)
    assert digest.source_order(28) == (28,)


def test_gmail_private_result_supports_a_full_review_window_and_labels_preview_quotes():
    message = {'subject': 'Synthetic activity', 'sender': 'fixture@example.invalid',
               'received_at': '2026-11-29T02:00:00+00:00', 'excerpt': 'Synthetic supporting evidence.'}
    messages = [dict(message) for _ in range(300)]
    messages[27]['preview_only'] = True
    observation = {'status': 'complete', 'lookback_days': 1, 'messages': messages}
    _, update = gmail_summary_surface('fixture', observation, source='Gmail Inbox', summary=json.dumps({
        'summary': ' '.join(f'[{index}]' for index in range(1, 301)),
        'actions': [action([28, 29, 30, 31, 32, 300], detail='Synthetic action detail.') for _ in range(12)],
    }))
    components = {item['id']: item for item in update['updateComponents']['components']}
    assert len(components['source_list']['children']) == 300
    assert len(components) > 560  # The historical Desktop limit did not fit this card.
    assert components['action_1_cite_28']['sourceNumber'] == 28
    assert components['action_12_cite_300']['sourceNumber'] == 300
    assert components['source_28_meta']['text'].endswith('Gmail preview')
    assert components['source_28_excerpt']['text'] == message['excerpt']
    assert 'Gmail preview' not in components['source_300_meta']['text']
    assert '300 messages reviewed' in components['scope']['text']

    observation['messages'].append(dict(message))
    with pytest.raises(ValueError, match='gmail_review_source_limit_exceeded'):
        gmail_summary_surface('fixture', observation, source='Gmail Inbox', summary='')


@pytest.mark.parametrize('quote_is_observed', [True, False])
def test_long_citation_shows_only_a_verified_quote_when_the_model_provides_one(quote_is_observed):
    supporting_text = 'Envoyez le formulaire signé avant vendredi.'
    body = 'Historique de la galerie et du matériel. ' * 90 + supporting_text
    proposed = supporting_text if quote_is_observed else 'Envoyez le formulaire signé avant samedi.'
    observation = {'status': 'complete', 'lookback_days': 1, 'messages': [{
        'subject': 'Confirmation de l’atelier', 'sender': 'fixture@example.invalid',
        'received_at': '2026-11-29T02:00:00+00:00', 'excerpt': body,
    }]}
    _, update = gmail_summary_surface('fixture', observation, source='Gmail Inbox', summary=json.dumps({
        'summary': '', 'actions': [action([1])], 'source_quotes': [{'source': 1, 'quote': proposed}],
    }))
    components = {item['id']: item for item in update['updateComponents']['components']}
    assert components['source_1_excerpt']['text'] == (supporting_text if quote_is_observed else body)
    assert ('Excerpt shortened' in components['source_1_meta']['text']) is quote_is_observed


def test_large_review_without_retained_sources_has_an_honest_summary_fallback():
    observation = {'status': 'complete', 'lookback_days': 30, 'messages': [],
                   'batch_review': {'checked': 311, 'reviewed': 311, 'previews': 291}}
    _, update = gmail_summary_surface('fixture', observation, source='Gmail Inbox', summary='{')
    components = {item['id']: item for item in update['updateComponents']['components']}
    assert '311 messages reviewed' in components['scope']['text']
    assert components['empty']['text'] == 'A structured summary could not be displayed.'
    assert 'sources' not in components
