"""Normalize private Gmail synthesis before projecting it to Desktop."""
from dataclasses import dataclass
from datetime import date
import json
import re

GMAIL_DIGEST_MAX_SOURCES = 300
GMAIL_EVIDENCE_QUOTE_BYTES = 1200
GMAIL_CITATION_TEXT_LIMIT = 4000  # Desktop A2UI text limit, in UTF-16 code units.
_CITATION = re.compile(r"(?<![\\\[])\[([1-9][0-9]{0,2})\](?:\(#source-\1\)|(?![\[(]))")


@dataclass(frozen=True)
class GmailDigestAction:
    date: str
    when: str
    title: str
    detail: str
    sources: tuple[int, ...]
    superseded_sources: tuple[int, ...] = ()


@dataclass(frozen=True)
class GmailQuestionResolution:
    message_id: str
    question_sha256: str
    source: int
    subject: str
    quote: str


@dataclass(frozen=True)
class GmailDigest:
    summary: str
    actions: tuple[GmailDigestAction, ...] = ()
    title: str = ''
    replaced_sources: tuple[int, ...] = ()
    source_quotes: tuple[tuple[int, str], ...] = ()
    question_resolutions: tuple[GmailQuestionResolution, ...] = ()

    def cited_sources(self, count: int) -> set[int]:
        return set(self.source_order(count))

    def source_order(self, count: int) -> tuple[int, ...]:
        count = min(count, GMAIL_DIGEST_MAX_SOURCES)
        citations = []
        for action in self.actions:
            citations.extend(action.sources)
            citations.extend(int(number) for number in _CITATION.findall(action.detail))
        citations.extend(int(number) for number in _CITATION.findall(self.summary))
        return tuple(dict.fromkeys(number for number in citations if 1 <= number <= count))

    def superseded_sources(self) -> set[int]:
        return set(self.replaced_sources).union(number for action in self.actions for number in action.superseded_sources)

    def source_excerpt(self, number, excerpt):
        return next((quote for source, quote in self.source_quotes if source == number and quote in excerpt), excerpt)

    def as_text(self) -> str:
        lines = [
            f"- {item.when.replace(chr(10), ' · ') or 'No date given'} · {item.title}"
            f"{' — ' + item.detail if item.detail else ''} "
            + ' '.join(f'[{number}]' for number in item.sources)
            for item in self.actions
        ]
        return '\n\n'.join(filter(None, (self.summary, '\n'.join(lines))))


def parse_gmail_digest(text: str, count: int) -> GmailDigest:
    """Keep supported rows and exact source numbers. Older replies are Markdown."""
    count = min(count, GMAIL_DIGEST_MAX_SOURCES)
    candidate = text.strip()
    if candidate.startswith('```json\n') and candidate.endswith('\n```'):
        candidate = candidate[len('```json\n'):-len('\n```')].strip()
    if not candidate.startswith('{'):
        return GmailDigest(text)
    try:
        value = json.loads(candidate)
    except (ValueError, RecursionError):
        return GmailDigest('')
    if (not isinstance(value, dict) or set(value) - {'title', 'superseded_sources', 'source_quotes', 'resolved_questions'} != {'summary', 'actions'}
            or not isinstance(value['summary'], str) or len(value['summary']) > 2000
            or not isinstance(value['actions'], list) or len(value['actions']) > 12):
        return GmailDigest('')
    items = []
    for row in value['actions']:
        if (not isinstance(row, dict) or set(row) - {'superseded_sources'} != {'date', 'when', 'title', 'detail', 'sources'}
                or not isinstance(row['title'], str) or not row['title'].strip() or len(row['title']) > 240
                or not isinstance(row['when'], str) or len(row['when']) > 140
                or not isinstance(row['detail'], str) or len(row['detail']) > 1000
                or not isinstance(row['sources'], list) or not 1 <= len(row['sources']) <= 6
                or any(type(number) is not int or not 1 <= number <= count for number in row['sources'])):
            continue
        due = row['date']
        if due is not None:
            try:
                if date.fromisoformat(due).isoformat() != due or not row['when'].strip():
                    continue
            except (TypeError, ValueError):
                continue
        sources = tuple(dict.fromkeys(row['sources']))
        marked = row.get('superseded_sources', [])
        superseded = ()
        if (isinstance(marked, list) and len(marked) < len(sources)
                and all(type(number) is int and number in sources for number in marked)):
            superseded = tuple(dict.fromkeys(marked))
        items.append(GmailDigestAction(
            due or '', row['when'].strip(), ' '.join(row['title'].split()), row['detail'].strip(),
            sources, superseded,
        ))
    items.sort(key=lambda item: (not item.date, not item.when, item.date))
    summary = value['summary'].strip()
    title = value.get('title')
    title = ' '.join(title.split()) if isinstance(title, str) and len(title) <= 100 else ''
    cited = GmailDigest(summary, tuple(items)).cited_sources(count)
    marked = value.get('superseded_sources')
    replaced = ()
    if isinstance(marked, list) and len(marked) < len(cited):
        replaced = tuple(dict.fromkeys(number for number in marked if type(number) is int and number in cited))
    quotes = []
    requested_quotes = value.get('source_quotes')
    if isinstance(requested_quotes, list):
        for quote in requested_quotes:
            if (isinstance(quote, dict) and set(quote) == {'source', 'quote'}
                    and type(quote['source']) is int and quote['source'] in cited and isinstance(quote['quote'], str)
                    and quote['quote'].strip() and len(quote['quote'].encode('utf-8', errors='replace')) <= GMAIL_EVIDENCE_QUOTE_BYTES):
                quotes.append((quote['source'], quote['quote']))
    resolutions = []
    proposed = value.get('resolved_questions')
    if isinstance(proposed, list) and len(proposed) <= 10:
        for resolution in proposed:
            if (isinstance(resolution, dict)
                    and set(resolution) == {'message_id', 'question_sha256', 'source', 'subject', 'quote'}
                    and isinstance(resolution['message_id'], str)
                    and re.fullmatch(r'[0-9a-f]{32}', resolution['message_id'])
                    and isinstance(resolution['question_sha256'], str)
                    and re.fullmatch(r'[0-9a-f]{64}', resolution['question_sha256'])
                    and type(resolution['source']) is int and resolution['source'] in cited
                    and isinstance(resolution['subject'], str) and 4 <= len(resolution['subject'].strip()) <= 120
                    and isinstance(resolution['quote'], str) and resolution['quote'].strip()
                    and len(resolution['quote'].encode('utf-8', errors='replace')) <= GMAIL_EVIDENCE_QUOTE_BYTES):
                resolutions.append(GmailQuestionResolution(**resolution))
    return GmailDigest(summary, tuple(items), title, replaced, tuple(quotes), tuple(resolutions))
