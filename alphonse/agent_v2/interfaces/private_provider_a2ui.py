"""Inert A2UI cards for verified private Desktop pickup."""
from datetime import date, datetime, time, timedelta
from email.utils import parseaddr
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from alphonse.agent_v2.core.intelligence.simple_loop.gmail_digest import (
    GMAIL_CITATION_TEXT_LIMIT, GMAIL_DIGEST_MAX_SOURCES, parse_gmail_digest,
)
from alphonse.agent_v2.core.intelligence.simple_loop.owner_gmail_search import (
    GMAIL_NO_MATCHES_IN_SCOPE, gmail_blocked_guidance, gmail_coverage_notes, gmail_earlier_empty_scopes,
    gmail_review_blocked, gmail_review_scope, gmail_reviewed_count,
)

from .a2ui import ALPHONSE_DESKTOP_CATALOG_ID, A2UI_VERSION, validate_envelope


def _text(identifier, text, *, component="Text", variant=None):
    item = {"id": identifier, "component": component, "text": text}
    if variant:
        item["variant"] = variant
    return item


def _gmail_excerpt_parts(text):
    # Desktop bounds each text component by its JavaScript string length.
    # Keep the supporting text usable even when the final model omits a quote.
    while len(text.encode('utf-16-le')) > 2 * GMAIL_CITATION_TEXT_LIMIT:
        end = GMAIL_CITATION_TEXT_LIMIT // 2
        boundary = text.rfind('\n', end // 2, end)
        if boundary != -1:
            end = boundary + 1
        yield text[:end]
        text = text[end:]
    if text:
        yield text


def _surface(message_id, provider, components, children):
    surface_id = f"private-{provider}:{message_id}"
    envelopes = [
        {"version": A2UI_VERSION, "createSurface": {
            "surfaceId": surface_id, "catalogId": ALPHONSE_DESKTOP_CATALOG_ID, "sendDataModel": False}},
        {"version": A2UI_VERSION, "updateComponents": {
            "surfaceId": surface_id, "components": [
                {"id": "root", "component": "Card", "children": children}, *components]}},
    ]
    for envelope in envelopes:
        validate_envelope(envelope)
    return envelopes


def _header(components, source, title, *, partial=False, coverage_note="", coverage_label="Partial coverage"):
    heading = ["title"]
    components.extend([_text("source", source),
                       _text("title", title, variant="heading"),
                       {"id": "result_head", "component": "Row", "children": heading}])
    if partial:
        heading.extend(["coverage", "coverage_note"])
        components.extend([_text("coverage", coverage_label, component="Status"),
                           _text("coverage_note", coverage_note)])


def gmail_summary_surface(message_id, observation, *, source, summary, timezone_name=None, searches=()):
    """Project the private digest and literal, bounded excerpts for its citations."""
    messages = observation["messages"]
    count = len(messages)
    if count > GMAIL_DIGEST_MAX_SOURCES:
        raise ValueError("gmail_review_source_limit_exceeded")
    components = [_text("scope", gmail_review_scope(observation))]
    blocked = gmail_review_blocked(observation)
    digest = parse_gmail_digest("" if blocked else summary, count)
    title = ("Couldn’t review Gmail" if blocked else
             digest.title or ("Deadlines & next steps" if digest.actions else "Gmail summary"))
    _header(components, source.replace("Gmail label ", "Gmail · ", 1), title)
    details = ["scope"]
    notes = gmail_coverage_notes(observation)
    if blocked:
        answer, next_step = gmail_blocked_guidance(observation, summary)
        notes = [note for note in notes if note != next_step]
    if notes:
        paragraphs = [_text(f"gmail_coverage_{index}", text) for index, text in enumerate(notes, 1)]
        components.extend([{"id": "gmail_coverage", "component": "Column",
                            "children": [paragraph["id"] for paragraph in paragraphs]}, *paragraphs])
        details.append("gmail_coverage")
    if blocked:
        components.extend([_text("gmail_answer", answer), _text("gmail_next_step", next_step),
                           {"id": "gmail_search_details", "component": "Disclosure",
                            "label": "Search details", "children": details}])
        return _surface(message_id, "gmail", components,
                        ["source", "result_head", "gmail_answer", "gmail_next_step", "gmail_search_details"])
    children = ["source", "result_head", *details]
    reviewed_count = gmail_reviewed_count(observation)
    if not reviewed_count:
        if observation["status"] == "complete":
            components.append(_text("empty", GMAIL_NO_MATCHES_IN_SCOPE))
            children.append("empty")
        for index, scope in enumerate(gmail_earlier_empty_scopes(observation, searches), 1):
            key = f"earlier_scope_{index}"
            components.append(_text(key, f"Also searched {scope}."))
            children.append(key)
        return _surface(message_id, "gmail", components, children)
    if digest.actions:
        rows = []
        components.append({"id": "actions", "component": "List", "children": rows})
        children.append("actions")
        for index, task in enumerate(digest.actions, 1):
            row = f"action_{index}"
            rows.append(row)
            title_id, meta_id = f"{row}_title", f"{row}_meta"
            citations = [f"{row}_cite_{number}" for number in task.sources]
            metadata = [f"{row}_detail"] if task.detail else []
            components.extend([
                {"id": row, "component": "Row", "children": [f"{row}_when", f"{row}_body"]},
                _text(f"{row}_when", task.when or "No date given", variant="due" if task.when else None),
                {"id": f"{row}_body", "component": "Column", "children": [title_id, meta_id]},
                _text(title_id, task.title, variant="strong"),
                {"id": meta_id, "component": "Row", "children": [*metadata, *citations]},
            ])
            if metadata:
                components.append(_text(metadata[0], task.detail, component="Markdown"))
            components.extend({"id": citation, "component": "EmailCitation", "sourceNumber": number}
                              for citation, number in zip(citations, task.sources))
    if digest.summary:
        components.append(_text("findings", digest.summary, component="Markdown"))
        children.append("findings")
    if not digest.actions and not digest.summary:
        notice = "A structured summary could not be displayed."
        if messages:
            notice += " The selected emails are below." if "batch_review" in observation else " The reviewed emails are below."
        components.append(_text("empty", notice))
        children.append("empty")
    cited = digest.source_order(count)
    superseded = digest.superseded_sources()
    zone = _zone(timezone_name, fallback="UTC")
    indexes = cited or range(1, count + 1)
    source_ids = []
    for index in indexes:
        message = messages[index - 1]
        row = f"source_{index}"
        source_ids.append(row)
        subject = message["subject"] or "No subject"
        sender_name, sender_address = parseaddr(message["sender"])
        sender = sender_name or sender_address or message["sender"] or "Sender unavailable"
        received = datetime.fromisoformat(message["received_at"]).astimezone(zone).date()
        details = [f"{row}_title", f"{row}_meta"]
        annotations = [sender, _month_day(received)]
        if message.get("preview_only") is True:
            annotations.append("Gmail preview")
        if index in superseded:
            annotations.append("Superseded")
        excerpt = digest.source_excerpt(index, message["excerpt"])
        if cited and (message.get("excerpt_truncated") or excerpt != message["excerpt"]):
            annotations.append("Excerpt shortened")
        components.extend([
            {"id": row, "component": "Column", "children": details},
            _text(details[0], f"[{index}] {subject}", variant="strong"),
            _text(details[1], " · ".join(annotations)),
        ])
        if cited:
            for part, text in enumerate(_gmail_excerpt_parts(excerpt)):
                details.append(f"{row}_excerpt" if part == 0 else f"{row}_excerpt_{part + 1}")
                components.append(_text(details[-1], text, variant="quote"))
    if not source_ids:
        return _surface(message_id, "gmail", components, children)
    source_label = (f"Cited emails ({len(cited)} of {reviewed_count} reviewed)" if cited else
                    f"Selected emails ({count} of {reviewed_count} reviewed)" if "batch_review" in observation else
                    f"Reviewed emails ({count})")
    components.extend([
        {"id": "sources", "component": "Disclosure", "label": source_label, "children": ["source_list", "qualifier"]},
        {"id": "source_list", "component": "List", "children": source_ids},
        _text("qualifier", "Based on message excerpts. Attachments were omitted."),
    ])
    return _surface(message_id, "gmail", components, [*children, "sources"])


def _month_day(day):
    return f"{day:%b} {day.day}"


def _date_label(day):
    return f"{day:%A}, {_month_day(day)}"


def _zone(name, *, fallback):
    try:
        return ZoneInfo(name)
    except (TypeError, ZoneInfoNotFoundError):
        return ZoneInfo(fallback)


def _calendar_event_time(event, zone, spanish=False):
    if event["all_day"]:
        start = date.fromisoformat(event["start"])
        last = date.fromisoformat(event["end"]) - timedelta(days=1)
        if spanish:
            return start, (0, 0), "Todo el día", f"Hasta el {last:%d/%m/%Y}" if start != last else ""
        detail = f"Continues through {_date_label(last)}" if start != last else ""
        return start, (0, 0), "All day", detail
    start, end = (datetime.fromisoformat(event[key]).astimezone(zone) for key in ("start", "end"))
    when = start.strftime("%H:%M")
    detail = ""
    if event["end_unspecified"]:
        detail = "Sin hora de fin" if spanish else "End time unspecified"
    elif start.date() == end.date():
        when += f"–{end:%H:%M}"
    else:
        detail = f"Termina el {end:%d/%m/%Y} a las {end:%H:%M}" if spanish else f"Ends {_date_label(end.date())}, {end:%H:%M}"
    return start.date(), (1, start.timestamp()), when, detail


def _agenda_title(start, end, spanish=False):
    first, last = start.date(), end.date()
    if end.time() == time.min:
        last -= timedelta(days=1)
    if spanish:
        return (f"Agenda del {first:%d/%m/%Y}" if first == last
                else f"Agenda del {first:%d/%m/%Y} al {last:%d/%m/%Y}")
    if first == last:
        return f"{_month_day(first)} schedule"
    ending = str(last.day) if first.month == last.month and first.year == last.year else _month_day(last)
    return f"{_month_day(first)}–{ending} schedule"


def calendar_agenda_surface(message_id, observation, *, timezone_name, language=None):
    """Group timed events by the Desktop user's local date. Keep all-day dates as given."""
    zone = _zone(timezone_name, fallback=observation["timezone"])
    start, end = (datetime.fromisoformat(value).astimezone(zone) for value in observation["window"])
    city = zone.key.rsplit("/", 1)[-1].replace("_", " ")
    spanish = (language or "").split("-")[0].lower() == "es"
    scope = f"Zona horaria · {zone.key}" if spanish else f"{city} time"
    if start.time() != time.min or end.time() != time.min:
        scope += (f" · {start:%d/%m/%Y %H:%M} – {end:%d/%m/%Y %H:%M}" if spanish else
                  f" · {_date_label(start.date())}, {start:%H:%M} – {_date_label(end.date())}, {end:%H:%M}")
    components = [_text("scope", scope)]
    _header(components, "Google Calendar", _agenda_title(start, end, spanish),
            partial=observation["status"] == "partial",
            coverage_label="Resultados parciales" if spanish else "Partial coverage",
            coverage_note="Prueba con un periodo más corto." if spanish else "Try a shorter date range.")
    children = ["source", "result_head", "scope"]
    groups = {}
    for event in observation["events"]:
        day, order, when, detail = _calendar_event_time(event, zone, spanish)
        if day < start.date() and not event["all_day"]:
            detail = (f"Empezó el {day:%d/%m/%Y} a las {when}. {detail}" if spanish else
                      f"Started {_date_label(day)} at {when}. {detail}").strip()
            when = "En curso" if spanish else "Ongoing"
        title = event["title"] or ("Título no disponible" if spanish else "Title unavailable")
        groups.setdefault(max(day, start.date()), []).append((order, when, title, detail))
    if groups and spanish:
        children.append("agenda_columns")
        components.extend([
            {"id": "agenda_columns", "component": "Row", "children": ["day_label", "time_label", "event_label"]},
            _text("day_label", "Día"), _text("time_label", "Hora"), _text("event_label", "Evento"),
        ])
    for index, (day, events) in enumerate(sorted(groups.items()), 1):
        group = f"day_{index}"
        children.append(group)
        rows = []
        components.extend([
            {"id": group, "component": "Column", "children": [f"{group}_heading", f"{group}_events"]},
            _text(f"{group}_heading", f"{day:%d/%m}" if spanish else f"{day:%a}, {_month_day(day)}",
                  variant="subheading"),
            {"id": f"{group}_events", "component": "List", "children": rows},
        ])
        for number, (_, when, title, detail) in enumerate(sorted(events), 1):
            row = f"{group}_event_{number}"
            rows.append(row)
            content = [f"{row}_title"]
            components.extend([
                {"id": row, "component": "Row", "children": [f"{row}_time", f"{row}_body"]},
                _text(f"{row}_time", when),
                {"id": f"{row}_body", "component": "Column", "children": content},
                _text(content[0], title, variant="strong"),
            ])
            if detail:
                content.append(f"{row}_meta")
                components.append(_text(content[-1], detail))
    if not groups:
        if observation["status"] == "complete":
            empty = "No se encontraron eventos en este periodo." if spanish else "No events were returned in this window."
        else:
            empty = "No se pudieron verificar eventos en esta página." if spanish else "No events could be verified in this page."
        components.append(_text("empty", empty))
        children.append("empty")
    return _surface(message_id, "calendar", components, children)
