"""Render a timed owner action from corroborated operands and host arithmetic."""
from __future__ import annotations

from dataclasses import dataclass, replace
import re


_DURATION = re.compile(r'PT(?=[0-9])(?:([0-9]+)H)?(?:([0-9]+)M)?(?:([0-9]+)S)?')
_CLOCK = re.compile(r'([01][0-9]|2[0-3]):([0-5][0-9])')
_WRITTEN_CLOCK = re.compile(
    r'(?<!\d)(\d{1,2})(?::(\d{2})(?!\d)(?:\s*([ap])\.?\s*m\b)?|\s*([ap])\.?\s*m\b)', re.I)
TIME_FIELDS = {name: {'type': 'string'} for name in
               ('clock_quote', 'clock_time', 'duration_quote', 'duration', 'relation_quote')}
TIME_FIELDS['relation'] = {'type': 'string', 'enum': ['', 'before', 'after']}
TIME_FIELDS['reference'] = {'type': 'string', 'enum': ['', 'started', 'planned']}
TIME_FORMAT = (
    'Extract time operands ONLY for a timed owner action. Keep the source readings distinct from the result. '
    'Copy clock_quote verbatim including any AM/PM or period of day, normalizing that same time '
    'into clock_time as HH:MM (24 hour). For an action before or after an event, use the '
    'event clock, never the result. For an explicit target time supply just that clock. '
    'Copy duration_quote verbatim (quantity and units only), normalizing it into duration '
    'as PT#H#M#S, omitting unused units. For elapsed time from a stated start return BOTH pairs. '
    'For an interval from this message or an explicit now (PT0S), supply just the duration pair. '
    'When BOTH operands occur, set relation to before if the requested action precedes the reference '
    'event or after if it follows. Copy just the connective in relation_quote verbatim, excluding the '
    'duration and clock. Do not infer a direction from word order. With both operands set reference '
    'to started if the owner reports the event already happened, planned if it is scheduled or future, '
    'otherwise empty. Leave unused fields empty. Leave time fields empty for ambiguity, missing '
    'a required reference or no timed action.')


def _quoted(phrase, source):
    # Only complete owner words, without punctuation that can splice in
    # another sentence or a command to the speech synthesizer.
    return (re.fullmatch(r"[^\W_]+(?:[ ’'-][^\W_]+)*", phrase)
            and re.search(r'(?<!\w)' + re.escape(phrase) + r'(?!\w)', source))


def _duration(text):
    if match := _DURATION.fullmatch(text):
        try:
            hours, minutes, seconds = (int(n or 0) for n in match.groups())
        except ValueError:
            return None
        return (hours * 60 + minutes) * 60 + seconds
    return None


def _numeric_duration(quote, *, signed=False):
    # Only use the installed relative-interval parser to corroborate numeric
    # units. No date inference, locale-specific intent rules or wall clock.
    from datetime import datetime
    try:
        from dateparser import parse
        anchor = datetime(2000, 1, 1)
        # dateparser can discard the integer part of a decimal comma.
        # Normalize the separator only between digits of a single quantity.
        quote = re.sub(r'(?<=\d),(?=\d)', '.', quote)
        parsed = parse(quote, languages=['en', 'es'], settings={
            'RELATIVE_BASE': anchor, 'PARSERS': ['relative-time'], 'RETURN_AS_TIMEZONE_AWARE': False})
    except (ImportError, ValueError, OverflowError, TypeError):
        return None
    if parsed is None:
        return None
    seconds = (parsed - anchor).total_seconds()
    return seconds if signed else abs(seconds)


def _number_forms(text):
    """Normalize quoted number words locally, independent of both proposed readings."""
    original = ' '.join(text.casefold().split())
    forms = {original}
    try:
        from text_to_num import alpha2digit
        for language in ('en', 'es'):
            forms.add(alpha2digit(original, language, threshold=0))
    except (ImportError, ValueError, OverflowError):
        # Already numeric evidence remains available without the word parser.
        pass
    return forms


def _interval_seconds(phrase):
    # The relative parser can ignore a trailing bare quantity ("one hour
    # and twenty"). Require a unit for every number and one shared result.
    candidates = set()
    for form in _number_forms(phrase):
        if not re.match(r'\d', form):
            continue
        units = re.findall(r'\d+(?:[.,]\d+)?\s*[^\W\d_]+', form)
        if len(units) != len(re.findall(r'\d+(?:[.,]\d+)?', form)):
            continue
        seconds = _numeric_duration(form)
        if seconds is None:
            continue
        if len(units) > 1:
            parts = [_numeric_duration(unit) for unit in units]
            if None in parts or sum(parts) != seconds:
                continue
        candidates.add(seconds)
    return candidates.pop() if len(candidates) == 1 else None


def _spoken_period(hour, spanish):
    if spanish:
        return ('de la madrugada' if hour < 6 else 'de la mañana' if hour < 12 else
                'de la tarde' if hour < 20 else 'de la noche')
    return ('in the morning' if hour < 12 else 'in the afternoon' if hour < 18 else
            'in the evening' if hour < 22 else 'at night')


def _offset(interval, relation, spanish, anchor=''):
    """Render a signed interval with or without an explicit reference."""
    if spanish:
        word = 'antes' if relation == 'before' else 'después'
        return f'{interval} {word} de {anchor}' if anchor else f'{interval} {word}'
    if anchor:
        return f'{interval} {relation} {anchor}'
    return f'{interval} {"earlier" if relation == "before" else "later"}'


def _offset_matches(request, duration, connective, relation):
    # Round-trip the signed operand, not just the unsigned magnitude. Two
    # readers can invert the very same connective and agree on a wrong time.
    # Require the quoted relation to be attached to this particular interval.
    quote = f'{duration} {connective}'
    if quote in request:
        for spanish in (True, False):
            for anchor in ('', '…'):
                rendered = _offset(duration, relation, spanish, anchor).removesuffix(' …')
                if quote.casefold() == rendered.casefold():
                    return True
    # For a preposition ahead of the quantity, check the sign with the
    # installed relative-time parser. A bare quantity defaults to the past.
    if relation == 'after' and f'{connective} {duration}' in request:
        return any((_numeric_duration(f'{connective} {form}', signed=True) or 0) > 0
                   for form in _number_forms(duration) if re.match(r'\d', form))
    return False


# Use the renderer's period names to catch an unquoted period, including
# compounds such as "tonight", without guessing which hour it implies.
_PERIOD_ENDINGS = tuple({_spoken_period(h, es).split()[-1] for h in range(24) for es in (True, False)})


def _has_period(clock):
    written = _WRITTEN_CLOCK.search(clock)
    return bool(re.search(r'\b[ap]\.?\s*m\.?$', clock, re.I)
                or (written and (written[3] or written[4] or not 1 <= int(written[1]) <= 12))
                or clock.casefold().endswith(_PERIOD_ENDINGS))


def _unquoted_time(request, clock, duration, target):
    # Mask each operand before splitting so internal dots in a clock or
    # decimal are preserved. Other numbers in the same clause may be a
    # competing start, an alternative or part of a compound quantity.
    clock_mark, interval_mark = '\ufffc', '\ufffd'
    remaining = request.replace(clock, clock_mark, 1) if clock else request
    if duration:
        remaining = remaining.replace(duration, interval_mark, 1)
    remaining = remaining.replace(target, ' ', 1)
    if clock and not _has_period(clock) and any(
            word.endswith(_PERIOD_ENDINGS) for word in re.findall(r'\w+', remaining.casefold())):
        return True
    for clause in re.split(r'[!?;]|\.(?!\d)', remaining):
        clock_clause = next((part for part in clause.split(interval_mark) if clock_mark in part), '')
        period = any(word.endswith(_PERIOD_ENDINGS) for word in re.findall(r'\w+', (clock_clause or clause).casefold()))
        for form in _number_forms(clause):
            if not any(map(str.isdigit, form)):
                continue
            if clock_clause or interval_mark in clause or period or _WRITTEN_CLOCK.search(form):
                return True
            # A separate quantity is relevant only if it also supplies
            # timing evidence. Unrelated counts should not cost the answer.
            if any(_numeric_duration(unit) is not None
                   for unit in re.findall(r'\d+(?:[.,]\d+)?\s*[^\W\d_]+', form)):
                return True
    return bool(clock and re.match(r'\s*[ap]\.?\s*m\b', request.partition(clock)[2], re.I))


def _display_time(hour, minute, spanish):
    if spanish:
        prefix = 'a la' if hour % 12 == 1 else 'a las'
        return f'{prefix} {hour % 12 or 12}:{minute:02} {_spoken_period(hour, True)}'
    return f'{hour % 12 or 12}:{minute:02} {"AM" if hour < 12 else "PM"}'


def _local_target(received_utc, duration, zone):
    # Add elapsed time on the UTC timeline before translating for display.
    # Keep just the interval across dates or during a repeated local hour.
    from datetime import timedelta
    from zoneinfo import ZoneInfo
    try:
        local = ZoneInfo(zone)
        start = received_utc.astimezone(local)
        due = (received_utc + timedelta(seconds=duration)).astimezone(local)
    except (KeyError, ValueError, OverflowError, OSError):
        return None
    if (start.date() == due.date() and due > start
            and due.replace(fold=0).utcoffset() == due.replace(fold=1).utcoffset()):
        return due
    return None


def _word_clock(quote):
    """Verify clock notation after word conversion, including the spoken period."""
    readings = set()
    for form in _number_forms(quote):
        match = re.fullmatch(
            r'(?:at |(?:a )?las? )?(\d{1,2})(?: (?:y )?(\d{1,2}|media))?(?: (.+))?', form)
        if not match:
            continue
        raw, minutes, period = match.groups()
        hour = int(raw)
        minute = 30 if minutes == 'media' else int(minutes or '0')
        if hour > 23 or minute > 59:
            continue
        if period:
            # Require agreement with a round-trip display of the spoken
            # period. Both reviewers can drop the same evening marker.
            if not 1 <= hour <= 12:
                continue
            for h in (hour % 12, hour % 12 + 12):
                if (period.replace('.', '').replace(' ', '') == ('am' if h < 12 else 'pm')
                        or any(period == _spoken_period(h, es) for es in (False, True))):
                    readings.add(f'{h:02}:{minute:02}')
        else:
            readings.add(f'{hour:02}:{minute:02}')
    return readings.pop() if len(readings) == 1 else None


def _clock_matches(request, quote, clock):
    # Check the complete source so a truncated quote cannot hide a meridiem
    # or convert a request with competing starts into an unambiguous one.
    matches = list(_WRITTEN_CLOCK.finditer(request))
    if not matches:
        return not any(map(str.isdigit, quote))
    if len(matches) != 1 or not clock:
        return False
    match, = matches
    hour, minute, marker, bare_marker = match.groups()
    if match.group() not in quote or re.match(r':\d', request[match.end():]):
        return False
    hour = int(hour)
    if period := marker or bare_marker:
        if not 1 <= hour <= 12:
            return False
        hour = hour % 12 + (12 if period.lower() == 'p' else 0)
    elif 1 <= hour <= 12:
        # "6:10" with a spoken day period is a 12-hour display. Require
        # a round trip through the renderer for that exact period instead
        # of silently imposing a 24-hour interpretation on the digits.
        suffix = quote.partition(match.group())[2].strip().casefold()
        if suffix:
            h, m = map(int, clock.split(':'))
            return (h % 12 == hour % 12 and m == int(minute)
                    and any(suffix == _spoken_period(h, es) for es in (False, True)))
        if len(match.group(1)) == 1:
            return False
    return clock == f'{hour:02}:{minute or "00"}'


@dataclass(frozen=True)
class OwnerDirection:
    action: str
    target: str
    clock: str
    seconds: int | None
    clock_quote: str
    duration_quote: str
    relation: str = ''
    relation_quote: str = ''
    reference: str = ''
    clarification: str = ''

    @classmethod
    def quoted(cls, proposal, request):
        if not proposal or proposal['answer']:
            return None
        action, target = proposal['action'].strip(), proposal['object'].strip()
        if (not _quoted(action, request) or not _quoted(target, request)
                or action.casefold() == target.casefold() or not any(map(str.isalpha, action))
                or not any(map(str.isalpha, target)) or any(map(str.isdigit, action))):
            return None
        clock = proposal['clock_time']
        seconds = _duration(proposal['duration'])
        if (clock and not _CLOCK.fullmatch(clock)) or (seconds is None and (not clock or proposal['duration'])):
            return None
        # The clock renderer has minute precision. Never truncate a partial minute.
        if clock and seconds is not None and seconds % 60:
            return None
        return cls(action, target, clock, seconds, proposal['clock_quote'], proposal['duration_quote'],
                   proposal['relation'], proposal['relation_quote'], proposal['reference'])

    def reviewed(self, check, request):
        if (not check or not check['supported'] or self.clock != check['clock_time']
                or (self.seconds is None and check['duration']) or self.seconds != _duration(check['duration'])):
            return None
        for first, second, needed in ((self.clock_quote, check['clock_quote'], bool(self.clock)),
                                      (self.duration_quote, check['duration_quote'], self.seconds is not None)):
            if not needed:
                if first or second:
                    return None
                continue
            short, long = sorted((first, second), key=len)
            if (not short.strip() or short not in long
                    or not all(re.search(r'(?<![\w-])' + re.escape(text) + r'(?![\w-])', request)
                               for text in (short, long))):
                return None
        clock = min(self.clock_quote, check['clock_quote'], key=len)
        duration = min(self.duration_quote, check['duration_quote'], key=len)
        paired = bool(clock and duration)
        if paired:
            # Never silently assume addition from the presence of two operands.
            if (self.relation not in ('before', 'after') or check['relation'] != self.relation
                    or not _quoted(self.relation_quote, request)
                    or not _quoted(check['relation_quote'], request)
                    or not (self.relation_quote in check['relation_quote']
                            or check['relation_quote'] in self.relation_quote)
                    or _quoted(self.relation_quote, clock) or _quoted(self.relation_quote, duration)):
                return None
        elif self.relation or self.relation_quote or check['relation'] or check['relation_quote']:
            return None
        if _unquoted_time(request, clock, duration, self.target):
            return None
        spoken = bool(clock) and not any(map(str.isdigit, clock))
        start = _word_clock(clock) if spoken else self.clock
        target = check.get('target_check', '')
        if not _clock_matches(request, clock, self.clock):
            # If both readers copied a complete 24-hour clock but normalized
            # it incorrectly, the quoted digits and the independent target
            # must agree before the normalized values can be discarded.
            if not paired or not target or not _CLOCK.fullmatch(clock) or not _clock_matches(request, clock, clock):
                return None
            start = clock
        interval = _interval_seconds(duration) if duration else None
        if self.seconds == 0 and not clock and not any(
                any(map(str.isdigit, form)) for form in _number_forms(duration)):
            # A localized standalone immediate may have one word of emphasis.
            words = duration.split()
            if len(words) <= 2 and any(_numeric_duration(word) == 0 for word in words):
                interval = 0
        # Preserve a past-start warning even if only one reader noticed it.
        result = replace(self, clock_quote=clock, duration_quote=duration,
                         reference='started' if 'started' in (self.reference, check['reference']) else self.reference)
        if paired and interval:
            connective = min(self.relation_quote, check['relation_quote'], key=len)
            if not _offset_matches(request, duration, connective, self.relation):
                return replace(result, clock='', seconds=None, clock_quote='', duration_quote='',
                               clarification='order')
        if paired and target:
            if not start or not interval or interval % 60 or not _CLOCK.fullmatch(target):
                return None
            result = replace(result, clock=start, seconds=int(interval))
            _, h, m = result._target_clock()
            if target != f'{h:02}:{m:02}':
                return replace(result, clock='', seconds=None, clock_quote='', duration_quote='')
            return result
        if start == self.clock and interval == self.seconds:
            return result
        if (self.clock_quote != check['clock_quote'] or self.duration_quote != check['duration_quote']
                or not (spoken or (duration and not any(map(str.isdigit, duration))))):
            return None
        # Discard both disputed normalizations. Repeat the original
        # relation only if both fragments parse as time expressions.
        relation = start and interval is not None and interval > 0
        return replace(self, clock='', seconds=None, clock_quote=clock if relation else '',
                       duration_quote=duration if relation else '')

    def reply(self, check, request):
        """Keep a rejected time out of advice while asking about the owner's specific task."""
        if check and not check.get('supported'):
            return None
        item = self.reviewed(check, request)
        if item and (item.clock or item.seconds is not None or item.clarification):
            return item
        detail = 'start' if self.clock and self.duration_quote else 'time'
        if not check:
            # A missing review never authorizes an instruction. Ask the
            # owner to confirm the original words only when we can read the
            # signed interval locally and the action is contiguous with it.
            if not (self.seconds and self.clock and _quoted(self.duration_quote, request)
                    and _quoted(self.relation_quote, request)
                    and f'{self.action} {self.duration_quote}' in request
                    and _interval_seconds(self.duration_quote) == self.seconds
                    and _offset_matches(request, self.duration_quote, self.relation_quote, self.relation)
                    and not _unquoted_time(request, self.clock_quote, self.duration_quote, self.target)
                    and _quoted(self.clock_quote, request) and _word_clock(self.clock_quote) == self.clock):
                return None
            return replace(self, clock='', seconds=None, clarification='confirm')
        if self.relation != check['relation'] or (self.clock and self.duration_quote and not self.relation):
            detail = 'order'
        elif self.duration_quote and _interval_seconds(self.duration_quote) != self.seconds:
            detail = 'duration'
        return replace(self, clock='', seconds=None, clock_quote='', duration_quote='', clarification=detail)

    def _clarify(self, spanish, named):
        subject = '' if named else self.target[0].upper() + self.target[1:] + '. '
        if self.clarification == 'confirm':
            timing = _offset(self.duration_quote, self.relation, spanish, self.clock_quote)
            return (f'{subject}No pude verificar la hora. ¿Querías {self.action} {timing}?' if spanish else
                    f'{subject}I couldn’t verify the timing. Did you mean to {self.action} {timing}?')
        if spanish:
            ask = {'order': '¿Era antes o después de la hora indicada?',
                   'start': '¿A qué hora empezó, y fue de mañana o de tarde?',
                   'time': '¿A qué hora quieres hacerlo?',
                   'duration': '¿Qué intervalo debo usar?'}[self.clarification]
            return f'{subject}No pude verificar cuándo {self.action}. {ask}'
        ask = {'order': 'Was that before or after the time you mentioned?',
               'start': 'What was the start time, including AM or PM?',
               'time': 'When should that happen?',
               'duration': 'How long should the interval be?'}[self.clarification]
        return f'{subject}I couldn’t verify when to {self.action}. {ask}'

    def _target_clock(self):
        hour, minute = map(int, self.clock.split(':'))
        offset = (self.seconds or 0) // 60
        if self.relation == 'before':
            offset = -offset
        days, within = divmod(hour * 60 + minute + offset, 1440)
        return days, *divmod(within, 60)

    def render_at(self, spanish, *, received, now, zone):
        from datetime import timezone
        if received.utcoffset() is None or now.utcoffset() is None:
            return self.render(spanish)
        sent = received.astimezone(timezone.utc)
        elapsed = (now.astimezone(timezone.utc) - sent).total_seconds()
        target = None
        # Only add a minute-resolution convenience clock with an explicit
        # user zone and at least one full minute left when answering.
        if zone and not self.clock and self.seconds and 0 <= elapsed <= self.seconds - 60:
            target = _local_target(sent, self.seconds, zone)
        text = self.render(spanish, seconds_since_request=elapsed, local_target=target)
        if not (self.clock and self.seconds and self.reference == 'started' and zone and elapsed >= 0):
            return text
        if self._ambiguous_period():
            return text
        from zoneinfo import ZoneInfo
        try:
            stamp = sent.astimezone(ZoneInfo(zone))
        except (KeyError, ValueError, OSError):
            return text
        # A reported past start later on the clock than receipt cannot
        # safely be treated as a start later today. Preserve the arithmetic
        # while making the date uncertainty and possible expiry audible.
        hour, minute = map(int, self.clock.split(':'))
        minutes = (stamp.hour - hour) * 60 + stamp.minute - minute
        if minutes < 0:
            warning = ('Confirma el día de inicio. El plazo podría haber pasado.' if spanish else
                       'Check the start date. The deadline may already have passed.')
        elif self.relation == 'before' or minutes * 60 + elapsed + stamp.second >= self.seconds:
            warning = 'El plazo ya pasó.' if spanish else 'The deadline has already passed.'
        else:
            return text
        return (f'{warning} Tu plan era «{text.rstrip(".")}». '
                'Revisa ahora si sigue pendiente y si aún es seguro hacerlo.' if spanish else
                f'{warning} Your plan was “{text.rstrip(".")}”. '
                'Check now whether it still needs doing and is safe to do.')

    def _ambiguous_period(self):
        return (self.clock and 1 <= int(self.clock[:2]) <= 12 and not _has_period(self.clock_quote)
                and not any(map(str.isdigit, self.clock_quote)))

    def render(self, spanish, *, seconds_since_request=0, local_target=None):
        if not self.clock and self.seconds is None:
            named = _quoted(self.target.casefold(), self.action.casefold())
            if self.clarification:
                return self._clarify(spanish, named)
            if spanish:
                subject = '' if named else f' para «{self.target}»'
                timing = ' ' + _offset(f'«{self.duration_quote}»', self.relation, True,
                                       f'«{self.clock_quote}»') if self.clock_quote else ''
                return f'No pude verificar la hora final. Tu plan{subject} era «{self.action}»{timing}.'
            subject = '' if named else f' for “{self.target}”'
            timing = ' ' + _offset(f'“{self.duration_quote}”', self.relation, False,
                                   f'“{self.clock_quote}”') if self.clock_quote else ''
            return f'I couldn’t verify the final time. Your plan{subject} was to “{self.action}”{timing}.'
        if self.clock:
            days, h, minute = self._target_clock()
            when = ('' if spanish else 'at ') + _display_time(h, minute, spanish)
            if self._ambiguous_period():
                # Retain the useful dial reading, never invent morning or evening.
                dial = f'{h % 12 or 12}:{minute:02}'
                when = (f'{"a la" if h % 12 == 1 else "a las"} {dial}. Confirma si es de mañana o de tarde'
                        if spanish else f'at {dial}. Check whether that is AM or PM')
            elif days < 0:
                if spanish:
                    when += ' del día anterior' if days == -1 else f', {-days} días antes'
                else:
                    when += ' the previous day' if days == -1 else f', {-days} days earlier'
            elif days and spanish:
                when += ' del día siguiente' if days == 1 else f', {days} días después'
            elif days:
                when += ' the following day' if days == 1 else f', {days} days later'
        else:
            duration = self.seconds
            hours, leftover = divmod(duration, 3600)
            minutes, seconds = divmod(leftover, 60)
            labels = ('hora', 'minuto', 'segundo') if spanish else ('hour', 'minute', 'second')
            elapsed = ' '.join(f'{n} {unit}{"s" if n != 1 else ""}'
                               for n, unit in zip((hours, minutes, seconds), labels) if n)
            # Otherwise the listener may restart a timer when the reply arrives.
            when = (elapsed + (' después de tu mensaje' if spanish else ' after your message')
                    if elapsed else 'ahora' if spanish else 'now')
            if duration and seconds_since_request >= duration:
                # Report the original plan in the past tense, never issue a late command.
                subject = ('' if _quoted(self.target.casefold(), self.action.casefold())
                           else self.target[0].upper() + self.target[1:] + '. ')
                if spanish:
                    return f'Ya pasó el plazo. {subject}Tu plan era «{self.action}» {when}.'
                return f'The deadline has already passed. {subject}Your plan was to “{self.action}” {when}.'

            if local_target:
                when += (', aproximadamente ' if spanish else ', around ')
                when += _display_time(local_target.hour, local_target.minute, spanish)

        def initial(text):
            return text[0].upper() + text[1:]

        instruction = f'{initial(self.action)} {when}.'
        if _quoted(self.target.casefold(), self.action.casefold()):
            return instruction
        return f'{initial(self.target)}. {instruction}'
