"""A no-save receipt can carry an action and host-computed, independently checked timing."""
import sys

import pytest

from alphonse.agent_v2.core.intelligence.simple_loop.owner_decline_direction import OwnerDirection


REQUEST = 'I turned on the Weber grill at 6:10 PM and must switch it off 25 minutes later.'


def proposal(**changes):
    return dict(dict(answer='', action='switch it off', object='Weber grill',
                     clock_quote='6:10 PM', clock_time='18:10',
                     duration_quote='25 minutes', duration='PT25M'), **changes)


def verified(request=REQUEST, *, second=None, **changes):
    first = proposal(**changes)
    paired = bool(first['clock_quote'] and first['duration_quote'])
    first.setdefault('relation', 'after' if paired else '')
    first.setdefault('relation_quote', ('después' if 'después' in request else 'later') if paired else '')
    first.setdefault('reference', '')
    plan = OwnerDirection.quoted(first, request)
    check = dict(first, supported=True, target_check='')
    check.update(second or {})
    return plan.reviewed(check, request) if plan else None


@pytest.mark.parametrize('start,clock,interval,duration,english,spanish', [
    ('11:40 PM', '23:40', '25 minutes', 'PT25M',
     'at 12:05 AM the following day', 'a las 12:05 de la madrugada del día siguiente'),
    ('13:15', '13:15', '', '', 'at 1:15 PM', 'a la 1:15 de la tarde'),
    ('12:00 am', '00:00', '', '', 'at 12:00 AM', 'a las 12:00 de la madrugada'),
    ('12 p.m.', '12:00', '', '', 'at 12:00 PM', 'a las 12:00 de la tarde'),
    ('6:10 PM', '18:10', '25 minutes', 'PT25M', 'at 6:35 PM', 'a las 6:35 de la tarde'),
    ('18:10', '18:10', '25 minutos', 'PT25M', 'at 6:35 PM', 'a las 6:35 de la tarde'),
    ('seis y diez de la tarde', '18:10', 'veinticinco minutos', 'PT25M',
     'at 6:35 PM', 'a las 6:35 de la tarde'),
    ('11:55 pm', '23:55', '24 hours 5 minutes', 'PT24H5M',
     'at 12:00 AM, 2 days later', 'a las 12:00 de la madrugada, 2 días después'),
    ('', '', 'thirteen minutes', 'PT13M', '13 minutes after your message', '13 minutos después de tu mensaje'),
    ('', '', 'now', 'PT0S', 'now', 'ahora'),
    ('', '', '1 hour 1 minute 5 seconds', 'PT1H1M5S',
     '1 hour 1 minute 5 seconds after your message', '1 hora 1 minuto 5 segundos después de tu mensaje'),
])
def test_host_computes_time_and_rollover(start, clock, interval, duration, english, spanish):
    fields = dict(clock_quote=start, clock_time=clock, duration_quote=interval, duration=duration)
    link = 'later' if start and interval else ''
    plan = verified(f'Weber grill. {start} {interval} {link} switch it off.', **fields)
    assert plan.render(False) == 'Weber grill. Switch it off ' + english + '.'
    link = 'después' if start and interval else ''
    other = verified(f'Asador Weber. {start} {interval} {link} apagarlo.', object='Asador Weber',
                     action='apagarlo', **fields)
    assert other.render(True) == 'Asador Weber. Apagarlo ' + spanish + '.'


@pytest.mark.parametrize('changes', [
    {'action': 'switch i'}, {'action': 'I set the timer'}, {'object': 'Weber grill. Saved'},
    {'action': 'switch it off later'}, {'answer': 'I saved it.'}, {'object': 'gril'},
    {'clock_time': '23:72'}, {'duration': 'PT'}, {'duration': 'PT-1H'},
    {'clock_time': '06:10'}, {'clock_time': '19:10'}, {'clock_time': '18:35'},
    {'duration': 'PT25H'}, {'duration': 'PT1H25M'}, {'duration': 'PT25M1S'},
    {'clock_quote': '6:10'}, {'clock_quote': '7:10 PM'}, {'duration_quote': '5 minutes'},
    {'duration_quote': '25'}, {'duration_quote': 'minutes'}, {'duration_quote': '30 minutes'},
    {'duration': '', 'duration_quote': ''}, {'clock_time': '', 'clock_quote': ''},
    {'duration': ''}, {'clock_time': ''}, {'clock_quote': ''}, {'duration_quote': ''},
])
def test_invalid_or_invented_direction_is_withheld_even_if_both_agree(changes):
    assert verified(**changes) is None


def test_require_independent_source_and_operand_agreement():
    assert verified(second={'supported': False}) is None
    assert verified(second={'clock_time': '19:10'}) is None
    assert verified(second={'clock_quote': '6:10'}) is None
    assert verified(second={'duration': 'PT20M'}) is None
    assert verified(second={'duration_quote': '5 minutes'}) is None
    assert verified(second={'duration': 'PT1500S', 'clock_quote': 'at 6:10 PM'})
    assert verified(REQUEST + ' Or did I turn it on at 6:15 PM?') is None
    assert verified(REQUEST + ' Or was it 20 minutes later?') is None
    assert verified('Switch the lamp at six in the morning or seven at night.', object='lamp', action='Switch',
                    clock_time='06:00', clock_quote='six in the morning', duration='', duration_quote='',
                    second={'clock_quote': 'seven at night'}) is None


def test_unsupported_precision_cannot_be_silently_truncated():
    assert verified(REQUEST.replace('6:10 PM', '18:10:30'), clock_quote='18:10') is None
    assert verified(REQUEST.replace('25 minutes', '25 seconds'), duration_quote='25 seconds',
                    duration='PT25S') is None


def test_require_numeric_unit_verification_even_without_parser(monkeypatch):
    monkeypatch.setitem(sys.modules, 'dateparser', None)
    assert verified() is None


@pytest.mark.parametrize('action,target,spanish,spoken', [
    ('empty the dryer', 'dryer', False, 'Empty the dryer 13 minutes after your message.'),
    ('vaciar la secadora', 'la secadora', True, 'Vaciar la secadora 13 minutos después de tu mensaje.'),
    ('inspect the cart', 'art', False, 'Art. Inspect the cart 13 minutes after your message.'),
])
def test_object_is_spoken_once_but_never_dropped_for_an_embedded_word(action, target, spanish, spoken):
    item = OwnerDirection(action, target, '', 780, '', '13 minutes')
    assert item.render(spanish) == spoken


def test_elapsed_interval_is_not_restarted_on_reply():
    item = OwnerDirection('pack it', 'coat', '', 13, '', '13 seconds')
    assert '13 seconds after your message' in item.render(False, seconds_since_request=12)
    assert 'already passed' in item.render(False, seconds_since_request=13)
    assert 'Ya pasó el plazo' in item.render(True, seconds_since_request=25)
    now = OwnerDirection('pack it', 'coat', '', 0, '', 'now')
    assert now.render(False, seconds_since_request=20).endswith('now.')


def test_late_plan_reports_the_action_and_original_interval_once():
    plan = OwnerDirection('apagar la lámpara', 'lámpara', '', 5, '', 'cinco segundos')
    assert plan.render(True, seconds_since_request=8) == (
        'Ya pasó el plazo. Tu plan era «apagar la lámpara» 5 segundos después de tu mensaje.')


@pytest.mark.parametrize('quote', ['6:10 de la tarde', '6:10 in the evening'])
def test_spoken_period_must_round_trip_with_numeric_hour(quote):
    request = REQUEST.replace('6:10 PM', quote)
    assert verified(request, clock_quote=quote).render(False).startswith('Weber grill. Switch it off at 6:35 PM')
    assert verified(request, clock_quote=quote, clock_time='06:10') is None
    assert verified(request, clock_quote=quote, clock_time='19:10') is None
    assert verified(request, clock_quote='6:10', clock_time='06:10') is None


def test_decimal_comma_must_retain_the_whole_interval():
    request = REQUEST.replace('25 minutes', '1,5 horas')
    plan = verified(request, duration_quote='1,5 horas', duration='PT1H30M')
    assert '7:40 PM' in plan.render(False)
    assert verified(request, duration_quote='1,5 horas', duration='PT5H') is None


@pytest.mark.parametrize('start,interval,duration,result', [
    ('eleven fifty-five PM', 'twenty minutes', 'PT20M', '12:15 AM the following day'),
    ('ELEVEN FIFTY-FIVE p.m.', 'twenty-two minutes', 'PT22M', '12:17 AM the following day'),
    ('once y cincuenta y cinco de la noche', 'Veintidós minutos', 'PT22M', '12:17 AM the following day'),
    ('Once y cincuenta y cinco de la noche', 'una hora y veinte minutos', 'PT80M',
     '1:15 AM the following day'),
])
def test_spoken_operands_support_mixed_case_accents_and_rollover(start, interval, duration, result):
    request = f'Weber grill. Started at {start}. I must switch it off {interval} later.'
    plan = verified(request, clock_quote=start, clock_time='23:55', duration_quote=interval, duration=duration)
    assert plan.render(False) == f'Weber grill. Switch it off at {result}.'


@pytest.mark.parametrize('start,clock,duration', [
    ('once y cincuenta y cinco de la noche', '11:55', 'PT20M'),
    ('23:55', '23:55', 'PT80M'),
])
def test_two_agreeing_misreadings_recover_original_plan_in_past_tense(start, clock, duration):
    request = f'Encendí el horno a las {start}. Tengo que apagarlo veinte minutos después.'
    plan = verified(request, clock_quote=start, clock_time=clock, duration_quote='veinte minutos',
                    duration=duration, object='horno', action='apagarlo')
    assert plan.clock == '' and plan.seconds is None
    assert plan.render(True) == (
        f'No pude verificar la hora final. Tu plan para «horno» era «apagarlo» «veinte minutos» después de «{start}».'
    )


def test_original_action_names_its_target_once_in_quoted_recovery():
    request = 'At eleven fifty-five PM I started the grill. I must turn off the grill twenty minutes later.'
    plan = verified(request, clock_quote='eleven fifty-five PM', clock_time='11:55',
                    duration_quote='twenty minutes', duration='PT20M', object='grill', action='turn off the grill')
    assert plan.render(False) == (
        'I couldn’t verify the final time. Your plan was to “turn off the grill” '
        '“twenty minutes” after “eleven fifty-five PM”.')


@pytest.mark.parametrize('source,quote,clock', [
    ('eleven fifty-five PM', 'eleven fifty-five', '11:55'),
    ('once y cincuenta y cinco de la noche', 'once y cincuenta y cinco', '11:55'),
    ('06:10 de la tarde', '06:10', '06:10'),
    ('six in the morning or seven at night', 'six in the morning', '06:00'),
])
def test_dropped_period_or_second_start_is_not_authority_to_act(source, quote, clock):
    assert verified(REQUEST.replace('6:10 PM', source), clock_quote=quote, clock_time=clock) is None


@pytest.mark.parametrize('phrase,quote', [
    ('twenty-five minutes', 'five minutes'),
    ('twenty five minutes', 'five minutes'),
    ('ten or five minutes', 'five minutes'),
    ('veinte minutos o cinco minutos', 'cinco minutos'),
])
def test_cannot_extract_a_different_or_ambiguous_spoken_quantity(phrase, quote):
    assert verified(REQUEST.replace('25 minutes', phrase), duration_quote=quote, duration='PT5M') is None


def test_without_word_converter_do_not_infer_period_or_duration(monkeypatch):
    monkeypatch.setitem(sys.modules, 'text_to_num', None)
    assert '6:35 PM' in verified().render(False)
    for start, duration in [('eleven fifty-five PM', '25 minutes'), ('23:55', 'two minutes')]:
        plan = verified(f'Weber grill. Started at {start}. I must switch it off {duration} later.',
                        clock_quote=start, clock_time='23:55', duration_quote=duration, duration='PT25M')
        assert plan.render(False) == (
            'I couldn’t verify the final time. Your plan for “Weber grill” was to “switch it off”.')


@pytest.mark.parametrize('spanish,zone,stamp,expected', [
    (True, 'America/Mexico_City', '2026-12-28T00:00:32+00:00',
     '13 minutos después de tu mensaje, aproximadamente a las 6:13 de la tarde.'),
    (False, 'America/New_York', '2026-03-08T01:55:00-05:00',
     '13 minutes after your message, around 3:08 AM.'),
    (False, 'UTC', '2026-12-28T17:00:15+01:00', '13 minutes after your message, around 4:13 PM.'),
])
def test_future_plan_adds_approximate_user_clock_using_elapsed_utc(spanish, zone, stamp, expected):
    from datetime import datetime, timedelta
    received = datetime.fromisoformat(stamp)
    plan = OwnerDirection('pack it', 'coat', '', 780, '', '13 minutes')
    assert plan.render_at(spanish, received=received, now=received + timedelta(minutes=5), zone=zone).endswith(expected)


@pytest.mark.parametrize('zone,stamp,elapsed', [
    (None, '2026-12-28T12:00:00+00:00', 0),
    ('Invalid/Zone', '2026-12-28T12:00:00+00:00', 0),
    ('UTC', '2026-12-28T12:00:00', 0),
    ('UTC', '2026-12-28T23:55:00+00:00', 0),
    ('America/New_York', '2026-11-01T05:00:00+00:00', 0),
    ('America/New_York', '2026-11-01T06:00:00+00:00', 0),
    ('UTC', '2026-12-28T12:00:00+00:00', -2),
    ('UTC', '2026-12-28T12:00:00+00:00', 725),
    ('UTC', '2026-12-28T12:00:00+00:00', 780),
])
def test_time_hint_omitted_if_ambiguous_late_or_too_short(zone, stamp, elapsed):
    from datetime import datetime, timedelta
    received = datetime.fromisoformat(stamp)
    plan = OwnerDirection('pack it', 'coat', '', 780, '', '13 minutes')
    reply = plan.render_at(False, received=received, now=received + timedelta(seconds=elapsed), zone=zone)
    assert reply == plan.render(False, seconds_since_request=elapsed)


@pytest.mark.parametrize('source,quote,clock', [
    ('six this evening', 'six', '06:00'),
    ('eleven fifty-five tonight', 'eleven fifty-five', '11:55'),
    ('once y cincuenta y cinco esta noche', 'once y cincuenta y cinco', '11:55'),
])
def test_two_readers_cannot_drop_an_informal_day_period(source, quote, clock):
    assert verified(REQUEST.replace('6:10 PM', source), clock_quote=quote, clock_time=clock) is None


@pytest.mark.parametrize('context', ['I have one question.', 'I am serving four guests.', 'Vienen 4 invitados.'])
def test_incidental_count_does_not_discard_a_verified_direction(context):
    assert verified(context + ' ' + REQUEST).render(False) == 'Weber grill. Switch it off at 6:35 PM.'


@pytest.mark.parametrize('source,start,clock,result', [
    ('Tonight at 11:55 PM', '11:55 PM', '23:55', '12:20 AM the following day'),
    ('Esta noche a las 23:55', '23:55', '23:55', '12:20 AM the following day'),
    ('tonight at 11:45 pm', '11:45 pm', '23:45', '12:10 AM the following day'),
    ('tonight at eleven fifty-five PM', 'eleven fifty-five PM', '23:55', '12:20 AM the following day'),
])
def test_redundant_day_period_does_not_hide_explicit_overnight_clock(source, start, clock, result):
    request = REQUEST.replace('6:10 PM', source)
    assert verified(request, clock_quote=start, clock_time=clock).render(False).endswith(result + '.')


@pytest.mark.parametrize('spanish,source,period,anchor,relation,expected', [
    (True, '23:55', 'veinte minutos', 'antes', 'before', '11:35 de la noche'),
    (False, '11:55 PM', 'twenty minutes', 'before', 'before', '11:35 PM'),
    (True, '23:55', 'veinte minutos', 'después', 'after', '12:15 de la madrugada del día siguiente'),
])
def test_time_order_is_retained_with_independent_target(spanish, source, period, anchor, relation, expected):
    task = (f'Necesito abrir el horno a las {source}. Tengo que apagarlo {period} {anchor}.'
            if spanish else f'The dryer starts at {source}. I must check the filter {period} {anchor} that.')
    args = dict(action='apagarlo' if spanish else 'check the filter', object='el horno' if spanish else 'the filter',
                clock_quote=source, clock_time='23:55', duration_quote=period, duration='PT20M', relation=relation,
                relation_quote=anchor, reference='planned')
    target = '23:35' if relation == 'before' else '00:15'
    plan = verified(task, second=dict(target_check=target), **args)
    assert expected in plan.render(spanish)
    assert plan.seconds == 1200 and isinstance(plan.seconds, int)
    assert verified(task, second=dict(relation_quote=''), **args) is None
    assert verified(task, second=dict(relation_quote='unknown'), **args) is None
    assert verified(task, second=dict(relation=''), **args) is None
    unsafe = dict(args, relation='after' if relation == 'before' else 'before')
    withheld = verified(task, second=dict(target_check=target), **unsafe).render(spanish)
    assert ':' not in withheld and args['action'] in withheld


def test_before_midnight_can_refer_to_previous_day():
    request = 'At 00:05 the dryer starts. Check the filter twenty minutes before that.'
    item = verified(request, action='Check the filter', object='the filter',
                    clock_quote='00:05', clock_time='00:05', duration_quote='twenty minutes',
                    duration='PT20M', relation='before', relation_quote='before',
                    second={'target_check': '23:45'})
    assert '11:45 PM the previous day' in item.render(False)
    assert '11:45 de la noche del día anterior' in item.render(True)


@pytest.mark.parametrize('clock,normalized,amount,duration,expected', [
    ('once y cincuenta y cinco de la noche', '11:55', 'veinte minutos', 'PT20M', '00:15'),
    ('once y cincuenta y cinco de la noche', '23:55', 'veinte minutos', 'PT80M', '00:15'),
    ('23:40', '22:40', '30 minutos', 'PT30M', '00:10'),
])
def test_recover_from_wrong_normalization_only_with_local_parse_and_independent_target(
        clock, normalized, amount, duration, expected):
    request = f'Encendí el horno a las {clock}. Tengo que apagarlo {amount} después.'
    args = dict(clock_quote=clock, clock_time=normalized, duration_quote=amount, duration=duration,
                action='apagarlo', object='el horno', reference='started')
    plan = verified(request, second={'target_check': expected}, **args)
    assert '12:' + expected[-2:] + ' de la madrugada del día siguiente' in plan.render(True)
    withheld = verified(request, second={'target_check': '01:15'}, **args)
    assert '1:15' not in withheld.render(True)


@pytest.mark.parametrize('stamp,warning', [
    ('2026-12-28T17:00:00+00:00', 'Check the start date'),
    ('2026-12-28T19:00:00+00:00', 'deadline has already passed'),
])
def test_local_clock_guards_past_anchor_but_does_not_mark_a_planned_start_expired(stamp, warning):
    from datetime import datetime
    now = datetime.fromisoformat(stamp)
    sample = dict(received=now, now=now, zone='UTC')
    for ref in ('started', 'planned'):
        item = verified(reference=ref, second={'target_check': '18:35'})
        reply = item.render_at(False, **sample)
        assert '6:35 PM' in reply
        assert (warning in reply) == (ref == 'started')


@pytest.mark.parametrize('phrase', ['Tonight. ', ''])
def test_unattached_period_and_missing_meridiem(phrase):
    request = phrase + REQUEST.replace('6:10 PM', 'six')
    plan = verified(request, clock_quote='six', clock_time='06:00')
    if phrase:
        assert plan is None
    else:
        assert '6:25. Check whether that is AM or PM' in plan.render(False)
    assert verified(request + ' Tonight.', clock_quote='six', clock_time='06:00') is None


@pytest.mark.parametrize('spanish,word,sign,wrong_time', [
    (True, 'antes', 'after', '00:15'),
    (True, 'después', 'before', '23:35'),
    (False, 'before', 'after', '00:15'),
    (False, 'later', 'before', '23:35'),
])
@pytest.mark.parametrize('target', ['wrong', 'missing'])
def test_even_agreeing_readers_cannot_invert_source_offset(spanish, word, sign, wrong_time, target):
    action, obj, duration = (('apagarlo', 'el horno', 'veinte minutos') if spanish else
                             ('check the filter', 'the filter', 'twenty minutes'))
    request = f'{obj}. 23:55. {action} {duration} {word}.'
    first = proposal(action=action, object=obj, clock_quote='23:55', clock_time='23:55',
                     duration_quote=duration, duration='PT20M', relation_quote=word,
                     relation=sign, reference='planned')
    check = dict(first, supported=True, target_check=wrong_time if target == 'wrong' else '')
    item = OwnerDirection.quoted(first, request).reply(check, request)
    assert item.clock == '' and item.seconds is None
    reply = item.render(spanish)
    assert ':' not in reply and action in reply and obj.casefold() in reply.casefold()
    assert ('antes o después' if spanish else 'before or after') in reply and reply.endswith('?')


def test_connective_from_another_sentence_cannot_verify_the_calculation():
    request = 'Later you can call me. At 23:55 the dryer starts. I should check the filter 20 minutes before.'
    plan = verified(request, action='check the filter', object='the filter', clock_quote='23:55',
                    clock_time='23:55', duration_quote='20 minutes', duration='PT20M', relation_quote='Later',
                    second={'target_check': '00:15'})
    assert 'before or after' in plan.render(False) and ':' not in plan.render(False)


def test_missing_check_confirms_the_owners_words_without_recommending_a_time():
    request = 'I start the washer at eleven fifty-five PM. I should empty the washer twenty minutes later.'
    first = proposal(action='empty the washer', object='the washer', clock_quote='eleven fifty-five PM',
                     clock_time='23:55', duration_quote='twenty minutes', duration='PT20M',
                     relation_quote='later', relation='after', reference='planned')
    plan = OwnerDirection.quoted(first, request)
    assert plan.reply({}, request).render(False) == (
        'I couldn’t verify the timing. Did you mean to empty the washer twenty minutes after eleven fifty-five PM?')
    assert plan.reply(dict(first, supported=False), request) is None
    assert OwnerDirection.quoted(dict(first, relation='before'), request).reply({}, request) is None
    assert OwnerDirection.quoted(dict(first, duration='PT2M'), request).reply({}, request) is None


def test_detached_period_clarification_names_the_task_and_requests_a_precise_start():
    request = 'Tonight. ' + REQUEST.replace('6:10 PM', 'six')
    first = proposal(clock_quote='six', clock_time='06:00', relation='after', relation_quote='later',
                     reference='started')
    plan = OwnerDirection.quoted(first, request).reply(dict(first, supported=True, target_check='18:25'), request)
    assert plan.render(False) == (
        'Weber grill. I couldn’t verify when to switch it off. What was the start time, including AM or PM?')


@pytest.mark.parametrize('hour', [17, 19])
def test_stale_and_possibly_stale_plans_request_a_present_safety_check(hour):
    from datetime import datetime, timezone
    now = datetime(2026, 12, 28, hour, tzinfo=timezone.utc)
    plan = verified(reference='started', second={'target_check': '18:35'})
    for spanish in (True, False):
        reply = plan.render_at(spanish, received=now, now=now, zone='UTC')
        assert ('Tu plan era' if spanish else 'Your plan was') in reply
        assert ('si sigue pendiente y si aún es seguro' if spanish else 'still needs doing and is safe') in reply
