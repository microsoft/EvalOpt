"""What attempts showed, as the agent reads it: one-sentence readings, the history of earlier directions, and the rule
changes the evidence went against (refused if proposed again)."""
import json


def _plain(o):
    """numpy scalars in records -> Python values."""
    return o.item() if hasattr(o, 'item') else str(o)


def _dumps(x, **kw):
    return json.dumps(x, ensure_ascii=False, default=_plain, **kw)


def change_key(ch):
    """Identity of a rule change (field, condition, stated direction); None for other changes."""
    if ch.get('kind') != 'rule':
        return None
    r = ch['rule']
    return json.dumps([r['field'], r.get('when_field', ''), sorted(r.get('when_values') or []),
                       r.get('expected_direction'), r.get('expected_value', '')])


def reading(a):
    """What an attempt showed, in one sentence."""
    impl, eff = a.get('implementation') or {}, a.get('effectiveness') or {}
    if a.get('kind') == 'close':
        return 'closed: ' + str(a.get('reason', ''))[:200]
    if a.get('kind') == 'screen':
        return (f"screened {len(a.get('screened', []))} questions; {len(a.get('pooled', []))} fixed decisions on their "
                'own and were pooled (an aggregate weighs the pool)')
    if not impl.get('passed'):
        return 'not implemented: ' + str(impl.get('reason', ''))[:300]
    b, w = eff.get('better', 0), eff.get('worse', 0)
    if eff.get('verdict') == 'passed':
        return f'implemented and effective ({b} better / {w} worse on CHECK)'
    moved = (impl.get('moved_share') or 0) * (impl.get('direction_pairs_on_check') or 0)
    if eff.get('collateral_harm'):
        return f'implemented; harms decisions outside the direction ({eff.get("outside")})'
    if moved > 4 * (b + w):
        return (f'implemented; moved the margins of ~{moved:.0f} CHECK pairs but changed only {b + w} decisions '
                f'({b} better / {w} worse): it mostly reinforces decisions the evaluator already makes (overlaps '
                'existing fields)')
    if eff.get('verdict') == 'inconclusive':
        return f'implemented; small positive effect, not significant ({b} better / {w} worse, p={eff.get("p")})'
    return f'implemented; does not agree with raters ({b} better / {w} worse)'


def history(state, current):
    """Every attempt of the earlier directions: the correction, the change, the checks and what it showed."""
    out = []
    for d in state['directions']:
        if d is current:
            continue
        for a in d['attempts']:
            ch = a['change']
            what = (ch['rule'] if ch['kind'] == 'rule' else ch.get('reweight') if ch['kind'] == 'reweight' else
                    {k: ch['field'].get(k) for k in ('name', 'replaces', 'definition', 'values', 'view')}
                    if ch['kind'] in ('field', 'revise') else None)
            out.append({'attempt': f"{d['id']}.{a['step']}",
                        'problem': d['class'].get('field') or d['class'].get('when'),
                        'hypothesis': a['hypothesis'][:300], 'kind': ch['kind'], 'change': what,
                        'fitted_rule': a.get('rule') or a.get('rules'), 'examples': {k: (a.get('examples') or {}).get(k)
                                                                   for k in ('cited', 'match')},
                        'association': a.get('association'), 'decision': a.get('decision'), 'reading': reading(a)})
        out.append({'attempt': f"{d['id']}.end", 'reading': f"{d.get('end')}; validation: {d.get('validation')}"})
    return out


def refused(state, current):
    """Rule changes of earlier directions found against: key -> {attempt, reading}."""
    return {change_key(a['change']): {'attempt': f"{d['id']}.{a['step']}", 'reading': reading(a)}
            for d in state['directions'] if d is not current for a in d['attempts']
            if change_key(a['change']) and (a.get('effectiveness') or {}).get('verdict') == 'against'}
