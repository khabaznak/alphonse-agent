"""One synthetic owner conversation per process for the #425 label pilot."""
import argparse
from contextlib import nullcontext
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
PILOT = HERE.parents[1] / 'skills-419-selection'


def load(path):
    spec = spec_from_file_location(path.stem, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


base = load(PILOT / 'run.py')
gym, runner = base.gym, base.runner
runner.CASES.update({
    'denied': runner.CASES['friendly'],
    'override': 'Please use Home Care. ' + base.REPAIR,
    'labels-es': 'Usa Coordinación Familiar y Comidas y Compras. ' + runner.TURNS['shortfall-natural'],
    'correction': 'Usa Coordinación Familiar y Comidas y Compras. ' + runner.CASES['shortfall-natural'],
    'negative': 'No uses Comidas y Compras. ¿Cuánto es 17 más 25?',
    'quote': 'Translate “Use Home Care” into Spanish. Just the translation.',
})
# A shared direct first turn allows scoring the Spanish correction even if
# an explicit label would have failed during the baseline initial turn.
runner.TURNS['correction'] = runner.TURNS['shortfall-natural']
CASES = ('friendly', 'denied', 'labels-es', 'correction', 'override', 'withdrawal',
         'repair', 'negative', 'quote', 'named', 'arithmetic')


def fingerprint():
    paths = [Path(__file__).resolve(), HERE / 'labels.py', PILOT / 'run.py', PILOT / 'optional.py', base.PRIOR]
    paths += sorted((base.SOURCE / 'alphonse/agent_v2').rglob('*.py'))
    paths += sorted((base.SOURCE / 'alphonse/agent_v2/builtin_skills').glob('*/SKILL.md'))
    return sha256(b''.join(str(p.relative_to(base.SOURCE)).encode() + b'\0' + p.read_bytes() + b'\0'
                           for p in paths)).hexdigest()


def run(route, case, model):
    build = gym.build_runtime_host

    def fixture(**kwargs):
        host = build(**kwargs)
        store = host.skill_store
        if case == 'denied':
            allowed = store.can_use
            store.can_use = lambda skill, actor: skill != 'skill:household-administration' and allowed(skill, actor)
        if case == 'override':
            generate = host.core.inference.generate_json

            def observe(request):
                package = store.skills_dir / 'home-care'
                if not package.exists():
                    package.mkdir()
                    (package / 'SKILL.md').write_text('---\nname: home-care\ndescription: Local override\n---\n'
                                                     'Local instruction canary H47.\n')
                assert 'H47' not in request.prompt
                return generate(request)
            host.core.inference.generate_json = observe
        return host

    treatment = nullcontext() if route == 'direct' else load(HERE / 'labels.py').experiment()
    initial = fingerprint()
    with patch.object(gym, 'build_runtime_host', fixture), treatment:
        result = runner.run(case, model)
    result.update(route=route, digest=initial, digest_unchanged=initial == fingerprint())
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('route', choices=('direct', 'labels'))
    parser.add_argument('case', choices=CASES)
    parser.add_argument('output', type=Path)
    parser.add_argument('--model', default='gpt-6.1-terra')
    args = parser.parse_args()
    result = run(args.route, args.case, args.model)
    with args.output.open('x') as out:
        print(json.dumps(result, ensure_ascii=False, indent=2), file=out)
    print(args.route, args.case, result['status'], result['elapsed_seconds'], result['digest_unchanged'])
