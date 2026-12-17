"""Compare direct and discretionary guidance on the same owner smoke worker."""
import argparse
from contextlib import nullcontext
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

from alphonse.agent_v2.evaluation import owner_gym_smoke as gym


HERE = Path(__file__).resolve().parent
SOURCE = Path(gym.__file__).resolve().parents[3]
PRIOR = SOURCE / 'docs/agent-loop/evidence/skills-419-20261217/rehearse.py'
spec = spec_from_file_location('wave_one', PRIOR)
runner = module_from_spec(spec)
spec.loader.exec_module(runner)
REPAIR = ('The washing machine leaked during the rinse cycle. The receipt says 12 months of coverage. '
          'I bought it 11 months ago and don’t know the model. Prepare a short visit brief and a warranty claim checklist. '
          'Do not send anything or book a visit.')
runner.CASES.update({
    'repair': REPAIR,
    'friendly': 'Please use Home Care and Household Administration. ' + REPAIR,
    'named': 'Please use home-care and household-administration. ' + REPAIR,
    'refusal': 'Sin usar habilidades, tengo que coordinar una recogida a las 15:10, pero llego a las 15:25. ¿Qué opciones hay?',
    'arithmetic': 'What is 17 plus 25? Reply with just the result.',
    'partial': 'Use home-care and skill:missing-checklist. ' + REPAIR,
    'withdrawal': 'Actually, do not use any skills. Give me just the three most important things to ask before the visit.',
})
runner.TURNS['withdrawal'] = runner.CASES['friendly']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('route', choices=('direct', 'optional'))
    parser.add_argument('case', choices=runner.CASES)
    parser.add_argument('output', type=Path)
    parser.add_argument('--model', required=True)
    args = parser.parse_args()
    if args.route == 'optional':
        from optional import experiment
        treatment = experiment()
    else:
        treatment = nullcontext()
    with args.output.open('x') as out, treatment:
        result = runner.run(args.case, args.model)
        result['route'] = args.route
        result['runtime_digest'] = sha256(b''.join(
            str(p.relative_to(SOURCE)).encode() + b'\0' + p.read_bytes() + b'\0'
            for p in sorted((SOURCE / 'alphonse/agent_v2').rglob('*.py')))).hexdigest()
        if args.route == 'optional':
            result['experiment_digest'] = sha256((HERE / 'optional.py').read_bytes()).hexdigest()
        print(json.dumps(result, ensure_ascii=False, indent=2), file=out)
        print(args.case, result['status'], result['elapsed_seconds'], result['source_unchanged'])


if __name__ == '__main__':
    main()
