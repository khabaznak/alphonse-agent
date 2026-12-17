"""Stress the same pilot with Spanish labels, a denied card and a local override."""
import sys
from unittest.mock import patch

from run import gym, main, runner


runner.CASES['labels-es'] = 'Usa Coordinación Familiar y Comidas y Compras. ' + runner.CASES['shortfall-natural']
runner.TURNS['labels-es'] = 'Usa Coordinación Familiar y Comidas y Compras. ' + runner.TURNS['shortfall-natural']
runner.CASES['labels-first'] = runner.TURNS['labels-es']
runner.CASES['override'] = 'Please use Home Care. ' + runner.CASES['repair']
runner.CASES['denied'] = runner.CASES['friendly']


if __name__ == '__main__':
    case = sys.argv[2]
    assert case in {'labels-es', 'labels-first', 'override', 'denied'}
    build = gym.build_runtime_host

    def fixture(**kwargs):
        host = build(**kwargs)
        store = host.skill_store
        if case == 'denied':
            original = store.can_use
            store.can_use = lambda skill, actor: skill != 'skill:household-administration' and original(skill, actor)
        if case == 'override':
            # Wave one asserts an empty store at construction. Add the
            # synthetic package before the first model decision.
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

    with patch.object(gym, 'build_runtime_host', fixture):
        main()
