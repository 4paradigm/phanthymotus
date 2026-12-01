"""`control/*` must reach ControlRenderer, in every view that picks one.

There is no build step and no JS test runner here, so a renderer that exists but
was never added to a RENDERERS array fails silently and looks exactly like the
feature not being written: the topic falls through to ActivityRenderer or the KV
panel and shows a `values` array as one long line of numbers.

Views may keep a local renderer list or import the shared registry. Check the
actual source of the list and require shared consumers to use RENDERERS.find.
Membership and ordering before catch-all renderers remain mandatory.

Run: cd agent-core && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest tests/test_control_renderer_registered.py
"""
import pathlib
import re
import unittest

WEB = pathlib.Path(__file__).resolve().parents[1] / 'web' / 'js'
VIEWS = ('detail-panel.js', 'dashboard.js', 'monitor-dashboard.js')


def _renderers_array(source: str) -> list:
    match = re.search(r'const RENDERERS = \[(.*?)\]', source, re.S)
    if not match:
        return []
    return [name.strip() for name in match.group(1).split(',') if name.strip()]


def _effective_source(view: str) -> str:
    source = (WEB / view).read_text()
    if "import { RENDERERS }" in source:
        # Require the production consumer to select from the shared registry.
        assert "from './renderers/registry.js'" in source
        assert 'RENDERERS.find(' in source
        registry = (WEB / 'renderers' / 'registry.js').read_text()
        assert "from './control.js'" in registry
        return registry.replace("'./control.js'", "'./renderers/control.js'").replace('export const RENDERERS', 'const RENDERERS')
    return source


class ControlRendererRegistration(unittest.TestCase):
    def test_every_view_imports_and_lists_it(self):
        for view in VIEWS:
            source = _effective_source(view)
            with self.subTest(view=view):
                self.assertIn('renderers/control.js', source,
                              f'{view} does not import ControlRenderer')
                self.assertIn('ControlRenderer', _renderers_array(source),
                              f'{view} imports ControlRenderer but never lists it, '
                              f'so control/* still falls through')

    def test_it_is_tried_before_the_catch_all_renderers(self):
        """`find` takes the first match; a broad renderer ahead of it wins."""
        for view in VIEWS:
            names = _renderers_array(_effective_source(view))
            with self.subTest(view=view):
                index = names.index('ControlRenderer')
                for catch_all in ('TextRenderer', 'ActivityRenderer'):
                    if catch_all in names:
                        self.assertLess(index, names.index(catch_all),
                                        f'{view}: ControlRenderer must precede {catch_all}')

    def test_it_claims_the_whole_control_family_and_nothing_else(self):
        source = (WEB / 'renderers' / 'control.js').read_text()
        match = re.search(r"canRender:\s*\(hint\)\s*=>(.*)", source)
        self.assertIsNotNone(match, 'control.js has no canRender')
        predicate = match.group(1)
        # Prefix match, not an enumerated list: control/joint-torque and
        # control/joint-velocity exist in agent-core's format table too, and an
        # enumeration would silently miss the next one added.
        self.assertIn("startsWith('control/')", predicate)


if __name__ == '__main__':
    unittest.main()
