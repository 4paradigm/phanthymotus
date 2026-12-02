"""`control/*` must reach ControlRenderer, in every view that picks one.

There is no build step and no JS test runner here, so a renderer that exists but
was never added to a RENDERERS array fails silently and looks exactly like the
feature not being written: the topic falls through to ActivityRenderer or the KV
panel and shows a `values` array as one long line of numbers.

Detail-panel and monitor-dashboard import the shared registry; dashboard still
keeps a local array. Check both the shared consumers and the actual lists, so
moving registration into a shared module does not cause a false failure.

The ordering assertion matters as much as the membership one: `RENDERERS.find`
takes the first match, and TextRenderer answers to a broad enough hint that a
ControlRenderer placed after it would never be reached.

Run: cd agent-core && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest tests/test_control_renderer_registered.py
"""
import pathlib
import re
import unittest

WEB = pathlib.Path(__file__).resolve().parents[1] / 'web' / 'js'
VIEWS = ('detail-panel.js', 'dashboard.js', 'monitor-dashboard.js')
SHARED_VIEWS = ('detail-panel.js', 'monitor-dashboard.js')
REGISTRIES = ('renderers/registry.js', 'dashboard.js')


def _renderers_array(source: str) -> list:
    match = re.search(r'const RENDERERS = \[(.*?)\]', source, re.S)
    if not match:
        return []
    return [name.strip() for name in match.group(1).split(',') if name.strip()]


class ControlRendererRegistration(unittest.TestCase):
    def test_shared_views_import_the_registry(self):
        for view in SHARED_VIEWS:
            source = (WEB / view).read_text()
            with self.subTest(view=view):
                self.assertRegex(source, r"import\s*\{\s*RENDERERS\s*\}\s*from\s*"
                                         r"['\"]\./renderers/registry\.js['\"]",
                                 f'{view} does not import the shared renderer list')
                self.assertNotRegex(source, r'\b(?:const|let|var)\s+RENDERERS\s*=',
                                    f'{view} shadows the shared renderer list')

    def test_every_view_uses_the_renderer_list(self):
        for view in VIEWS:
            with self.subTest(view=view):
                self.assertRegex((WEB / view).read_text(),
                                 r'RENDERERS\.find\(\s*\w+\s*=>\s*\w+\.canRender\(hint\)\s*\)')

    def test_every_registry_imports_and_lists_it(self):
        for registry in REGISTRIES:
            source = (WEB / registry).read_text()
            with self.subTest(registry=registry):
                self.assertRegex(source, r"import\s*\{\s*ControlRenderer\s*\}\s*from\s*"
                                         r"['\"]\./(?:renderers/)?control\.js['\"]")
                self.assertIn('ControlRenderer', _renderers_array(source),
                              f'{registry} imports ControlRenderer but never lists it, '
                              f'so control/* still falls through')

    def test_it_is_tried_before_the_catch_all_renderers(self):
        """`find` takes the first match; a broad renderer ahead of it wins."""
        for registry in REGISTRIES:
            names = _renderers_array((WEB / registry).read_text())
            with self.subTest(registry=registry):
                self.assertIn('ControlRenderer', names)
                index = names.index('ControlRenderer')
                for catch_all in ('TextRenderer', 'ActivityRenderer'):
                    if catch_all in names:
                        self.assertLess(index, names.index(catch_all),
                                        f'{registry}: ControlRenderer must precede {catch_all}')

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
