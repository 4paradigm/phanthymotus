"""`control/*` must reach ControlRenderer, in every view that picks one.

The detail panel and monitor dashboard share renderers/registry.js; the legacy
main dashboard still owns its list. Check the list each view actually uses,
including the import wiring, rather than requiring duplicated registrations.

The ordering assertion matters as much as the membership one: `RENDERERS.find`
takes the first match, and TextRenderer answers to a broad enough hint that a
ControlRenderer placed after it would never be reached.

Run: cd agent-core && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest tests/test_control_renderer_registered.py
"""
import pathlib
import re
import unittest

WEB = pathlib.Path(__file__).resolve().parents[1] / 'web' / 'js'
SHARED_VIEWS = ('detail-panel.js', 'monitor-dashboard.js')
REGISTRATIONS = (('renderers/registry.js', './control.js'),
                 ('dashboard.js', './renderers/control.js'))


def _renderers_array(source: str) -> list:
    match = re.search(r'const RENDERERS = \[(.*?)\]', source, re.S)
    if not match:
        return []
    return [name.strip() for name in match.group(1).split(',') if name.strip()]


class ControlRendererRegistration(unittest.TestCase):
    def test_every_view_imports_and_lists_it(self):
        for view in SHARED_VIEWS:
            source = (WEB / view).read_text()
            with self.subTest(view=view):
                self.assertRegex(source, r"import\s*\{\s*RENDERERS\s*\}\s*from\s*['\"]\./renderers/registry\.js['\"]")
                self.assertRegex(source, r'RENDERERS\.find\(')
                self.assertIsNone(re.search(r'const RENDERERS\s*=', source),
                                  f'{view} must use the shared registry')
        for registration, import_path in REGISTRATIONS:
            source = (WEB / registration).read_text()
            with self.subTest(registration=registration):
                self.assertRegex(source, r"import\s*\{\s*ControlRenderer\s*\}\s*from\s*['\"]" + re.escape(import_path) + r"['\"]")
                self.assertIn('ControlRenderer', _renderers_array(source))

    def test_it_is_tried_before_the_catch_all_renderers(self):
        """`find` takes the first match; a broad renderer ahead of it wins."""
        for view, _ in REGISTRATIONS:
            names = _renderers_array((WEB / view).read_text())
            with self.subTest(view=view):
                self.assertIn('ControlRenderer', names, f'{view} renderer list omits ControlRenderer')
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
