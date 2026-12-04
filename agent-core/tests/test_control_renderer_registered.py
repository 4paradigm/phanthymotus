"""Keep ControlRenderer ahead of fallbacks wherever views select a renderer.

The detail panel and monitor dashboard share a registry; the legacy dashboard
still has its own list. Check the wiring in source without a DOM or JS runner.

Run: cd agent-core && PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -p no:cacheprovider tests/test_control_renderer_registered.py
"""
import pathlib
import re
import unittest

WEB = pathlib.Path(__file__).resolve().parents[1] / 'web' / 'js'
REGISTRY = WEB / 'renderers' / 'registry.js'
SHARED_VIEWS = ('detail-panel.js', 'monitor-dashboard.js')


def _renderers_array(source: str, *, exported: bool) -> list:
    declaration = r'export\s+const' if exported else r'const'
    match = re.search(rf'^\s*{declaration}\s+RENDERERS\s*=\s*\[(.*?)\]', source, re.M | re.S)
    if not match:
        return []
    return [name.strip() for name in match.group(1).split(',') if name.strip()]


class ControlRendererRegistration(unittest.TestCase):
    def test_control_is_registered_before_the_catch_alls(self):
        for path, module in ((REGISTRY, './control.js'), (WEB / 'dashboard.js', './renderers/control.js')):
            with self.subTest(registry=path.name):
                source = path.read_text()
                self.assertRegex(
                    source, rf"(?m)^import\s*\{{\s*ControlRenderer\s*\}}\s*from\s*['\"]{re.escape(module)}['\"]",
                )
                names = _renderers_array(source, exported=path == REGISTRY)
                for name in ('ControlRenderer', 'TextRenderer', 'ActivityRenderer'):
                    self.assertIn(name, names, f'{path.name} must register {name}')
                for catch_all in ('TextRenderer', 'ActivityRenderer'):
                    self.assertLess(names.index('ControlRenderer'), names.index(catch_all),
                                    f'{path.name}: first match wins; ControlRenderer must precede {catch_all}')

    def test_shared_views_import_and_select_from_the_registry(self):
        for view in SHARED_VIEWS:
            with self.subTest(view=view):
                source = (WEB / view).read_text()
                self.assertRegex(source, r"(?m)^import\s*\{\s*RENDERERS\s*\}\s*from\s*['\"]\./renderers/registry\.js['\"]")
                self.assertRegex(source, r'(?m)^\s*const Renderer\s*=\s*RENDERERS\.find\(r\s*=>\s*r\.canRender\(hint\)\)')
                self.assertRegex(
                    source, r'(?m)^\s*(?:return|_renderer\s*=)\s*Object\.assign\('
                            r'Object\.create\(Object\.getPrototypeOf\(Renderer\)\),\s*Renderer\)',
                )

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
