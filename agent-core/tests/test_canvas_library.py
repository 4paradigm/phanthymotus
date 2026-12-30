import json
import pathlib
import sqlite3
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
from canvas_library import CanvasConflict, catalog, change, check_write


class LibraryTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = pathlib.Path(directory.name) / 'data.db'
        self.conn = sqlite3.connect(self.path)
        self.addCleanup(lambda: self.conn.close())
        self.conn.execute('CREATE TABLE config(key TEXT PRIMARY KEY, value TEXT NOT NULL)')
        self.original = {'cards': [{'id': 'demo'}], 'connections': [{'fromCardId': 'demo'}],
                         'execConnections': [], 'transform': {'zoom': 2}}
        self.write('canvas_layout', self.original)
        self.write('tool_config:device:tool:demo', {'source': '/local/file', 'sensitive': 'test-only'})
        self.write('tool_config:device:tool', {'unit': 'mm'})
        self.write('core', {'project_running': False})

    def write(self, key, value):
        with self.conn:
            self.conn.execute('INSERT OR REPLACE INTO config VALUES (?,?)', (key, json.dumps(value)))

    def read(self, key):
        row = self.conn.execute('SELECT value FROM config WHERE key=?', (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def test_roundtrip_and_restart(self):
        dev = change(self.conn, '', 'copy', '开发')
        self.assertEqual(self.read('canvas_layout'), self.original)
        self.write('canvas_layout', {'cards': []})
        self.write('tool_config:device:tool:demo', {'source': 'changed'})
        show = change(self.conn, dev['generation'], 'switch', target='showroom')
        self.assertEqual(self.read('canvas_layout'), self.original)
        self.assertEqual(self.read('tool_config:device:tool:demo')['sensitive'], 'test-only')
        with self.assertRaises(CanvasConflict):
            check_write(show, show['generation'])
        self.conn.close()
        self.conn = sqlite3.connect(self.path)
        self.assertEqual(catalog(self.conn), show)
        back = change(self.conn, show['generation'], 'switch', target=dev['active'])
        self.assertEqual(self.read('canvas_layout'), {'cards': []})
        self.assertEqual(self.read('tool_config:device:tool:demo'), {'source': 'changed'})
        self.assertEqual(self.read('core'), {'project_running': False})
        with self.assertRaises(CanvasConflict):
            check_write(back, dev['generation'])

    def test_blank_and_conflicts(self):
        blank = change(self.conn, '', 'new', '空白')
        self.assertIsNone(self.read('canvas_layout'))
        self.assertIsNone(self.read('tool_config:device:tool:demo'))
        self.assertEqual(self.read('tool_config:device:tool'), {'unit': 'mm'})
        for generation, action, name, target in [('', 'copy', '过期', ''),
                (blank['generation'], 'copy', '空白', ''), (blank['generation'], 'switch', '', 'missing')]:
            with self.assertRaises(CanvasConflict):
                change(self.conn, generation, action, name, target)
        self.assertEqual(catalog(self.conn), blank)

    def test_new_keeps_only_shared_config_for_names_with_colons(self):
        self.write('services', {'mcp': [{'id': 'lab:device', 'tools': [{'name': 'sensor:rgb'}]}]})
        self.write('tool_config:lab:device:sensor:rgb', {'units': 'px'})
        self.write('tool_config:lab:device:sensor:rgb:card-a', {'input': 'camera'})
        change(self.conn, '', 'new', '开发')
        self.assertEqual(self.read('tool_config:lab:device:sensor:rgb'), {'units': 'px'})
        self.assertIsNone(self.read('tool_config:lab:device:sensor:rgb:card-a'))

    def test_failed_activation_rolls_back(self):
        self.conn.execute("CREATE TRIGGER fail BEFORE INSERT ON config WHEN NEW.key='canvas_library:index' BEGIN SELECT RAISE(ABORT,'disk error'); END")
        with self.assertRaises(sqlite3.DatabaseError):
            change(self.conn, '', 'new', '开发')
        self.assertEqual(self.read('canvas_layout'), self.original)
        self.assertEqual(catalog(self.conn)['generation'], '')
        self.assertIsNone(self.read('canvas_library:showroom'))


if __name__ == '__main__':
    unittest.main()
