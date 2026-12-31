"""Offline packaging, fixed Python examples, content contracts and deterministic build."""
from pathlib import Path
import hashlib
import json
import re
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]

class PackageTests(unittest.TestCase):
    def test_deterministic_assembly(self):
        before = (ROOT / 'circle-lab.html').read_bytes()
        subprocess.run([sys.executable, str(ROOT / 'build.py')], check=True, capture_output=True)
        self.assertEqual(before, (ROOT / 'circle-lab.html').read_bytes())
        self.assertNotIn(b'/* STYLE */', before)
        self.assertNotIn(b'/* APP */', before)

    def test_python_outputs(self):
        lessons = json.loads(subprocess.check_output(['node', '-e', 'process.stdout.write(JSON.stringify(require(process.argv[1])))', str(ROOT / 'source/content.js')], text=True))
        self.assertEqual(len(lessons), 6)
        for lesson in lessons:
            with self.subTest(lesson=lesson['name']):
                result = subprocess.run([sys.executable, '-I', '-c', lesson['python']], check=True, text=True, capture_output=True, timeout=10)
                self.assertEqual(result.stdout.rstrip(), lesson['output'])
                self.assertEqual(result.stderr, '')
                self.assertGreater(len(re.sub('<[^>]+>', '', lesson['reading']).split()), 550)
                for field in ['say', 'mental', 'limit', 'question', 'answer', 'experiment', 'connection']:
                    self.assertGreater(len(lesson[field]), 50, field)

    def test_independent_hero_equations_have_explicit_separators(self):
        lessons = json.loads(subprocess.check_output(['node', '-e', 'process.stdout.write(JSON.stringify(require(process.argv[1])))', str(ROOT / 'source/content.js')], text=True))
        self.assertEqual(len(lessons), 6)
        equation_count = 0
        for lesson in lessons:
            with self.subTest(lesson=lesson['name']):
                # Multiplication dots inside an equation remain valid. Each
                # semicolon/line separates a complete independent equation.
                equations = re.split(r';|<br\s*/?>', lesson['formula'])
                for equation in equations:
                    self.assertEqual(equation.count('='), 1, equation)
                    left, right = equation.split('=')
                    self.assertTrue(left.strip() and right.strip(), equation)
                equation_count += len(equations)
        self.assertEqual(equation_count, 9)

    def test_offline_surface(self):
        html = (ROOT / 'circle-lab.html').read_text()
        self.assertNotRegex(html, r'(?i)(?:src|href)=["\'](?:https?:|//)')
        self.assertNotRegex(html, r'\b(?:fetch|XMLHttpRequest|WebSocket|EventSource|eval|Function|localStorage|sessionStorage|indexedDB)\s*[.(]')
        self.assertIn("connect-src 'none'", html)
        self.assertIn("form-action 'none'", html)
        self.assertEqual(len(re.findall('<button data-lesson="[0-5]"', html)), 6)
        self.assertIn('prefers-reduced-motion', html)
        self.assertIn('aria-valuenow', html)
        self.assertIn('type="number"', html)
        self.assertIn('<noscript>', html)
        self.assertIn('role="status"', html)

    def test_document_links(self):
        from urllib.parse import unquote, urlsplit
        for file in ROOT.glob('*.md'):
            text = re.sub(r'```.*?```', '', file.read_text(), flags=re.S)
            for target in re.findall(r'\]\(([^)]+)\)', text):
                url = urlsplit(target)
                if not url.scheme and url.path:
                    self.assertTrue((file.parent / unquote(url.path)).exists(), f'{file.name}: {target}')
        html = (ROOT / 'circle-lab.html').read_text()
        for anchor in re.findall(r'href="#([^" ]+)"', html):
            self.assertIn(f'id="{anchor}"', html)

    def test_math_fixtures(self):
        result = subprocess.run(['node', str(ROOT / 'tests/test_math.js')], check=True, text=True, capture_output=True, timeout=10)
        self.assertIn('33 mathematical fixtures passed', result.stdout)

if __name__ == '__main__':
    unittest.main()
