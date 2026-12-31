"""Offline packaging and embedded-source checks. No browser or network needed."""
from pathlib import Path
from html.parser import HTMLParser
import re
import unittest
ROOT = Path(__file__).resolve().parents[1]
class Resources(HTMLParser):
    def __init__(self):
        super().__init__(); self.external = []
    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        for name in ('src', 'href'):
            v = a.get(name, '')
            if v and not v.startswith(('#', 'data:')): self.external.append((tag, name, v))
class OfflinePackage(unittest.TestCase):
    def setUp(self): self.html = (ROOT / 'change-lab.html').read_text()
    def test_no_external_resources(self):
        p = Resources(); p.feed(self.html); self.assertEqual(p.external, [])
        self.assertNotRegex(self.html, r'\b(fetch\s*\(|XMLHttpRequest|WebSocket\s*\(|EventSource\s*\(|sendBeacon\s*\(|localStorage|sessionStorage|eval\s*\(|new Function\s*\()')
    def test_source_matches_deliverable(self):
        expected = (ROOT / 'source/shell.html').read_text()
        for marker, name in [('STYLE','style.css'),('MODEL','model.js'),('APP','app.js')]:
            expected = expected.replace(f'/* {marker} */', (ROOT / 'source' / name).read_text())
        self.assertEqual(self.html, expected)
    def test_teaching_is_embedded(self):
        for text in ('Only when h ≠ 0', 'we say', 'partial derivatives alone', 'minimum certificate'):
            if text == 'we say': self.assertIn(text, self.html.lower())
            elif text == 'partial derivatives alone': self.assertIn('Having partial derivatives alone',self.html)
            else: self.assertIn(text,self.html)
        self.assertEqual(self.html.count('Observed output:'), 3)
    def test_accessible_and_motion_support(self):
        for text in ('prefers-reduced-motion','focus-visible','aria-live','aria-invalid','Skip to lesson','Read the plot as numbers'):
            self.assertIn(text,self.html)
    def test_bounded_and_stable_math(self):
        self.assertIn("n!==0&&Math.abs(n)<1e-9", self.html)
        self.assertIn('slope:h===0?null:2*x+h',self.html)
        self.assertIn('Number.isFinite(n)',self.html)
if __name__ == '__main__': unittest.main(verbosity=2)
