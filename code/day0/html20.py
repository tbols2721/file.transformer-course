from html.parser import HTMLParser
from urllib.request import urlopen
class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.title, self.links, self.inside = "", [], False
    def handle_starttag(self, tag, attrs):
        if tag == "title": self.inside = True
        if tag == "a" and "href" in dict(attrs):
            self.links.append(dict(attrs)["href"])
    def handle_endtag(self, tag):
        if tag == "title": self.inside = False
    def handle_data(self, text):
        if self.inside: self.title += text
page = Page()
with urlopen("https://example.com", timeout=20) as response:
    page.feed(response.read().decode("utf-8"))
print("title:", page.title)
print("links:", page.links)
# This parses downloaded HTML; it does not execute JavaScript.
