"""Convert an arXiv HTML page to plain text (keeps math as LaTeX alttext).

Usage:
    curl -sL https://arxiv.org/html/<id> -o /tmp/p.html
    python3 arxiv_html_to_text.py /tmp/p.html > docs/other/kaynaklar/<id>.txt
"""
import html.parser
import re
import sys


class _Parser(html.parser.HTMLParser):
    def __init__(self):
        super().__init__()
        self.out, self.skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag == "math" and not self.skip:
            self.out.append(" " + dict(attrs).get("alttext", "") + " ")
        if tag in ("script", "style", "math", "annotation"):
            self.skip += 1
        if tag in ("p", "h1", "h2", "h3", "h4", "li", "tr", "figcaption", "div"):
            self.out.append("\n")
        if tag in ("td", "th"):
            self.out.append(" | ")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "math", "annotation"):
            self.skip -= 1

    def handle_data(self, data):
        if not self.skip:
            self.out.append(data)


def convert(text: str) -> str:
    p = _Parser()
    p.feed(text)
    t = re.sub(r"[ \t]+", " ", "".join(p.out))
    return re.sub(r"\n\s*\n+", "\n", t)


if __name__ == "__main__":
    assert "x^2" in convert('<p>a <math alttext="x^2"><mi>x</mi></math></p>')
    print(convert(open(sys.argv[1], encoding="utf-8").read()))
