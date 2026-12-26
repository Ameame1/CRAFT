#!/usr/bin/env python3
"""Compare project-page values with the published PDF or a local TeX source."""

import argparse
import json
import re
import subprocess
from decimal import Decimal
from html.parser import HTMLParser
from pathlib import Path


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.section = None
        self.tables = []
        self.table = None
        self.row = None
        self.cell = None
        self.text = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == 'section':
            self.section = attrs.get('id')
        if tag == 'table' and self.section == 'results':
            self.table = []
        if tag == 'tr' and self.table is not None:
            self.row = []
        if tag in ('td', 'th') and self.row is not None:
            self.cell = []

    def handle_data(self, data):
        self.text.append(data)
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if tag in ('td', 'th') and self.cell is not None:
            self.row.append(''.join(self.cell).strip())
            self.cell = None
        if tag == 'tr' and self.row is not None:
            self.table.append(self.row)
            self.row = None
        if tag == 'table' and self.table is not None:
            self.tables.append(self.table)
            self.table = None
        if tag == 'section':
            self.section = None


def table(tex, label):
    end = tex.index(r'\label{' + label + '}')
    start = max(tex.rfind(r'\begin{table}', 0, end),
                tex.rfind(r'\begin{table*}', 0, end))
    assert start >= 0, label
    return tex[start:end]


def numbers(cells):
    # Only the first numeric literal in a cell is the score; later ones are deltas.
    return [Decimal(re.search(r'-?\d+(?:\.\d+)?', c).group()) for c in cells]


def tex_data(tex):
    title = re.search(r'\\title\{([^}]+)\}', tex).group(1)
    main = table(tex, 'tab:main_results_v1')
    rows = [numbers(line.split('&')[2:]) for line in main.splitlines()
            if line.strip().startswith(r'\quad')]
    ablation = table(tex, 'tab:comparison_7b_v1_v5')
    v1 = [numbers(line.split('&')[1:]) for line in ablation.splitlines()
          if line.strip().startswith(r'CRAFT$_{\text{v1}}$')]
    human = table(tex, 'tab:human_validation')
    dimensions = [numbers(line.split('&')[1:]) for line in human.splitlines()
                  if line.strip().startswith(('Plan-Reason &', 'Evidence Gr. &',
                                               'Answer Deriv. &', 'Gold Doc Cit. &'))]
    return title, rows, v1, dimensions


def pdf_data(pdf):
    # Poppler's layout mode keeps the score columns of Tables 1–3 in order.
    pages = pdf.split('\f')
    title = ' '.join(' '.join(pages[0].splitlines()[:2]).split())
    main = pages[5].split('Table 1:')[0]
    rows = [numbers(line.split()[-9:]) for line in main.splitlines()
            if re.search(r'\s+(?:Pre-Trained|API|Trained)\s+\d+\.\d+', line)]
    ablation = pages[6].split('Table 2:')[0]
    v1 = [numbers(line.split()[1:]) for line in ablation.splitlines()
          if line.strip().startswith('CRAFTv1 ')]
    # Table 3 occupies only the right-hand column on page 8.
    dimensions = [numbers(line.split()[-6:]) for line in pages[7].splitlines()
                  if re.search(r'(?:Plan-Reason|Evidence Gr\.|Answer Deriv\.|Gold Doc Cit\.)\s+\d', line)]
    return title, rows, v1, dimensions


def check(paper, page):
    if paper.suffix.lower() == '.pdf':
        try:
            source = subprocess.check_output(
                ['pdftotext', '-layout', str(paper.resolve()), '-'], encoding='utf-8')
        except FileNotFoundError:
            raise SystemExit('Reading the PDF requires pdftotext from Poppler.') from None
        title, rows, v1, dimensions = pdf_data(source)
    else:
        source = paper.read_text()
        title, rows, v1, dimensions = tex_data(source)
    html = page.read_text()
    parsed = Page()
    parsed.feed(html)
    text = ' '.join(' '.join(parsed.text).split())
    assert f'<title>{title}</title>' in html
    assert f'<p class="paper-title">{title}</p>' in html

    # The interactive example uses Table 15's document order and Algorithm 1's labels.
    gold = re.search(r'data-f="gold"[^>]*>.*?<span>(.*?)</span>', html, re.S)
    assert gold and json.loads(gold[1]) == [6, 7], 'Unexpected gold_docs example'
    duel = html.split('<section id="duel">', 1)[1].split('</section>', 1)[0]
    assert 'Holiday Harmony' in duel and 'pop/soft rock stations' in duel
    assert 'Adult Contemporary' in duel and '[8]' in duel
    stamps = re.findall(r'class="stamp (ok|no)"', duel)
    assert stamps == ['ok', 'no', 'ok', 'no'] + ['ok'] * 4, 'Unexpected Table 15 verdicts'
    fields = json.loads(re.search(r'const CHECK_FIELDS\s*=\s*(\{.*?\});', html, re.S)[1])
    assert fields == {
        'A': ['plan', 'reason'], 'B': ['gold', 'reason'],
        'C': ['reason', 'answer'], 'D': ['gold', 'reason'],
    }, 'Unexpected links between trace fields and judge checks'

    assert len(rows) == 17 and all(len(row) == 9 for row in rows)
    base, sft, craft = rows[3], rows[12], rows[16]
    api = [max(row[i] for row in rows[6:9]) for i in range(9)]
    expected = [
        [[row[i] for i in (0, 3, 6)] for row in (base, sft, api, craft)],
        [[row[i] for i in (2, 5, 8)] for row in (base, sft, api, craft)],
        [[row[0], row[2]] for row in rows[13:17]],
    ]
    assert len(parsed.tables) == 3
    checked = 0
    for actual, wanted in zip(parsed.tables, expected):
        values = [[Decimal(x) for x in row[1:]] for row in actual[1:]]
        assert values == wanted, (values, wanted)
        checked += sum(map(len, wanted))

    for name, wanted in [('EM_DATA', expected[0]), ('FAITH_DATA', expected[1])]:
        block = re.search(r'const ' + name + r' = \{(.*?)\n\};', html, re.S).group(1)
        actual = []
        for key in ('base', 'sft', 'api', 'craft'):
            seq = re.search(key + r':\[([^]]+)\]', block).group(1)
            actual.append([Decimal(x) for x in seq.split(',')])
        assert actual == wanted, name
        checked += sum(map(len, wanted))
    scale = re.search(r'const SCALE_DATA = \{(.*?)\n\};', html, re.S).group(1)
    for index, key in enumerate(('em', 'faith')):
        actual = numbers(re.search(key + r':\[([^]]+)\]', scale).group(1).split(','))
        assert actual == [row[index] for row in expected[2]], key
        checked += len(actual)

    assert len(v1) == 4
    assert v1[0] == base and v1[1] == sft and v1[3] == craft
    deltas = [craft[0] - v1[2][0], craft[2] - v1[2][2],
              craft[6] - api[6], craft[6] - base[6],
              craft[2] - base[2], craft[2] - sft[2]]
    for delta in deltas:
        assert f'{delta:.2f}' in text, delta
    for value in (v1[2][0], v1[2][2], craft[0], api[0]):
        assert f'{value:.2f}' in text, value

    assert len(dimensions) == 4
    for row in dimensions:
        assert sum(row[:4]) == 500
        assert f'κ {row[-1]:.2f}' in text
    mean_agreement = sum(row[-2] for row in dimensions) / 4
    mean_kappa = sum(row[-1] for row in dimensions) / 4
    assert f'{mean_agreement:.1f}' in text
    assert f'κ {mean_kappa:.2f}' in text
    assert '500' in text
    pdf_url = 'https://aclanthology.org/2026.emnlp-main.1447.pdf'
    for label, number in [('Table 1', 6), ('Table 2', 7), ('Table 3', 8),
                          ('Appendix A', 13), ('Table 15', 19)]:
        assert f'href="{pdf_url}#page={number}">{label}</a>' in html, label
    paper_text = ' '.join(source.split())
    assert '1,000 test examples and evaluate them ten times' in paper_text
    assert 'mean over ten 1,000-example evaluation' in paper_text
    assert ('For each benchmark, the paper reports the mean over ten evaluation runs '
            'on the same 1,000 randomly selected test examples' in text)
    print(f'PASS: title, {checked} table/chart score occurrences, 6 deltas, '
          'ablation scores, human-validation counts and aggregates, '
          'Table 15 example, paper references and evaluation protocol.')
    print('This check compares the page with the paper without running inference.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paper', type=Path, required=True)
    parser.add_argument('--page', type=Path, default=Path('index.html'))
    args = parser.parse_args()
    check(args.paper, args.page)
