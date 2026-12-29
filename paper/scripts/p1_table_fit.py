"""Column widths for a Word table that make it as low as possible (Times New Roman, 10 points).

Use:  from p1_table_fit import best_widths, set_widths
"""
import os
import re

from PIL import ImageFont

FONT = "/System/Library/Fonts/Supplemental/Times New Roman.ttf"
SCALE = 20                                                  # the font is measured 20 times larger
LINE, ROW = 230, 100                                        # height of a line and the space in a row (twips)
_font = ImageFont.truetype(FONT, 10 * SCALE) if os.path.exists(FONT) else None
_width: dict[str, float] = {}


def width(text: str) -> float:
    """Width of a text in twips (1 point = 20 twips)."""
    if text not in _width:
        _width[text] = _font.getlength(text) / SCALE * 20
    return _width[text]


def lines(text: str, room: float) -> int:
    """Number of lines of a cell, broken at spaces."""
    count, used = 1, 0.0
    for word in text.split():
        need = width(word)
        if used and used + width(" ") + need > room:
            count, used = count + 1, 0.0
        used += need + (width(" ") if used else 0)
        while used > room:                                  # a word that is wider than the cell
            count, used = count + 1, used - room
    return count


def height(rows: list[list[str]], widths: list[int], margin: int = 160) -> int:
    """Height of the table in twips."""
    return sum(max(lines(c, w - margin) for c, w in zip(row, widths)) * LINE + ROW for row in rows)


def best_widths(rows: list[list[str]], start: list[int], step: int = 60, least: int = 700) -> list[int]:
    """Moves width between two columns as long as the table gets lower."""
    widths, low = list(start), height(rows, start)
    better = True
    while better:
        better = False
        for size in (step * 4, step * 2, step):
            for a in range(len(widths)):
                for b in range(len(widths)):
                    trial = list(widths)
                    trial[a] -= size
                    trial[b] += size
                    if a != b and trial[a] >= least and height(rows, trial) < low:
                        widths, low, better = trial, height(rows, trial), True
    return widths


def cells(table: str) -> list[list[str]]:
    """Texts of all cells of a table (XML of Word)."""
    plain = lambda x: re.sub(r"<[^>]+>", "", x).replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    return [[plain(c) for c in re.findall(r"<w:tc>.*?</w:tc>", r, re.S)]
            for r in re.findall(r"<w:tr(?: [^>]*)?>.*?</w:tr>", table, re.S)]


def set_widths(table: str, widths: list[int]) -> str:
    """The same table with new column widths."""
    table = re.sub(r"<w:tblGrid>.*?</w:tblGrid>",
                   "<w:tblGrid>" + "".join(f'<w:gridCol w:w="{w}"/>' for w in widths) + "</w:tblGrid>",
                   table, count=1, flags=re.S)

    def row(match):
        number = iter(widths)
        return re.sub(r'<w:tcW w:w="\d+" w:type="dxa"/>', lambda m: f'<w:tcW w:w="{next(number)}" w:type="dxa"/>',
                      match.group(0))

    return re.sub(r"<w:tr(?: [^>]*)?>.*?</w:tr>", row, table, flags=re.S)
