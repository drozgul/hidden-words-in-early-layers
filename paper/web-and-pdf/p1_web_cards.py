"""Paper 1, web version: the eight picture cards at the top of the page. Each card leads to one section of the paper.

The drawings are our own (simple SVG shapes in the colours of the page: yellow = hidden word, green = answer). All values and
words in them come from the saved results; an assert stops the program if a word does not fit the data. The program
p1_make_web_version.py calls  cards(...)  and puts the result on the page.
"""
N = 240                                                           # every drawing is N x N units


def text(x, y, s, size=15, cls="k", anchor="middle", more=""):
    return f'<text x="{x:g}" y="{y:g}" class="{cls}" style="font-size:{size}px" text-anchor="{anchor}"{more}>{s}</text>'


def pill(x, y, w, s, cls, size=15, h=27, on="on", more=""):
    """A word on a coloured field; x is the left side, y the upper side."""
    return f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h}" rx="6" class="{cls}"{more}/>' + text(x + w / 2, y + h / 2 + size * .34, s, size, on)


def introduction():
    """The open question: words are known in late layers, but what is in the early layers?"""
    out = []
    for i in range(9):                                            # nine plates, the lowest is the first layer
        y = 191 - 17 * i
        out.append(f'<path d="M80 {y - 23:g}L148 {y:g}L80 {y + 23:g}L12 {y:g}Z" class="{"early" if i < 3 else "plate"}"/>')
    late, middle = 191 - 17 * 8, 191 - 17 * 5
    return "".join(out) + (f'<path d="M148 {late:g}H160M148 {middle:g}H160" class="wire"/>' + pill(160, late - 13.5, 66, "Lisbon", "gr")
                           + pill(160, middle - 13.5, 70, "Portugal", "ye")
                           + text(194, 209, "?", 82, "k", more=' font-weight="700"') + text(80, 23, "late layers", 15, "q") + text(80, 231, "early layers", 15, "q"))


def methods(shown):
    """The J-lens as a telescope; the words are the readout at the end of the cue in layer 14 of the 13B model."""
    sky = [("Portugal", 157, 95, 24, "sunny"), ("Portuguese", 143, 62, 15, "star"), ("Lisbon", 172, 123, 16, "leaf"), ("Goa", 112, 123, 14, "star"), ("India", 187, 43, 14, "star")]
    assert all(w in shown for w, *_ in sky), shown
    stars = "".join(f'<circle cx="{x}" cy="{y}" r="{r}" class="star"/>' for x, y, r in ((120, 35, 1.5), (207, 73, 1.6), (101, 82, 1.3), (150, 144, 1.5), (212, 108, 1.2), (152, 27, 1.1), (133, 142, 1), (196, 134, 1.2)))
    tube = ('<g transform="translate(56 184) rotate(-46)"><rect x="-44" y="-7" width="16" height="14" rx="3" class="k"/><rect x="-30" y="-12" width="72" height="24" rx="3" class="k"/>'
            '<rect x="16" y="-12" width="8" height="24" class="ye"/><rect x="40" y="-16" width="15" height="32" rx="3" class="k"/></g>')
    return (f'<path d="M84 137L77 92L146 162L107 160Z" class="beam"/><circle cx="154" cy="85" r="77" class="night"/>{stars}'
            + "".join(text(x, y, w, size, cls) for w, x, y, size, cls in sky)
            + f'<path d="M56 188L30 232M56 188L57 235M56 188L84 232" class="leg"/>{tube}')


def at_the_cue(shown, last, n):
    """One dot is one prompt (7B model, first third of the layers): the hidden word at the cue and at the last token."""
    cols, d = 11, 8
    rows = n // cols
    assert rows * cols == n and last == 0

    def block(x, count):
        full, rest = divmod(count, cols)
        top, bottom = 40, 40 + rows * d
        out = f'<rect x="{x}" y="{top}" width="{cols * d}" height="{rows * d}" fill="url(#dots-grey)"/>'
        if count:
            out += f'<rect x="{x}" y="{bottom - full * d}" width="{cols * d}" height="{full * d}" class="paper"/><rect x="{x}" y="{bottom - full * d}" width="{cols * d}" height="{full * d}" fill="url(#dots-gold)"/>'
            out += f'<rect x="{x}" y="{bottom - (full + 1) * d}" width="{rest * d}" height="{d}" class="paper"/><rect x="{x}" y="{bottom - (full + 1) * d}" width="{rest * d}" height="{d}" fill="url(#dots-gold)"/>'
        return out + text(x, 31, f"{100 * count / n:.0f}%", 25, "k", "start", ' font-weight="700"')
    dots = "".join(f'<pattern id="dots-{k}" x="20" y="40" width="{d}" height="{d}" patternUnits="userSpaceOnUse"><circle cx="4" cy="4" r="2.95" class="{k}"/></pattern>' for k in ("grey", "gold"))
    return f"<defs>{dots}</defs>" + block(20, shown) + block(132, last) + text(20, 216, "cue", 15, "k", "start") + text(132, 216, "last token", 15, "k", "start") + text(20, 233, "7B, first third of the layers", 13, "q", "start")


def question(curves):
    """Figure 4 as a small picture (7B model): share of the prompts that show the hidden word, layer by layer."""
    out = [f'<circle cx="26" cy="25" r="6" class="vi"/>', text(38, 30, "needed", 15, "k", "start"), '<circle cx="112" cy="25" r="6" class="pi"/>', text(123, 30, "not needed", 15, "k", "start")]
    for x0, key, label in ((20, "cue", "cue"), (128, "last", "last token")):
        out.append(f'<path d="M{x0} 192H{x0 + 92}" class="base"/>')
        for kind, cls in (("needed", "line vio"), ("not needed", "line pin")):
            v = curves[f"{key}_by_layer, {kind}"]
            out.append('<path d="M' + "L".join(f"{x0 + 92 * i / (len(v) - 1):.1f} {192 - 1.42 * p:.1f}" for i, p in enumerate(v)) + f'" class="{cls}"/>')
        out.append(text(x0, 213, label, 15, "k", "start"))
    return "".join(out) + text(20, 232, "7B, all layers from left to right", 13, "q", "start")


def to_the_end():
    """The attention from the later tokens to the cue is blocked: the way from the cue to the last token is cut."""
    return ('<path d="M66 118C70 66 96 46 122 44" class="way"/><path d="M134 44C162 46 186 68 189 112" class="way cut"/><path d="M182 104L189.500 117L197 104" class="tip"/>'
            '<rect x="122" y="14" width="12" height="60" rx="3" class="re"/>' + pill(29, 122, 74, "Portugal", "ye") + pill(152, 122, 74, "Portugal", "gone", on="q")
            + text(66, 188, "Vasco da Gama", 15) + '<path d="M14 195H118" class="under"/>' + '<rect x="128" y="177" width="16" height="13" rx="3" class="tok"/><rect x="150" y="177" width="25" height="13" rx="3" class="tok"/>'
            + text(189, 188, "is", 15) + text(66, 219, "cue", 14, "q") + text(189, 219, "last token", 14, "q"))


def planets(is_planet, is_moon):
    """The hidden word is the Sun; the words are real planets and moons of Portugal on the word map of the 7B model."""
    for p, moons in (("brazil", ("rio", "amazon")), ("spain", ("madrid",))):
        assert is_planet(p) and all(is_moon(m, p) for m in moons), p
    stars = "".join(f'<circle cx="{x}" cy="{y}" r="{r}" class="star"/>' for x, y, r in ((22, 24, 1.4), (62, 52, 1), (30, 88, 1.2), (205, 18, 1.3), (226, 92, 1), (188, 214, 1.4), (228, 182, 1.1), (150, 222, 1), (84, 14, 1), (222, 232, 1.2)))
    return ('<defs><radialGradient id="sun-light" cx=".62" cy=".3" r=".8"><stop offset="0" stop-color="#ffe683"/><stop offset="1" stop-color="#f3a712"/></radialGradient>'
            '<linearGradient id="planet-a" x1="0" y1="1" x2="1" y2="0"><stop offset=".25" stop-color="#8fd8c8"/><stop offset="1" stop-color="#1c6f73"/></linearGradient>'
            '<linearGradient id="planet-b" x1="0" y1="1" x2="1" y2="0"><stop offset=".25" stop-color="#f5a78c"/><stop offset="1" stop-color="#a33b45"/></linearGradient></defs>'
            f'<rect width="{N}" height="{N}" class="night"/>{stars}<circle cx="36" cy="206" r="126" class="orbit"/><circle cx="36" cy="206" r="180" class="orbit"/>'
            '<circle cx="36" cy="206" r="88" fill="url(#sun-light)"/>' + text(12, 207, "Portugal", 22, "on", "start", ' font-weight="700"')
            + '<circle cx="124" cy="49" r="19" fill="url(#planet-a)"/><circle cx="124" cy="49" r="29" class="orbit"/>' + text(160, 45, "Brazil", 18, "star", "start")
            + '<circle cx="101" cy="31" r="4.500" class="moon"/>' + text(91, 34, "Rio", 14, "moon", "end") + '<circle cx="147" cy="67" r="4.500" class="moon"/>' + text(157, 73, "Amazon", 14, "moon", "start")
            + '<circle cx="147" cy="147" r="14" fill="url(#planet-b)"/><circle cx="147" cy="147" r="23" class="orbit"/>' + text(177, 146, "Spain", 18, "star", "start")
            + '<circle cx="161" cy="165" r="4" class="moon"/>' + text(171, 172, "Madrid", 14, "moon", "start"))


def exchange(prompt, hidden, own, new, answer):
    """The hidden word is exchanged inside the model, and the answer follows (7B model)."""
    assert "Vespa" in prompt and (hidden, own, new, answer) == ("Italy", "Rome", "Pakistan", "Islamabad")
    vespa = ('<g transform="translate(6 -14)"><circle cx="76" cy="104" r="13.500" class="k"/><circle cx="76" cy="104" r="5" class="paper"/><circle cx="160" cy="104" r="13.500" class="k"/><circle cx="160" cy="104" r="5" class="paper"/>'
             '<path d="M50 98C46 72 66 60 98 63C110 64 114 74 116 86H138C141 70 139 58 133 44L143 41C155 58 158 78 154 97H100C98 84 90 80 78 80C66 80 60 86 58 98Z" class="re"/>'
             '<path d="M143 99C145 83 174 82 178 99L170 100C166 91 155 91 151 100Z" class="re"/><path d="M62 61C62 52 78 53 104 55C111 56 110 64 104 64C88 62 74 62 62 61Z" class="k"/>'
             '<path d="M140 46L124 37" class="bar"/><circle cx="147" cy="47" r="6.500" class="ye"/></g>')
    arrow = lambda y: f'<path d="M88 {y}H107M101 {y - 5}L107 {y}L101 {y + 5}" class="arrow"/>'
    return (vespa + text(120, 130, "Vespa", 17) + '<path d="M96 137H144" class="under"/>'
            + pill(27, 152, 52, hidden, "ye old", on="k old") + arrow(165.5) + pill(117, 152, 78, new, "ye")
            + pill(27, 194, 52, own, "gr old", on="k old") + arrow(207.5) + pill(117, 194, 90, answer, "gr"))


def discussion(headings):
    """The parts of the Discussion as a list."""
    names = ["Principal findings", "Interpretation", "Limitations", "Future directions", "Conclusion"]
    assert all(any(h.startswith(n) for h in headings) for n in names), headings
    return "".join(text(22, 52 + 38 * i, n, 21, "k", "start") for i, n in enumerate(names))


def cards(ids, shown, count, curves, is_planet, is_moon, change, headings):
    """The list of the cards: picture, title and link. ids = names of the places on the page."""
    c, last, n = count
    rows = [("introduction", "Introduction", introduction(), "Nine layers of a model as plates. Words are known in the late layers. A question mark stands beside the early layers."),
            ("methods", "Methods", methods(shown), "A telescope that shows words like stars. The brightest one is Portugal."),
            ("hidden-words-at-the-cue", "Hidden words at the cue", at_the_cue(c, last, n), f"One dot is one prompt. In the first third of the layers, the hidden word was shown at the cue in {c} of {n} prompts and at the last token in {last}."),
            ("influence-of-the-question", "Influence of the question", question(curves), "Two small graphs. At the cue, the curves for needed and not needed lie together. At the last token, they lie far apart."),
            ("from-the-cue-to-the-last-token", "From the cue to the last token", to_the_end(), "The way from the cue to the last token is blocked, and the word Portugal fades there."),
            ("planets-and-moons-results", "Planets and moons", planets(is_planet, is_moon), "Portugal is the Sun, Brazil and Spain are planets, Rio, Amazon and Madrid are moons."),
            ("third-experiment-exchange-of-the-hidden-word-results", "Exchange of the hidden word", exchange(*change), "At the cue Vespa, Italy is exchanged for Pakistan. The answer changes from Rome to Islamabad."),
            ("discussion", "Discussion", discussion(headings), "The parts of the Discussion.")]
    assert all(a in ids for a, *_ in rows), [a for a, *_ in rows if a not in ids]
    return '<ul class="cards">' + "\n".join(f'<li><a href="#{a}"><svg viewBox="0 0 {N} {N}"{' class="sky"' if t == "Planets and moons" else ""} role="img" aria-label="{alt}">{svg}</svg><b>{t}</b></a></li>' for a, t, svg, alt in rows) + "</ul>"
