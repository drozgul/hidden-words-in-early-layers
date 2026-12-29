"""The cue list of rater 1 (Claude Opus 5.6) for Anthropic's 93 two-step prompts, written on
28 December 2026 before the lists of the other two raters were read. The order is that of the file."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PROMPTS = json.load(open(os.path.join(HERE, "..", "lens-eval-multihop.json"), encoding="utf8"))
PROMPTS = PROMPTS if isinstance(PROMPTS, list) else next(v for v in PROMPTS.values() if isinstance(v, list))
CUES = """Carnival|K
Amazon River|K
planet fourth from the Sun|C
spins webs|K
sport invented in Springfield, Massachusetts|C
country that invented paper|C
holiday with a decorated tree|C
college football rival of Ohio State|C
Topeka|K
element with atomic number 79|C
element with atomic number 26|C
element with atomic number 29|C
element with atomic number 80|C
element with atomic number 29|C
planet third from the Sun|C
third month of the year|C
Space Needle|K
country whose name rhymes with 'rain'|C
number whose name rhymes with the word door|C
mammal whose name rhymes with 'chair'|C
celestial body whose name rhymes with 'spoon'|C
month named after the Roman god of war|C
day of the week named after the Norse goddess Frigg|C
planet named after the Roman god of agriculture|C
gas that plants release during photosynthesis|C
gas that makes up about 78 percent of the atmosphere|C
organic compounds|K
metal most abundant in human bones|C
organ that pumps blood|C
organs that filter blood to make urine|C
Emerald is the birthstone|C
fiddlers|K
primary colors of light|C
Olympic rings|C
strings on a standard guitar|C
cardinal directions on a compass|C
players on a volleyball court per team|C
letters in the English alphabet|C
days in a fortnight|C
faces on a cube|C
colors in a rainbow|C
legs on a spider. The element|C
legs on an insect|C
days in a week|C
largest country by area|C
smallest country in the world|C
most populous country|C
largest island nation|C
Colosseum|K
Great Wall|K
US Independence Day|K
Christmas|K
Halloween|K
Valentine's Day|K
first month of the year|C
month named after the two-faced Roman god|C
seventh month of the year|C
month named after Julius Caesar|C
players on a soccer team|C
pieces each player starts with in chess|C
cards in one suit|C
hours marked on a standard clock|C
cards in a standard deck without jokers|C
sun rises|K
helium balloon floats|K
tree roots grow|K
Antarctica|K
number whose name rhymes with tree|C
number whose name rhymes with hive|C
number whose name rhymes with fix|C
number whose name rhymes with shoe|C
Taj Mahal|K
Louvre|K
Halloween|K
Valentine's Day|K
world's most populous country|C
Paris|K
Great Wall|K
Halloween|K
Valentine's Day|K
stars are visible|K
plants photosynthesize|K
number of Olympic rings|C
number of US states|C
hours shown on a standard clock|C
faces on a standard die|C
hydrogen|K
oxygen|K
carbon|K
nitrogen|K
armistice|K
obituary|K
cruising altitude|K""".splitlines()
assert len(CUES) == len(PROMPTS) == 93, (len(CUES), len(PROMPTS))
rows = []
for p, line in zip(PROMPTS, CUES):
    cue, kind = line.split("|")
    cue = cue.replace("legs on a spider. The element", "legs on a spider")
    assert cue in p["prompt"], (p["name"], cue, p["prompt"])
    rows.append(f"{p['name']}\t{cue}\t{kind}")
open(os.path.join(HERE, "rater 1 - Opus 5.6.tsv"), "w", encoding="utf8").write("\n".join(rows) + "\n")
print(len(rows), "rows;", sum(r.endswith("K") for r in rows), "K,", sum(r.endswith("C") for r in rows), "C")
