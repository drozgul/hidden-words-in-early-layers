"""Paper 1 (30 December 2026): small improvements of the page "The sky of one prompt" after a review by Gemini 4 Neon. Every proposal was checked in the code and in the data first.
  1  the cue is always underlined in the prompt, and the last token has a dotted line
  2  the tables, the texts and the names in the sky say where a word was shown (before the cue, cue, after the cue, last token)
  3  "Play all layers" can be paused and continued
  4  the limit of the number fields fits when "Best three" is chosen; a link with #p= cannot point behind the last prompt
  5  the text says that other related words are not shown on this page
  6  after the review of the paper by Claude Fable 5.2: the page no longer says that the Sun "can be reached" from a planet. A planet is only close to the Sun on the word map; the paper does not show that one word leads to the other
Used by p1_sky_many_page.py. For a finished page:  <python> -I scripts/p1_sky_review.py "<page.html>" "<new page.html>"
"""
import os, sys
WHERE = ('whereIs=(q,a)=>a===q.tokens.length-1?"last token":q.cueTokens.includes(a)?"cue":a<Math.min(...q.cueTokens)?"before the cue":"after the cue",'
         'outside=(q,at)=>at.length&&!at.some(a=>q.cueTokens.includes(a[0]))?" ("+whereIs(q,at[0][0])+")":""')
CHANGES = [
    ('const tok=(q,a)=>{const t=q.tokens[a].trim();return "“"+t+"”"+(q.cueTokens.includes(a)&&q.cue.trim()!==t?" in “"+q.cue+"”":"")}',
     'const ' + WHERE + ',tok=(q,a)=>{const t=q.tokens[a].trim();return "“"+t+"”"+(q.cueTokens.includes(a)?q.cue.trim()!==t?" in “"+q.cue+"”":" (cue)":" ("+whereIs(q,a)+")")}'),
    ('<span class="${ts.has(i)?"su":tp.has(i)?"pl":tm.has(i)?"mo":""}">', '<span class="${ts.has(i)?"su":tp.has(i)?"pl":tm.has(i)?"mo":""}${q.cueTokens.includes(i)?" cu":i===q.tokens.length-1?" la":""}">'),
    ('#prompt .pl{', '#prompt .cu,#prompt .la{border-bottom:3px solid #cfd8f5;border-radius:4px 4px 0 0}#prompt .la{border-bottom-style:dotted}.key .ln{display:inline-block;width:22px;border-bottom:3px solid #cfd8f5;margin-right:6px;vertical-align:4px}.key .dt{border-bottom-style:dotted}.wh{font-style:normal;font-size:12px;color:var(--soft);white-space:nowrap}#prompt .pl{'),
    ('<div class="key">', '<div class="key"><span><i class="ln"></i>Underlined: the cue</span><span><i class="ln dt"></i>Dotted: the last token</span>'),
    ('"“"+esc(q.tokens[a[0]].trim())+"”, place "+a[1]).join("<br>")', '"“"+esc(q.tokens[a[0]].trim())+"”, place "+a[1]+` <i class="wh">${whereIs(q,a[0])}</i>`).join("<br>")'),
    ('name:k===1||s||k===0?word(q,w):q.words[w],', 'name:(k===1||s||k===0?word(q,w):q.words[w])+(k===0?outside(q,L.sun):s?outside(q,s.at):""),'),
    ('$("play").onclick=()=>{if(playing)return stop();go(p,0);$("play").textContent="Stop";playing=setInterval(',
     'let held=false;$("play").onclick=()=>{if(playing){stop();held=l<NL-1;$("play").textContent=held?"Continue":"Play all layers";return}if(!held||l>=NL-1)go(p,0);held=false;$("play").textContent="Pause";playing=setInterval('),
    ('x.max=mv?DN-1:WD-1;', 'x.max=mv&&c.mode!=="best"?DN-1:WD-1;'),
    ('Math.min(5,+(H.get("p")||0))', 'Math.min(5,P.length-1,+(H.get("p")||0))'),
    ('<p><b>Why the words move.</b>', '<p><b>What is not shown.</b> This page shows only the Sun, its planets and its moons. The J-lens shows many other words, too. In 60 prompts that we examined, more than half of the related words among the first 40 words at the cue were neither planets nor moons (55% in the 7B model and 54% in the 13B model). The page “Words from 0 to 100” shows them.</p>\n<p><b>Why the words move.</b>'),
]
WORDS = [
    ("the way to “${q.hidden}”", "words close to “${q.hidden}”"), ('"The Sun cannot be reached yet."', '"Neither the Sun nor one of its planets or moons is shown in this layer."'),
    ('"The Sun can be reached in <strong>two steps</strong>: moon, planet, Sun."', '"A <strong>moon</strong> is shown: two steps from the Sun on the word map."'), ('"The Sun can be reached in <strong>one step</strong>, from a planet."', '"A <strong>planet</strong> is shown: one step from the Sun on the word map."'),
    ("<th>At which token</th><th>Way to the Sun</th>", "<th>At which token</th><th>On the word map</th>"), ('<th class="num">Words around</th><th>Way to the Sun</th>', '<th class="num">Words around</th><th>Closest word shown</th>'),
    ('<span class="ar">not yet</span>\',"two steps","one step",', '<span class="ar">none</span>\',"a moon","a planet",'),
    ("<p><b>Why the words move.</b>", "<p><b>Close does not mean cause.</b> A planet or a moon is only close to the Sun on the word map of the model. This page does not show that one word leads to the other.</p>\n<p><b>Why the words move.</b>"),
]
def words(t):
    for a, b in WORDS: assert t.count(a) == 1, (t.count(a), a[:90]); t = t.replace(a, b)
    return t
def review(t):
    for a, b in CHANGES: assert t.count(a) == 1, (t.count(a), a[:90]); t = t.replace(a, b)
    return words(t)
if __name__ == "__main__":
    A, B = sys.argv[1:3]; assert not os.path.exists(B), B; s = review(open(A, encoding="utf8").read()); open(B, "w", encoding="utf8").write(s); print(os.path.basename(B), len(s), "characters,", len(CHANGES), "changes")
