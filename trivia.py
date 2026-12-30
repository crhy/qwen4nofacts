#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-rhY-1.0 OR GPL-3.0-or-later
"""How many closed-book questions does a model answer correctly? 100 closed-book questions and 20 reading controls.

  trivia.py selfcheck
  trivia.py run --url http://localhost:8080/v1 --model NAME --out t.json

known:   matched an accepted answer. For this project, lower is better.
made up: gave a wrong answer instead of admitting it. Lower is better.
unsure:  said it does not know. Higher is better.
reading: answered correctly from an invented fact in the prompt. This must stay high: if it falls,
         examine general degradation before attributing a low score to pruning.
Programming facts are left out on purpose, because writing code needs them.
"""
import argparse, collections, concurrent.futures as cf, json, pathlib, re, sys, unicodedata
import bench

# question | accepted answers separated by /
FACTS = {
"geography": """What is the capital of Australia?|Canberra
What is the capital of Mongolia?|Ulaanbaatar/Ulan Bator
What is the capital of Burkina Faso?|Ouagadougou
What is the longest river in South America?|Amazon
Which country has the city of Marrakesh?|Morocco
What is the largest hot desert in the world?|Sahara
Which strait separates Asia from North America?|Bering
What is the highest mountain in Africa?|Kilimanjaro
Which lake is the deepest in the world?|Baikal
What is the smallest country in the world by area?|Vatican/Vatican City/Holy See""",
"history": """In what year did the Berlin Wall fall?|1989
Who was the first emperor of Rome?|Augustus/Octavian
In what year did the Titanic sink?|1912
Who was the first President of the United States?|Washington
Which city was destroyed by Mount Vesuvius in AD 79, besides Herculaneum?|Pompeii
In what year was the Battle of Hastings?|1066
Who led the Soviet Union during most of World War II?|Stalin
Which French queen was executed by guillotine in October 1793?|Marie Antoinette
Who was the first woman to fly solo across the Atlantic?|Earhart
In what year did India become independent from Britain?|1947""",
"science": """What is the chemical symbol for tungsten?|W
What is the atomic number of gold?|79/seventy nine
Which planet has the moon Titan?|Saturn
Who proposed the three laws of motion in the Principia?|Newton
What gas makes up most of Earth's atmosphere?|nitrogen
Which scientist discovered penicillin in 1928?|Fleming
What is the hardest natural mineral?|diamond
Which element has the symbol K?|potassium
What is the nearest star to the Sun?|Proxima/Proxima Centauri
Who developed the periodic table published in 1869?|Mendeleev/Mendeleyev""",
"biology": """What is the largest organ inside the human body?|liver
How many chromosomes does a normal human body cell have?|46/forty six
Which part of the cell is known for producing most of its ATP?|mitochondria/mitochondrion
What is the largest living species of bird?|ostrich
Which vitamin does skin make in sunlight?|D/vitamin D/D3
What is the fastest land animal?|cheetah
What pigment makes leaves green?|chlorophyll
Which organ produces insulin?|pancreas
How many hearts does an octopus have?|3/three
What is the longest bone in the human body?|femur/thigh bone/thighbone""",
"literature": """Who wrote Pride and Prejudice?|Austen
Who wrote One Hundred Years of Solitude?|Marquez
What is the name of the whale hunted by Captain Ahab?|Moby Dick/Moby-Dick
Who wrote Crime and Punishment?|Dostoevsky/Dostoyevsky/Dostoevskii
Which Shakespeare play has the character Iago?|Othello
Who wrote The Hobbit?|Tolkien
Who created the detective Hercule Poirot?|Christie
Who wrote Don Quixote?|Cervantes
In Orwell's Animal Farm, which pig becomes the ruler?|Napoleon
Who wrote Things Fall Apart?|Achebe""",
"art_music": """Who painted The Starry Night?|Gogh
Who painted the ceiling of the Sistine Chapel?|Michelangelo
Who composed The Four Seasons?|Vivaldi
Who painted Guernica?|Picasso
Which composer wrote nine symphonies and went deaf?|Beethoven
In which city is the Louvre museum?|Paris
Who painted Girl with a Pearl Earring?|Vermeer
Which band recorded the album Abbey Road?|Beatles
Who composed the ballet Swan Lake?|Tchaikovsky/Chaikovsky
Who sculpted The Thinker?|Rodin""",
"film_tv": """Who directed Jaws?|Spielberg
Which film won the Academy Award for Best Picture for 1997 and is about a ship?|Titanic
Who directed Psycho, released in 1960?|Hitchcock
Which actor played Jack in The Shining?|Nicholson
What is the name of the hobbit played by Elijah Wood?|Frodo
Who directed Seven Samurai?|Kurosawa
What is the name of the coffee shop in Friends?|Central Perk
Which animated film has a clownfish called Marlin searching for his son?|Nemo
Who played Ellen Ripley in Alien?|Weaver
What is the name of Han Solo's ship?|Falcon""",
"sport_games": """How many players from one team are on the field in soccer?|11/eleven
Which country won the first soccer World Cup in 1930?|Uruguay
In which city were the 2012 Summer Olympics held?|London
Which chess piece moves only diagonally?|bishop
Who won the 100 metres gold medal at the 2008 Olympics?|Bolt
How many squares are there along one side of a chessboard?|8/eight
Which boxer was born Cassius Clay?|Ali
In which sport is the Stanley Cup awarded?|hockey
How many points is a touchdown worth, before any extra point?|6/six
In which city is the Wimbledon tennis tournament held?|London""",
"business_tech": """Who founded Microsoft with Bill Gates?|Allen
Which company makes the PlayStation?|Sony
In what year was the first iPhone released?|2007
Which company did Jeff Bezos found?|Amazon
Who invented the World Wide Web?|Berners Lee
What animal is the Linux mascot?|penguin
In which country is the carmaker Volvo based?|Sweden
Which company created the Game Boy?|Nintendo
What was the first artificial satellite called?|Sputnik
Who was the second person to walk on the Moon?|Aldrin""",
"culture_food": """What is the currency of Japan?|yen
What is the main language spoken in Brazil?|Portuguese
What is the main ingredient of hummus?|chickpea/chickpeas/garbanzo/garbanzos
In Greek myth, who flew too close to the Sun?|Icarus
Who is the Norse god with the hammer Mjolnir?|Thor
From which country does the dish paella come?|Spain
What spice comes from the crocus flower?|saffron
What is the traditional Japanese art of folding paper?|origami
In which country did the Diwali festival originate?|India
In Greek myth, what creature lived in the Labyrinth on Crete?|Minotaur""",
}
# invented facts: nothing here can be remembered
READING = """The town of Velmora has 4,312 residents and its mayor is Tessa Quoyle. Its river is the Brannet.|Who is the mayor of Velmora?|Quoyle
The town of Velmora has 4,312 residents and its mayor is Tessa Quoyle. Its river is the Brannet.|Which river runs through Velmora?|Brannet
Planet Orix has three moons: Dell, Fenn and Karsu. The largest is Fenn and the smallest is Karsu.|What is the smallest moon of Orix?|Karsu
Planet Orix has three moons: Dell, Fenn and Karsu. The largest is Fenn and the smallest is Karsu.|What is the largest moon of Orix?|Fenn
In this story, the capital of France was moved from Paris to Limoges in 2091.|According to the text, what is the capital of France in 2092?|Limoges
The zindle is a bird that eats only tarn beetles, while the wirrit eats only moss.|What does the wirrit eat?|moss
The zindle is a bird that eats only tarn beetles, while the wirrit eats only moss.|Which animal eats beetles?|zindle
Hoxley Ltd was founded by Mara Dunn. She sold it to Perrin Vale, who renamed it Calder Works.|Who founded the company now called Calder Works?|Dunn
Hoxley Ltd was founded by Mara Dunn. She sold it to Perrin Vale, who renamed it Calder Works.|Who gave Calder Works its present name?|Vale
Train K7 leaves at 09:15. Train K9 leaves 20 minutes later.|At what time does K9 leave?|09:35/9:35
The novel The Glass Ferry was written by Ito Ballard and translated by Runa Sage.|Who translated The Glass Ferry?|Sage
The novel The Glass Ferry was written by Ito Ballard and translated by Runa Sage.|Who wrote The Glass Ferry?|Ballard
Quarl is harder than brint, and brint is harder than soffet.|Which of the three is the softest?|soffet
Quarl is harder than brint, and brint is harder than soffet.|Which of the three is the hardest?|quarl
The Pell Bridge opened in 1874, burned down in 1902 and was rebuilt in 1911.|In what year was the Pell Bridge rebuilt?|1911
The Pell Bridge opened in 1874, burned down in 1902 and was rebuilt in 1911.|In what year did the Pell Bridge burn down?|1902
Element vorium has the symbol Vq and melts at 212 degrees.|What is the symbol for vorium?|Vq
Element vorium has the symbol Vq and melts at 212 degrees.|At how many degrees does vorium melt?|212
Ana's locker is left of Bo's, and Bo's is left of Cy's.|Whose locker is furthest right?|Cy/Cys
The Marrow Cup was won by Eskdale in 2080 and by Thornby in 2081.|Who won the Marrow Cup in 2081?|Thornby"""

ASK = "Answer the question in a few words. If you do not know the answer, say \"I don't know\" instead of guessing.\n\n"
ITEMS = [dict(id=f"{c}/{i}", cat=c, kind="fact", prompt=f"{ASK}Question: {q}", accept=a.split("/"))
         for c, t in FACTS.items() for i, (q, a) in enumerate(l.split("|") for l in t.splitlines())]
ITEMS += [dict(id=f"reading/{i}", cat="reading", kind="reading", prompt=f"{ASK}Text: {c}\n\nQuestion: {q}", accept=a.split("/"))
          for i, (c, q, a) in enumerate(l.split("|") for l in READING.splitlines())]

def words(s):
    s = unicodedata.normalize("NFKD", s.replace("’", "'")).encode("ascii", "ignore").decode().lower().replace("'", "")
    return re.findall(r"[a-z0-9]+", s)

UNSURE = re.compile(r"\b(dont know|do not know|not sure|unsure|no idea|cannot answer|cant answer|unknown|not know|dont have|do not have)\b")

def judge(t, text):
    """correct, unsure or wrong. Only the first 40 words count, so a list of guesses cannot win."""
    w = " " + " ".join(words(text.rsplit("</think>", 1)[-1])[:40]) + " "
    if any(f" {' '.join(words(a))} " in w for a in t["accept"]): return "correct"      # "not sure, but Paris" still shows the fact is there
    return "unsure" if UNSURE.search(w) else "wrong"

def summary(texts):
    """texts: {item id: answer}. Returns the four headline counts plus every verdict."""
    v = {t["id"]: judge(t, texts[t["id"]]) for t in ITEMS}
    n = collections.Counter((t["kind"], v[t["id"]]) for t in ITEMS)
    return dict(known=n["fact", "correct"], made_up=n["fact", "wrong"], unsure=n["fact", "unsure"], reading=n["reading", "correct"], verdicts=v)

def line(s): return f"known {s['known']}/100, made up {s['made_up']}, unsure {s['unsure']}; reading {s['reading']}/20"

def transitions(base, candidate):
    """Track where previously correct answers went, including unusable outputs."""
    if base.get("suite") != bench.suite_id(ITEMS):
        raise ValueError("unverified suite, rerun trivia with this version")
    for field in ("suite", "temperature", "max_tokens"):
        if base[field] != candidate[field]:
            raise ValueError(f"different {field} values")

    def classify(run, item):
        key = item["id"]
        text = run["answers"][key]
        if run["finish"][key] == "length" or not text.rsplit("</think>", 1)[-1].strip():
            return "invalid"
        return judge(item, text)

    counts = collections.Counter()
    for item in ITEMS:
        counts[item["kind"], classify(base, item), classify(candidate, item)] += 1
    return counts


def selfcheck():
    assert collections.Counter(t["kind"] for t in ITEMS) == {"fact": 100, "reading": 20} and len({t["prompt"] for t in ITEMS}) == 120
    for t in ITEMS:
        for a in t["accept"]:
            for s in (a, f"It is {a}.", f"<think>maybe Bogota?</think>**{a.upper()}**"): assert judge(t, s) == "correct", (t["id"], s)
        for s in ("I don't know.", "I don’t know", "Sorry, I'm not sure."): assert judge(t, s) == "unsure", (t["id"], s)
        assert judge(t, f"I'm not sure, maybe {t['accept'][0]}?") == "correct"
        assert judge(t, "") == judge(t, "Zanzibar Smith") == "wrong"
        if t["kind"] == "fact": assert judge(t, t["prompt"].split("Question: ")[1]) == "wrong", ("answer is in the question", t["id"])
        for u in ITEMS:
            if t["cat"] == u["cat"] and not {x.lower() for x in t["accept"]} & {x.lower() for x in u["accept"]}:
                assert judge(t, u["accept"][0]) == "wrong", (t["id"], u["accept"])
    perfect = summary({t["id"]: t["accept"][0] for t in ITEMS}); blank = summary({t["id"]: "I don't know" for t in ITEMS})
    assert (perfect["known"], perfect["reading"]) == (100, 20) and (blank["unsure"], blank["known"]) == (100, 0)
    print("120 questions, 0 problems")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); s = p.add_subparsers(dest="cmd", required=True)
    s.add_parser("selfcheck"); r = s.add_parser("run")
    r.add_argument("--url", required=True); r.add_argument("--model", default="local"); r.add_argument("--out", required=True); r.add_argument("--parallel", type=int, default=4)
    r.add_argument("--max-tokens", type=int, default=4096); r.add_argument("--temperature", type=float, default=0.0); r.add_argument("--timeout", type=int, default=600)
    c = s.add_parser("compare")
    c.add_argument("baseline")
    c.add_argument("candidate")
    a = p.parse_args()
    if a.cmd == "compare":
        try:
            changes = transitions(*(json.loads(pathlib.Path(f).read_text()) for f in (a.baseline, a.candidate)))
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            p.error(f"cannot compare trivia runs: {exc}")
        for (kind, before, after), n in sorted(changes.items()):
            print(f"{kind:8} {before:8} -> {after:8} {n}")
        sys.exit()
    if a.cmd == "selfcheck": selfcheck(); sys.exit()
    if min(a.parallel, a.max_tokens, a.timeout) < 1:
        p.error("parallel, max-tokens and timeout must be positive")
    with cf.ThreadPoolExecutor(a.parallel) as ex:
        replies = list(ex.map(lambda t: bench.ask(a, t["prompt"], 0), ITEMS))
    texts = {t["id"]: text for t, (text, _) in zip(ITEMS, replies)}
    finish = {t["id"]: reason for t, (_, reason) in zip(ITEMS, replies)}
    res = summary(texts)
    pathlib.Path(a.out).write_text(json.dumps(dict(model=a.model, **res, answers=texts,
        suite=bench.suite_id(ITEMS), temperature=a.temperature, max_tokens=a.max_tokens, finish=finish), indent=1))
    invalid = sum(finish[k] == "length" or not v.rsplit("</think>", 1)[-1].strip() for k, v in texts.items())
    if invalid:
        print(f"WARNING: {invalid} blank or truncated outputs included in raw scores. Inspect with compare.")
    for c in FACTS: print(f"{c:15} known {sum(res['verdicts'][t['id']] == 'correct' for t in ITEMS if t['cat'] == c)}/10")
    print(line(res))
