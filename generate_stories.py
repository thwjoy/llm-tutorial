"""Generate word-level toy stories with a known entropy floor."""

import argparse
import json
import math
import random
from array import array
from collections import Counter
from itertools import accumulate
from pathlib import Path

HE = ["tom", "sam", "ben", "max", "leo", "jack", "finn", "noah", "oli", "dan", "ted", "rob", "jim", "kai", "ned", "raj"]
SHE = ["lily", "mia", "ava", "zoe", "emma", "lucy", "rose", "ella", "amy", "kim", "nia", "eve", "ivy", "sue", "ana", "meg"]
ANIMALS = {
    "cat": "meow", "dog": "woof", "cow": "moo", "duck": "quack", "pig": "oink", "sheep": "baa",
    "owl": "hoot", "frog": "ribbit", "mouse": "squeak", "lion": "roar", "horse": "neigh", "bee": "buzz",
    "goat": "maa", "hen": "cluck", "snake": "hiss", "wolf": "howl",
}
COLORS = ["red", "blue", "green", "yellow", "pink", "black", "white", "brown", "orange", "purple", "grey", "gold"]
TRAITS = ["happy", "kind", "brave", "shy", "silly", "sleepy", "clever", "funny", "gentle", "quiet", "loud", "busy"]
PLACES = ["park", "garden", "forest", "beach", "farm", "river", "hill", "school", "shop", "barn", "pond", "cave", "field", "lake", "town", "zoo"]
OBJECTS = ["ball", "hat", "kite", "book", "drum", "cup", "sock", "bell", "key", "box", "scarf", "shoe", "boat", "spoon", "coin", "bag"]
FOODS = ["cake", "bread", "soup", "an apple", "a pear", "jam", "rice", "cheese", "milk", "honey", "a carrot", "an egg"]
THINGS = ["a bird", "a tree", "a flower", "a cloud", "a rock", "a fish", "a bug", "a star", "a leaf", "a rainbow", "a puddle", "a stick"]
GAMES = ["tag", "catch", "hide and seek", "with a ball", "in the mud", "on the swings", "with blocks", "in the sand"]
PAD, EOS, SOS = "<pad>", "<eos>", "<sos>"
WEATHER = ["sunny", "rainy", "windy", "cold", "warm", "snowy", "cloudy", "foggy"]

CLUES = {
    "friends": ["{c} and {c2} made a plan together .", "{c} said , \" we are friends , {c2} . \"", "{c} and {c2} held hands ."],
    "danger": ["{c} heard a loud noise in the {place} and was scared .", "a big dark shadow moved near the {place} .", "{c} said , \" i am scared ! \""],
    "far": ["{hero} walked far away from the {home} .", "{hero} did not know this land .", "the {place} here looked strange to {hero} ."],
    "lost": ["{hero} lost {poss} {ocolor} {obj} at the {lost} .", "{c} looked for the {ocolor} {obj} at the {other} , but it was not there .", "{hero} was sad without {poss} {ocolor} {obj} ."],
    "hungry": ["{hero} was very hungry .", "there was no food for {hero} .", "{hero} looked for food at the {place} ."],
    "greed": ["{hero} took {food} from {c2} .", "{hero} said , \" it is all mine ! \"", "{hero} did not share with {c2} ."],
    "quarrel": ["{c} and {c2} shouted at each other .", "{c} was cross with {c2} .", "{c2} said , \" go away , {c} ! \""],
}
PLOTS = {
    "monster": ("friends", "danger"),
    "voyage": ("danger", "far"),
    "quest": ("far", "lost"),
    "rags": ("lost", "hungry"),
    "tragedy": ("hungry", "greed"),
    "rebirth": ("greed", "quarrel"),
    "comedy": ("quarrel", "friends"),
}
ENDINGS = {
    "monster": "{hero} and {friend} were brave and chased the shadow away . the {home} was safe again .",
    "voyage": "{hero} walked and walked , and at last {pron} came home to the {home} .",
    "quest": "{hero} went back to the {lost} . there {pron} found {poss} {ocolor} {obj} !",
    "rags": "{hero} worked hard every day . soon {pron} had a big house and lots of food .",
    "tragedy": "nobody wanted to play with {hero} . in the end {pron} was all alone .",
    "rebirth": "{friend} was kind to {hero} anyway . {hero} said sorry and was never mean again .",
    "comedy": "{hero} and {friend} laughed and said sorry . they all had a big party .",
}
assert set(Counter(f for pair in PLOTS.values() for f in pair).values()) == {2}, "every clue must fit exactly two plots"
assert len({frozenset(p) for p in PLOTS.values()}) == len(PLOTS), "two plots share the same clue pair"
assert set(CLUES) == {f for pair in PLOTS.values() for f in pair} and set(ENDINGS) == set(PLOTS)


def article(word):
    return "an" if word[0] in "aeiou" else "a"


class Story:
    def __init__(self, rng):
        self.rng = rng
        self.bits = 0.0
        self.words = []

    def pick(self, xs):
        self.bits += math.log2(len(xs))
        return self.rng.choice(xs)

    def say(self, text):
        self.words += text.split()


def make_story(rng, min_words, max_words):
    s = Story(rng)
    s.say(SOS)
    target = s.pick(range(min_words, max_words + 1))
    pool = HE + SHE
    chars = []
    for _ in range(s.pick([2, 3, 4])):
        name = s.pick(pool)
        pool = [p for p in pool if p != name]
        animal = s.pick(list(ANIMALS))
        he = name in HE
        chars.append(dict(name=name, pron="he" if he else "she", poss="his" if he else "her", animal=animal,
                          sound=ANIMALS[animal], color=s.pick(COLORS), trait=s.pick(TRAITS), home=s.pick(PLACES)))

    for i, c in enumerate(chars):
        opener = "once upon a time there was" if i == 0 else "there was also"
        s.say(f"{opener} {article(c['color'])} {c['color']} {c['animal']} named {c['name']} .")
        s.say(f"{c['name']} was very {c['trait']} . {c['pron']} lived near the {c['home']} .")

    hero = chars[0]
    plot = s.pick(list(PLOTS))
    fields = dict(hero=hero["name"], pron=hero["pron"], poss=hero["poss"], home=hero["home"], friend=chars[1]["name"])
    if "lost" in PLOTS[plot]:
        fields.update(ocolor=s.pick(COLORS), obj=s.pick(OBJECTS), lost=s.pick(PLACES))
    seen = set()

    def clue(feature, c, c2):
        templates = CLUES[feature]
        t = s.pick(templates) if feature in seen else templates[0]
        seen.add(feature)
        f = dict(fields, c=c["name"], c2=c2["name"])
        if "{place}" in t:
            f["place"] = s.pick(PLACES)
        if "{other}" in t:
            f["other"] = s.pick([p for p in PLACES if p != fields["lost"]])
        if "{food}" in t:
            f["food"] = s.pick(FOODS)
        s.say(t.format(**f))

    while len(s.words) < target:
        c = s.pick(chars)
        c2 = s.pick([o for o in chars if o is not c])
        kind = s.pick(range(11))
        if kind == 0:
            s.say(f"{c['name']} went to the {s.pick(PLACES)} .")
        elif kind == 1:
            s.say(f"at the {s.pick(PLACES)} , the {c['color']} {c['animal']} saw {s.pick(THINGS)} .")
        elif kind == 2:
            s.say(f"\" {c['sound']} , {c['sound']} ! \" said {c['name']} .")
        elif kind == 3:
            s.say(f"{c['name']} and {c2['name']} played {s.pick(GAMES)} .")
        elif kind == 4:
            s.say(f"{c['name']} ate {s.pick(FOODS)} with {c2['name']} .")
        elif kind == 5:
            clue(s.pick(PLOTS[plot]), c, c2)
        elif kind == 6:
            s.say(f"{c['name']} said , \" i am {c['trait']} ! \"")
        elif kind == 7:
            s.say(f"it was {s.pick(WEATHER)} .")
        elif kind == 8:
            s.say(f"the {c['animal']} sat on the mat and {c['pron']} felt {c['trait']} .")
        elif kind == 9:
            color = s.pick(COLORS)
            s.say(f"{c['name']} gave {c2['name']} {article(color)} {color} {s.pick(OBJECTS)} .")
        else:
            trait = s.pick(TRAITS)
            answer = "yes ." if trait == c["trait"] else f"no , i am {c['trait']} ."
            s.say(f"{c2['name']} asked {c['name']} , \" are you {trait} ? \" {c['name']} said , \" {answer} \"")

    for feature in PLOTS[plot]:
        if feature not in seen:
            clue(feature, hero, chars[1])
    s.say(ENDINGS[plot].format(**fields) + f" the end . {EOS}")
    return s


def write_split(out, name, stories, ids):
    with open(out / f"{name}.bin", "wb") as f:
        array("H", (ids[w] for s in stories for w in s.words)).tofile(f)
    with open(out / f"{name}.idx", "wb") as f:
        array("I", accumulate((len(s.words) for s in stories), initial=0)).tofile(f)


def entropy(counts):
    total = sum(counts.values())
    return -sum(c / total * math.log2(c / total) for c in counts.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-train", type=int, required=True)
    ap.add_argument("--n-val", type=int, required=True)
    ap.add_argument("--block-size", type=int, default=2048)
    ap.add_argument("--min-words", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    max_words = args.block_size - 64
    train = [make_story(rng, args.min_words, max_words) for _ in range(args.n_train)]
    val = [make_story(rng, args.min_words, max_words) for _ in range(args.n_val)]
    longest = max(len(s.words) for s in train + val)
    assert longest <= args.block_size, f"story of {longest} tokens exceeds block size {args.block_size}"

    vocab = [PAD, EOS, SOS] + sorted({w for s in train for w in s.words} - {EOS, SOS})
    unseen = {w for s in val for w in s.words} - set(vocab)
    assert not unseen, f"val words missing from train vocab: {sorted(unseen)}"
    ids = {w: i for i, w in enumerate(vocab)}

    args.out.mkdir(parents=True, exist_ok=True)
    write_split(args.out, "train", train, ids)
    write_split(args.out, "val", val, ids)
    (args.out / "vocab.txt").write_text("\n".join(vocab) + "\n")

    h_uni = entropy(Counter(w for s in train for w in s.words[1:]))
    h_prev = entropy(Counter(w for s in train for w in s.words[:-1]))
    h_pair = entropy(Counter(pair for s in train for pair in zip(s.words, s.words[1:])))
    train_tokens = sum(len(s.words) for s in train)
    val_tokens = sum(len(s.words) for s in val)
    floor = sum(s.bits for s in val) / (val_tokens - len(val))
    stats = {
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "vocab_size": len(vocab),
        "mean_story_tokens": round(train_tokens / args.n_train),
        "max_entropy_bits_per_token": round(math.log2(len(vocab) - 2), 3),
        "unigram_bits_per_token": round(h_uni, 3),
        "bigram_bits_per_token": round(h_pair - h_prev, 3),
        "floor_bits_per_token": round(floor, 3),
        "floor_nats_per_token": round(floor * math.log(2), 3),
    }
    (args.out / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
