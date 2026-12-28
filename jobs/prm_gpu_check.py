"""GPU sanity check for Qwen2.5-Math-PRM-7B: a wrong step must score lower than the matching correct step."""

from src.text_generation.sdar_value.prm import PRMScorer, aggregate

QUESTION = "A store sells pencils at 3 dollars each. Tom buys 7 pencils and pays with a 50 dollar bill. How much change does he get?"
GOOD = "Each pencil costs 3 dollars, so 7 pencils cost 7 * 3 = 21 dollars.\n\nHe pays 50 dollars, so the change is 50 - 21 = 29 dollars.\n\nThe answer is \\boxed{29}."
BAD = "Each pencil costs 3 dollars, so 7 pencils cost 7 * 3 = 24 dollars.\n\nHe pays 50 dollars, so the change is 50 - 24 = 26 dollars.\n\nThe answer is \\boxed{26}."


def main():
    scorer = PRMScorer()
    good, _, _ = scorer.score(QUESTION, GOOD)
    bad, _, _ = scorer.score(QUESTION, BAD)
    print("good", [round(x, 3) for x in good], aggregate(good))
    print("bad ", [round(x, 3) for x in bad], aggregate(bad))
    ok = len(good) == len(bad) == 3 and good[0] > 0.5 and bad[0] < good[0] and aggregate(bad)["min"] < aggregate(good)["min"]
    print("PRM CHECK", "PASS" if ok else "FAIL")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
