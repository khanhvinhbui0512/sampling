"""Matched four-example prompts with the checkpoint's required formatting."""

INSTRUCTION = r"Solve the problem step by step. Put the final answer in \boxed{}."
EXAMPLES = (
    ("If the roots of x^2-6x+5=0 are r and s, find r^2+s^2.",
     r"By Vieta's formulas, r+s=6 and rs=5. Therefore r^2+s^2=(r+s)^2-2rs=36-10=\boxed{26}."),
    ("A circle has radius 5. A chord has length 8. Find the distance from the center to the chord.",
     r"The perpendicular from the center bisects the chord. The resulting right triangle has hypotenuse 5 and one leg 4, so the distance is \sqrt{25-16}=\boxed{3}."),
    ("How many positive divisors does 72 have?",
     r"Since 72=2^3\cdot3^2, a divisor can choose four exponents for 2 and three for 3. The product is \boxed{12}."),
    ("A fair die is rolled twice. What is the probability that the sum is 10?",
     r"The ordered outcomes giving 10 are (4,6), (5,5) and (6,4). All 36 outcomes are equally likely, so the probability is 3/36=\boxed{\frac{1}{12}}."),
)


def encode(tokenizer, problem, kind, device):
    examples = "\n\n".join(f"Problem: {q}\nSolution: {a}" for q, a in EXAMPLES)
    text = f"{INSTRUCTION}\n\n{examples}\n\nProblem: {problem}\nSolution:"
    if kind == "instruct":
        text = tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                             add_generation_prompt=True)
    return tokenizer(text, add_special_tokens=kind == "base", return_tensors="pt").input_ids.to(device)
