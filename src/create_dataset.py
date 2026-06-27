"""
Creates a realistic product review dataset
with 3 sentiment classes: positive, negative, neutral
"""
import pandas as pd
import os

reviews = [
    # ── POSITIVE reviews ──────────────────────────────
    ("This product is absolutely amazing! Exceeded all my expectations.", "positive"),
    ("Best purchase I have made this year. Highly recommend to everyone.", "positive"),
    ("Outstanding quality. Arrived quickly and works perfectly.", "positive"),
    ("Love this product! It does exactly what it promises.", "positive"),
    ("Five stars! Great value for money. Will buy again.", "positive"),
    ("Excellent build quality. Very happy with this purchase.", "positive"),
    ("Works great! Setup was easy and performance is top notch.", "positive"),
    ("Fantastic product. My whole family loves it.", "positive"),
    ("Super fast delivery and product quality is superb.", "positive"),
    ("Absolutely worth every penny. Great customer service too.", "positive"),
    ("Perfect! Exactly as described. Very satisfied customer.", "positive"),
    ("This is the best product in its category. Highly impressed.", "positive"),
    ("Wonderful experience from ordering to delivery. 10/10.", "positive"),
    ("Great product at an unbeatable price. Very impressed.", "positive"),
    ("Works like a charm. Exactly what I was looking for.", "positive"),
    ("Quality is exceptional. Way better than I expected.", "positive"),
    ("Super happy with this. Would definitely recommend.", "positive"),
    ("Brilliant product. Does everything it says and more.", "positive"),
    ("Amazing value. Solid build and great performance.", "positive"),
    ("Really pleased with this purchase. Fast shipping too.", "positive"),
    ("Incredible product. Far exceeded my expectations.", "positive"),
    ("So glad I bought this. Works perfectly every time.", "positive"),
    ("Top quality item. Packaging was great, arrived in perfect condition.", "positive"),
    ("Highly satisfied. This product changed my daily routine.", "positive"),
    ("Best thing I bought all year. Absolutely love it.", "positive"),
    ("Wow, just wow. This product is a game changer.", "positive"),
    ("Sturdy, reliable, and exactly as described. Very happy.", "positive"),
    ("Great product. Easy to use and very effective.", "positive"),
    ("Exceeded expectations in every way. Will order again.", "positive"),
    ("Delighted with this purchase. Arrived ahead of schedule.", "positive"),

    # ── NEGATIVE reviews ──────────────────────────────
    ("Terrible product. Broke after just two days of use.", "negative"),
    ("Complete waste of money. Does not work as advertised.", "negative"),
    ("Very disappointed. Quality is extremely poor.", "negative"),
    ("Returned immediately. Cheaply made and overpriced.", "negative"),
    ("Do not buy this. It stopped working within a week.", "negative"),
    ("Worst purchase ever. Packaging was damaged and product missing parts.", "negative"),
    ("Absolutely awful. Customer service refused to help.", "negative"),
    ("Poor quality. Looks nothing like the photos.", "negative"),
    ("Total garbage. Fell apart the first time I used it.", "negative"),
    ("Do not waste your money on this. Complete junk.", "negative"),
    ("Horrible experience. Late delivery and wrong item sent.", "negative"),
    ("This product is a scam. Nothing like what was advertised.", "negative"),
    ("Terrible quality control. Half the parts were missing.", "negative"),
    ("Extremely fragile. Broke on first use. Very disappointing.", "negative"),
    ("Awful product. Instructions were wrong and it never worked.", "negative"),
    ("Broken on arrival. Packaging was poor and item was damaged.", "negative"),
    ("Very poor quality. Started rusting after one week.", "negative"),
    ("Not worth even one star. Completely useless product.", "negative"),
    ("Defective product. Returned immediately for full refund.", "negative"),
    ("Garbage. Does not work. Seller ignored my complaints.", "negative"),
    ("Disgraceful quality. Fell apart immediately.", "negative"),
    ("Avoid this product at all costs. Total waste of money.", "negative"),
    ("Cheap material, bad design, does not function properly.", "negative"),
    ("Extremely unhappy. Product failed within 24 hours.", "negative"),
    ("Would give zero stars if possible. Absolutely dreadful.", "negative"),
    ("Misleading description. Product is nothing like shown.", "negative"),
    ("Terrible experience. Took weeks to arrive and was broken.", "negative"),
    ("Faulty item. Seller takes no responsibility. Stay away.", "negative"),
    ("Not functional at all. Money completely wasted.", "negative"),
    ("Dreadful quality. Already stopped working after 3 days.", "negative"),

    # ── NEUTRAL reviews ───────────────────────────────
    ("Product is okay. Does what it says but nothing special.", "neutral"),
    ("Average quality. Neither great nor terrible.", "neutral"),
    ("It works as expected. Nothing to complain about.", "neutral"),
    ("Decent product for the price. Could be better.", "neutral"),
    ("Meets basic requirements. Not particularly impressive.", "neutral"),
    ("Standard quality. Arrived on time. Does the job.", "neutral"),
    ("It is fine. Not amazing but not bad either.", "neutral"),
    ("Acceptable product. Some minor issues but overall okay.", "neutral"),
    ("Works as described. Average in every way.", "neutral"),
    ("Okay product. Packaging could be improved.", "neutral"),
    ("Neither impressed nor disappointed. Just okay.", "neutral"),
    ("Does what it is supposed to do. Pretty average.", "neutral"),
    ("Middle of the road product. Some pros and cons.", "neutral"),
    ("Adequate for basic use. Nothing exceptional.", "neutral"),
    ("Reasonable quality for the price point.", "neutral"),
    ("It is alright. Not the best but gets the job done.", "neutral"),
    ("Mediocre product. Works but has room for improvement.", "neutral"),
    ("Expected more but it is functional enough.", "neutral"),
    ("Fairly standard product. No major issues.", "neutral"),
    ("Just okay. Would not strongly recommend or discourage.", "neutral"),
    ("Average experience overall. Product is functional.", "neutral"),
    ("Not bad but not great. Somewhere in the middle.", "neutral"),
    ("Works fine for basic tasks. Nothing spectacular.", "neutral"),
    ("So so product. Serves its purpose but unremarkable.", "neutral"),
    ("Okay for occasional use. Would not rely on it heavily.", "neutral"),
    ("Satisfactory but not outstanding. Normal quality.", "neutral"),
    ("Decent enough. Some good points and some bad points.", "neutral"),
    ("It does the job. Average build quality.", "neutral"),
    ("Not impressed but not disappointed either.", "neutral"),
    ("Functional product. Meets minimum expectations.", "neutral"),
]

df = pd.DataFrame(reviews, columns=["review_text", "sentiment"])

# shuffle
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

os.makedirs("data/raw", exist_ok=True)
df.to_csv("data/raw/reviews.csv", index=False)

print(f"Dataset created: {len(df)} reviews")
print(f"\nClass distribution:")
print(df["sentiment"].value_counts())
print(f"\nSample:")
print(df.head(3))