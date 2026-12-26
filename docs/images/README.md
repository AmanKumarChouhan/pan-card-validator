# Walkthrough image sources

[Photo comparison](photo-quality.png) was generated with the built-in OpenAI image generation tool. The subject is fictional. The three panels are used as inputs by [the CPU walkthrough](../../pan_validator/walkthrough.py). There are no FairFace images or applicant records in this directory.

## Generation prompt

Create a wide landscape 3:1 horizontal photographic comparison strip for an educational software README. Three edge-to-edge square photos of exactly equal width, in one row. No borders, margins, dividers, words, text, logos, symbols, cards, document, or labels. Repeat the exact same frontal photo of one entirely fictional Indian adult man, age 32, short neat black hair, light stubble, plain teal collared shirt, calm expression looking directly into camera, showing his head and a little of his shoulders against a plain pale cool gray wall. Keep identical identity, framing, expression and camera angle in each of the three panels, full hair and chin visible in all three. Left third is sharp and evenly exposed, realistic subtle skin texture. Middle third repeats it severely underexposed, including a very dark background and face, very faint details still visible. Right third repeats the original bright exposure with very heavy optical defocus blur across the entire photo including hair and eyes, clearly out of focus. The three panels show sharp, dark, blurry in precisely this order. No other people.

## Signature examples

[Generated test strokes](demo-signature.jpg) and [blank test box](demo-blank.jpg) are the original synthetic JPEGs from rows 1 and 14 of [the demo generator](../../pan_validator/generate_mock_batch.py). They contain no handwritten personal data.
