# Narration draft: "Why is orthogonal-to-timelike spacelike?"

Narration first, visuals second. Read it aloud: it must work as audio only.
Target ~13 min (about 1,950 spoken words at an audiobook pace).
Rule: the question is posed in beat 2, and the *reason* is withheld until beat 9.

`[SHOW: ...]` = visual idea, to be storyboarded later (manim unless stated).
`[TRY IT: ...]` = a pause where the viewer is invited to run something themselves.
Both are notes, not spoken.

---

## 1. Cold open

Two people look at the same pair of events. A flash of light here, and a flash over there.

One of them says: those happened three seconds apart. The other says: no, five. One says they were a thousand kilometres apart. The other says: closer to two thousand.

Neither of them is wrong. Turns out, not everyone agrees on time and distance.

But everyone agrees on one number. Take the time between the events, multiply it by the speed of light, and square it. Take the distance, and square it. Now subtract. Physicists call the result the interval, and every observer, however they are moving, gets the same answer.

[SHOW: two observers with different clocks and rulers; the two readings differ, then a third quantity, c²t² − d², is identical on both.]

And the sign of the interval is everything. Positive: a clock could travel from one event to the other, so one event can cause the other. Negative: not even light could make the trip, so neither event can possibly influence the other. Exactly zero: only light connects them.

[SHOW: three labelled regions around an event: reachable by a clock, reachable only by light, and out of reach.]

## 2. The question

Pick one of them, and look at their *now*: every event, near or far, happening at the same moment for them.

Can two events in that now cause each other? No. They happen at the same moment, so nothing has time to travel between them.

So we get a rule. Take any two events in anyone's now. The interval between them must be negative.

Let's put this in vectors. The observer moves along a direction in spacetime: a vector pointing forward in time. Their now is every vector at right angles to it. The rule says each of those vectors has a negative square.

Does it hold? Or could some strange observer have a now with two events able to cause each other?

## 3. A test

Let's just try it.

[SHOW: notebook, brief screen capture: pick a random vector pointing forward in time, build everything orthogonal to it, square each piece.]

Pick a random observer. Find everything orthogonal to them. Square each piece. Negative. Negative. Negative.

Do it again with a different observer. Negative, all of them. Again, and again.

[TRY IT: the hook cell in the notebook. Run it as many times as you like, and try to catch one that isn't negative.]

A thousand tries, and not one exception. But a thousand tries isn't a reason. Something is forcing this. What?

## 4. A clue

Look at how the claim is built. "Orthogonal" is a statement about a dot product: the dot product is zero. "Negative square" is a statement about a vector multiplied by itself.

So what connects a dot product to squares?

One famous inequality connects them: Cauchy–Schwarz. It says the dot product of two vectors, squared, is never more than the square of one times the square of the other.

Now put zero in for the dot product. Orthogonal means exactly this. The inequality says: zero is at most the product of the two squares. Which tells us nothing.

But imagine the inequality pointed the *other* way. Then it would say: the product of the two squares is at most zero. And if one of those squares is positive, because the observer points forward in time, the other can't be positive. It has to be negative. Exactly what we've been seeing.

So everything hangs on a single question. In spacetime, which way does Cauchy–Schwarz point?

[SHOW: the inequality, with the dot product replaced by zero. Then the inequality sign flips, and the consequence appears.]

## 5. An experiment

Let's start with ordinary space, where we know the answer. Pick two random vectors, compute both sides. The left side is smaller. Every time.

[TRY IT: the Euclidean cell.]

Now change the rules. Let some directions count as negative. Same experiment: two random vectors, both sides.

And now the inequality fails. Not always, but often. Left side bigger than right.

[TRY IT: the spacetime cell and the mixed-signature cell. Run them repeatedly until it fails.]

When does it fail? Let's keep score. Sort the pairs by the signs of their squares. Both positive, both negative, or one of each.

Take the pairs with opposite signs. The inequality reverses. Every time. Thousands of pairs, no exceptions.

The other cases? It depends. In spacetime, two forward-pointing vectors always reverse. Two sideways ones can go either way.

So the signs of the squares aren't the whole story. Something else is deciding.

Think about what two vectors actually span: a plane. Inside it, every vector has a square, positive, negative, or zero.

In some planes, every nonzero vector has a same sign square. Distance behaves like ordinary geometry.

In others, the squares come in both signs. Walk from a vector with a positive square toward one with a negative square, and you must cross a direction where the square is exactly zero. Those are the directions of light. In a plane they are just two lines, crossing at the origin.

[SHOW: a plane with axes. First, every vector coloured the same: ordinary geometry. Then a plane where the colour changes with the sign of the square, and the boundary between the colours appears as two lines labelled "square zero: light".]

A guess. The inequality reverses exactly when the plane contains a direction of light. Can we find a formula saying so?

## 6. One identity

Let's ask for the exact gap: the product of the squares, minus the dot product squared.

In a plane, with two coordinates and a sign attached to each, expand everything out and a pattern appears. The gap is a sign times a perfect square.

Start in ordinary space, and watch it happen. Two vectors at right angles span a rectangle. Fix one side and tilt the other. The rectangle squeezes into a parallelogram. Its area is a lower band of the old rectangle, so area is lost.

Now look at the tilted side. It rises, and it overhangs. Rise, overhang, and the side itself form a right triangle. Scale the triangle by the length of the fixed side, and the three sides become three areas: the parallelogram, the dot product, and the full rectangle.

Pythagoras. Draw a square on each. The big square is the product of the two squares. One small square is the dot product, squared. The other is the gap: the parallelogram's area, squared. The identity, drawn.

The sign is the product of the two signs of the plane. In ordinary space, plus.

Done. One identity, true in every signature at once.

[SHOW: two perpendicular vectors and the rectangle they span, area labelled. Fix the first vector as the base and tilt the second, keeping its length: the rectangle squeezes into a parallelogram. Shade the band of the original rectangle beneath the parallelogram's top edge, and shear the parallelogram onto it to show the two areas are equal. Then mark the tilted side's rise h and overhang d, forming a right triangle; scale it by the base length so the sides become the parallelogram area, the dot product, and the rectangle area. Draw a square on each side: big square = product of the squares, small squares = gap and dot product squared. Colour the sign factor separately. Keep this scene: it returns in beat 9, where the dot product square becomes the biggest square.]

And the sign carries everything. If the product of signs is positive, the gap is positive: the ordinary inequality. If negative, the gap is negative: reversed, and the dot product's square becomes the biggest of the three.

Is the identity right? You don't have to take my word for it. A proof assistant checks it in one line: unfold the definitions, then let a computer settle the algebra.

[SHOW: Lean, brief screen capture: the statement, then one line of proof, then the checkmark.]

[TRY IT: the Lean file. Delete the proof and try to write it yourself. Hint: "unfold", then "ring".]

## 7. The sign flip

Now everything falls into place.

Take the identity. Put in a dot product of zero. Then the product of the two squares equals the sign times a square. Which means: if the plane contains a direction of light, the product of the squares is at most zero.

One of them is positive, because the observer points forward in time. So the other can't be.

[SHOW: the chain of steps, one per line, each appearing as it's spoken.]

And a short extra argument shows it can't even be zero, unless the vector itself is zero. So every nonzero vector orthogonal to a forward-pointing one has a strictly negative square.

The claim from the beginning, proved.

## 8. But wait

Except I cheated a little.

Our proof lived in a plane. Two coordinates. Spacetime has four. Does the proof still work?

The quantities in the inequality only involve two vectors, and two vectors always live in a plane. So can we always shrink the problem down to the plane?

Take the second vector, and subtract whatever part of it points along the first. What remains is orthogonal to the first. Now the two of them form a set of axes for the plane, and in those axes the gap is simply the square of the first vector times the square of the remainder.

[SHOW: v decomposed into a part along u and a part orthogonal to u; the plane spanned by u and v highlighted inside a higher-dimensional picture.]

So what's left to show: the remainder does not point forward. Here the single dimension of time matters. Orthogonality says the time parts multiply to equal the dot product of the space parts. And in ordinary space, Cauchy–Schwarz holds. Put those together, and the remainder has no room to point forward in time.

[SHOW: Lean, brief: the reduction as three statements, in any number of space dimensions.]

[TRY IT: the plane-reduction file. The two proofs marked "live" are short.]

So the claim holds in any number of space dimensions, as long as spacetime has exactly one dimension of time.

## 9. The reason

We have a proof. But do we have a reason? Something we could see?

Look back at what the proof turned on: one sign. Positive, you get Euclid. Negative, directions of light. What does the sign look like?

Let's draw it. Time going up, space going sideways, and the paths of light at forty-five degrees. Together they form the light cone. A forward-pointing vector lives inside it.

[SHOW: the light cone, with a vector u drawn inside it.]

Now, in ordinary geometry, "orthogonal" means a right angle: you rotate the vector by ninety degrees. Here, rotate it by ninety degrees and you get nonsense. The orthogonal vector is something else entirely.

The mirror image. Reflect u across the edge of the cone, and you've found the vector orthogonal to it.

[SHOW: the mirror animation: u moves, and its mirror image moves with it, crossing from inside to outside. When u approaches the cone, its mirror closes in from the other side. On the cone itself, u and its mirror coincide.]

The whole reason, right there. A mirror swaps inside and outside. Inside the cone is forward in time. Outside is sideways. So whatever is orthogonal to a forward-pointing vector must be sideways.

And the picture tells you more. In ordinary space the dot product is a cosine: zero is possible, a right angle. For two vectors inside the cone, the dot product is a hyperbolic cosine, never smaller than one: the longest side of the triangle from before. It can never be zero. No right angle fits inside the cone.

And a vector exactly on the cone is its own mirror image, so orthogonal to itself.

Three facts, three different-sounding surprises. One identity. One sign flipped. And the sign is the light cone.

## 10. Your turn

We showed the "now" of any observer is made entirely of sideways vectors. Turn it around. Take two events with no possible causal connection. Is there an observer who sees them at the same moment?

Such observers should exist, and a recipe finds them: you travel in the direction from one event to the other, at a speed given by the time between them, divided by the distance. The speed is always less than the speed of light, which is exactly why this works.

[TRY IT: the last cell of the notebook builds that observer. Then try to find a second one.]

One more question. A light ray is orthogonal to itself. So what does everything orthogonal to a light ray look like, in four dimensions? Not a space. Not a time. Something in between.

[SHOW: end card: links to the notebook and the Lean files.]

---

## Appendix: manim scene list (draft)

For when the narration is settled. One scene per beat, so each can be rendered and rehearsed on its own.

| Scene | Beat | What moves |
|---|---|---|
| 1 | Cold open | two observers with different readings; the interval is the same for both |
| 2 | Cold open | three regions around an event: reachable by a clock, only by light, out of reach |
| 3 | The question | observer's direction vector, and the plane of "now" |
| 4 | Clue | Cauchy–Schwarz with zero substituted; the flip |
| 5 | Experiment | table of sign patterns filling in as counts come in |
| 6 | One identity | the identity, the sign factor highlighted |
| 7 | Sign flip | the proof chain, line by line |
| 8 | But wait | decomposition of v; the plane inside a larger space |
| 9 | The reason | **the mirror animation** (the one scene worth the most time) |
| 10 | Your turn | observer from the recipe; end card |

Captured screen clips (not manim): notebook hook cell, Lean `lagrange` line, Lean plane-reduction.
