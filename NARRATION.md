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

One of them says: those happened three seconds apart. The other says: no, five. One says they happened in the same place. The other says: no, four light-seconds apart, as far as light travels in four seconds.

Neither of them is wrong. Turns out, not everyone agrees on time and distance.

But everyone agrees on one number. Take the time between the events, multiply it by the speed of light, and square it. Take the distance, and square it. Now subtract. Physicists call the result the interval, and every observer, however they are moving, gets the same answer.

[SHOW: two observers with different clocks and rulers; the two readings differ, then a third quantity, c²t² − d², is identical on both.]

And the sign of the interval is everything. Positive: a clock could travel from one event to the other, so one event can cause the other. Negative: not even light could make the trip, so neither event can possibly influence the other. Exactly zero: only light connects them.

[SHOW: three labelled regions around an event: reachable by a clock, reachable only by light, and out of reach.]

## 2. The question

Pick one of them, and look at their *now*: every event, near or far, happening at the same moment for them.

Can two events in one now cause each other? No. They happen at the same moment, so nothing has time to travel between them.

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

Call the product of the squares, minus the dot product squared, the gap. What is it exactly?

Start in ordinary space, and watch it happen. Lay the first vector flat, with length a. The second vector has length b. Rotate it, and its tip travels around a circle of radius b. Two things matter about the tip: its shadow on the first vector, and its height above.

Now multiply every length by a. The shadow becomes the dot product. The height becomes the area of the parallelogram. And the circle grows to radius a times b: the square root of the product of the squares.

So the dot product and the area are the two coordinates of a point on a circle. Pythagoras: dot product squared, plus area squared, equals the product of the squares. Move the dot product to the other side, and the gap is the parallelogram's area, squared.

Now take a plane with a direction of light. Same recipe: the dot product, and the area. But the identity changes sign.

Here's where the sign comes from. Multiply the two vectors with the geometric product: u v is the dot product plus the wedge, u wedge v, whose size is the area. Swap the order, and the wedge flips sign. Now multiply u v by v u. On one side, v times v is just v squared, so we get u squared times v squared. On the other, the dot product squared, minus the wedge squared.

So everything hangs on the square of the wedge. In ordinary space it is minus the area squared: the wedge turns vectors like a rotation, and rotations trace circles. In a plane with light it is plus the area squared: a hyperbolic rotation, and those trace hyperbolas.

[SHOW: uv = u·v + u∧v, then vu = u·v − u∧v, then uv·vu = u²v² = (u·v)² − (u∧v)². Two rows: ordinary space, (u∧v)² = −area², a small circle; plane with light, (u∧v)² = +area², a small hyperbola.]

The dot product squared, minus the area squared, equals the product of the squares. The point no longer goes around a circle. It slides along a hyperbola.

One identity, true in every signature: the gap is a sign times the parallelogram's area, squared. Positive in ordinary space. Negative here.

[SHOW: Euclidean panel: the first vector horizontal, the second rotating with its tip on a circle; drop the tip's shadow on the first vector and its height above it. Stretch the picture by the first vector's length: the shadow becomes a rectangle labelled "dot product" (base |u|), the height becomes the parallelogram labelled "area" (shear it onto a rectangle of the same base). Second panel: axes (dot product, area); the point moves on a circle of radius |u||v|, with the Pythagoras triangle drawn from the origin. Then the plane with a direction of light: same two axes, the point now moves on a hyperbola x² − y² = u²v². Colour the sign factor separately. This scene returns in beat 9.]

[TRY IT: the notebook. Multiply two random vectors in `euclidean`, then in `sta`; read off the scalar part and the bivector part; plot (scalar, bivector) for many random second vectors and watch a circle appear, then a hyperbola.]

And the sign carries everything. On the circle, the dot product can never go beyond the radius: the ordinary inequality. On the hyperbola, the dot product squared is always at least the product of the squares: reversed.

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

Take the second vector, and subtract whatever part of it points along the first. What remains is orthogonal to the first. Now the two of them form a set of axes for the plane, and in those axes the gap, or the parallelogram's area squared, is simply the square of the first vector times the square of the remainder.

[SHOW: v decomposed into a part along u and a part orthogonal to u; the parallelogram of u and v shears into the rectangle of u and the remainder, same area; the plane spanned by u and v highlighted inside a higher-dimensional picture.]

So what's left to show: the remainder does not point forward. Here sizes matter, and so does the single dimension of time. Split every vector into a time part and a space part. Orthogonal means the time parts, multiplied, match the space parts, dotted. And in ordinary space, Cauchy–Schwarz limits how big that can be. Put those together, and the remainder has no room to point forward.

[SHOW: the split as equations, one line per spoken phrase. u = (t, x), w = (s, y). Orthogonal: ts − x·y = 0, so ts = x·y. Cauchy–Schwarz: x·y ≤ |x||y|. Forward-pointing u: |x| < t. Chain: ts ≤ |x||y| < t|y|, so s < |y|, so w² = s² − |y|² < 0. Colour time parts and space parts differently throughout.]

[SHOW: Lean, brief: the reduction as three statements, in any number of space dimensions.]

[TRY IT: the plane-reduction file. The two proofs marked "live" are short.]

So the claim holds in any number of space dimensions, as long as spacetime has exactly one dimension of time.

## 9. The reason

We have a proof. But do we have a reason? Something we could see?

Look back at what the proof turned on: one sign. Positive, you get Euclid. Negative, directions of light. What does the sign look like?

Let's draw it. Time going up, space going sideways, and the paths of light at forty-five degrees. Together they form the light cone. A forward-pointing vector lives inside it.

[SHOW: the light cone, with a vector u drawn inside it.]

Now, in ordinary geometry, "orthogonal" means a right angle: you rotate the vector by ninety degrees. In spacetime, orthogonal can be as sharp as can be.

Why? Draw one observer's axes: time up, space sideways. Along them, u has a time part a and a space part b. Now swap them: time part b, space part a. The dot product is a times b, minus b times a. Zero. So the swapped vector is orthogonal to u.

And swapping time with space is exactly a reflection across the path of light. Reflect u across the edge of the cone, and the mirror image spans everything orthogonal to u: in this plane, a whole line.

And it has to be this cone. Tilt the mirror, and the picture falls apart.

[SHOW: u = (a, b) and its swap (b, a) as coordinates; the dot product a·b − b·a = 0 written out; then the swap drawn as a reflection across the 45° line.]

[SHOW: the mirror animation: u moves, and its mirror image moves with it, crossing from inside to outside. When u approaches the cone, its mirror closes in from the other side. On the cone itself, u and its mirror coincide.]

The whole reason, right there. A mirror swaps inside and outside. Inside the cone is forward in time. Outside is sideways. So whatever is orthogonal to a forward-pointing vector must be sideways.

And the picture tells you more. In ordinary space the dot product is a cosine: zero is possible, a right angle. For two vectors inside the cone, the dot product is a hyperbolic cosine, never smaller than one. Remember the hyperbola: its branch never reaches zero. No right angle fits inside the cone.

Let's lift the picture into three dimensions.

Start flat: u, the path of light, and u's mirror image. The path of light sits exactly halfway between them, wherever u points.

Now add a second direction of space, out of the page. It's at right angles to the whole page, so it's orthogonal to u.

The mirror image and this new direction span a plane: everything orthogonal to u.

Spin the paths of light around the time axis, and they sweep out the light cone.

Draw a circle in the plane. Now tilt u. The plane tilts with it, the circle stretches into an ellipse, but the plane never enters the cone.

And the cone isn't arbitrary. Put u back upright, and mirror it across every line of the cone. The mirror images land on a circle in our plane. Make the cone steeper or shallower, and the circle lifts away. The directions through it form a cone, not a plane.

Last, push u toward the edge of the cone. The plane closes in, until it touches the cone along a single path of light.

[SHOW: the same animation lifted from 2D to 3D (time up, two space directions). Start with the flat picture in the (x, t) plane: u, the light line, and u's mirror image. Point out the Euclidean fact: the light line bisects the angle between u and its mirror image. Now add the third direction, y, sticking out of the page: it is perpendicular to the whole plane, so orthogonal to u. The mirror image and y span a flat plane through the origin: everything orthogonal to u. Spin the light lines around the time axis to reveal the cone, and keep the orange surface fixed. In that plane draw the unit circle (red), centred at the origin. Tilt u inside the cone, still in the same frame: the plane tilts with it, the circle becomes an ellipse still centred at the origin, and its shadow on the space plane (dashed) stretches along the tilt. The plane is a subspace, so it never enters the cone. Then show the cone is not arbitrary. Put u back on the time axis and mirror it across every generator of the cone, all the way around: at exactly 45° the mirror images form a circle through the origin, a flat plane, a subspace. Now slide the cone steeper or shallower: the circle lifts off the origin, and the rays through it sweep out a cone, no longer a subspace. Only the true light cone gives a plane. Push u toward the cone: the ellipse stretches without limit, the plane closes onto the cone and touches it along one light line. Intended as the picture behind "a light ray is orthogonal to itself" in beat 10. Everything stays in one observer's axes: changing the time and space split, a boost, is a separate topic. Prototypes: the 3D cells in the notebook before section 5d.]

And a vector exactly on the cone is its own mirror image, so orthogonal to itself.

Three facts, three different-sounding surprises. One identity. One sign flipped. And the sign is the light cone.

## 10. Your turn

We showed the "now" of any observer is made entirely of sideways vectors. Turn it around. Take two events with no possible causal connection. Is there an observer who sees them at the same moment?

Such observers should exist, and a recipe finds them: you travel in the direction from one event to the other, at a speed given by the time between them, divided by the distance. The speed is always less than the speed of light, which is exactly why this works.

[TRY IT: the last cell of the notebook builds that observer. Then try to find a second one.]

A loose end. We drew one observer's axes: time up, space sideways. Another observer, moving, splits time from space differently. Their axes tilt. Does the mirror survive? Does the cone stay put? Worth asking yourself before moving on.

[TRY IT: pause and think about it. For a good introduction to the boost, see https://www.youtube.com/watch?v=e7aIVSVc8cI (linked in the description).]

One more question. A light ray is orthogonal to itself. So what does everything orthogonal to a light ray look like, in four dimensions? Not a space. Not a time. Something in between.

[SHOW: credit card: "Animated with" the Manim Community logo, manim.community. Links to the notebook, the Lean files and the boost video (https://www.youtube.com/watch?v=e7aIVSVc8cI) go in the video description, not on screen.]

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
| 9 | The reason | **the mirror animation** (the one scene worth the most time): 2D reflection first, then spun into 3D, where the mirror line becomes a plane, tilting with u, outside the cone |
| 10 | Your turn | observer from the recipe; end card |

Captured screen clips (not manim): notebook hook cell, Lean `lagrange` line, Lean plane-reduction.
