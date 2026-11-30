# Chain-of-thought step size on 3-digit addition

Neil Deshpande · November 2026 · Code and full notes: [github.com/Neil-Deshpande29/ChainOfThought-Arithmetic](https://github.com/Neil-Deshpande29/ChainOfThought-Arithmetic)

## 1. The paper's claim and what it predicts for addition

Nadgir, Balasubramanian and Chaudhari argue that a model learns a task best when it breaks the answer into a sequence of steps, each choosing from a smaller pool of options of the same size, so the possible chains form a balanced tree. This is what chain of thought does: it turns one hard choice into several easier ones, so the task is learned step by step, closer to how a person works through it. Fewer choices per step means more steps, and each step carries its own chance of error, which grows like m^(2/d). So the total error behaves like n · m^(2/d): a large m makes every step hard, and a small m adds more steps where an error can happen. The result is a U-shaped curve in m, and the paper's estimates put its minimum at m* = e^(d/2), where d is the intrinsic dimension of the inputs.

In 3-digit addition, six digits can change. Problems are sampled uniformly from almost every combination, so all six vary independently, and I take d = 6. This predicts m* = e^3 ≈ 20.1.

I expected k1 (m = 10) to do best: it is the closest format to 20, and it is how people learn to add.

## 2. How the setup tests it

The goal is to change only the number of choices per step, m, and hold everything else fixed, so any difference in performance comes from m. Every format uses the same model and training settings (GPT-style, embedding 64, 2 layers, 4 heads, the paper's optimizer settings), so the model adds no other factor; the same digit-by-digit prompt tokens (`0 3 7 + 0 4 8 =`), so the input and d are identical; and the same training and test problems. Only the answer vocabulary changes, so each answer step is a true m-way choice:

| Format | Answer steps (n) | Choices per step | Effective m |
|---|---|---|---|
| split | 8 | 2, then 5 | √10 ≈ 3.2 |
| k1 | 4 | 10 | 10 |
| k2 | 2 | 100 | 100 |
| direct | 1 | ~2,000 | ~2,000 |

Effective m is the per-step choice count that gives the same number of possible answers: split's 8 steps of 2 and 5 cover the same 10,000 answers as k1's 4 steps of 10, so m⁸ = 10⁴ and m = √10.

The sum is written ones digit first, the way addition is done by hand, with carries moving from the ones to the tens to the hundreds. Loss is computed on the answer only, and a problem counts as right only if the model writes the whole answer correctly by itself.

## 3. Results against the prediction

At 10,000 training problems the task is easy for every step format: over 5 seeds, mean test error is 0.000 for split, 0.000 for k1 and 0.001 for k2, while direct fails at 0.917. To separate the formats I trained all four at 500 to 5,000 problems with exactly 3,000 steps each (2 seeds, Figure 1):

| Effective m | 500 | 1,000 | 2,000 | 5,000 |
|---|---|---|---|---|
| split (3.2) | 0.993 | **0.51** | **0.0095** | 0.0003 |
| k1 (10) | 0.994 | 0.67 | 0.0275 | 0.0003 |
| k2 (100) | 0.993 | 0.97 | 0.53 | 0.0008 |
| direct (~2,000) | 0.997 | 1.00 | 0.99 | 0.98 |

![Figure 1. Test error vs effective m after 3,000 steps at each training size (2 seeds); dashed line is the predicted m* = 20.1.](results/plots/error_vs_m_by_size.png)
*Figure 1. Test error vs effective m after 3,000 steps at each training size (2 seeds); dashed line is the predicted m\* = 20.1.*

Split had the lowest mean error at every size where the formats differ, though within seed noise of k1, and both clearly beat k2 and direct. So error grows with m above 10 as the paper predicts, but the best m sits at or below 10, not at the predicted 20.1.

This suggests the intrinsic dimension of the inputs is smaller than I assumed. I took d = 6 by treating each digit as independent, but the model may effectively see the problem as two 3-digit numbers, giving d ≈ 2 and m* = e ≈ 2.7, closest to split. Plugging d = 2 into the paper's cost m^(2/d) / ln m predicts exactly the measured order, split < k1 < k2 < direct, while d = 6 predicts k1 first and split behind k2. In that formula split beats k1 only when d < 3.3.


A grid of training problems against training steps separates data from practice (Figure 2). k1 is accurate almost everywhere (0.996 even at 2,000 problems and 500 steps). Split is limited by steps: below 1,000 steps it reaches only 0.43 to 0.77, but with more steps it is near perfect even at 2,000 problems. k2 is limited by data: at 2,000 problems it never passes 0.62. Direct stays below 0.19 everywhere. The edges of the grid show the two ways training goes wrong. Along the bottom row, too few steps for the number of examples leaves the model underfit. Along the left column, too few problems lets it overfit the small sample. Direct fails at every setting, so this trade-off barely shows in its accuracy.

![Figure 2. Test accuracy over training problems (columns) and training steps (rows), one run per cell.](results/plots/grid_exact_match.png)
*Figure 2. Test accuracy over training problems (columns) and training steps (rows), one run per cell.*

## 4. Why direct fails

Direct fails because of data, not training time. With 10,000 problems, training 4 times longer (200 epochs, 7,800 steps) drives the train loss to 0.002 while the test loss rises to 11.0 and accuracy stays at 5%: the model overfits, memorizing the training problems instead of learning addition. Train and test loss track each other for about the first 200 steps, then separate; test loss bottoms out around steps 600 to 800, which is where overfitting starts. With the same 7,800 steps on 100,000 problems, accuracy reaches 67%. Even so, direct is much harder to learn than the step formats. This matches the paper: with the same d and an m of about 2,000, the per-step error term m^(2/d) is far larger. There are many more wrong answers to choose from (about 5 training examples per possible sum at 10,000 problems), so there is less to learn a pattern from.

Its gradient confirms this: it stays at 1 to 2 for the whole run, while k1's and split's drop to about 0.001 once they have learned the task.


## 5. What surprised me

I assumed repeating the same data would always be worse than having more unique data. But with the same total number of training steps, k1 did just as well on fewer problems seen more times as on more problems seen fewer times, which showed me how much repetition matters. My first data-size experiment had held epochs fixed, which gave small datasets fewer steps and made k1 look data-hungry until a step-matched control fixed it.

I expected loss to fall steadily, but every step format sits on a plateau and then drops suddenly (k1 around step 300, split around 450). On the plateau, train and test loss are equal and close to what guessing answer tokens by their frequency would give, so the model has learned what answers look like but not yet the rule, and then it finds the rule.


## 6. Limits and next steps

I kept the paper's learning rate and settings for every format, treated d = 6 as a hypothesis rather than a measurement, and tested only four values of m.

Next I want to measure d directly on the model's internal representations, as the paper does, starting with addition to test whether the model really treats the problem as two numbers (d ≈ 2). Then I want to try multiplication. The inputs are the same two 3-digit numbers, but every output digit depends on all the input digits, so I expect the model to need a higher intrinsic dimension to represent the problem, and with it a higher m*. Measuring d the same way for multiplication, and running the same format sweep, would test whether its d and best m are higher.
