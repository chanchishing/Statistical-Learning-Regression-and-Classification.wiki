## Generative and Discriminative models

The difference between **Generative** and **Discriminative** models lies in what probability distribution they learn and how they approach the problem of classification or prediction.

## Discriminative Models

A discriminative model learns the **conditional probability distribution**:

$$ P(Y \mid X) $$

It models the decision boundary directly. It answers the question: "_Given the data_ $X$, _what is the probability that it belongs to class_
$Y$ _?_"

To make a prediction for a new input $x$, the model selects the class $y$ that maximizes this probability:

$$ \hat{y} =  \underset{y}{argmax}~P(y \mid x) $$

## Generative Models

A generative model learns the **joint probability distribution**:

$$P(X,Y)$$
