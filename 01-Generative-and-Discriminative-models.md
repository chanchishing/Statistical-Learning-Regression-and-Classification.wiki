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

It models the distribution of individual classes and the underlying structure of the data. It answers the question: "_What is the likelihood that the feature_ $X$ _and the label_ $Y$ _occur together?_"

Usually, generative models estimate this by factoring the joint probability using the chain rule of probability:

$$P(X,Y)=P(X∣Y)P(Y)$$

$$
\begin{alignat*}{4}
&& P(X,Y) &= P(X∣Y)P(Y) &&\\
&& &\text{where} &&\\
&& &\text{$P(X∣Y)$: The likelihood (how the data is generated given the class)} &&\\
&& &\text{$P(Y)$: The class prior probability.} &&\\
\end{alignat*}
$$ 