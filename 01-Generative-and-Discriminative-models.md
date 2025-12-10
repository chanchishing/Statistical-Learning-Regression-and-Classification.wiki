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

To make a prediction (classification) using a generative model, we use **Bayes' Theorem** to convert the joint probability back into a conditional probability:

$$P(Y∣X)= \dfrac{P(X∣Y)P(Y)} {P(X)}$$

## Generative vs Discriminative Models

<table>
  <thead>
    <tr>
      <th>Feature</th>
      <th>Discriminative Model</th>
      <th>Generative Model</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Probability Modeled</strong></td>
      <td>$P(Y \mid X)$</td>
      <td>$P(X, Y)$ or $P(X \mid Y)P(Y)$</td>
    </tr>
    <tr>
      <td><strong>Focus</strong></td>
      <td>Learns the <strong>boundary</strong> between classes.</td>
      <td>Learns the <strong>distribution</strong> of the data classes.</td>
    </tr>
    <tr>
      <td><strong>Outliers</strong></td>
      <td>Generally more robust against outliers.</td>
      <td>Can be sensitive to outliers as they affect the distribution shape.</td>
    </tr>
    <tr>
      <td><strong>Data Requirements</strong></td>
      <td>Often performs better with larger datasets.</td>
      <td>Can perform well with smaller datasets if the priors $P(Y)$ are good.</td>
    </tr>
    <tr>
      <td><strong>New Data Generation</strong></td>
      <td>Cannot generate new data instances.</td>
      <td>Can generate new samples of $X$ by sampling from $P(X \mid Y)$.</td>
    </tr>
    <tr>
      <td><strong>Example</strong></td>
      <td>Logstic Regression models: $ln \left( \dfrac{P(y=1|X)} {P(y=0|X)} \right)$ </td>
      <td>Naive Bayes, LDA(Linear Discriminant Analysis), ...</td>
    </tr>
  </tbody>
</table>
