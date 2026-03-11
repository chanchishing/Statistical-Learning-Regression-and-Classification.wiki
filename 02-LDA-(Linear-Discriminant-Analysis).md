## Linear Discriminant Analysis (LDA)

Linear Discriminant Analysis (LDA) is a Generative Model.  The "Discriminant" in its name refers to the decision boundaries it creates (linear discriminants), the way it learns its parameters is not Discriminative.

[note: not to confuse with Latent Dirichlet Allocation in text topic identification.  Both are Generative Model and rely on Bays Theorem]

### How LDA learn (the distribution)

LDA learns how the data is distributed for each class. It makes the following generative assumptions:

- Class Priors: It estimates the probability of seeing each class, $P(Y=k)$, usually denoted as $\pi_k$
- Class-Conditional Densities: It assumes the data $X$ for each class $k$ comes from a multivariate Gaussian distribution:

$$ P(X∣Y=k)\sim N(\mu_k,\Sigma)$$

(Note: LDA assumes different means $\mu_k$ for each class, but a shared covariance matrix of the data $X$, $\Sigma$, across all classes.)

### How LDA Classify

Because LDA has learnt/modeled $P(Y=k)$ and $P(X∣Y)$, it uses Bayes' Theorem to classify a new point:

$$ P(Y=k∣X)=\dfrac {P(X∣Y=k)P(Y=k)} {P(X)}$$
 
Calculate $P(Y=k∣X)$ for each $k$ using the above posterior probability, then classify the observation to class $k$ that has the largest posterior probability.

The denominator, $P(X)$, is the probability of seeing the data point $X$ regardless of the class. It is calculated as:

$$P(X)= \sum_j P(X∣Y=j)P(Y=j) $$

Since $P(X)$ is the same for every class $k$, it does not affect the ranking. Therefore, we can ignore it and simply maximize the numerator:

$$ \hat{y} =  \underset{k}{argmax}~P(X∣Y=k)P(Y=k) $$

Since LDA assumes the data $X$ follows a Gaussian (Normal) Distribution, the term $P(X∣Y=k)$ is the Multivariate Gaussian Distribution PDF which is an exponential functions.  To get rid of the exponential and turn multiplications into additions, we take the natural logarithm ($ln$) of the numerator and  it is called the **Linear Discriminant Function**, denoted by $\delta_k(x)$:

$$
\begin{alignat*}{4}
&& \delta_k(x) &= ln(P(X∣Y=k))+ln(P(Y=k)) &&\\
&&  &= x^T\Sigma^{-1}\mu_k-\dfrac{1}{2}\mu_k^T\Sigma^{-1}\mu_k+ln(\pi_k) &&\text{plug in the Multivariate Gaussian Distribution PDF and $\pi_k$ as $P(Y=k)$} \\
&&  & &&\text{and some serious algebraic manipulations } \\
&& & &&\text{note: A $p$-variate Multivariate Gaussian Distribution PDF is } \\
&& & &&\dfrac{1}{(2\pi)^{p/2}|\Sigma|^{1/2}} exp\left( -\dfrac{1}{2} (x-\mu_k)^T \Sigma^{-1} (x-\mu_k) \right) \\
&&~&~&& \\
&& \hat{y} &=  \underset{k}{argmax}~ \delta_k(x) &&\\
\end{alignat*}
$$

 