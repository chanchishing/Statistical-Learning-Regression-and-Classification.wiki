## Linear Discriminant Analysis (LDA)

Linear Discriminant Analysis (LDA) is a Generative Model.  The "Discriminant" in its name refers to the decision boundaries it creates (linear discriminants), the way it learns its parameters is not Discriminative.

LDA learns how the data is distributed for each class. It makes the following generative assumptions:

- Class Priors: It estimates the probability of seeing each class, $P(Y=k)$, usually denoted as $\pi_k$
- Class-Conditional Densities: It assumes the data $X$ for each class $k$ comes from a multivariate Gaussian distribution:

$$ P(X∣Y=k)∼N(\mu_k,\Sigma)$$

(Note: LDA assumes different means $\mu_k$ for each class, but a shared covariance matrix $\Sigma$ across all classes.)


